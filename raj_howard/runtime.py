"""Runtime discovery and execution engine for Howard-0.6B (TTS) and Raj-0.6B (ASR) on CPU."""

from __future__ import annotations

import base64
import concurrent.futures
import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .audio import (
    AudioSegment,
    CaptionEntry,
    check_output_format,
    convert_to_wav,
    decode_to_pcm16,
    pcm16_to_wav_bytes,
    split_pcm_on_silence,
    stitch_voiceover,
)
from .sysinfo import HostProfile, WorkerPlan, detect_host, plan_cpu_workers
from .text import TextChunk, normalized_cer, speak_numbers, split_script


DEFAULT_HOME = Path(os.environ.get("RAJ_HOWARD_HOME", Path.home() / ".cache" / "raj-howard"))
REPO_ROOT = Path(__file__).resolve().parent.parent
# Model servers are local, so never send their requests through a configured http_proxy.
_LOCAL_HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass(frozen=True)
class VoiceProfile:
    name: str
    root: Path
    spk_path: Path | None
    rvq_path: Path | None
    wav_path: Path | None
    text_path: Path | None

    @property
    def has_latents(self) -> bool:
        return self.spk_path is not None and self.spk_path.exists()

    @property
    def has_icl(self) -> bool:
        return (
            self.text_path is not None
            and self.text_path.exists()
            and (
                (self.spk_path is not None and self.rvq_path is not None and self.spk_path.exists() and self.rvq_path.exists())
                or (self.wav_path is not None and self.wav_path.exists())
            )
        )


def _candidate_bin_dirs() -> list[Path]:
    dirs = [
        REPO_ROOT / "bin",
        REPO_ROOT / "src" / "qwentts.cpp" / "build-cpu",
        REPO_ROOT / "src" / "llama.cpp" / "build-cpu" / "bin",
        DEFAULT_HOME / "bin",
        Path("/opt/raj-howard/bin"),
    ]
    return [d for d in dirs if d.exists()]


def find_binary(name: str) -> Path | None:
    env_key = f"RAJ_HOWARD_{name.upper().replace('-', '_')}"
    if env_val := os.environ.get(env_key):
        p = Path(env_val)
        if p.exists():
            return p
    for d in _candidate_bin_dirs():
        cand = d / name
        if cand.exists() and os.access(cand, os.X_OK):
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


def _env_with_libs(binary: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    lib_dir = str(binary.parent)
    for var in ("LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH"):
        prev = env.get(var, "")
        env[var] = f"{lib_dir}:{prev}" if prev else lib_dir
    if extra:
        env.update(extra)
    return env


def _candidate_model_dirs() -> list[Path]:
    return [
        REPO_ROOT / "models",
        DEFAULT_HOME / "models",
        Path("/opt/raj-howard/models"),
    ]


def find_model(patterns: list[str]) -> Path | None:
    for base in _candidate_model_dirs():
        if not base.exists():
            continue
        for pat in patterns:
            matches = sorted(base.glob(pat))
            if matches:
                return matches[0]
    return None


def resolve_howard_models(quant: str = "Q4_K_M") -> tuple[Path, Path]:
    q_upper = quant.upper()
    talker = find_model(
        [
            f"**/Howard-0.6B-{q_upper}.gguf",
            "**/Howard-0.6B-Q4_K_M.gguf",
            "**/Howard-0.6B-Q8_0.gguf",
        ]
    )
    codec = find_model(["**/Howard-12Hz-codec-Q8_0.gguf", "**/Howard-12Hz-codec-*.gguf"])
    if not talker or not codec:
        raise FileNotFoundError(
            "Howard-0.6B GGUF weights not found. Run `raj-howard setup` or place GGUFs in models/howard-0.6b/gguf/."
        )
    return talker, codec


def resolve_raj_models(quant: str = "Q8_0") -> tuple[Path, Path]:
    q_upper = quant.upper()
    llm = find_model(
        [
            f"**/Raj-0.6B-{q_upper}.gguf",
            "**/Raj-0.6B-Q8_0.gguf",
            "**/Raj-0.6B-Q4_K_M.gguf",
            "**/Raj-0.6B-Q5_K_M.gguf",
        ]
    )
    mmproj = find_model(["**/mmproj-Raj-0.6B-Q8_0.gguf", "**/mmproj-Raj-0.6B-*.gguf"])
    if not llm or not mmproj:
        raise FileNotFoundError(
            "Raj-0.6B GGUF weights not found. Run `raj-howard setup` or place GGUFs in models/raj-0.6b/gguf/."
        )
    if llm.name != f"Raj-0.6B-{q_upper}.gguf":
        hint = " To create it, run `raj-howard setup --compact`." if q_upper == "Q4_K_M" else ""
        print(f"Raj-0.6B-{q_upper} is not installed, using {llm.name} instead.{hint}", file=sys.stderr)
    return llm, mmproj


def _candidate_voice_dirs() -> list[Path]:
    # Cloned voices live in DEFAULT_HOME and win over a bundled preset of the same name.
    return [
        DEFAULT_HOME / "voices",
        REPO_ROOT / "voices",
        Path("/opt/raj-howard/voices"),
    ]


def list_voices() -> dict[str, VoiceProfile]:
    voices: dict[str, VoiceProfile] = {}
    for root in _candidate_voice_dirs():
        if not root.exists():
            continue
        for entry in sorted(root.iterdir()):
            if not entry.is_dir() or entry.name.startswith(".") or entry.name == "raw":
                continue
            spk = entry / "voice.spk"
            rvq = entry / "voice.rvq"
            wav = entry / "voice.wav"
            txt = entry / "voice.txt"
            if spk.exists() or wav.exists():
                voices.setdefault(
                    entry.name,
                    VoiceProfile(
                        name=entry.name,
                        root=entry,
                        spk_path=spk if spk.exists() else None,
                        rvq_path=rvq if rvq.exists() else None,
                        wav_path=wav if wav.exists() else None,
                        text_path=txt if txt.exists() else None,
                    ),
                )
    return voices


def resolve_voice(voice_spec: str) -> VoiceProfile:
    """Resolve either a named preset/cloned voice or a direct path to a WAV file."""
    p = Path(voice_spec)
    if p.exists() and p.is_file():
        txt = p.with_suffix(".txt")
        spk = p.with_suffix(".spk")
        rvq = p.with_suffix(".rvq")
        return VoiceProfile(
            name=p.stem,
            root=p.parent,
            spk_path=spk if spk.exists() else None,
            rvq_path=rvq if rvq.exists() else None,
            wav_path=p,
            text_path=txt if txt.exists() else None,
        )
    voices = list_voices()
    if voice_spec in voices:
        return voices[voice_spec]
    avail = ", ".join(sorted(voices.keys())) or "(none)"
    raise FileNotFoundError(f"Voice '{voice_spec}' not found. Available voices: {avail}")


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _ServerProcess:
    """A model server child whose stderr is always drained (a full pipe would block the server)."""

    _live: set[_ServerProcess] = set()

    def __init__(self, cmd: list[str], env: dict[str, str]) -> None:
        self._popen = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, env=env)
        self._tail: deque[bytes] = deque(maxlen=32)
        self._drainer = threading.Thread(target=self._drain, daemon=True)
        self._drainer.start()
        self._live.add(self)

    def _drain(self) -> None:
        with self._popen.stderr as stream:
            while data := stream.read1(1 << 16):
                self._tail.append(data)

    def exit_code(self) -> int | None:
        return self._popen.poll()

    def log_tail(self) -> str:
        self._drainer.join(timeout=2)
        return b"".join(list(self._tail)).decode(errors="ignore")[-500:]

    def terminate(self) -> None:
        self._popen.terminate()

    def stop(self) -> None:
        if self.exit_code() is None:
            self.terminate()
            try:
                self._popen.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._popen.kill()
                self._popen.wait()
        self._live.discard(self)


def terminate_servers() -> None:
    """Signal every running model server to exit, unblocking requests waiting on them."""
    for proc in list(_ServerProcess._live):
        proc.terminate()


def _clean_asr_text(raw: str) -> str:
    if "<asr_text>" in raw:
        return raw.split("<asr_text>", 1)[1].strip()
    return raw.strip()


class RajServer:
    """Context manager running a warm local llama-server CPU instance for Raj-0.6B."""

    def __init__(
        self,
        llm_path: Path,
        mmproj_path: Path,
        threads: int = 4,
        parallel_slots: int = 1,
        host: str = "127.0.0.1",
        port: int | None = None,
    ) -> None:
        self.llm_path = llm_path
        self.mmproj_path = mmproj_path
        self.threads = threads
        self.parallel_slots = max(1, parallel_slots)
        self.host = host
        self.port = port or _free_port()
        self.proc: _ServerProcess | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, timeout_sec: float = 90.0) -> None:
        binary = find_binary("llama-server")
        if not binary:
            raise FileNotFoundError("llama-server binary not found.")
        ctx_size = 2048 * self.parallel_slots
        cmd = [
            str(binary),
            "-m",
            str(self.llm_path),
            "--mmproj",
            str(self.mmproj_path),
            "--host",
            self.host,
            "--port",
            str(self.port),
            "-c",
            str(ctx_size),
            "-np",
            str(self.parallel_slots),
            "-ngl",
            "0",
            "--no-mmproj-offload",
            "--device",
            "none",
            "--no-op-offload",
            "-t",
            str(self.threads),
            "-tb",
            str(self.threads),
            "-b",
            "512",
            "--log-disable",
        ]
        env = _env_with_libs(
            binary,
            {
                "OMP_NUM_THREADS": str(self.threads),
                "OPENBLAS_NUM_THREADS": str(self.threads),
            },
        )
        self.proc = _ServerProcess(cmd, env)

        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if (code := self.proc.exit_code()) is not None:
                raise RuntimeError(f"llama-server exited early ({code}): {self.proc.log_tail()}")
            try:
                with _LOCAL_HTTP.open(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.15)
        self.stop()
        raise TimeoutError("Timed out waiting for Raj llama-server /health")

    def transcribe_wav_bytes(self, wav_data: bytes, max_tokens: int = 1024) -> str:
        payload = {
            "messages": [
                {"role": "system", "content": ""},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_audio",
                            "input_audio": {
                                "data": base64.b64encode(wav_data).decode("ascii"),
                                "format": "wav",
                            },
                        }
                    ],
                },
            ],
            "temperature": 0.0,
            "seed": 42,
            "max_tokens": max_tokens,
            "cache_prompt": False,
            "stream": False,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOCAL_HTTP.open(req, timeout=300) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        return _clean_asr_text(content)

    def stop(self) -> None:
        if self.proc:
            self.proc.stop()
        self.proc = None

    def __enter__(self) -> RajServer:
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()


class HowardServer:
    """Context manager running a warm local tts-server CPU instance for Howard-0.6B."""

    def __init__(
        self,
        talker_path: Path,
        codec_path: Path,
        threads: int = 4,
        icl_nonstreaming: bool = True,
        host: str = "127.0.0.1",
        port: int | None = None,
    ) -> None:
        self.talker_path = talker_path
        self.codec_path = codec_path
        self.threads = threads
        self.icl_nonstreaming = icl_nonstreaming
        self.host = host
        self.port = port or _free_port()
        self.proc: _ServerProcess | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self, timeout_sec: float = 90.0) -> None:
        binary = find_binary("tts-server")
        if not binary:
            raise FileNotFoundError("tts-server binary not found.")
        cmd = [
            str(binary),
            "--model",
            str(self.talker_path),
            "--codec",
            str(self.codec_path),
            "--device",
            "CPU",
            "--alias",
            "howard-0.6b",
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--lang",
            "auto",
        ]
        env = _env_with_libs(
            binary,
            {
                "QWENTTS_THREADS": str(self.threads),
                "QWENTTS_ICL_NONSTREAMING": "1" if self.icl_nonstreaming else "0",
                "OMP_NUM_THREADS": str(self.threads),
                "OPENBLAS_NUM_THREADS": str(self.threads),
            },
        )
        self.proc = _ServerProcess(cmd, env)
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            if (code := self.proc.exit_code()) is not None:
                raise RuntimeError(f"tts-server exited early ({code}): {self.proc.log_tail()}")
            try:
                with _LOCAL_HTTP.open(f"{self.base_url}/health", timeout=2.0) as resp:
                    if resp.status == 200:
                        return
            except Exception:
                time.sleep(0.15)
        self.stop()
        raise TimeoutError("Timed out waiting for Howard tts-server /health")

    def register_voice(self, voice: VoiceProfile, use_icl: bool = True) -> str:
        body: dict[str, object] = {"name": voice.name}
        if voice.has_latents and voice.rvq_path and voice.rvq_path.exists():
            body["spk_b64"] = base64.b64encode(voice.spk_path.read_bytes()).decode("ascii")
            body["rvq_b64"] = base64.b64encode(voice.rvq_path.read_bytes()).decode("ascii")
            if use_icl and voice.text_path and voice.text_path.exists():
                body["ref_text"] = voice.text_path.read_text(encoding="utf-8").strip()
        elif voice.wav_path and voice.wav_path.exists():
            body["wav_b64"] = base64.b64encode(voice.wav_path.read_bytes()).decode("ascii")
            if use_icl and voice.text_path and voice.text_path.exists():
                body["ref_text"] = voice.text_path.read_text(encoding="utf-8").strip()
        else:
            raise ValueError(f"Voice {voice.name} has neither latents nor wav_path.")

        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/voices",
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOCAL_HTTP.open(req, timeout=120) as resp:
            resp.read()
        return voice.name

    def synthesize(
        self,
        text: str,
        voice_name: str,
        output_wav: Path,
        seed: int = 42,
        temperature: float = 0.65,
        top_p: float = 0.90,
        sub_temp: float = 0.15,
        max_new_tokens: int = 340,
    ) -> Path:
        payload = {
            "model": "howard-0.6b",
            "input": text,
            "voice": voice_name,
            "language": "auto",
            "response_format": "wav",
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "subtalker_temperature": sub_temp,
            "max_new_tokens": max_new_tokens,
        }
        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/speech",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with _LOCAL_HTTP.open(req, timeout=300) as resp:
            wav_bytes = resp.read()
        output_wav.parent.mkdir(parents=True, exist_ok=True)
        output_wav.write_bytes(wav_bytes)
        return output_wav

    def stop(self) -> None:
        if self.proc:
            self.proc.stop()
        self.proc = None

    def __enter__(self) -> HowardServer:
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()


def synthesize_one_cli(
    text: str,
    voice: VoiceProfile,
    output_wav: Path,
    talker_path: Path,
    codec_path: Path,
    threads: int = 4,
    use_icl: bool = True,
    seed: int = 42,
    temperature: float = 0.65,
    top_p: float = 0.90,
    sub_temp: float = 0.15,
    max_new_tokens: int = 340,
) -> Path:
    """Run qwen-tts directly for one utterance (used for parallel worker pool or single clips)."""
    binary = find_binary("qwen-tts")
    if not binary:
        raise FileNotFoundError("qwen-tts binary not found.")
    cmd = [
        str(binary),
        "--model",
        str(talker_path),
        "--codec",
        str(codec_path),
        "--device",
        "CPU",
        "--lang",
        "auto",
        "--seed",
        str(seed),
        "--temp",
        str(temperature),
        "--top-p",
        str(top_p),
        "--sub-temp",
        str(sub_temp),
        "--max-new",
        str(max_new_tokens),
        "-o",
        str(output_wav),
    ]
    if voice.has_latents:
        cmd.extend(["--ref-spk", str(voice.spk_path)])
        if use_icl and voice.has_icl and voice.rvq_path and voice.text_path:
            cmd.extend(["--ref-rvq", str(voice.rvq_path), "--ref-text", str(voice.text_path)])
    elif voice.wav_path:
        cmd.extend(["--ref-wav", str(voice.wav_path)])
        if use_icl and voice.text_path:
            cmd.extend(["--ref-text", str(voice.text_path)])
    else:
        raise ValueError(f"Voice '{voice.name}' has no .spk or .wav file.")

    env = _env_with_libs(
        binary,
        {
            "QWENTTS_THREADS": str(threads),
            "QWENTTS_ICL_NONSTREAMING": "1",
            "OMP_NUM_THREADS": str(threads),
            "OPENBLAS_NUM_THREADS": str(threads),
        },
    )
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(cmd, input=text.encode("utf-8"), stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"qwen-tts failed ({proc.returncode}): {proc.stderr.decode(errors='ignore')[-500:]}")
    return output_wav


def encode_voice_profile(
    audio_path: Path,
    name: str,
    ref_text: str | None = None,
    voices_root: Path | None = None,
    howard_quant: str = "Q4_K_M",
    raj_quant: str = "Q8_0",
    threads: int | None = None,
) -> VoiceProfile:
    """
    Create a pre-encoded reusable voice profile (.spk + .rvq + .txt + 24kHz .wav).
    If ref_text is omitted, Raj-0.6B automatically transcribes the reference audio!
    """
    codec_bin = find_binary("qwen-codec")
    if not codec_bin:
        raise FileNotFoundError("qwen-codec binary not found.")

    talker_path, codec_path = resolve_howard_models(howard_quant)
    profile = detect_host()
    t = threads or min(4, profile.effective_cpus)

    # Outside the repository, so a cloned voice cannot be committed by accident
    out_dir = (voices_root or (DEFAULT_HOME / "voices")) / name
    out_dir.mkdir(parents=True, exist_ok=True)
    wav_24k = out_dir / "voice.wav"
    convert_to_wav(audio_path, wav_24k, sample_rate=24000)

    # Run qwen-codec --talker to extract voice.spk and voice.rvq in one pass
    cmd = [
        str(codec_bin),
        "--model",
        str(codec_path),
        "--talker",
        str(talker_path),
        "--device",
        "CPU",
        "-i",
        str(wav_24k),
    ]
    env = _env_with_libs(
        codec_bin,
        {
            "QWENTTS_THREADS": str(t),
            "OMP_NUM_THREADS": str(t),
            "OPENBLAS_NUM_THREADS": str(t),
        },
    )
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"qwen-codec failed ({proc.returncode}): {proc.stderr.decode(errors='ignore')[-500:]}")

    spk_path = out_dir / "voice.spk"
    rvq_path = out_dir / "voice.rvq"
    if not spk_path.exists() or not rvq_path.exists():
        raise RuntimeError(f"Expected {spk_path} and {rvq_path} to be created by qwen-codec.")

    # Auto-transcribe with Raj-0.6B if no transcript was provided
    if not ref_text:
        llm_path, mmproj_path = resolve_raj_models(raj_quant)
        pcm16 = decode_to_pcm16(wav_24k, sample_rate=16000)
        with RajServer(llm_path, mmproj_path, threads=t, parallel_slots=1) as srv:
            ref_text = srv.transcribe_wav_bytes(pcm16_to_wav_bytes(pcm16, 16000))

    txt_path = out_dir / "voice.txt"
    txt_path.write_text(ref_text.strip() + "\n", encoding="utf-8")

    return VoiceProfile(
        name=name,
        root=out_dir,
        spk_path=spk_path,
        rvq_path=rvq_path,
        wav_path=wav_24k,
        text_path=txt_path,
    )


def transcribe_file(
    audio_path: Path,
    quant: str = "Q8_0",
    chunk_sec: float = 18.0,
    workers_override: int | None = None,
    threads_override: int | None = None,
) -> dict:
    """Transcribe an audio/video file on CPU with silence-cut chunks and parallel Raj workers."""
    t0 = time.monotonic()
    llm_path, mmproj_path = resolve_raj_models(quant)
    pcm = decode_to_pcm16(audio_path, sample_rate=16000)
    duration = len(pcm) / (16000 * 2)
    segments = split_pcm_on_silence(pcm, sample_rate=16000, chunk_sec=chunk_sec)

    host = detect_host()
    plan = plan_cpu_workers(
        task="asr",
        n_items=len(segments),
        profile=host,
        workers_override=workers_override,
        threads_override=threads_override,
    )

    # Start N independent RajServer workers (each pinned to threads_per_worker) so parallel
    # audio encoder + LLM decode scale cleanly across CPU cores without single-server contention.
    results: list[tuple[AudioSegment, str]] = [None] * len(segments)  # type: ignore[list-item]
    servers = [
        RajServer(llm_path, mmproj_path, threads=plan.threads_per_worker, parallel_slots=1)
        for _ in range(plan.workers)
    ]
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=plan.workers) as pool:
            list(pool.map(lambda s: s.start(), servers))

        # Partition segments round-robin across warm workers
        buckets: list[list[AudioSegment]] = [[] for _ in range(plan.workers)]
        for i, seg in enumerate(segments):
            buckets[i % plan.workers].append(seg)

        def _run_bucket(worker_idx: int) -> None:
            srv = servers[worker_idx]
            for seg in buckets[worker_idx]:
                wav_b = pcm16_to_wav_bytes(seg.pcm, sample_rate=16000)
                txt = srv.transcribe_wav_bytes(wav_b)
                results[seg.index] = (seg, txt)

        with concurrent.futures.ThreadPoolExecutor(max_workers=plan.workers) as pool:
            futs = [pool.submit(_run_bucket, wi) for wi in range(plan.workers)]
            for f in futs:
                f.result()
    finally:
        for srv in servers:
            srv.stop()

    elapsed = time.monotonic() - t0
    captions = [
        CaptionEntry(index=i + 1, start_sec=seg.start_sec, end_sec=seg.end_sec, text=txt)
        for i, (seg, txt) in enumerate(results)
        if txt.strip()
    ]
    full_text = "\n".join(c.text for c in captions)
    return {
        "text": full_text,
        "segments": [
            {"index": c.index, "start": round(c.start_sec, 3), "end": round(c.end_sec, 3), "text": c.text}
            for c in captions
        ],
        "captions": captions,
        "audio_seconds": round(duration, 3),
        "processing_seconds": round(elapsed, 3),
        "rtf": round(elapsed / max(0.001, duration), 3),
        "model": llm_path.name,
        "plan": {"workers": plan.workers, "threads_per_worker": plan.threads_per_worker, "reason": plan.reason},
    }


def _job_key(chunks: list[TextChunk], voice: VoiceProfile, models: tuple[Path, ...], settings: dict) -> str:
    """Identify a narration by everything that affects its synthesized audio."""
    files = (voice.spk_path, voice.rvq_path, voice.text_path, None if voice.has_latents else voice.wav_path)
    spec = {
        "texts": [speak_numbers(c.text) for c in chunks],
        "voice": [sha256_file(f) if f else None for f in files],
        "models": [(m.name, m.stat().st_size) for m in models],
        **settings,
    }
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:24]


@contextlib.contextmanager
def _narration_job(key: str) -> Iterator[Path]:
    """Yield a directory for finished lines: kept if the narration is interrupted, removed once it succeeds."""
    job_dir = DEFAULT_HOME / "jobs" / key
    job_dir.mkdir(parents=True, exist_ok=True)
    with (job_dir / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("This narration is already running in another process.") from None
        yield job_dir
        shutil.rmtree(job_dir)


def _progress(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def narrate_script(
    text: str,
    output_path: Path,
    voice_spec: str = "female",
    howard_quant: str = "Q4_K_M",
    raj_quant: str = "Q8_0",
    use_icl: bool = True,
    max_chars: int = 150,
    seed: int = 42,
    temperature: float = 0.65,
    top_p: float = 0.90,
    sub_temp: float = 0.15,
    max_new_tokens: int = 340,
    sentence_pause_ms: int = 180,
    paragraph_pause_ms: int = 380,
    normalize_loudness: bool = True,
    verify_with_raj: bool = False,
    max_cer: float = 0.12,
    max_retries: int = 2,
    workers_override: int | None = None,
    threads_override: int | None = None,
) -> dict:
    """
    Generate a full multi-sentence voiceover on CPU using Howard-0.6B with parallel warm
    workers, optional Raj-0.6B QA verification & auto-retry, and ffmpeg stitching.

    Finished lines are saved as they complete, so rerunning an interrupted narration resumes it.
    """
    t0 = time.monotonic()
    check_output_format(output_path)
    chunks = split_script(text, max_chars=max_chars)
    if not chunks:
        raise ValueError("Input script is empty.")

    talker_path, codec_path = resolve_howard_models(howard_quant)
    voice = resolve_voice(voice_spec)
    host = detect_host()
    total = len(chunks)
    job_key = _job_key(
        chunks,
        voice,
        (talker_path, codec_path),
        {
            "use_icl": use_icl,
            "seed": seed,
            "temperature": temperature,
            "top_p": top_p,
            "sub_temp": sub_temp,
            "max_new_tokens": max_new_tokens,
        },
    )

    with _narration_job(job_key) as job_dir:
        clip_paths = [job_dir / f"chunk_{c.index:04d}.wav" for c in chunks]
        qa_reports: list[dict] = [{} for _ in chunks]
        pending = [c for c in chunks if not clip_paths[c.index].exists()]
        if len(pending) < total:
            _progress(f"Resuming: {total - len(pending)} of {total} lines already synthesized")

        plan = plan_cpu_workers(
            task="tts",
            n_items=len(pending),
            profile=host,
            workers_override=workers_override,
            threads_override=threads_override,
        )
        # HowardServer daemons stay warm across lines (~3 GB peak RSS per worker)
        servers = [
            HowardServer(
                talker_path=talker_path,
                codec_path=codec_path,
                threads=plan.threads_per_worker,
                icl_nonstreaming=True,
            )
            for _ in range(plan.workers)
        ]

        # One chunk: a single qwen-tts run avoids the server round trip. More: warm servers.
        use_server = total > 1

        def _start(srv: HowardServer) -> None:
            srv.start()
            srv.register_voice(voice, use_icl=use_icl)

        def _synthesize(srv: HowardServer, ch: TextChunk, out: Path, line_seed: int, temp: float) -> None:
            sampling = {
                "seed": line_seed,
                "temperature": temp,
                "top_p": top_p,
                "sub_temp": sub_temp,
                "max_new_tokens": max_new_tokens,
            }
            spoken = speak_numbers(ch.text)
            if use_server:
                srv.synthesize(text=spoken, voice_name=voice.name, output_wav=out, **sampling)
            else:
                synthesize_one_cli(
                    text=spoken,
                    voice=voice,
                    output_wav=out,
                    talker_path=talker_path,
                    codec_path=codec_path,
                    threads=plan.threads_per_worker,
                    use_icl=use_icl,
                    **sampling,
                )

        progress_lock = threading.Lock()
        synthesized = total - len(pending)

        def _synth_bucket(wi: int) -> None:
            nonlocal synthesized
            for ch in pending[wi :: plan.workers]:
                clip = clip_paths[ch.index]
                part = clip.with_suffix(".part.wav")
                _synthesize(servers[wi], ch, part, seed + ch.index, temperature)
                part.replace(clip)  # Only complete clips get the name a resumed run looks for
                with progress_lock:
                    synthesized += 1
                    _progress(f"[{synthesized}/{total}] synthesized ({time.monotonic() - t0:.0f}s)")

        try:
            if pending:
                with concurrent.futures.ThreadPoolExecutor(max_workers=plan.workers) as pool:
                    if use_server:
                        list(pool.map(_start, servers))
                    list(pool.map(_synth_bucket, range(plan.workers)))

            # Optional Raj-0.6B QA verification + auto-retry loop
            if verify_with_raj:
                for srv in servers[1:]:  # Retries only use servers[0]; free ~3 GB each before loading Raj
                    srv.stop()
                qa_settings = {"model": raj_quant, "max_cer": max_cer, "max_retries": max_retries}
                unverified: list[TextChunk] = []
                for ch in chunks:
                    saved = clip_paths[ch.index].with_suffix(".qa.json")
                    record = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
                    if record.get("settings") == qa_settings:
                        qa_reports[ch.index] = record["report"]
                    else:
                        unverified.append(ch)
                if unverified:
                    llm_path, mmproj_path = resolve_raj_models(raj_quant)
                    qa_threads = min(4, host.effective_cpus)
                    with RajServer(llm_path, mmproj_path, threads=qa_threads, parallel_slots=1) as raj:
                        for done, ch in enumerate(unverified, total - len(unverified) + 1):
                            clip = clip_paths[ch.index]
                            candidate = clip
                            best_cer = 999.0
                            best_bytes = b""
                            best_hyp = ""
                            attempts = 0
                            for attempt in range(max_retries + 1):
                                attempts = attempt + 1
                                if attempt > 0:
                                    if use_server and servers[0].proc is None:
                                        _start(servers[0])  # Not started when every line was resumed
                                    candidate = clip.with_suffix(".part.wav")
                                    _synthesize(
                                        servers[0],
                                        ch,
                                        candidate,
                                        seed + ch.index + attempt * 1009,
                                        max(0.45, temperature - 0.1 * attempt),
                                    )
                                pcm16 = decode_to_pcm16(candidate, sample_rate=16000)
                                hyp = raj.transcribe_wav_bytes(pcm16_to_wav_bytes(pcm16, 16000))
                                _, _, cer = normalized_cer(ch.text, hyp)
                                if cer < best_cer:
                                    best_cer = cer
                                    best_bytes = candidate.read_bytes()
                                    best_hyp = hyp
                                if cer <= max_cer:
                                    break
                            if attempts > 1:
                                candidate.write_bytes(best_bytes)
                                candidate.replace(clip)
                            report = {
                                "attempts": attempts,
                                "cer": round(best_cer, 4),
                                "passed": best_cer <= max_cer,
                                "transcript": best_hyp,
                            }
                            qa_reports[ch.index] = report
                            qa_part = clip.with_suffix(".qa.part")
                            qa_part.write_text(
                                json.dumps({"settings": qa_settings, "report": report}, ensure_ascii=False),
                                encoding="utf-8",
                            )
                            qa_part.replace(clip.with_suffix(".qa.json"))
                            verdict = "passed" if report["passed"] else "FAILED"
                            _progress(
                                f"[{done}/{total}] verified line {ch.index + 1}: {verdict}, "
                                f"CER {best_cer:.3f} ({time.monotonic() - t0:.0f}s)"
                            )
        finally:
            for srv in servers:
                srv.stop()

        captions, total_audio_sec = stitch_voiceover(
            clip_paths=clip_paths,
            texts=[c.text for c in chunks],
            paragraph_ends=[c.paragraph_end for c in chunks],
            output_path=output_path,
            sentence_pause_ms=sentence_pause_ms,
            paragraph_pause_ms=paragraph_pause_ms,
            trim_silence=True,
            normalize_loudness=normalize_loudness,
        )

    elapsed = time.monotonic() - t0
    return {
        "output": str(output_path),
        "voice": voice.name,
        "voice_mode": "icl" if (use_icl and voice.has_icl) else "xvec",
        "model": talker_path.name,
        "chunks": len(chunks),
        "audio_seconds": round(total_audio_sec, 3),
        "processing_seconds": round(elapsed, 3),
        "rtf": round(elapsed / max(0.001, total_audio_sec), 3),
        "plan": {"workers": plan.workers, "threads_per_worker": plan.threads_per_worker, "reason": plan.reason},
        "captions": captions,
        "qa": qa_reports if verify_with_raj else None,
    }


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()
