"""Unified zero-dependency CLI for the Raj-0.6B + Howard-0.6B CPU Cloud Combo."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import signal
import sys
import time
import urllib.request
from pathlib import Path

from . import __version__
from .audio import write_srt
from .runtime import (
    DEFAULT_HOME,
    HowardServer,
    RajServer,
    encode_voice_profile,
    find_binary,
    list_voices,
    narrate_script,
    resolve_howard_models,
    resolve_raj_models,
    terminate_servers,
    transcribe_file,
)
from .sysinfo import detect_host, plan_cpu_workers


EXIT_QA_FAILED = 3

HF_DOWNLOADS = {
    "howard-q4": (
        "https://huggingface.co/aungzaythant/Howard-0.6B/resolve/main/gguf/Howard-0.6B-Q4_K_M.gguf",
        "howard-0.6b/gguf/Howard-0.6B-Q4_K_M.gguf",
    ),
    "howard-codec": (
        "https://huggingface.co/aungzaythant/Howard-0.6B/resolve/main/gguf/Howard-12Hz-codec-Q8_0.gguf",
        "howard-0.6b/gguf/Howard-12Hz-codec-Q8_0.gguf",
    ),
    "raj-q8": (
        "https://huggingface.co/aungzaythant/Raj-0.6B/resolve/main/gguf/Raj-0.6B-Q8_0.gguf",
        "raj-0.6b/gguf/Raj-0.6B-Q8_0.gguf",
    ),
    "raj-mmproj": (
        "https://huggingface.co/aungzaythant/Raj-0.6B/resolve/main/gguf/mmproj-Raj-0.6B-Q8_0.gguf",
        "raj-0.6b/gguf/mmproj-Raj-0.6B-Q8_0.gguf",
    ),
}


class _HubRedirects(urllib.request.HTTPRedirectHandler):
    """Remember the SHA-256 Hugging Face sends when redirecting a large file to its CDN."""

    sha256: str | None = None

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        etag = headers.get("X-Linked-ETag", "").strip('"')
        if re.fullmatch(r"[0-9a-f]{64}", etag):
            self.sha256 = etag
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [cached] {dest}", file=sys.stderr)
        return
    tmp = dest.with_suffix(dest.suffix + ".part")
    print(f"  [fetch]  {url} -> {dest}", file=sys.stderr)
    req = urllib.request.Request(url, headers={"User-Agent": f"raj-howard-cpu/{__version__}"})
    redirects = _HubRedirects()
    digest = hashlib.sha256()
    size = 0
    with urllib.request.build_opener(redirects).open(req, timeout=300) as resp, tmp.open("wb") as out:
        expected = resp.headers.get("Content-Length")
        while block := resp.read(1 << 20):
            out.write(block)
            digest.update(block)
            size += len(block)
    problem = None
    if expected is not None and size != int(expected):
        problem = f"got {size} of {expected} bytes"
    elif redirects.sha256 and digest.hexdigest() != redirects.sha256:
        problem = f"SHA-256 is {digest.hexdigest()}, expected {redirects.sha256}"
    if problem:
        tmp.unlink()
        raise RuntimeError(f"Download of {url} failed: {problem}")
    tmp.replace(dest)


def cmd_doctor(args: argparse.Namespace) -> int:
    host = detect_host()
    tts_plan = plan_cpu_workers("tts", n_items=8, profile=host)
    asr_plan = plan_cpu_workers("asr", n_items=8, profile=host)

    bins = {name: str(find_binary(name) or "MISSING") for name in ("qwen-tts", "qwen-codec", "tts-server", "llama-server", "llama-quantize", "ffmpeg")}
    models: dict[str, str] = {}
    try:
        t, c = resolve_howard_models(args.howard_quant)
        models["howard_talker"] = str(t)
        models["howard_codec"] = str(c)
    except FileNotFoundError as e:
        models["howard"] = f"MISSING ({e})"
    try:
        l, m = resolve_raj_models(args.raj_quant)
        models["raj_llm"] = str(l)
        models["raj_mmproj"] = str(m)
    except FileNotFoundError as e:
        models["raj"] = f"MISSING ({e})"

    voices = {
        k: {"latents": v.has_latents, "icl": v.has_icl, "path": str(v.root)}
        for k, v in list_voices().items()
    }
    report = {
        "version": __version__,
        "host": {
            "os": host.os_name,
            "arch": host.arch,
            "logical_cpus": host.logical_cpus,
            "physical_cpus": host.physical_cpus,
            "cgroup_cpus": host.cgroup_cpus,
            "effective_cpus": host.effective_cpus,
            "ram_gb": host.ram_gb,
            "isa_flags": list(host.isa_flags),
        },
        "recommended_batch_plan": {
            "tts_8_chunks": {"workers": tts_plan.workers, "threads": tts_plan.threads_per_worker},
            "asr_8_chunks": {"workers": asr_plan.workers, "threads": asr_plan.threads_per_worker},
        },
        "binaries": bins,
        "models": models,
        "voices": voices,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    missing = [name for name, path in bins.items() if path == "MISSING" and name != "llama-quantize"]
    missing += [name for name, path in models.items() if path.startswith("MISSING")]
    if not voices:
        missing.append("voices")
    if missing:
        print(f"Not ready, missing: {', '.join(missing)}", file=sys.stderr)
    return 1 if missing else 0


def cmd_setup(args: argparse.Namespace) -> int:
    target = Path(args.dest or (DEFAULT_HOME / "models"))
    print(f"Downloading Raj-0.6B + Howard-0.6B CPU bundle to {target} ...", file=sys.stderr)
    for key, (url, rel) in HF_DOWNLOADS.items():
        _download_file(url, target / rel)

    raj_q8 = target / "raj-0.6b/gguf/Raj-0.6B-Q8_0.gguf"
    raj_q4 = target / "raj-0.6b/gguf/Raj-0.6B-Q4_K_M.gguf"
    if args.compact and not raj_q4.exists():
        quant_bin = find_binary("llama-quantize")
        if not quant_bin:
            raise SystemExit("--compact needs llama-quantize. Run scripts/cloud-setup.sh first.")
        import subprocess

        print("Quantizing Raj-0.6B Q8_0 -> Q4_K_M (smaller, less accurate)...", file=sys.stderr)
        subprocess.run(
            [str(quant_bin), "--allow-requantize", str(raj_q8), str(raj_q4), "Q4_K_M", "4"],
            check=True,
        )
    print("Setup complete. Ready for offline CPU inference.", file=sys.stderr)
    return 0


def cmd_narrate(args: argparse.Namespace) -> int:
    if args.script:
        text = Path(args.script).read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    elif not sys.stdin.isatty():
        text = sys.stdin.read()
    else:
        raise SystemExit("Provide --text, --script <file>, or pipe text on stdin.")

    res = narrate_script(
        text=text,
        output_path=Path(args.output),
        voice_spec=args.voice,
        howard_quant=args.howard_quant,
        raj_quant=args.raj_quant,
        use_icl=not args.xvec_only,
        max_chars=args.max_chars,
        seed=args.seed,
        temperature=args.temp,
        top_p=args.top_p,
        sub_temp=args.sub_temp,
        max_new_tokens=args.max_new,
        sentence_pause_ms=args.pause_ms,
        paragraph_pause_ms=args.paragraph_pause_ms,
        normalize_loudness=not args.no_normalize,
        verify_with_raj=args.verify,
        max_cer=args.max_cer,
        max_retries=args.retries,
        workers_override=args.workers,
        threads_override=args.threads,
    )

    if args.srt:
        write_srt(res["captions"], Path(args.srt))
    summary = {k: v for k, v in res.items() if k != "captions"}
    summary["captions"] = [
        {"index": c.index, "start": round(c.start_sec, 3), "end": round(c.end_sec, 3), "text": c.text}
        for c in res["captions"]
    ]
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    failed = [i + 1 for i, qa in enumerate(res["qa"] or []) if not qa["passed"]]
    if failed:
        print(f"QA failed for line(s) {failed}: above --max-cer {args.max_cer}. Audio was still written.", file=sys.stderr)
        return EXIT_QA_FAILED
    return 0


def cmd_clone(args: argparse.Namespace) -> int:
    ref_text = Path(args.text_file).read_text(encoding="utf-8").strip() if args.text_file else args.text
    vp = encode_voice_profile(
        audio_path=Path(args.audio),
        name=args.name,
        ref_text=ref_text,
        voices_root=Path(args.voices_dir) if args.voices_dir else None,
        howard_quant=args.howard_quant,
        raj_quant=args.raj_quant,
        threads=args.threads,
    )
    out = {
        "name": vp.name,
        "dir": str(vp.root),
        "spk": str(vp.spk_path),
        "rvq": str(vp.rvq_path),
        "transcript": vp.text_path.read_text(encoding="utf-8").strip() if vp.text_path else "",
    }
    print(json.dumps(out, indent=2, ensure_ascii=False))
    return 0


def cmd_transcribe(args: argparse.Namespace) -> int:
    res = transcribe_file(
        audio_path=Path(args.audio),
        quant=args.raj_quant,
        chunk_sec=args.chunk_sec,
        workers_override=args.workers,
        threads_override=args.threads,
    )
    if args.srt:
        write_srt(res["captions"], Path(args.srt))
    if args.format == "txt":
        print(res["text"])
    elif args.format == "srt":
        from .audio import format_srt_time

        for c in res["captions"]:
            print(f"{c.index}\n{format_srt_time(c.start_sec)} --> {format_srt_time(c.end_sec)}\n{c.text}\n")
    else:
        payload = {k: v for k, v in res.items() if k != "captions"}
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


def cmd_serve(args: argparse.Namespace) -> int:
    host = detect_host()
    threads = args.threads or max(2, min(4, host.effective_cpus // 2 or host.effective_cpus))
    talker, codec = resolve_howard_models(args.howard_quant)
    llm, mmproj = resolve_raj_models(args.raj_quant)

    howard = HowardServer(talker, codec, threads=threads, host=args.host, port=args.tts_port)
    raj = RajServer(llm, mmproj, threads=threads, parallel_slots=1, host=args.host, port=args.asr_port)

    def _shutdown(*_):
        howard.stop()
        raj.stop()
        raise SystemExit(0)

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    print(f"Starting Howard-0.6B TTS on http://{args.host}:{args.tts_port} (threads={threads})...", file=sys.stderr)
    howard.start()
    for v in list_voices().values():
        howard.register_voice(v, use_icl=True)
        print(f"  Registered voice: {v.name} (icl={v.has_icl})", file=sys.stderr)

    print(f"Starting Raj-0.6B ASR on http://{args.host}:{args.asr_port} (threads={threads})...", file=sys.stderr)
    raj.start()
    print("Both servers are ready.", file=sys.stderr)
    try:
        while True:
            time.sleep(1.0)
    finally:
        howard.stop()
        raj.stop()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="raj-howard",
        description="CPU-optimized Raj-0.6B (ASR) + Howard-0.6B (TTS) combo for cloud agent sandboxes.",
    )
    p.add_argument("--version", action="version", version=f"raj-howard {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    # doctor
    d = sub.add_parser("doctor", help="Inspect host CPU/cgroup/ISA, binaries, models, and voices")
    d.add_argument("--howard-quant", default="Q4_K_M")
    d.add_argument("--raj-quant", default="Q8_0")
    d.set_defaults(func=cmd_doctor)

    # setup
    s = sub.add_parser("setup", help="Download and prepare models for offline cloud execution")
    s.add_argument("--dest", help="Destination models directory")
    s.add_argument("--compact", action="store_true", help="Also create the smaller, less accurate Raj Q4_K_M model")
    s.set_defaults(func=cmd_setup)

    # narrate
    n = sub.add_parser("narrate", help="Synthesize Burmese/English voiceover with Howard-0.6B (+ optional Raj QA)")
    n.add_argument("--text", help="Text to narrate")
    n.add_argument("--script", help="Path to UTF-8 text script file")
    n.add_argument("-o", "--output", required=True, help="Output audio path (.wav, .mp3, .m4a, .opus)")
    n.add_argument("--voice", default="female", help="Named voice preset/clone or path to WAV file")
    n.add_argument("--howard-quant", default="Q4_K_M")
    n.add_argument("--raj-quant", default="Q8_0")
    n.add_argument("--xvec-only", action="store_true", help="Disable ICL transcript conditioning")
    n.add_argument("--max-chars", type=int, default=150)
    n.add_argument("--seed", type=int, default=42)
    n.add_argument("--temp", type=float, default=0.65)
    n.add_argument("--top-p", type=float, default=0.90)
    n.add_argument("--sub-temp", type=float, default=0.15)
    n.add_argument("--max-new", type=int, default=340)
    n.add_argument("--pause-ms", type=int, default=180)
    n.add_argument("--paragraph-pause-ms", type=int, default=380)
    n.add_argument("--no-normalize", action="store_true")
    n.add_argument("--verify", action="store_true", help="QA-verify each line with Raj-0.6B and auto-retry mismatches")
    n.add_argument("--max-cer", type=float, default=0.12)
    n.add_argument("--retries", type=int, default=2)
    n.add_argument("--srt", help="Write synchronized SRT subtitles to this path")
    n.add_argument("--json-out", help="Write detailed metadata/timings JSON to this path")
    n.add_argument("--workers", type=int, help="Override parallel worker count")
    n.add_argument("--threads", type=int, help="Override CPU threads per worker")
    n.set_defaults(func=cmd_narrate)

    # clone
    c = sub.add_parser("clone", help="Pre-encode a voice (.spk/.rvq); auto-transcribes with Raj-0.6B if no text given")
    c.add_argument("--audio", required=True, help="Reference audio clip (WAV/MP3/M4A)")
    c.add_argument("--name", required=True, help="Voice profile name")
    c.add_argument("--text", help="Optional verbatim transcript (auto-transcribed by Raj-0.6B if omitted)")
    c.add_argument("--text-file", help="Optional path to verbatim transcript file")
    c.add_argument("--voices-dir", help="Override voices directory")
    c.add_argument("--howard-quant", default="Q4_K_M")
    c.add_argument("--raj-quant", default="Q8_0")
    c.add_argument("--threads", type=int)
    c.set_defaults(func=cmd_clone)

    # transcribe
    t = sub.add_parser("transcribe", help="Transcribe Burmese/English audio/video with Raj-0.6B on CPU")
    t.add_argument("audio", help="Input audio/video file")
    t.add_argument("--format", choices=("txt", "json", "srt"), default="json")
    t.add_argument("--srt", help="Also write SRT file to this path")
    t.add_argument("--raj-quant", default="Q8_0")
    t.add_argument("--chunk-sec", type=float, default=18.0)
    t.add_argument("--workers", type=int)
    t.add_argument("--threads", type=int)
    t.set_defaults(func=cmd_transcribe)

    # serve
    sv = sub.add_parser("serve", help="Run warm OpenAI-compatible local HTTP servers for Howard + Raj")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--tts-port", type=int, default=8080)
    sv.add_argument("--asr-port", type=int, default=8081)
    sv.add_argument("--howard-quant", default="Q4_K_M")
    sv.add_argument("--raj-quant", default="Q8_0")
    sv.add_argument("--threads", type=int)
    sv.set_defaults(func=cmd_serve)

    return p


def _exit_on_signal(signum: int, _frame) -> None:
    # Stop the servers first: worker threads blocked on a request would otherwise delay the exit.
    terminate_servers()
    raise SystemExit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    signal.signal(signal.SIGINT, _exit_on_signal)
    signal.signal(signal.SIGTERM, _exit_on_signal)
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
