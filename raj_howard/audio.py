"""Audio conversion, silence-aware chunking, trimming, stitching, SRT, and loudness normalization."""

from __future__ import annotations

import io
import math
import shutil
import subprocess
import sys
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AudioSegment:
    index: int
    start_sec: float
    end_sec: float
    pcm: bytes


@dataclass(frozen=True)
class CaptionEntry:
    index: int
    start_sec: float
    end_sec: float
    text: str


def require_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if not path:
        raise RuntimeError("ffmpeg not found on PATH. Install ffmpeg for audio conversion/stitching.")
    return path


OUTPUT_FORMATS = (".wav", ".mp3", ".m4a", ".aac", ".opus")


def check_output_format(path: Path) -> None:
    if path.suffix.lower() not in OUTPUT_FORMATS:
        raise ValueError(f"Unsupported output format '{path.suffix}'. Use one of: {', '.join(OUTPUT_FORMATS)}")


def decode_to_pcm16(input_path: Path, sample_rate: int = 16000) -> bytes:
    """Decode any audio/video file to mono 16-bit signed little-endian PCM using ffmpeg."""
    ffmpeg = require_ffmpeg()
    cmd = [
        ffmpeg,
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "s16le",
        "-acodec",
        "pcm_s16le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg decode failed for {input_path}: {proc.stderr.decode(errors='ignore').strip()}")
    return proc.stdout


def convert_to_wav(input_path: Path, output_wav: Path, sample_rate: int = 24000) -> Path:
    """Convert any audio file to mono PCM16 WAV at the target sample rate."""
    ffmpeg = require_ffmpeg()
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg convert failed: {proc.stderr.decode(errors='ignore').strip()}")
    return output_wav


def pcm16_to_wav_bytes(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm)
    return buf.getvalue()


def read_wav_pcm16(path: Path) -> tuple[bytes, int]:
    """Read a mono PCM16 WAV directly (falls back to ffmpeg if format differs)."""
    try:
        with wave.open(str(path), "rb") as wf:
            if wf.getnchannels() == 1 and wf.getsampwidth() == 2:
                return wf.readframes(wf.getnframes()), wf.getframerate()
    except Exception:
        pass
    return decode_to_pcm16(path, sample_rate=24000), 24000


def wav_duration_sec(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        return wf.getnframes() / float(wf.getframerate())


def _rms_pcm16(pcm: bytes) -> float:
    if not pcm:
        return 0.0
    vals = array("h")
    vals.frombytes(pcm[: len(pcm) - (len(pcm) % 2)])
    if sys.byteorder != "little":
        vals.byteswap()
    if not vals:
        return 0.0
    return math.sqrt(sum(v * v for v in vals) / len(vals))


def split_pcm_on_silence(
    pcm: bytes,
    sample_rate: int = 16000,
    chunk_sec: float = 18.0,
    search_window_sec: float = 3.0,
) -> list[AudioSegment]:
    """Split mono PCM16 audio into <= chunk_sec segments cut at the quietest 100ms window."""
    bytes_per_sec = sample_rate * 2
    limit = int(chunk_sec * bytes_per_sec)
    limit -= limit % 2
    win = max(2, int(0.1 * bytes_per_sec))
    win -= win % 2
    search_start_offset = max(win, int((chunk_sec - search_window_sec) * bytes_per_sec))
    search_start_offset -= search_start_offset % 2

    segments: list[AudioSegment] = []
    offset = 0
    total = len(pcm)
    idx = 0
    while offset < total:
        remaining = total - offset
        if remaining <= limit:
            end = total
        else:
            chunk = pcm[offset : offset + limit]
            candidates = range(search_start_offset, limit + 1, win)
            best = min(candidates, key=lambda pos: _rms_pcm16(chunk[max(0, pos - win) : pos]))
            end = offset + best
        seg_pcm = pcm[offset:end]
        segments.append(
            AudioSegment(
                index=idx,
                start_sec=offset / bytes_per_sec,
                end_sec=end / bytes_per_sec,
                pcm=seg_pcm,
            )
        )
        offset = end
        idx += 1
    return segments


def trim_silence_pcm16(
    pcm: bytes,
    sample_rate: int = 24000,
    threshold_rms: float = 180.0,
    keep_pad_ms: int = 45,
) -> bytes:
    """Trim leading/trailing silence from synthesized speech without clipping breath/plosives."""
    frame_bytes = max(2, int(sample_rate * 0.02) * 2)  # 20ms frames
    n_frames = len(pcm) // frame_bytes
    if n_frames <= 4:
        return pcm

    first = 0
    while first < n_frames and _rms_pcm16(pcm[first * frame_bytes : (first + 1) * frame_bytes]) < threshold_rms:
        first += 1
    last = n_frames - 1
    while last > first and _rms_pcm16(pcm[last * frame_bytes : (last + 1) * frame_bytes]) < threshold_rms:
        last -= 1

    if first >= last:
        return pcm

    pad_frames = max(1, int(keep_pad_ms / 20))
    start_byte = max(0, first - pad_frames) * frame_bytes
    end_byte = min(n_frames, last + 1 + pad_frames) * frame_bytes
    return pcm[start_byte:end_byte]


def stitch_voiceover(
    clip_paths: list[Path],
    texts: list[str],
    paragraph_ends: list[bool],
    output_path: Path,
    sample_rate: int = 24000,
    sentence_pause_ms: int = 180,
    paragraph_pause_ms: int = 380,
    trim_silence: bool = True,
    normalize_loudness: bool = True,
) -> tuple[list[CaptionEntry], float]:
    """
    Stitch synthesized WAV clips into final voiceover (WAV/MP3/M4A/OPUS) and return
    exact caption timestamps + total duration.
    """
    bytes_per_sec = sample_rate * 2
    sent_pause = b"\x00" * (int(sample_rate * sentence_pause_ms / 1000) * 2)
    para_pause = b"\x00" * (int(sample_rate * paragraph_pause_ms / 1000) * 2)

    stitched = bytearray()
    captions: list[CaptionEntry] = []
    cursor_sec = 0.0

    for i, (clip_path, text, is_para_end) in enumerate(zip(clip_paths, texts, paragraph_ends)):
        pcm, sr = read_wav_pcm16(clip_path)
        if sr != sample_rate:
            pcm = decode_to_pcm16(clip_path, sample_rate=sample_rate)
        if trim_silence:
            pcm = trim_silence_pcm16(pcm, sample_rate=sample_rate)
        dur = len(pcm) / bytes_per_sec
        captions.append(CaptionEntry(index=i + 1, start_sec=cursor_sec, end_sec=cursor_sec + dur, text=text))
        stitched.extend(pcm)
        cursor_sec += dur
        if i < len(clip_paths) - 1:
            pause = para_pause if is_para_end else sent_pause
            stitched.extend(pause)
            cursor_sec += len(pause) / bytes_per_sec

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ext = output_path.suffix.lower()
    raw_wav = output_path if (ext == ".wav" and not normalize_loudness) else output_path.with_suffix(".raw.wav")

    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(bytes(stitched))

    if raw_wav != output_path:
        ffmpeg = require_ffmpeg()
        cmd = [ffmpeg, "-nostdin", "-y", "-v", "error", "-i", str(raw_wav)]
        if normalize_loudness:
            cmd.extend(["-af", "loudnorm=I=-16:TP=-1.5:LRA=11"])
        if ext == ".mp3":
            cmd.extend(["-c:a", "libmp3lame", "-b:a", "192k"])
        elif ext in (".m4a", ".aac"):
            cmd.extend(["-c:a", "aac", "-b:a", "192k"])
        elif ext == ".opus":
            cmd.extend(["-c:a", "libopus", "-b:a", "96k"])
        else:
            cmd.extend(["-c:a", "pcm_s16le", "-ar", str(sample_rate), "-ac", "1"])
        cmd.append(str(output_path))
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        raw_wav.unlink(missing_ok=True)
        if proc.returncode != 0:
            raise RuntimeError(f"ffmpeg post-process failed: {proc.stderr.decode(errors='ignore').strip()}")

    return captions, cursor_sec


def format_srt_time(seconds: float) -> str:
    ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(captions: list[CaptionEntry], path: Path) -> None:
    lines: list[str] = []
    for c in captions:
        lines.append(str(c.index))
        lines.append(f"{format_srt_time(c.start_sec)} --> {format_srt_time(c.end_sec)}")
        lines.append(c.text)
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
