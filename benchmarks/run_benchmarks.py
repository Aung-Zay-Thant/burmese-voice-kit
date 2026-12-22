#!/usr/bin/env python3
"""Comprehensive CPU benchmark suite for the Raj-0.6B + Howard-0.6B combo."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from raj_howard.audio import (
    decode_to_pcm16,
    pcm16_to_wav_bytes,
    wav_duration_sec,
)
from raj_howard.runtime import (
    HowardServer,
    RajServer,
    find_binary,
    resolve_howard_models,
    resolve_raj_models,
    resolve_voice,
    synthesize_one_cli,
)
from raj_howard.sysinfo import detect_host
from raj_howard.text import normalized_cer


RAJ_TEST_CLIPS = [
    (
        "everyday",
        ROOT / "models/howard-0.6b/assets/everyday.wav",
        "ဒီနေ့ မိုးရွာလို့ အိမ်မှာ စာဖတ်နေပါတယ်။",
    ),
    (
        "meeting",
        ROOT / "models/howard-0.6b/assets/meeting.wav",
        "ဒီနေ့ meeting ကို online ကနေ တက်ပါမယ်။",
    ),
    (
        "reference",
        ROOT / "models/howard-0.6b/assets/voice-reference.wav",
        "မြန်မာဘာသာစကားအတွက် AI အသံပလက်ဖောင်းဖြစ်ပါတယ်။ စိတ်ချစွာအသုံးပြုနိုင်ပါတယ်။",
    ),
]

HOWARD_TEST_LINES = [
    "ဒီနေ့ မိုးရွာလို့ အိမ်မှာ စာဖတ်နေပါတယ်။",
    "ဒီနေ့ meeting ကို online ကနေ တက်ပါမယ်။",
    "Cloud server ပေါ်မှာ CPU တစ်ခုတည်းနဲ့ Burmese voiceover တွေကို မြန်မြန်ဆန်ဆန် ထုတ်ပေးနိုင်ပါတယ်။",
    "Raj နဲ့ Howard ကို တွဲသုံးလိုက်ရင် audio transcription နဲ့ speech synthesis နှစ်ခုလုံးကို အဆင်ပြေပြေ လုပ်နိုင်ပါပြီ။",
]


def bench_raj_quants(threads: int = 4) -> list[dict]:
    print("\n=== 1. Raj-0.6B Quantization Benchmark (CPU, threads=%d) ===" % threads, flush=True)
    _, mmproj = resolve_raj_models("Q8_0")
    # Preload WAV bytes at 16kHz
    clips = []
    for name, path, ref in RAJ_TEST_CLIPS:
        pcm = decode_to_pcm16(path, sample_rate=16000)
        dur = len(pcm) / (16000 * 2)
        clips.append((name, pcm16_to_wav_bytes(pcm, 16000), dur, ref))

    results = []
    for quant in ("Q8_0", "Q5_K_M", "Q4_K_M", "Q4_0"):
        llm = ROOT / f"models/raj-0.6b/gguf/Raj-0.6B-{quant}.gguf"
        if not llm.exists():
            continue
        size_mb = round(llm.stat().st_size / (1024 * 1024), 1)
        t_load0 = time.monotonic()
        with RajServer(llm, mmproj, threads=threads, parallel_slots=1) as srv:
            load_s = time.monotonic() - t_load0
            # Warmup on first clip (excluded from steady-state RTF? record both!)
            total_audio = 0.0
            total_infer = 0.0
            total_dist = 0
            total_ref = 0
            per_clip = []
            for name, wav_b, dur, ref in clips:
                t0 = time.monotonic()
                hyp = srv.transcribe_wav_bytes(wav_b)
                dt = time.monotonic() - t0
                dist, rlen, cer = normalized_cer(ref, hyp)
                total_audio += dur
                total_infer += dt
                total_dist += dist
                total_ref += rlen
                per_clip.append(
                    {
                        "clip": name,
                        "audio_s": round(dur, 2),
                        "infer_s": round(dt, 2),
                        "rtf": round(dt / dur, 3),
                        "edit_dist": f"{dist}/{rlen}",
                        "cer": round(cer, 4),
                        "hyp": hyp,
                    }
                )
        row = {
            "quant": quant,
            "llm_mb": size_mb,
            "load_s": round(load_s, 2),
            "total_audio_s": round(total_audio, 2),
            "total_infer_s": round(total_infer, 2),
            "rtf": round(total_infer / total_audio, 3),
            "aggregate_cer": round(total_dist / max(1, total_ref), 4),
            "aggregate_edit": f"{total_dist}/{total_ref}",
            "clips": per_clip,
        }
        results.append(row)
        print(
            f"  Raj {quant:6s} | {size_mb:5.1f} MB | load {load_s:.2f}s | infer {total_infer:.2f}s / {total_audio:.2f}s "
            f"(RTF={row['rtf']:.3f}) | edit={row['aggregate_edit']} (CER={row['aggregate_cer']:.4f})",
            flush=True,
        )
    return results


def bench_raj_scaling(quant: str = "Q4_K_M") -> list[dict]:
    print(f"\n=== 2. Raj-0.6B Thread & Multi-Worker Scaling ({quant}, 6 clips) ===", flush=True)
    llm, mmproj = resolve_raj_models(quant)
    base_clips = []
    for name, path, _ in RAJ_TEST_CLIPS:
        pcm = decode_to_pcm16(path, sample_rate=16000)
        base_clips.append((pcm16_to_wav_bytes(pcm, 16000), len(pcm) / (16000 * 2)))
    batch = base_clips * 2  # 6 clips (~25s total audio)
    total_audio = sum(d for _, d in batch)

    configs = [(1, 2), (1, 4), (1, 8), (2, 4), (3, 4)]
    results = []
    for workers, threads in configs:
        servers = [RajServer(llm, mmproj, threads=threads, parallel_slots=1) for _ in range(workers)]
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(lambda s: s.start(), servers))

            t0 = time.monotonic()
            buckets = [[] for _ in range(workers)]
            for i, item in enumerate(batch):
                buckets[i % workers].append(item[0])

            def _run(wi: int) -> None:
                for wb in buckets[wi]:
                    servers[wi].transcribe_wav_bytes(wb)

            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run, wi) for wi in range(workers)]
                for f in futs:
                    f.result()
            dt = time.monotonic() - t0
        finally:
            for s in servers:
                s.stop()
        row = {
            "workers": workers,
            "threads": threads,
            "total_audio_s": round(total_audio, 2),
            "wall_s": round(dt, 2),
            "effective_rtf": round(dt / total_audio, 3),
            "realtime_x": round(total_audio / dt, 2),
        }
        results.append(row)
        print(
            f"  {workers}w x {threads}t | wall {dt:5.2f}s for {total_audio:.1f}s audio | "
            f"RTF={row['effective_rtf']:.3f} ({row['realtime_x']:.2f}x realtime)",
            flush=True,
        )
    return results


def bench_howard_quants_and_latents(threads: int = 4) -> list[dict]:
    print("\n=== 3. Howard-0.6B Quant + Pre-Encoded Latents Benchmark (CPU, threads=%d) ===" % threads, flush=True)
    voice = resolve_voice("reference")
    llm, mmproj = resolve_raj_models("Q4_K_M")

    results = []
    with tempfile.TemporaryDirectory(prefix="bench-howard-") as tmp, RajServer(llm, mmproj, threads=4) as raj:
        tmp_dir = Path(tmp)
        for quant in ("Q8_0", "Q4_K_M"):
            talker, codec = resolve_howard_models(quant)
            size_mb = round(talker.stat().st_size / (1024 * 1024), 1)
            for mode in ("cold_wav_xvec", "cold_spk_icl", "warm_server_icl"):
                t_start = time.monotonic()
                total_audio = 0.0
                total_dist = 0
                total_ref = 0
                lines = HOWARD_TEST_LINES[:2]
                if mode == "warm_server_icl":
                    with HowardServer(talker, codec, threads=threads, icl_nonstreaming=True) as srv:
                        srv.register_voice(voice, use_icl=True)
                        t_synth0 = time.monotonic()
                        for i, line in enumerate(lines):
                            out = tmp_dir / f"{quant}_{mode}_{i}.wav"
                            srv.synthesize(line, voice.name, out, seed=42, temperature=0.65, top_p=0.90, sub_temp=0.15, max_new_tokens=160)
                            total_audio += wav_duration_sec(out)
                            pcm = decode_to_pcm16(out, 16000)
                            hyp = raj.transcribe_wav_bytes(pcm16_to_wav_bytes(pcm, 16000))
                            d, rl, _ = normalized_cer(line, hyp)
                            total_dist += d
                            total_ref += rl
                        wall_s = time.monotonic() - t_synth0
                else:
                    use_icl = mode == "cold_spk_icl"
                    v_arg = voice
                    if mode == "cold_wav_xvec":
                        from raj_howard.runtime import VoiceProfile

                        v_arg = VoiceProfile("ref-wav", voice.root, None, None, voice.wav_path, None)
                    t_synth0 = time.monotonic()
                    for i, line in enumerate(lines):
                        out = tmp_dir / f"{quant}_{mode}_{i}.wav"
                        synthesize_one_cli(
                            line, v_arg, out, talker, codec, threads=threads, use_icl=use_icl,
                            seed=42, temperature=0.65, top_p=0.90, sub_temp=0.15, max_new_tokens=160,
                        )
                        total_audio += wav_duration_sec(out)
                        pcm = decode_to_pcm16(out, 16000)
                        hyp = raj.transcribe_wav_bytes(pcm16_to_wav_bytes(pcm, 16000))
                        d, rl, _ = normalized_cer(line, hyp)
                        total_dist += d
                        total_ref += rl
                    wall_s = time.monotonic() - t_synth0
                row = {
                    "quant": quant,
                    "talker_mb": size_mb,
                    "mode": mode,
                    "audio_s": round(total_audio, 2),
                    "wall_s": round(wall_s, 2),
                    "rtf": round(wall_s / max(0.01, total_audio), 3),
                    "raj_edit": f"{total_dist}/{total_ref}",
                    "raj_cer": round(total_dist / max(1, total_ref), 4),
                }
                results.append(row)
                print(
                    f"  Howard {quant:6s} | {mode:15s} | wall {wall_s:5.2f}s / {total_audio:4.2f}s audio "
                    f"(RTF={row['rtf']:.3f}) | Raj QA={row['raj_edit']} (CER={row['raj_cer']:.4f})",
                    flush=True,
                )
    return results


def bench_howard_scaling(quant: str = "Q4_K_M") -> list[dict]:
    print(f"\n=== 4. Howard-0.6B Multi-Worker CPU Scaling ({quant}, 4 voiceover lines, warm server) ===", flush=True)
    talker, codec = resolve_howard_models(quant)
    voice = resolve_voice("reference")

    configs = [(1, 2), (1, 4), (1, 8), (2, 4), (3, 4)]
    results = []
    with tempfile.TemporaryDirectory(prefix="bench-howard-scale-") as tmp:
        tmp_dir = Path(tmp)
        for workers, threads in configs:
            servers = [HowardServer(talker, codec, threads=threads, icl_nonstreaming=True) for _ in range(workers)]
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    list(pool.map(lambda s: s.start(), servers))
                    list(pool.map(lambda s: s.register_voice(voice, use_icl=True), servers))

                buckets = [[] for _ in range(workers)]
                for i, line in enumerate(HOWARD_TEST_LINES):
                    buckets[i % workers].append((i, line))

                t0 = time.monotonic()
                outs = [tmp_dir / f"w{workers}_t{threads}_{i}.wav" for i in range(len(HOWARD_TEST_LINES))]

                def _run(wi: int) -> None:
                    for idx, line in buckets[wi]:
                        servers[wi].synthesize(
                            line, voice.name, outs[idx], seed=42 + idx,
                            temperature=0.65, top_p=0.90, sub_temp=0.15, max_new_tokens=220,
                        )

                with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                    futs = [pool.submit(_run, wi) for wi in range(workers)]
                    for f in futs:
                        f.result()
                wall_s = time.monotonic() - t0
                total_audio = sum(wav_duration_sec(p) for p in outs)
            finally:
                for s in servers:
                    s.stop()
            row = {
                "workers": workers,
                "threads": threads,
                "audio_s": round(total_audio, 2),
                "wall_s": round(wall_s, 2),
                "effective_rtf": round(wall_s / max(0.01, total_audio), 3),
                "realtime_x": round(total_audio / max(0.01, wall_s), 2),
            }
            results.append(row)
            print(
                f"  {workers}w x {threads}t | wall {wall_s:5.2f}s for {total_audio:.1f}s audio | "
                f"RTF={row['effective_rtf']:.3f} ({row['realtime_x']:.2f}x realtime)",
                flush=True,
            )
    return results


def main() -> None:
    host = detect_host()
    print(f"Host: {host}", flush=True)
    report = {
        "host": host.__dict__,
        "raj_quants": bench_raj_quants(threads=4),
        "raj_scaling": bench_raj_scaling("Q4_K_M"),
        "howard_quants_and_latents": bench_howard_quants_and_latents(threads=4),
        "howard_scaling": bench_howard_scaling("Q4_K_M"),
    }
    out_path = ROOT / "benchmarks/results.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
