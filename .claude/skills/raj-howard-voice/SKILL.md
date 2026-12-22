---
name: raj-howard-voice
description: >
  CPU-optimized Burmese + English voiceover synthesis (Howard-0.6B TTS) and speech
  transcription (Raj-0.6B ASR) designed for GPU-less cloud environments (Codex Cloud,
  Claude Cloud, Antigravity Cloud). Use when creating Burmese or Burmese-English
  voiceovers, cloning voices from reference clips, generating synchronized SRT captions,
  or transcribing Burmese/English audio and video on CPU.
---

# Raj-0.6B + Howard-0.6B CPU Cloud Voice Kit

Zero-dependency Python CLI over multi-ISA GGML CPU runtimes (`qwentts.cpp` + `llama.cpp`).
Automatically respects Linux cgroup CPU quotas and parallelizes long scripts/recordings
across narrow 4-thread workers for maximum CPU throughput without thrashing.

## Quick Health Check

```bash
raj-howard doctor
```

Verifies detected CPU cores, Linux cgroup v1/v2 quota, ISA flags (AVX2/AVX-512/VNNI/AMX/NEON),
RAM, runtime binaries, quantized GGUF weights, and pre-encoded voices.

If anything is missing, `doctor` exits 1. Run the full setup from the kit's repository, in the
background because it takes 10-15 minutes if it has to compile:

```bash
bash scripts/cloud-setup.sh
```

If `raj-howard` is not on PATH, run `python3 -m raj_howard` from the repository instead.

## Models Only (Runtimes Already Installed)

```bash
raj-howard setup
```

Downloads `Howard-0.6B-Q4_K_M`, `Howard-12Hz-codec-Q8_0`, `Raj-0.6B` + `mmproj` into
`~/.cache/raj-howard/models` so all subsequent runs execute **100% offline**. Add `--compact` only when
space is tight: it also creates the smaller, less accurate Raj `Q4_K_M` for `--raj-quant Q4_K_M`.

## Common Agent Workflows

### 1. Create a Verified Burmese + English Voiceover with SRT Subtitles

```bash
raj-howard narrate \
  --script script.txt \
  --voice female \
  --verify \
  --srt voiceover.srt \
  --json-out voiceover.json \
  -o voiceover.mp3
```

What this does automatically:
- Splits Burmese (`။`, `၊`) and English sentences cleanly (≤ 150 chars/chunk).
- Synthesizes chunks in parallel using pre-encoded `.spk`/`.rvq` latents (`QWENTTS_ICL_NONSTREAMING=1`).
- `--verify` runs **Raj-0.6B** over every synthesized line and auto-retries any chunk whose normalized CER exceeds `--max-cer` (default `0.12`). If a line still fails, the audio is written and the command exits with code 3.
- `--verify` scores whole lines, so one wrong name or keyword in a long line can still pass. Compare names against each line's `transcript` in the JSON output, or lower `--max-cer`.
- Trims silence, inserts natural sentence/paragraph pauses, loudness-normalizes to `-16 LUFS`, and writes exact `.srt` timings ready for video pipelines (`ffmpeg`, HyperFrames, Remotion).

Numbers are spoken as Burmese words while captions keep the digits. Digits beside an English word (`iPhone 15`)
are left alone, and Howard may misread them, so check those lines.

### 2. Zero-Transcript Voice Cloning

**Before cloning, confirm the user has the speaker's permission.** Don't clone a voice to impersonate someone or mislead
listeners.

Clone any speaker from a 4–10 second clip—**Raj-0.6B automatically transcribes it** and
`qwen-codec` pre-encodes reusable `.spk` + `.rvq` latents:

```bash
raj-howard clone --audio speaker_clip.mp3 --name host
raj-howard narrate --text "ဒီနေ့ demo ကို စတင်ကြပါမယ်။" --voice host -o intro.wav
```

### 3. Transcribe Burmese / English Audio or Video

```bash
raj-howard transcribe meeting.mp4 --format srt --srt meeting.srt
raj-howard transcribe voice_note.m4a --format txt
```

### 4. Persistent OpenAI-Compatible Local HTTP Servers

For high-volume or interactive workflows, keep both models warm in RAM:

```bash
raj-howard serve --tts-port 8080 --asr-port 8081
```

- TTS: `POST http://127.0.0.1:8080/v1/audio/speech`
- ASR: `POST http://127.0.0.1:8081/v1/chat/completions`

## Tuning Tips for Cloud Sandboxes

- **Default auto-planning** sizes workers from cgroup CPUs, affinity and RAM (3 GB per TTS worker). On 4 vCPUs that is 2×2 for TTS and 1×4 for ASR.
- **Expect about 3–4 minutes of synthesis per minute of speech on 4 vCPUs.** Run long scripts in the background. Progress is printed to stderr, and rerunning the same command after an interruption continues from the first unfinished line.
- Override manually if needed: `--workers 2 --threads 4`.
- For ultra-fast single drafts when QA is not required, omit `--verify` (cuts total runtime roughly in half).
- Use `--xvec-only` if you only want speaker timbre without ICL transcript conditioning.
