# Agent Instructions — Raj-0.6B + Howard-0.6B CPU Cloud Voice Kit

This repository provides CPU-optimized **Burmese + English ASR (`Raj-0.6B`)** and **TTS / Voice Cloning (`Howard-0.6B`)** designed for GPU-less cloud environments (Codex Cloud, Claude Cloud, Antigravity Cloud).

## Environment Setup (Run Once While Internet Is Available)

Setup needs `huggingface.co` and `us.aws.cdn.hf.co` in the environment's allowed domains (Claude Cloud
blocks them by default). If no prebuilt runtime fits the machine, setup compiles both, which takes 10-15 minutes, so run it in the background.

```bash
bash scripts/cloud-setup.sh
```

This builds or fetches the patched multi-ISA CPU runtimes (`qwentts.cpp` + `llama.cpp`), downloads the quantized GGUF weights into `~/.cache/raj-howard/models`, and runs `raj-howard doctor`. Pre-encoded preset voices (`female`, `male`, `reference`) are already bundled in `voices/`.

## Usage

Read `.claude/skills/raj-howard-voice/SKILL.md` for full workflow instructions. Quick commands:

```bash
# Check health, cgroup CPU quota, binaries, models, and voices
python3 -m raj_howard doctor

# Generate verified Burmese/English voiceover + SRT subtitles
python3 -m raj_howard narrate --text "မင်္ဂလာပါ။" --voice female --verify --srt out.srt -o out.mp3

# Zero-transcript voice cloning (Raj transcribes automatically)
python3 -m raj_howard clone --audio speaker.wav --name narrator

# Transcribe audio/video
python3 -m raj_howard transcribe input.mp4 --format srt --srt input.srt
```
