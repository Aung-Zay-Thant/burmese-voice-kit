# Claude Cloud Instructions — Raj-0.6B + Howard-0.6B CPU Voice Kit

See `AGENTS.md` and `.claude/skills/raj-howard-voice/SKILL.md` for full setup and usage instructions.

Setup needs `huggingface.co` and `us.aws.cdn.hf.co` in the environment's allowed domains (Claude Cloud
blocks them by default). A first run compiles both runtimes and takes about 10 minutes, so run it in the background.

Quick start in a fresh cloud sandbox:

```bash
bash scripts/cloud-setup.sh
python3 -m raj_howard doctor
python3 -m raj_howard narrate --text "ဒီနေ့ meeting ကို online ကနေ တက်ပါမယ်။" --voice male --verify --srt out.srt -o out.mp3
```
