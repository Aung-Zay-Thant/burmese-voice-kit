

https://github.com/user-attachments/assets/b7a0e882-226e-4399-ba91-fd9c5be7ade2

# Raj-0.6B + Howard-0.6B · CPU Cloud Combo

[![Download the 45-second Burmese Voice Kit video](docs/demo.jpg)](https://github.com/Aung-Zay-Thant/burmese-voice-kit/raw/main/docs/demo.mp4)

Click the picture to download the video. Its Burmese narration was made with this kit, on 4 CPU cores and no GPU.

CPU-optimized **Burmese + English ASR (`Raj-0.6B`) and TTS (`Howard-0.6B`)** toolkit built for GPU-less cloud environments (**Codex Cloud**, **Claude Cloud**, **Antigravity Cloud**).

Zero third-party Python dependencies (pure Python 3.10+ stdlib) over native multi-ISA GGML runtimes (`llama.cpp` + patched `qwentts.cpp`).

---

## Why This Combo Works So Well on Cloud CPUs

1. **Multi-ISA Runtime Auto-Dispatch (`GGML_CPU_ALL_VARIANTS=ON`)**: Linux builds include every CPU variant and select AVX-512 / AVX-VNNI / AMX / AVX2 / ARM i8mm at startup, so a cached container still works when it resumes on a different CPU.
2. **Cgroup-Aware Threading (`QWENTTS_THREADS` + `/sys/fs/cgroup/cpu.max`)**: Cloud sandboxes often report 32–64 host cores via `nproc` while throttled to 4–8 vCPUs. Both the patched `qwentts.cpp` runtime and the Python scheduler read Linux cgroup CPU quotas to avoid thread thrashing.
3. **Narrow Workers, Wide Parallelism**: Several narrow workers beat one wide worker when synthesizing many sentences. On a 4 vCPU sandbox, 2 workers × 2 threads is about 1.5× faster than 1 × 4 for Howard TTS.
4. **Pre-Encoded Voice Latents (`.spk` + `.rvq`)**: Preset and cloned voices are pre-encoded (~5 KB each) so Howard skips speaker + codec encoding on every synthesis call.
5. **Closed-Loop Raj + Howard Workflows**:
   - **Verified Voiceovers (`narrate --verify`)**: Synthesize Burmese/English scripts in parallel, QA-verify every line with Raj-0.6B, auto-retry mispronounced lines, loudness-normalize to `-16 LUFS`, and emit exact `.srt` subtitles.
   - **Zero-Transcript Voice Cloning (`clone`)**: Supply only a reference audio clip—Raj-0.6B transcribes it automatically and `qwen-codec` writes reusable `.spk`/`.rvq`/`.txt` latents for full ICL cloning (`QWENTTS_ICL_NONSTREAMING=1`).

---

## Measured on Cloud Sandboxes

### Claude Cloud (AVX-512)

4 vCPU Intel Xeon @ 2.10 GHz (AVX-512, AMX), 15.7 GB RAM, default quants, 4 voiceover lines = 18.5 s of audio, multi-ISA build. Single run per row.

| Task | Topology | Wall Time | Throughput | Peak RAM / worker |
|---|---|---:|---:|---:|
| Howard TTS | 1 worker × 4 threads | 76.7s | 0.24× realtime | 3.0 GB |
| Howard TTS | **2 workers × 2 threads** *(default)* | **49.9s** | **0.37× realtime** | 2.9 GB |
| Raj ASR | **1 worker × 4 threads** *(default)* | 10.3s | 1.79× realtime | 2.0 GB |
| Raj ASR | 2 workers × 2 threads | 8.9s | 2.07× realtime | 1.9 GB |

Raj's transcripts of Howard's audio differed from the script by 10 of 256 characters (3.9%).

### Antigravity Cloud (AVX2 only)

4 vCPU Intel Xeon @ 2.30 GHz (AVX2, no AVX-512 or AMX), 15.6 GB RAM, same 4 lines = 16.9 s of audio, multi-ISA + OpenBLAS build. Single run per row.

| Task | Quant | Topology | Wall Time | Throughput | Peak RAM / worker | CER |
|---|---|---|---:|---:|---:|---:|
| Howard TTS | `Q4_K_M` | 1 worker × 4 threads | 106.8s | 0.16× realtime | 2.9 GB | — |
| Howard TTS | `Q4_K_M` | **2 workers × 2 threads** *(default)* | **69.6s** | **0.24× realtime** | 2.9 GB | — |
| Raj ASR | `Q8_0` | 1 worker × 4 threads *(default)* | 20.6s | 0.82× realtime | 1.3 GB | 12/256 (4.7%) |
| Raj ASR | `Q8_0` | **2 workers × 2 threads** | **13.7s** | **1.23× realtime** | 1.3 GB | 12/256 (4.7%) |
| Raj ASR | `Q4_K_M` | 1 worker × 4 threads | 13.7s | 1.23× realtime | 1.3 GB | 34/256 (13.3%) |

### What to expect

- The ASR rows above use clips of about 4 seconds. On longer recordings, 2 × 2 was no faster than 1 × 4 on Claude Cloud and often slower, so 1 × 4 is the default. On an AVX2-only machine, try `transcribe --workers 2 --threads 2`.
- `--verify` scores whole lines, so one wrong name in a long line can still pass (`Raj` heard as `Rice`, for example). Check names in the `transcript` fields of the JSON output, or lower `--max-cer`.
- Plan for about **3–4 minutes of synthesis per minute of speech**, plus QA time with `--verify`. Run long scripts in the background.
- On Linux, setup downloads a prebuilt runtime. If that fails, or on macOS, it compiles both runtimes, which takes 10–15 minutes on 4 vCPUs.

---

## Measured on Apple M2 Pro (Pure CPU, Metal/CUDA Disabled)

Measured on Apple M2 Pro (ARM64 CPU only, NEON + dotprod + i8mm, no GPU). Full raw JSON: `benchmarks/results.json`.

### 1. Raj-0.6B ASR Quantization (`mmproj` fixed at `Q8_0`, 4 CPU threads)

| Quant | LLM Size | Load | Infer / Audio | RTF | Edit Dist (CER) | Verdict |
|---|---:|---:|---:|---:|---:|---|
| **`Q8_0`** *(default)* | 609.8 MB | 0.79s | 2.30s / 8.12s | **0.283** (3.5× RT) | **1/137 (0.73%)** | **Best overall**: nearly identical CPU speed to 4-bit (audio encoder dominates), sharpest Burmese spelling & code-switching. |
| `Q5_K_M` | 423.8 MB | 0.77s | 2.51s / 8.12s | 0.310 (3.2× RT) | 2/137 (1.46%) | Good middle ground. |
| **`Q4_K_M`** *(compact)* | **378.3 MB** | 0.62s | **2.20s** / 8.12s | **0.271** (3.7× RT) | 3/137 (2.19%) | **Best compact option**: 38% smaller, preserves English code-switching. |
| `Q4_0` | 363.9 MB | 0.62s | 2.12s / 8.12s | 0.261 (3.8× RT) | 21/137 (15.33%) | **Avoid**: degrades Burmese-English code-switching (`meeting` → `မီဒေး`). |

### 2. Raj-0.6B Multi-Worker CPU Scaling (`Q4_K_M`, 6 clips = 16.2s audio)

| Topology | Wall Time | Effective RTF | Throughput |
|---|---:|---:|---:|
| 1 worker × 2 threads | 7.30s | 0.449 | 2.23× realtime |
| 1 worker × 4 threads | 4.35s | 0.268 | 3.73× realtime |
| 1 worker × 8 threads | 3.38s | 0.208 | 4.80× realtime |
| **2 workers × 4 threads** | **2.57s** | **0.158** | **6.31× realtime** *(+31% faster than 1w×8t on the same 8 cores!)* |
| 3 workers × 4 threads | 3.00s | 0.185 | 5.42× realtime |

### 3. Howard-0.6B TTS Quantization & Modes (`codec` fixed at `Q8_0`, 4 CPU threads)

| Quant | Talker Size | Mode | Wall / Audio | RTF | Raj Round-Trip QA |
|---|---:|---|---:|---:|---:|
| `Q8_0` | 946.6 MB | `cold_wav_xvec` | 9.05s / 3.76s | 2.408 | 2/67 (2.99%) |
| `Q8_0` | 946.6 MB | `warm_server_icl` | 11.11s / 3.76s | 2.955 | **0/67 (0.00%)** |
| **`Q4_K_M`** *(default)* | **599.8 MB** | `cold_wav_xvec` | **7.17s** / 3.92s | **1.829** | **1/67 (1.49%)** |
| **`Q4_K_M`** *(default)* | **599.8 MB** | `warm_server_icl` | 11.72s / 4.24s | 2.765 | 2/67 (2.99%) |

### 4. Howard-0.6B Multi-Worker CPU Scaling (`Q4_K_M`, 4 voiceover lines = 14.5s audio, warm ICL server)

| Topology | Wall Time | Effective RTF | Throughput |
|---|---:|---:|---:|
| 1 worker × 2 threads | 53.69s | 3.708 | 0.27× realtime |
| 1 worker × 4 threads | 28.57s | 1.973 | 0.51× realtime |
| 1 worker × 8 threads | 17.31s | 1.195 | 0.84× realtime |
| **2 workers × 4 threads** | **17.08s** | **1.180** | **0.85× realtime** *(nearly 1:1 realtime TTS on pure CPU!)* |
| 3 workers × 4 threads | 19.55s | 1.350 | 0.74× realtime |

---

## Recommended Combo Footprint

- **Standard CPU Cloud Combo (~1.75 GB)**: `Howard-0.6B-Q4_K_M` (600 MB) + `Howard-12Hz-codec-Q8_0` (278 MB) + `Raj-0.6B-Q8_0` (610 MB) + `mmproj-Raj-0.6B-Q8_0` (198 MB) + pre-encoded voices (~15 KB) + multi-ISA runtime (~70 MB).
- **Compact CPU Cloud Combo (~1.52 GB)**: swap `Raj-0.6B-Q8_0` → `Raj-0.6B-Q4_K_M` (378 MB): run `raj-howard setup --compact` once, then pass `--raj-quant Q4_K_M`. It made almost 3× as many errors on mixed Burmese–English audio, so use it only when space is tight.

---

## Quick Start

Setup needs network access to `huggingface.co` and `us.aws.cdn.hf.co` (weights) and `github.com` (runtime). Some clouds are sent to `us.gcp.cdn.hf.co` for the weights instead. Claude Cloud blocks the Hugging Face hosts by default, so add them to the environment's allowed domains first.

```bash
# 0. Install runtimes and download weights (10-15 minutes if it has to compile; run it in the background)
bash scripts/cloud-setup.sh

# 1. Inspect host CPUs, cgroup quota, ISA flags, binaries, models, and voices (exits 1 if anything is missing)
python3 -m raj_howard doctor

# 2. Generate a verified Burmese + English voiceover MP3 + synchronized SRT captions
python3 -m raj_howard narrate \
  --text "ဒီနေ့ meeting ကို online ကနေ တက်ပါမယ်။" \
  --voice female --verify --srt out.srt -o out.mp3

# 3. Zero-transcript voice cloning (Raj transcribes -> qwen-codec encodes .spk/.rvq)
python3 -m raj_howard clone --audio speaker.wav --name narrator

# 4. Transcribe audio or video to SRT / TXT / JSON
python3 -m raj_howard transcribe recording.mp4 --format srt --srt recording.srt

# 5. Start warm OpenAI-compatible local HTTP servers (Howard :8080 + Raj :8081)
python3 -m raj_howard serve
```

## Use Voices With Permission

Only clone a voice when you have the speaker's permission. Don't use a clone to impersonate a real person or to mislead
listeners about who is speaking. When generated speech could be mistaken for a real recording, say that it was generated.

Cloned voices are saved in `~/.cache/raj-howard/voices/`, outside this repository.

## Numbers

Howard garbles digits, so `narrate` speaks numbers as Burmese words (`၂၀၂၄` → `နှစ်ထောင့်နှစ်ဆယ့်လေး`) while captions keep the digits. Western digits beside an English word, such as `iPhone 15`, are left as they are.

## Interrupted Narrations

Finished lines are saved under `~/.cache/raj-howard/jobs/` as they complete. If `narrate` is stopped, run the same command again and it continues from the first unfinished line, including `--verify` results. The saved lines are deleted once the narration succeeds. Changing the text, voice, model or sampling settings starts fresh.

## Tests

```bash
python3 -m unittest discover -s tests -t .   # stub model servers: no weights or builds needed
```

## Cloud Packaging

- **Docker (Linux x86_64/arm64 multi-ISA CPU)**: `docker build -f docker/Dockerfile.cpu -t raj-howard:cpu .`
- **GitHub Actions CI**: `.github/workflows/build-runtime.yml` builds zero-compile portable runtime tarballs for `linux-x86_64` and `linux-arm64`.
- **Cloud Agent Skill**: Claude Code finds `.claude/skills/raj-howard-voice/SKILL.md` automatically in this repo. For Codex, Antigravity or another project, copy that folder into the agent's skills folder.
- **Rebased Patch**: `patches/qwentts-cpu-cloud.patch` adds `QWENTTS_ICL_NONSTREAMING=1`, `QWENTTS_THREADS=<n>`, and Linux cgroup v2 CPU quota detection to `qwentts.cpp` (`f7e9ad57`).

## License

Apache 2.0. See [LICENSE](LICENSE). `patches/qwentts-cpu-cloud.patch` modifies [qwentts.cpp](https://github.com/ServeurpersoCom/qwentts.cpp) (MIT), and the prebuilt runtimes also contain [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT). Their license texts ship inside each runtime tarball.
