# Dubline

<div align="center">

**Fully Local, Unattended Cinematic Film-Dubbing Pipeline with Automatic Stem Separation, ASR, LLM Adaptation, Voice Cloning, and Cinema Mastering.**

*No cloud inference · No hosted APIs · 100% On-Device*

</div>

---

## Overview

**Dubline** is an end-to-end cinematic audio dubbing system designed to translate and dub full-length feature films and video programmes into English entirely offline on local CUDA hardware. 

Drop in any video file (with optional sidecar subtitles), select your workflow policy, and receive a broadcast-ready MKV with master-quality English dialogue and music/effects (M&E) stems, complete with automated quality-control (QC) reports.

```
┌─────────────┐     ┌───────────────────────┐     ┌───────────────────────┐
│ Input Video │ ──► │ Cinematic Separation  │ ──► │ Multi-pass ASR        │
│ & Subtitles │     │ (Bandit v2 / RoFormer)│     │ & Forced Alignment    │
└─────────────┘     └───────────────────────┘     └───────────┬───────────┘
                                                              │
┌─────────────┐     ┌───────────────────────┐     ┌───────────▼───────────┐
│ Delivery    │ ◄── │ Studio Match EQ &     │ ◄── │ IndexTTS 2.5 /        │
│ (MKV & QC)  │     │ Cinema Mastering      │     │ Hy-MT2 Adaptation     │
└─────────────┘     └───────────────────────┘     └───────────────────────┘
```

---

## Key Features

- **Strict Process & VRAM Isolation:** Designed to run reliably on consumer GPUs (8 GB+ VRAM). Every heavy AI model (Bandit, RoFormer, pyannote, Qwen ASR, LLM, IndexTTS) executes in its own isolated subprocess where process exit guarantees clean CUDA memory release.
- **Cinematic Stem Separation:** Uses Bandit v2 for multilingual music, effects, and speech separation, with MelBand-RoFormer and HTDemucs vocal recovery gating.
- **Audiovisual Speaker Tracking:** Fuses whole-film `pyannote.audio` diarization and CAMPPlus voiceprints with OpenCV YuNet & SFace visual active-mouth tracking for accurate character identity assignment.
- **Syllable- & Timing-Aware Dialogue Adaptation:** Hy-MT2 7B LLM generates multiple dubbing candidates scored by semantic adequacy, syllable count, natural pauses, and viseme compatibility.
- **Independent Bilingual QC Judge:** Translations are audited by an independent Qwen 8B bilingual judge to catch hallucinated facts, omissions, or tone shifts before synthesis.
- **Prosody & Emotion-Matched TTS:** Synthesizes speech with IndexTTS 2.5 using source cue audio as performance/emotion prompts, with automatic Qwen3-TTS fallback.
- **Non-Verbal Sound Preservation:** Retains natural human expressions (laughter, gasps, crying, grunts, sighs) by selectively removing only forced-aligned spoken word spans from the original performance track.
- **Cinema Mastering & Spatial Matching:** Applies 6-band dynamic Match EQ, early-reflection convolution matching, dialogue-gated loudness normalization (Cinema −27 LUFS, EBU R128 −23 LUFS, or Web −16 LUFS), and true-peak limiting.

---

## How to Use

### 1. Ingesting Media
- **Choose video** picks one or more videos. The English subtitles are found by name, as Bazarr saves them: `Film.mkv` needs
  `Film.en.srt` in the same folder. The page warns when it is missing; the dub is translated from its words, so it is required.
- **Add a folder to the queue** adds every such pair in a folder and its subfolders, after showing how many there are. Videos that
  are already dubbed, or already in the project list, are left out.
- The buttons open a file window, so use a browser on the PC that runs Dubline.

### 2. Review
Every finished dub goes to the output folder and is **pending**. It has the dub as its only audio track; a Chinese dub has four
subtitle tracks (hanzi + pinyin + English, hanzi + pinyin, hanzi, pinyin). Hanzi is green, pinyin is yellow, and a line break
always means that another person is speaking. Watch it on the project's page, then:
- **Approve:** the dub is converted from its lossless master to the codec, bit rate, sample rate and channels of the original soundtrack. MKVToolNix then adds it, your subtitles (with tidied line breaks and, if they did not fit the video, corrected times) and the generated subtitles to a copy of the original, whose own tracks are not re-encoded.
  The copy is compared with the original (picture, audio, subtitles, chapters, length). If it passes, you confirm before the old
  original is deleted. A drive without a Recycle Bin, such as a network drive, deletes permanently; the page says so first.
- **Reject:** the pending video goes to the Recycle Bin.

The trash button beside a cancelled, failed, rejected or completed run (or the one at the top of the list, for all of them) permanently
deletes its working files and performance logs from this PC, after you confirm. It never touches your own videos or a network drive.

`.\setup.ps1 -OnlyMkvToolNix` fetches just the portable MKVToolNix into `vendor\mkvtoolnix`.

### 3. Audio Mastering Targets
Every dub is measured after mixing and brought to a standard loudness with one gain. The page uses EBU R128; the scripts can choose:
- **Cinema (−27 LUFS / −2 dBTP):** Dialogue-gated theatrical dynamic range standard.
- **EBU R128 / Broadcast (−23 LUFS / −1 dBTP):** Standard television broadcast delivery.
- **Web / Streaming (−16 LUFS / −1 dBTP):** High-loudness target for online platforms.
- **Unmastered:** Raw balanced stems without final limiter/compressor coloration.

---

## Pipeline Architecture

1. **Preflight & Ingest:** Probes containers, streams, chapters, timebases, and audio layouts. Automatically synchronizes sidecar subtitles or extracts internal tracks.
2. **Dialogue & M&E Separation:** Runs Bandit v2 to extract clean speech and cinema-grade Music & Effects (M&E) stems. Employs cue-level contamination gates to recover masked lines via RoFormer.
3. **Dialogue Mapping & Forced Alignment:** Uses Qwen3-ASR and Qwen3 Forced Aligner on CUDA for word-level timestamps, falling back to Whisper Large-v3-Turbo for boundary validation.
4. **Audiovisual Diarization:** Tracks speaking faces across scenes, building a persistent character voice-bank gated by strict confidence thresholds (≥ 0.62).
5. **Contextual Translation & Adaptation:** Translates scene-by-scene with Hy-MT2, evaluating up to six duration-constrained variants against source rhythm and mouth visibility.
6. **Performance Cloning & Generation:** Extracts energy contours, pitch, and cadence to drive IndexTTS 2.5 synthesis with BF16 precision.
7. **Generate–Measure–Reject Loop:** Trims outer silence, verifies active duration, and retries overlong lines. Applies non-linear Rubber Band time-stretching strictly to voiced phrases (< 8% skew, < 5% for visible mouth close-ups).
8. **Automated Quality Control (QC):** Back-transcribes every synthesized take with Whisper Turbo to calculate WER/CER, speaker cosine similarity, and M&E bed leakage.
9. **Acoustic Finish & Delivery:** Renders multichannel/stereo English FLAC delivery tracks, muxes with the original video container, and outputs comprehensive HTML/JSON QC reports.

---

## Restrictions & Scope

- **Local Video Files Only:** Designed for local DRM-free files. It does not ingest encrypted disc images (ISO/AACS), protected stream URLs, or DRM-wrapped media.
- **Target Language:** Dubs into English, Spanish, Japanese or Chinese with IndexTTS-2.5, and into French, German, Italian, Portuguese, Korean or Russian with Qwen3-TTS (chosen automatically from the target). Dialogue adaptation heuristics (syllable and viseme scoring) are tuned for English and are approximate for other targets.
- **Hardware Architecture:** Requires an NVIDIA CUDA-capable GPU. CPU inference is supported as a fallback for LLM adaptation, but real-time separation and TTS synthesis require a CUDA device.
- **Audio Channel Boundaries:** When a discrete 5.1/7.1 M&E bed is provided, it is preserved in the final mix. For stereo sources, the pipeline outputs an enhanced spatialized stereo delivery.

---

## Inherent Limitations

- **Extreme Dramatic Vocalizations:** While IndexTTS 2.5 and Qwen3-TTS capture natural speech nuances and prosody, extreme edge cases (screaming in terror, hysterical sobbing, guttural monster sounds, or fast multi-person banter) may still lack the dramatic depth of human voice actors.
- **Dense Mono Dialogue Overlaps:** When two characters speak simultaneously over a single mono microphone track, source separation models cannot always isolate 100% clean voiceprints. In such cases, Dubline preserves the natural background audio and flags the cue as `Needs review`.
- **Processing Time:** Processing a 2-hour feature film through multi-pass neural separation, speaker clustering, LLM adaptation, and multi-take TTS synthesis is computationally intensive and will take several hours on consumer GPUs.
- **Generative Lip-Sync Scope (MuseTalk):** The optional visual lip-sync pass is deliberately conservative. It only processes clear, single-face forward angles and skips complex multi-face shots, distance scenes, or HDR/10-bit color grades to protect master picture quality.

---

## Troubleshooting & Problem Areas

| Issue | Cause | Solution |
| :--- | :--- | :--- |
| **CUDA Out of Memory (OOM)** | Background apps or browser consuming VRAM on 8 GB cards | Close VRAM-heavy applications before starting long feature films. Set `DUB_LLAMA_GPU_LAYERS=20` to offload fewer LLM layers if needed. |
| **Rubberband Audio Filter Error** | FFmpeg build missing `librubberband` library | Ensure your local FFmpeg installation includes Rubber Band support for audio time-stretching. |
| **Pyannote Model Download Fails** | Hugging Face gated access requirement | Pyannote models require accepting user conditions on Hugging Face. Generate an access token and place it in `.env` under `HF_TOKEN=your_token`. |
| **Subtitle Alignment Drifts** | Frame rate mismatch or non-standard timebases | Check that sidecar subtitles match the film's frame rate (23.976 / 24 / 25 / 29.97 fps). Timing that does not fit is corrected automatically by listening to the video. |
| **Slow Processing on Long Media** | Working drive I/O bottlenecks | Ensure `DUB_WORKDIR` points to a fast internal NVMe/SSD drive with at least 40 GB free space. |

---

## System Requirements

- **Operating System:** Linux (Ubuntu 22.04/24.04 tested) or Windows 10/11 (64-bit)
- **GPU:** NVIDIA GPU with CUDA support (8 GB VRAM minimum; 12 GB+ recommended)
- **CPU:** 6+ cores / 12+ threads recommended
- **RAM:** 16 GB minimum (32 GB recommended)
- **Storage:** 40 GB+ free disk space for models and working caches (SSD strongly recommended)
- **External Dependencies:** Python 3.11, Git, FFmpeg (with Rubber Band audio filter support), and recent NVIDIA GPU drivers.

---

## Quick Start

### Linux (e.g. a headless GPU server)

```bash
git clone https://github.com/leighrobertabbott/Dubline.git
cd Dubline
cp .env.example .env            # optional: set DUB_WORKDIR to a big, fast disk; add HF_TOKEN
./setup.sh                      # clones IndexTTS v2.5, builds CUDA llama.cpp, downloads ~45 GB of models
./run.sh                        # serves on http://0.0.0.0:8000 (DUB_HOST / DUB_PORT to change)
```

Requirements: NVIDIA driver + CUDA toolkit ≥ 12.8 at `/usr/local/cuda` (needed to build `llama-cpp-python`
with GPU offload; Blackwell cards such as the RTX 5090 need 12.8+), `git`, `curl`, and an FFmpeg build with
`librubberband`. `uv` and Python 3.11 are installed automatically. Every PyTorch runtime uses `torch 2.8 / cu128`.

To keep the server running as a service:

```bash
cp deploy/dubline.service ~/.config/systemd/user/   # edit WorkingDirectory if not ~/Dubline
systemctl --user daemon-reload && systemctl --user enable --now dubline
loginctl enable-linger "$USER"
journalctl --user -u dubline -f
```

The optional MuseTalk lip-sync pass requires `./setup.sh --with-musetalk`. Dubline installs it on torch 2.8 / CUDA 12.8
with `face_alignment` landmarks in place of the upstream mmpose/DWPose stack, so it runs on RTX 50-series GPUs
(see `deploy/musetalk/`).

### Windows

```powershell
git clone -c core.autocrlf=false https://github.com/bsmith925/Dubline.git
cd Dubline
Copy-Item .env.mandarin-12gb .env    # optional: Mandarin / animation / 12 GB profile
.\setup.ps1                          # add -WithMuseTalk for the optional lip-sync stack
.\run.ps1
```

`setup.ps1` clones IndexTTS, installs a CUDA build of `llama-cpp-python` (falling back to CPU) and stops at the first
step that fails. Open your browser at **`http://127.0.0.1:8000`**.

`.\run.ps1` dubs at middle quality. `.\run.ps1 -Full` turns on every check and rewrite, which takes many times longer, and
`.\run.ps1 -Turbo` is the fastest and roughest. The settings are in `.env.middle`, `.env.full` and `.env.turbo`; they are used on
top of your own `.env`, which is never changed.

### Mandarin dubs

- Line lengths and speaking speed are planned in syllables, and the speed is calibrated from the first few takes.
- Exports add `dub.pinyin.srt` (characters + pinyin), `dub.pinyin_only.srt` and `dub.study.srt` (characters + pinyin + original line).
- The pronunciation glossary takes IndexTTS markup, e.g. `银行` → `银<行|HANG2>`. It fixes the voice and the pinyin together.
- A new speaker on a card is recognised by a dash on any line, a change of text colour, `NAME:` or `>>`, and gets a separate line
  in the dub. Every other line break is treated as a space.
- The English subtitle file is the script: its wording is used exactly and only its timing is measured from the audio.
  Speech is recognised only when the file's times do not fit, to correct offsets, frame-rate differences and re-cuts.
  A file for another video, or one that cannot be read, stops the job with a message; words are never guessed instead.
  At middle quality that is found out before the music and effects are separated, a few minutes into the job.
  Turbo quality does not check the timing, so it does not notice a wrong file.
- `DUB_SEPARATION=0` takes voice samples, timing and speakers from the untouched soundtrack. Bandit v2 is then used only for the
  music and effects under the dub (`DUB_BACKGROUND=0` for voices only). Lines that are just a shout ("D'oh!") keep the original sound.
- Songs are detected by ear and keep the original performance (`DUB_SONGS=dub` to change).
- Every run saves a performance log in `<output folder>/performance-logs`: a readable `.txt` with the longest stages
  first, and a `.json` with every measurement. Logs hold timings and settings, not dialogue.
- `DUB_VISUAL_SPEAKERS=0` turns off face tracking, which is meant for live action.

### Sending a video to a remote Dubline server

`scripts/dubline_send.py` is a standard-library-only client: it creates a job, streams the file in resumable
16 MiB chunks, answers the audio/subtitle-track question, waits for the dub, and downloads the MKV + QC report.

```bash
# from any machine that can reach the server
python scripts/dubline_send.py --server http://isengard:8000 film.mkv film.srt --out ./dubs
python scripts/dubline_send.py --server http://isengard:8000 film.mkv --preset web
python scripts/dubline_send.py --server http://isengard:8000 --remote-path /mnt/media/film.mkv --subtitles /mnt/media/film.srt   # file already on the server
python scripts/dubline_send.py --server http://isengard:8000 --status                            # health + job list
python scripts/dubline_send.py --server http://isengard:8000 --job <id> --wait --exports srt,mix   # reattach later
```

Finished videos are saved in the server's output folder, `DUB_DELIVERY_DIR` (`--deliver-to <folder>` picks a
subfolder), which avoids the download step entirely when the server's disk is shared or mounted locally.
`DUBLINE_SERVER` can be set instead of `--server`. The web UI at the same address works remotely too.
The server has no authentication — keep it on a trusted LAN or behind a VPN/SSH tunnel
(`ssh -L 8000:localhost:8000 isengard`).

---

## Configuration

Dubline can be configured via environment variables or by creating a `.env` file (see [`.env.example`](.env.example)):

| Variable | Default | Description |
| :--- | :--- | :--- |
| `DUB_ENGINE` | `indextts` | Primary TTS engine (`indextts` or `qwen-tts`) |
| `DUB_WORKDIR` | `./data` | Working directory for job stems and temporary files |
| `DUB_HOST` / `DUB_PORT` | `0.0.0.0` / `8000` | Bind address for `run.sh` |
| `DUB_DELIVERY_DIR` | `./output` | Output folder for pending videos, until another is chosen on the page |
| `*_RUNTIME` | auto | Interpreter of each isolated venv; auto-resolves `bin/python` or `Scripts\python.exe` |
| `DUB_DIARIZATION_DEVICE` | `cuda` | Hardware device for diarization (`cuda` or `cpu`) |
| `DUB_LLAMA_GPU_LAYERS` | `-1` | Number of GPU layers for LLM adaptation (`-1` = full offload) |
| `BANDIT_CHECKPOINT` | `./vendor/...` | Path to Bandit v2 separation checkpoint |
| `MUSETALK_ENABLED` | `0` | Enable optional generative visual lip-sync pass (`0` or `1`) |
| `HF_TOKEN` | *None* | Optional Hugging Face token for gated models (e.g. pyannote) |

---

## Outputs & Deliverables

Each completed dubbing job produces a self-contained project workspace containing:

- **`dubbed-english.mkv`** — Lossless video with original streams preserved and new English FLAC delivery track.
- **`english-dialogue.flac`** — Clean, source-positioned English dialogue stem.
- **`english-mix.flac`** — Fully balanced mix (Dialogue + M&E).
- **`cues.json`** — Detailed timeline of every cue, transcript, timing, speaker ID, and QC metrics.
- **`qc-report.html` & `qc-report.json`** — Visual and machine-readable QC audit (WER, speaker similarity, loudness, clip warnings).
- **`subtitles.srt` & `cues.csv`** — Time-aligned English subtitle cards and editorial cue sheets.
- **Per-Character Stems & WAV takes** — Individual character dialogue tracks and ZIP archive of every synthesized line.

---

## Model Acknowledgments & References

Dubline brings together world-class open-source research and foundational models:

- **TTS & Voice Cloning:** [IndexTTS](https://github.com/index-tts/index-tts) · [Qwen3-TTS](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)
- **Audio Separation:** [Bandit v2](https://github.com/kwatcharasupat/bandit-v2) · [MelBand-RoFormer](https://github.com/lucidrains/mel-band-roformer) · [Demucs](https://github.com/facebookresearch/demucs)
- **ASR & Alignment:** [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) · [OpenAI Whisper](https://github.com/openai/whisper)
- **Translation & Adaptation:** [Hy-MT2](https://github.com/Tencent-Hunyuan/HunyuanTranslation-2) · [Qwen2.5 / Qwen3](https://github.com/QwenLM/Qwen2.5) · [llama.cpp](https://github.com/ggerganov/llama.cpp)
- **Diarization & Voiceprints:** [pyannote.audio](https://github.com/pyannote/pyannote-audio) · [CAMPPlus (ModelScope)](https://github.com/modelscope/3D-Speaker)
- **Visual Sync & Face Models:** [OpenCV YuNet & SFace](https://github.com/opencv/opencv_zoo) · [MuseTalk](https://github.com/TMElyralab/MuseTalk)

---

## License

This project is licensed under the [MIT License](LICENSE) (or applicable component licenses for bundled third-party models). Please review the respective model licenses for commercial usage terms.
