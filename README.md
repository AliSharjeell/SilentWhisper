<div align="center">

<a href="https://kespora.co">
  <img src="docs/logo.png" alt="Kespora Silent Whisper logo" width="92" />
</a>

# Kespora Silent Whisper

### Speak silently. *Type anywhere.*

**Turn your laptop webcam into a private, real-time English dictation engine — zero microphone, zero cloud, 100% local on CPU.**

<p>
  <a href="https://kespora.co"><b>Website</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/alisharjeell/silent-whisper-v1"><b>HuggingFace Models</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/AliSharjeell/SilentWhisper/releases/latest"><b>Windows Installer</b></a> &nbsp;·&nbsp;
  <a href="#how-it-works"><b>How It Works</b></a> &nbsp;·&nbsp;
  <a href="#architecture"><b>Architecture</b></a>
</p>

<br />

<a href="https://kespora.co/#demo">
  <img src="docs/demo.gif" alt="Kespora Silent Whisper live desktop app UI showing translucent sidebar, floating top notch, real-time lip tracking, and streaming dictation across Light and Dark modes" width="860" />
</a>

<sub>Live app UI & dictation preview from <a href="https://kespora.co"><b>kespora.co</b></a> — translucent sidebar, floating top notch, live lip tracking, streaming transcript, and Light / Dark themes.</sub>

</div>

---

## How It Works

**From lips to text.** Mouth words silently in a noisy café, a quiet library, a shared office, or outdoors — a floating macOS-style notch drops down at the top of your screen, reads your lips locally on CPU, and types directly into whatever app you have focused.

<div align="center">
  <a href="https://kespora.co/#how-it-works">
    <img src="docs/walkthrough.gif" alt="Silent Whisper 3-step walkthrough: press Ctrl + Space, mouth your words, and watch live text flow into any focused app" width="860" />
  </a>
</div>

| Step | Action | What Happens |
| :---: | --- | --- |
| **01** | **Press `Ctrl + Space`** | Click into any text field (chat, email, docs, coding agent, terminal) and press your global shortcut. The non-focus-stealing notch drops down from the top of your screen. |
| **02** | **Mouth your words** | Face your webcam and form English words silently at a natural pace. MediaPipe tracks your lips and Auto-AVSR + our 131K-word in-beam decoder stream live drafts locally (~3.4 ms rerank). |
| **03** | **Watch words appear** | Text flows directly into your focused window. Brief pauses rescore a word-level lattice with **SmolLM2-360M INT8** using rolling multi-sentence context; press the shortcut again to finish. |

---

## Your Words, Your Way

| | |
| --- | --- |
| **Private by default** | Video stays on your PC and is never saved. Silent Whisper never opens your microphone, and after the one-time SHA-256 verified model pull from [HuggingFace](https://huggingface.co/alisharjeell/silent-whisper-v1), everything runs **100% offline on CPU** (~560M total params). |
| **Works where you type** | Reply to messages, draft emails, write notes, or prompt a coding agent — words stream straight into any focused Windows text box via native UI Automation while the floating notch stays out of your way. |
| **Personal vocabulary** | Ships with an expanded **131,290-word** lexicon covering everyday speech, **coding-agent terms** (`GitHub`, `TypeScript`, `pytest`, `refactor`, `worktree`, `subagent`), and **gaming callouts** (`Valorant`, `flashbang`, `cooldown`, `respawn`, `clutch`) — plus your own custom words in Settings. |
| **Modern Windows desktop app** | Built with Tauri + native Windows acrylic translucent sidebar, custom shortcut recorder, idle camera/model sleep timer, Light / Dark Zinc / System themes, and experimental **Whisper mode**. |

---

## Download & Install (Windows)

### Option 1: Windows Installer (Recommended)

1. Download **`Silent Whisper_1.0.1_x64-setup.exe`** from [**GitHub Releases (`v1.0.1`)**](https://github.com/AliSharjeell/SilentWhisper/releases/latest).
2. Run the installer and launch **Silent Whisper** from your Start Menu.
3. On first launch, click **Install & Download Models** in the 3-step onboarding screen — Silent Whisper automatically installs `uv` (if missing), sets up an isolated Python 3.12 + ONNX runtime in AppData, and pulls the SHA-256 verified models (~545 MB) with 6-stream parallel acceleration from [HuggingFace (`alisharjeell/silent-whisper-v1`)](https://huggingface.co/alisharjeell/silent-whisper-v1). Zero manual terminal setup required.

### Option 2: Build from Source

Prerequisites: Windows 11 (WebView2), [uv](https://docs.astral.sh/uv/) (Python 3.12), [Node.js 22+](https://nodejs.org/), and [Rust MSVC + Visual Studio C++ Build Tools](https://rustup.rs/).

```powershell
git clone https://github.com/AliSharjeell/SilentWhisper.git
cd SilentWhisper

uv sync --frozen --python 3.12
uv run python -m lipreader.assets
npm ci
npm run release
```

Double-click **`Start Webcam to Text.cmd`** (or run `.\scripts\install-shortcut.ps1` to add **Silent Whisper** to your Start menu).

### Daily Usage

1. **Focus any text field** in any application.
2. **Press your shortcut** (default `Ctrl + Space` or `Ctrl + Shift + Space` — customizable in the sidebar).
3. **Wait for the notch**, then silently mouth short English phrases at a natural pace. Live text streams into the field as you speak.
4. **Press the shortcut again** to finalize the paragraph cleanly in place.

> Closing the main window minimizes Silent Whisper to the system tray so your global shortcut stays ready anytime.

---

## Architecture

Silent Whisper pairs a native **Tauri (Rust + React)** desktop shell with a warm **Python + ONNX Runtime** visual decoder communicating over a private local JSON pipe.

### End-to-End Real-Time Pipeline

```mermaid
flowchart LR
    A["Laptop Webcam (25 FPS)"] --> B["MediaPipe Face Mesh"]
    B --> C["Align & Crop Mouth (88x88 Grayscale)"]
    C --> D["Lip Motion Segmenter"]
    D --> E["Auto-AVSR Visual Encoder (INT8 ONNX)"]
    E --> F["In-Beam LM + Word Lattice + SmolLM2-360M"]
    F --> G["Animated Top Notch UI"]
    F --> H["Focused Windows Text Field (UIA)"]
```

1. **Face & Mouth Tracking:** MediaPipe Face Mesh locates eye and lip landmarks on each frame, normalizes head tilt and scale, and extracts a stabilized `88 × 88` grayscale mouth crop at 25 Hz.
2. **Motion Endpointing:** A lightweight lip-motion detector tracks movement onset, requests live drafts every ~400 ms while you speak, and detects brief pauses (~0.8 s) to finalize each phrase.
3. **Visual Speech Recognition:** A quantized [Auto-AVSR](https://github.com/mpc001/auto_avsr) encoder converts mouth frames directly into 5,000-subword CTC probabilities — purely from video.
4. **Live Typing & Notch:** The Tauri shell displays live words in a floating top-of-screen notch while streaming atomic revisions into your focused text field via Windows UI Automation.

### Two-Stage Decoding: In-Beam LM, Word Lattice & Rolling Context

Pure lip reading is ambiguous because many English sounds look identical on the lips (*p/b/m*, *t/d/n*). Silent Whisper v1 resolves ambiguity across four coordinated steps:

```mermaid
flowchart TD
    V["Visual CTC Posteriors (Auto-AVSR)"] --> B["In-Beam Language Fusion (CTC Prefix Search + Trigrams)"]
    L["131K Spoken-English + Coding + Gaming Lexicon"] --> B
    B -->|"Live Draft (every ~400 ms, width 16)"| S["Stage 1: 16-Feature Shortlist Ranker"]
    T["Personal Vocabulary & Local Corrections"] --> S
    S --> D["Instant Live Draft (~3.4 ms)"]

    B -->|"Pause / Stop (width 48)"| LAT["Word-Level Confusion-Network Lattice"]
    LAT --> S2["Stage 1: Top-12 Shortlist"]
    L --> S2
    T --> S2
    CTX["Rolling Previous Sentences (KV-Cached Prefix)"] --> N["Stage 2: SmolLM2-360M INT8 Neural Fusion"]
    S2 --> N
    N --> F["Final Committed Phrase (~225 ms)"]
```

- **In-Beam Language Fusion:** Injects spoken-English trigram probabilities *during* frame-by-frame CTC prefix beam search so valid English, coding, and gaming words aren't pruned early.
- **Word-Level Confusion-Network Lattice:** Aligns top visual hypotheses at phrase boundaries and recombines visually supported word alternatives across disagreement slots without hallucinating unseen words.
- **Stage 1 (Live Drafts):** Ranks candidates with 16 visual, pronunciation, n-gram, and speaking-rate features against `lipreader/spoken-en.npz` (**131,290 spellings**) in ~3.4 ms.
- **Stage 2 (SmolLM2-360M + Rolling Context):** Rescores up to 12 finalists with a local **SmolLM2-360M INT8** LLM conditioned on a KV-cached prefix of your previous finalized sentences to disambiguate homophenes in context.

---

## How We Trained Silent Whisper v1

Silent Whisper keeps the pretrained Auto-AVSR visual backbone frozen for CPU efficiency and trains the spoken-English lexicon, in-beam language guidance, Stage 1 shortlist ranker, and SmolLM2-360M Stage 2 fusion weights across **10,120 real English video clips**.

### Training Pipeline

```mermaid
flowchart TD
    subgraph Lexicon["1. Spoken-English, Coding & Gaming Lexicon"]
        C1["CMU Pronouncing Dictionary (124,101 words)"] --> LX["Lexicon Builder (training.lexicon)"]
        C2["Claire Dialogue English (16.3M conversational tokens)"] --> LX
        C3["Coding-Agent & Gaming Vocabulary (training.domain_vocab)"] --> LX
        LX --> NPZ["lipreader/spoken-en.npz (131,290 spellings, 711K bigrams, 467K trigrams)"]
    end

    subgraph Visual["2. 10-Shard Video Posterior Caching"]
        V1["10 LRS3 Presenter Shards (10,120 clips, split strictly by talk)"] --> VC["Frozen Auto-AVSR Encoder (Top-48 CTC Posteriors)"]
        VC --> TR["8,888 Train Clips (1,131 talks, ~493 min)"]
        VC --> DV["1,059 Unseen Dev Clips (134 talks)"]
    end

    subgraph Ranker["3. Two-Stage v1 Optimization"]
        TR --> NB["In-Beam LM + Lattice N-Best Features (training.choices)"]
        NPZ --> NB
        NB --> R1["Stage 1: Minimum Expected WER Optimizer (training.fit_rank)"]
        DV --> R1
        R1 --> F1["Stage 2: SmolLM2-360M 12-Finalist Fusion (1,084 train + 1,059 dev)"]
        F1 --> JSON["lipreader/ranking.json"]
    end

    subgraph Eval["4. Blind Holdout Evaluation"]
        H1["Untouched 561-Clip LRS3 Benchmark (4,330 words)"] --> EV["Paired Bootstrap Evaluation (training.assess)"]
        JSON --> EV
    end
```

### Training Data & Benchmarks

- **Spoken + Domain Lexicon:** Combined CMUdict (124,101 pronunciations) + 5 conversational English corpora from [Claire Dialogue English 0.1](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-0.1) (16.3M tokens) + curated coding-agent and gaming vocabulary (`training/domain_vocab.py`) -> **131,290 spellings**, **711,528 bigrams**, **466,962 trigrams**.
- **Video Splits (strictly talk-disjoint):**
  - **Training:** **8,888 clips** · 1,131 talks · 739,888 frames (~493 minutes) · 102,537 words
  - **Unseen Validation:** **1,059 clips** · 134 unseen talks · 87,569 frames · 11,938 words
  - **Untouched Held-Out Test:** **561 clips** from [LRS3 test](https://huggingface.co/datasets/mattymchen/lrs3-test) (4,330 words), isolated outside training.

#### Unseen Validation Talks (1,059 clips · 11,938 reference words)

| Decoding Stage | Word Edits / 11,938 | Word Error Rate |
| --- | ---: | ---: |
| Greedy CTC (visual alone) | 2,625 | 21.99% |
| Stage 1 (In-Beam LM + Shortlist) | 2,444 | 20.47% |
| Prior DistilGPT2 (82M) on same candidates | 2,331 | 19.53% |
| **Silent Whisper v1 (SmolLM2-360M + 12 finalists)** | **2,302** | **19.28%** |

#### Untouched 561-Clip Held-Out LRS3 Benchmark (4,330 reference words, isolated single clips)

| Decoding Stage | Word Edits / 4,330 | Word Error Rate | Exact Clips | Median Rerank CPU |
| --- | ---: | ---: | ---: | ---: |
| Original Draft (Greedy CTC) | 1,384 | 31.96% | 135 | — |
| Prior Draft (6-shard shortlist) | 1,327 | 30.65% | 156 | 1.59 ms |
| **Silent Whisper v1 Draft (10-shard + In-Beam LM)** | **1,320** | **30.49%** | **157** | **3.42 ms** |
| Original Final (Beam + DistilGPT2) | 1,307 | 30.18% | 169 | 62.45 ms |
| **Silent Whisper v1 Final (SmolLM2-360M + Lattice)** | **1,275** | **29.45%** | **176** | **225.64 ms** |

In addition, **SmolLM2-360M + rolling multi-sentence context** dramatically improves coding-agent, gaming, and homophene disambiguation where isolated 82M DistilGPT2 failed (e.g., flipping *"plant the spike on b site"* by **+9.68 nats** and contextual *"check the log"* vs *"check the lock"* by **+6.04 nats**).

See [MEASUREMENTS.md](MEASUREMENTS.md) for detailed benchmarks and [training/README.md](training/README.md) for step-by-step reproduction commands.

---

## Next Steps & Roadmap

Silent Whisper v1 captures much of the CPU-side decoding headroom, while the frozen visual encoder's 48-wide beam still leaves a clear path for future releases:

```mermaid
flowchart LR
    S2["Silent Whisper 2 (In Development): Hybrid CTC+Attention, Jaw+Lip 200+ WPM & Optional Faint Whisper"] --> S3["Silent Whisper 3 (Planned): End-to-End VSR-LLM, Causal Conformer, TB-Scale & Teacher Distillation"]
    S3 --> S4["Silent Whisper 4: NPU/iGPU & Cross-Platform Polish"]
```

### Silent Whisper 2 — Next-Gen Local Visual + Optional Faint Whisper Engine *(In Development)*

Merging the highest-impact visual fine-tuning and architectural breakthroughs into one major release achieving **539–685 WPM** CPU throughput (`0.29–0.37×` real-time) across every real-world benchmark:

1. **Hybrid CTC + 6-Layer Attention Decoding & Real Silent-Webcam Fine-Tuning:** Restores Auto-AVSR's 6-layer Transformer Attention Decoder with **Watanabe in-beam CTC Prefix Scoring**, fine-tuned on Kaggle 2× T4 with frozen Conformer `BatchNorm1d`, 220+ WPM speed perturbation, real unseen silent laptop-webcam recordings (`StormHacks` + `Confusable-100` + `Heard`), and clean per-channel INT8 quantization (FP32 output heads):
   - **Unseen validation (`dev`):** `19.28%` (v1 Final) → **`11.23%` WER** (**-41.7% fewer word errors**, 52.1% exact sentences).
   - **Untouched 561-clip held-out LRS3:** `176` exact clips (v1 Final) → **`223–231` exact clips (+27–31%)**, `29.45%` → **`27.6%–27.8%` WER**, faster finalize (`198.6 ms` vs `225.6 ms`).
   - **Unseen real silent laptop-webcam speaker (`p3`, 80 zero-voice clips, local CPU):** `54.49%` WER (`7/80` exact) → **`48.97%` WER (`19/80` exact = 2.71× more perfect silent sentences)** at `0.311×` real-time.
2. **Jaw + Lip Kinematic Tracking & 200+ WPM Streaming:** Tracks 4 mandibular/jaw landmarks (chin drop, jaw hinge width, lip-to-chin, nasion-to-chin) alongside lip gaps and adaptive low-light CLAHE normalization for faster speech onset detection, 240 ms live drafts, and snap-shut pause commits.
3. **Optional *Faint Whisper Boost* (Toggleable 39M INT8 ONNX Audio-Visual Fusion, OFF by default):** Inspired by [*SilentWhisper* (CHI EA '25)](https://dl.acm.org/doi/10.1145/3706599.3721185) — pure zero-mic webcam mode stays the default, while toggling **Faint Whisper Boost** runs our fine-tuned **39M `Faint-Whisper-Tiny` INT8 ONNX** (~60 MB total, pure-NumPy log-Mel + 180 Hz HPF + 1.5–6.5 kHz fricative boost, **`2,083 WPM` / `0.11×` real-time on CPU**) trained on real ThinkPad laptop-mic whispers:
   - **Clean laptop-mic whisper:** `35.00%` (stock `whisper-tiny.en`) → **`22.12%` WER (-12.88 pp)**.
   - **Ultra-faint noisy whisper (`-22 dB`, 4 dB SNR fan noise):** `66.92%` → **`41.15%` WER (-25.77 pp)**.

### Silent Whisper 3 — Scale & Streaming Architecture *(Planned — Requires Multi-A100 / TB-Scale Storage)*

4. **End-to-end VSR-LLM (~570M–900M total params):** Connect continuous visual encoder embeddings directly into an LLM (`SmolLM2-360M` / `Qwen2.5-0.5B`) via a learned temporal projector trained across 50K–100K+ clips.
5. **Full TB-scale multi-corpus visual pretraining:** Unfreeze and train across full multi-terabyte muted corpora (VoxCeleb2, AVSpeech, MuAViC) beyond LRS3.
6. **Causal streaming Conformer encoder:** Replace fixed sliding-window re-encoding with a cacheable causal/chunked Conformer trained/distilled for constant-compute infinite paragraphs with zero boundary glitches.
7. **Knowledge distillation from a larger teacher:** Distill heavier offline teachers (AV-HuBERT Large / Auto-AVSR Large) into a smaller, faster INT8 CPU student.
8. **One-click personal silent-speech LoRA trainer:** Record 15–30 minutes of your own silently mouthed & whispered phrases on your webcam to train a ~5–15 MB personal LoRA adapter.

### Silent Whisper 4 — Real-World Polish & Cross-Platform

9. **Smart punctuation & silent editing commands:** Automatically punctuate and capitalize finalized sentences, with optional silent editing commands (undo last phrase, new line).
10. **NPU / iGPU acceleration & cross-platform installers:** Enable optional OpenVINO / DirectML / CoreML execution providers so integrated GPUs and laptop NPUs cut latency further, and ship signed installers for macOS and Linux alongside Windows.

---

## Privacy

- **Video only:** Silent Whisper never opens or reads your microphone.
- **Offline by default:** After the initial SHA-256 verified model download from HuggingFace, everything runs 100% locally on your CPU.
- **No recordings stored:** Camera frames stay in memory only for the active speech window and are discarded immediately.

---

## CLI & Development

```powershell
# Transcribe a short video clip
uv run python -m lipreader read clip.mp4

# Stream JSON draft/final events from webcam or video
uv run python -m lipreader stream
uv run python -m lipreader stream --video clip.mp4

# Run tests and linters
uv run pytest -q
uv run ruff check .
cargo fmt --manifest-path src-tauri/Cargo.toml --check
```

---

## Credits

- **Website & Interactive Demo:** [kespora.co](https://kespora.co)
- **Model Hub:** [alisharjeell/silent-whisper-v1](https://huggingface.co/alisharjeell/silent-whisper-v1) on HuggingFace.
- **Visual Speech Model:** [Auto-AVSR](https://github.com/mpc001/auto_avsr) (Ma et al.) via [eschmechel's INT8 ONNX export](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) (research / non-commercial weights).
- **Face Landmarks:** [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe).
- **Language Rescoring:** [SmolLM2-360M](https://huggingface.co/onnx-community/SmolLM2-360M-ONNX), [CMUdict](https://github.com/cmusphinx/cmudict), and [Claire Dialogue English 0.1](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-0.1).
- **Desktop & Runtime:** [Tauri](https://tauri.app/), [Glisse](https://github.com/0kzh/glisse), and [ONNX Runtime](https://onnxruntime.ai/).
- **Demo Video Excerpts:** [Wikitongues — James speaking West Riding Yorkshire English](https://commons.wikimedia.org/wiki/File:James_speaking_West_Riding_Yorkshire_English.webm) (CC0 1.0) & [Wikitongues — Sam speaking English](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Sam_speaking_English.webm) (CC BY-SA 4.0).
