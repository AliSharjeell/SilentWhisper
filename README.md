# Silent Whisper

**Speak silently into your webcam and watch words stream straight into any text box — 100% locally, with zero microphone and zero cloud.**

Silent Whisper turns your laptop webcam into a private, real-time English dictation tool. Mouth words silently in a noisy café, a quiet library, a shared office, or outdoors: a floating macOS-style notch appears at the top of your screen, reads your lips on CPU, and streams the text directly into whatever app you have focused.

---

## Highlights

- **Stream into any app** — Focus a message box, doc, email, or code editor, press your global shortcut, and watch live words appear in place.
- **Floating top notch** — A minimal, non-focus-stealing notch animates down from the top of your screen so you can see live drafts without leaving your editor.
- **100% local & private** — Runs entirely on your CPU with ONNX Runtime. No microphone, no cloud API, no video recordings saved.
- **Fast live drafts + smart pause polish** — Drafts update every ~400 ms using a 131K-word spoken-English ranker (~2 ms overhead), then refine with a local neural language model whenever you pause.
- **Personal vocabulary** — Add names, brands, and technical terms (like `GitHub` or `Figma`) so Silent Whisper prioritizes them whenever your lip movements match.
- **Instant wake, smart sleep** — Keeps the camera, face tracker, and models warm for snappy shortcuts, then automatically releases them after your chosen idle delay.
- **Modern Windows desktop app** — Built with Tauri, transparent native Windows acrylic sidebar, custom shortcut recorder, Light / Dark Zinc / System themes, and an experimental **Whisper mode** for subtle lip motion.

---

## Quick Start (Windows)

### Prerequisites

- Windows 11 (with WebView2)
- [uv](https://docs.astral.sh/uv/) (Python 3.12), [Node.js 22+](https://nodejs.org/), and [Rust MSVC + Visual Studio C++ Build Tools](https://rustup.rs/)

### Install & Launch

```powershell
git clone https://github.com/AliSharjeell/SilentWhisper.git
cd SilentWhisper

uv sync --frozen --python 3.12
uv run python -m lipreader.assets
npm ci
npm run release
```

Double-click **`Start Webcam to Text.cmd`** (or run `.\scripts\install-shortcut.ps1` to add **Silent Whisper** to your Windows Start menu).

### Using Silent Whisper

1. **Focus any text field** in any application.
2. **Press your shortcut** (default `Ctrl + Space` or `Ctrl + Shift + Space` — customizable in the sidebar).
3. **Wait for the notch**, then silently mouth short English phrases at a natural pace. Live text streams into the field as you speak.
4. **Press the shortcut again** to finalize the paragraph cleanly in place.

> Closing the main window minimizes Silent Whisper to the system tray so your global shortcut stays ready anytime.

---

## Architecture

Silent Whisper splits the workload between a lightweight native **Tauri (Rust + React)** desktop shell and a warm **Python + ONNX Runtime** visual recognition worker communicating over a private local JSON pipe.

### End-to-End Real-Time Pipeline

```mermaid
flowchart LR
    A["Laptop Webcam (25 FPS)"] --> B["MediaPipe Face Mesh"]
    B --> C["Align & Crop Mouth (88x88 Grayscale)"]
    C --> D["Lip Motion Segmenter"]
    D --> E["Auto-AVSR Visual Encoder (INT8 ONNX)"]
    E --> F["Two-Stage English Decoder"]
    F --> G["Animated Top Notch UI"]
    F --> H["Focused Windows Text Field (UIA)"]
```

1. **Face & Mouth Tracking:** MediaPipe Face Mesh locates eye and lip landmarks on each frame, normalizes head tilt and scale, and extracts a stabilized `88 × 88` grayscale mouth crop at 25 Hz.
2. **Motion Endpointing:** A lightweight lip-motion detector tracks movement onset, requests live drafts every ~400 ms while you are speaking, and detects natural pauses (~0.8 s of stillness) to finalize each phrase.
3. **Visual Speech Recognition:** A quantized [Auto-AVSR](https://github.com/mpc001/auto_avsr) Conformer/ResNet encoder converts mouth frame sequences directly into subword CTC probabilities — purely from video frames.
4. **Live Typing & Notch:** The Tauri shell displays the live draft in a top-of-screen non-activating notch while safely streaming atomic revisions into your focused text box via Windows UI Automation.

### Two-Stage Decoding: Fast Drafts vs. Final Polish

Pure lip reading is ambiguous because many English sounds look identical on the lips (such as *p/b/m* or *t/d/n*). Silent Whisper resolves that ambiguity in two stages without slowing down live streaming:

```mermaid
flowchart TD
    V["Visual CTC Posteriors (Auto-AVSR)"] --> B["CTC Prefix Beam Search"]
    B -->|"Live Draft (every ~400 ms, width 12)"| S["Stage 1: Lexical Shortlist Ranker"]
    L["Spoken-English Lexicon (131K words, CMUdict + n-grams)"] --> S
    T["Personal Vocabulary & Local Corrections"] --> S
    S --> D["Instant Live Draft (~1.6 ms)"]

    B -->|"Pause / Stop (width 48)"| S2["Stage 1: Top-8 Shortlist"]
    L --> S2
    T --> S2
    S2 --> N["Stage 2: DistilGPT2 Neural Fusion (INT8 ONNX)"]
    N --> F["Final Committed Phrase (~65 ms)"]
```

- **Stage 1 (Live Drafts):** Scores visual beam candidates with 16 learned visual, pronunciation, unigram/bigram/trigram, and speaking-rate features against a compact **131,086-word** spoken-English dictionary (`lipreader/spoken-en.npz`). Adds under **2 ms** per draft.
- **Stage 2 (Pause Finalization):** Takes up to 8 shortlisted candidates and fuses their visual and lexical evidence with a local **DistilGPT2** language model (`decoder_model_quantized.onnx`). The language model can only rank visually supported candidates — it never invents unrelated completions.

---

## How We Trained the Model

Rather than retraining a massive visual backbone from scratch on a laptop, Silent Whisper freezes the pretrained Auto-AVSR visual encoder and trains specialized English ranking and adaptation layers on top of it — keeping training reproducible on a single CPU while delivering measurable accuracy gains on unseen speakers.

### Training Pipeline

```mermaid
flowchart TD
    subgraph Lexicon["1. Spoken-English Vocabulary"]
        C1["CMU Pronouncing Dictionary (124,101 words)"] --> LX["Lexicon Builder (training.lexicon)"]
        C2["Claire Dialogue English (AMI, ICSI, DailyDialog, Switchboard, BNC — 16.3M words)"] --> LX
        LX --> NPZ["lipreader/spoken-en.npz (131,086 spellings, 711K bigrams, 466K trigrams)"]
    end

    subgraph Visual["2. Video Feature Caching"]
        V1["6 LRS3 Presenter Shards (5,976 clips, split strictly by talk)"] --> VC["Frozen Auto-AVSR Encoder (Top-48 CTC Posteriors)"]
        VC --> TR["5,443 Train Clips (659 talks, ~305 min)"]
        VC --> DV["533 Unseen Dev Clips (68 talks)"]
    end

    subgraph Ranker["3. Two-Stage Ranker Optimization"]
        TR --> NB["N-Best Candidate Features (training.choices)"]
        NPZ --> NB
        NB --> R1["Stage 1: Minimum Expected WER Optimizer (training.fit_rank)"]
        DV --> R1
        R1 --> F1["Stage 2: DistilGPT2 Fusion Sweep (1,278 train + 533 dev clips)"]
        F1 --> JSON["lipreader/ranking.json"]
    end

    subgraph Eval["4. Blind Holdout Evaluation"]
        H1["Untouched 561-Clip LRS3 Benchmark (4,330 words)"] --> EV["Paired Bootstrap Evaluation (training.assess)"]
        JSON --> EV
    end
```

### Training Data & Method

1. **Spoken-English Lexicon (`training.lexicon`):** Combined the CMU Pronouncing Dictionary with five real conversational English datasets from [Claire Dialogue English 0.1](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-0.1) (meetings, phone calls, and everyday dialogue — **16.3 million tokens**). Turn boundaries are preserved so n-grams never cross between speakers.
2. **Talk-Disjoint Video Splits (`training.cache`):** Cached top-48 framewise CTC posteriors across six [LRS3 presenter shards](https://huggingface.co/datasets/TheNHz/ellipsis-lrs3-B-roicore) covering varied head angles and natural speech. All clips from a given talk are hashed into the same split so validation always measures generalization to unseen talks:
   - **Training:** 5,443 clips · 659 talks · 457,809 frames · 62,811 reference words
   - **Validation:** 533 clips · 68 unseen talks · 43,874 frames · 6,017 reference words
   - **Held-out Benchmark:** 561 untouched clips from [LRS3 test](https://huggingface.co/datasets/mattymchen/lrs3-test) (4,330 reference words), isolated outside the training tree.
3. **Minimum Expected Word-Error Training (`training.fit_rank` & `training.fit_fusion`):**
   - Stage 1 uses L-BFGS-B to minimize expected word edit distance over visual N-best hypotheses using 16 visual, pronunciation, n-gram, repetition, and speaking-rate features (selecting L2 regularization `0.0002` on dev).
   - Stage 2 collects DistilGPT2 scores across a deterministic 1/4 training subset (1,278 clips) and all 533 dev clips, sweeping L2 regularization to learn balanced visual + lexical + neural weights (`learned-0.2`, neural weight `0.331`).
4. **Experimental Whisper Mode (`training.train`):** Separately trained a tiny 677-parameter residual CTC adapter on 1,902 clips (including 105 filtered whispered phrases and 9 silent webcam clips) paired with a more sensitive lip-motion trigger. Because held-out whisper WER did not reliably beat normal mode, Whisper mode remains an optional toggle.

### Held-Out Benchmark Results

Evaluated paired on the untouched **561-clip LRS3 benchmark (4,330 reference words)** with identical cached visual posteriors and personalization disabled:

| Decoding Stage | Word Edits / 4,330 | Word Error Rate | Exact Clips | Median Rerank CPU | 95% Bootstrap Delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior Draft (Greedy CTC) | 1,384 | 31.96% | 135 | — | — |
| **Silent Whisper Draft (Stage 1)** | **1,327** | **30.65%** | **156** | **1.59 ms** | **-1.93 to -0.69 pp** (93 better, 45 worse) |
| Prior Final (Beam + DistilGPT2) | 1,307 | 30.18% | 169 | 62.45 ms | — |
| **Silent Whisper Final (Stage 1 + 2)** | **1,275** | **29.45%** | **179** | **65.12 ms** | **-1.32 to -0.19 pp** (58 better, 35 worse) |

- On the **533 unseen validation clips (6,017 words)**, draft WER fell from **20.43% -> 18.81%** and final WER fell from **18.40% -> 17.78%**.
- On the **original 100-clip LRS3 sample (824 words)**, draft WER fell from **28.40% -> 27.18%** and final WER fell from **26.82% -> 25.97%**.

See [MEASUREMENTS.md](MEASUREMENTS.md) for full timing and system benchmarks, and [training/README.md](training/README.md) for step-by-step reproduction commands.

---

## Privacy

- **Video only:** Silent Whisper never opens or reads your microphone.
- **Offline by default:** After the initial ~289 MB model download (verified by pinned SHA-256 hashes), everything runs 100% locally.
- **No recordings stored:** Camera frames stay in memory only for the active speech window and are discarded immediately.

---

## CLI & Development

You can also run the visual decoder directly from the terminal:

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

- **Visual Speech Model:** [Auto-AVSR](https://github.com/mpc001/auto_avsr) (Ma et al.) via [eschmechel's INT8 ONNX export](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx) (research / non-commercial weights).
- **Face Landmarks:** [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe).
- **Language Rescoring:** [DistilGPT2](https://huggingface.co/distilbert/distilgpt2) via [Xenova's ONNX export](https://huggingface.co/Xenova/distilgpt2), [CMUdict](https://github.com/cmusphinx/cmudict), and [Claire Dialogue English 0.1](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-0.1).
- **Desktop & Runtime:** [Tauri](https://tauri.app/), [Glisse](https://github.com/0kzh/glisse), and [ONNX Runtime](https://onnxruntime.ai/).
