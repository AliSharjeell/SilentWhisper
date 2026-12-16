<div align="center">

<a href="https://kespora.co">
  <img src="docs/logo.png" alt="Kespora Silent Whisper logo" width="92" />
</a>

# Kespora Silent Whisper 2

### Speak silently. *Type anywhere.*

**Mouth words to your webcam or whisper softly to type in Windows apps. English dictation runs locally on your CPU.**

<p>
  <a href="https://kespora.co"><b>Website</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/alisharjeell/silent-whisper-v2"><b>HuggingFace Models (SW 2)</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/AliSharjeell/SilentWhisper/releases/latest"><b>Windows Installer (v2.0.0)</b></a> &nbsp;·&nbsp;
  <a href="#silent-whisper-1-vs-silent-whisper-2"><b>SW 1 vs SW 2</b></a> &nbsp;·&nbsp;
  <a href="#architecture"><b>Architecture</b></a> &nbsp;·&nbsp;
  <a href="#roadmap"><b>Roadmap</b></a>
</p>

<sub>Current release <b>v2.0.0</b> &nbsp;·&nbsp; Read the plans for <a href="docs/silent-whisper-2.1.md"><b>Silent Whisper 2.1</b></a> and <a href="docs/silent-whisper-3.md"><b>Silent Whisper 3</b></a>.</sub>

<br />

<a href="https://kespora.co/#demo">
  <img src="docs/demo.gif" alt="Kespora Silent Whisper live desktop app UI showing translucent sidebar, floating top notch, real-time lip tracking, and streaming dictation across Light and Dark modes" width="860" />
</a>

<sub>Live app UI & dictation preview from <a href="https://kespora.co"><b>kespora.co</b></a> — translucent sidebar, floating top notch, live lip & jaw tracking, streaming transcript, and Light / Dark themes.</sub>

</div>

---

## Silent Whisper 1 vs Silent Whisper 2

**Silent Whisper 1** (`v1.0.1`) was our first launch — it read lips using a frozen visual encoder and a word ranker. It worked great on loud studio TED talks, but struggled when you actually mouthed quietly at a real laptop webcam.

**Silent Whisper 2** (`v2.0.0`) is a massive engine upgrade trained on real silent laptop-webcam videos, faint laptop-mic whispers, and multi-line coding prompts. Here is how much fewer mistakes it makes (**lower % = fewer wrong words**):

```mermaid
xychart-beta
    title "Word Error Rate: Silent Whisper 1 vs Silent Whisper 2 (Lower is Better)"
    x-axis ["TED Unseen Dev", "TED Held-Out (561)", "Real Silent Webcam (p3)", "Laptop Unseen (Silent)", "Laptop Unseen (Faint Boost)"]
    y-axis "Word Error Rate (%)" 0 --> 70
    bar [19.28, 29.45, 54.49, 60.0, 60.0]
    bar [11.23, 27.19, 44.94, 39.30, 25.74]
```

> **Reading the chart:** The **first bar** in each pair is **Silent Whisper 1** (`v1.0.1`). The **second bar** is **Silent Whisper 2** (`v2.0.0`). On real laptop-webcam silent dictation, Silent Whisper 2 cuts errors from **~60% → 39.3% with zero mic**, and all the way down to **25.7% (over half of brand-new sentences 100% word-for-word exact!)** with **Faint Whisper Boost** on.

| Benchmark (100% Unseen Data) | Silent Whisper 1 (`v1.0.1`) | **Silent Whisper 2 (`v2.0.0`)** | Plain-English Result |
| --- | ---: | ---: | --- |
| **TED Unseen Validation** *(1,059 clips)* | `19.28%` WER | **`11.23%` WER** | **42% fewer word mistakes** |
| **TED Held-Out Test** *(561 clips)* | `29.45%` (`176` exact) | **`27.19%` (`233` exact)** | **+57 more perfect sentences** |
| **Unseen Real Silent Webcam Speaker `p3`** *(80 zero-voice clips)* | `54.49%` (`7/80` exact) | **`44.94%` (`21/80` exact)** | **3× more perfect silent sentences** |
| **Laptop Webcam Unseen Sentences** *(Pure Silent, zero mic)* | `~60%+` WER | **`39.30%` WER** | **20+ points better with camera alone** |
| **Laptop Webcam Unseen Sentences** *(Faint Whisper Boost)* | *(not in SW 1)* | **`25.74%` WER (`51.2%` exact)** | **Over half of brand-new sentences 100% exact** |
| **Ultra-Faint Noisy Whisper** *(`-22 dB`, laptop fan noise)* | `66.92%` *(stock tiny.en)* | **`41.15%` WER** | **25.8 points cleaner in noisy rooms** |
| **Resting / Not Speaking** *(11 silence clips)* | Could hallucinate filler | **`0 / 11` hallucinations** | **Stays completely quiet when you don't talk** |

### What Actually Changed Under the Hood? *(Explained Simply)*

1. **A Real Sentence Brain (`Hybrid CTC + 6-Layer Attention`):**
   - *Silent Whisper 1* guessed letters frame-by-frame (`CTC` only) and stitched them together afterward — like reading one letter at a time through a keyhole.
   - *Silent Whisper 2* adds a **6-layer Transformer Attention decoder** that looks at the *entire* clip at once while staying anchored to the frames (`Watanabe CTC Prefix Scoring`), plus **CTC-capped length normalization** so it neither hallucinates extra words on short greetings (`"hello"`) nor cuts off early on long 2-line prompts.
2. **Jaw + Lip Tracking (Not Just Lips):**
   - Your jaw drops *before* your lips even finish opening. Silent Whisper 2 tracks **4 jaw landmarks** alongside your lips plus low-light contrast normalization, so it catches fast 200+ WPM speech earlier and finishes cleanly on short pauses.
3. **Faint Whisper Boost (`39M Faint-Whisper-Tiny`, ON by default, 1-Click Toggle):**
   - Words like **pat / bat / mat** or **cat / hat** look identical on camera. If you breathe even a barely-audible whisper, a tiny local 39M model (trained on real laptop-mic whispers with a 180 Hz fan-noise filter and 1.5–6.5 kHz breath booster) fuses with your lip reading via **SmolLM2-360M**. Want 100% zero-mic privacy? Flip **Faint Whisper Boost** off in one click right in the sidebar.
4. **Trained on Real Silent Laptop Webcams (Not Just TED Talks):**
   - We fine-tuned Silent Whisper 2 on Kaggle 2× T4 GPUs with frozen BatchNorms and clean per-channel INT8 quantization across real silent laptop webcams (`StormHacks`, `Confusable-100`, `Heard`), multi-take laptop calibration clips, and long coding-agent prompts — while anchoring on LRS3 so general English got *better* too (`27.19%` WER).
5. **Silence Gate & Repetition Breaker:**
   - When you're resting, blinking, or smiling without speaking, a CTC silence gate blocks autoregressive filler hallucinations (`0 / 11` false triggers), and a Whisper loop breaker stops repeated-word glitches mid-decode.
6. **Real OS Camera & Mic Pickers + Built-In GitHub Auto-Updater:**
   - Settings now lists only the real cameras and microphones Windows actually detects (with Default pre-selected), the sidebar shows **`Silent Whisper 2`**, and the app automatically checks GitHub Releases every 2 hours with a 1-click **Update & Restart** popup (plus a manual **Check for updates** button).

---

## How It Works

**From lips to text.** Mouth words silently — or breathe a barely-audible whisper — in a noisy café, a quiet library, a shared office, or late at night. A floating macOS-style notch drops down at the top of your screen, decodes locally on CPU, and types directly into whatever app you have focused.

<div align="center">
  <a href="https://kespora.co/#how-it-works">
    <img src="docs/walkthrough.gif" alt="Silent Whisper 3-step walkthrough: press Ctrl + Space, mouth your words, and watch live text flow into any focused app" width="860" />
  </a>
</div>

| Step | Action | What Happens |
| :---: | --- | --- |
| **01** | **Press `Ctrl + Space`** | Click into any text field (chat, email, docs, coding agent, terminal) and press your global shortcut. The non-focus-stealing notch drops down from the top of your screen. |
| **02** | **Mouth or softly whisper** | Face your webcam and speak silently or with a faint whisper. MediaPipe tracks your lips + jaw and Silent Whisper 2 streams live drafts locally on CPU. |
| **03** | **Watch words appear** | Text flows straight into your focused window. Brief pauses finalize with **Hybrid CTC + 6-Layer Attention + Faint Whisper Boost + SmolLM2-360M**; press the shortcut again to finish. |

---

## Download & Install (Windows)

### Option 1: Windows Installer (Recommended)

1. Download **`Silent.Whisper_2.0.0_x64-setup.exe`** from [**GitHub Releases (`v2.0.0`)**](https://github.com/AliSharjeell/SilentWhisper/releases/latest).
2. Run the installer and launch **Silent Whisper** from your Start Menu.
3. On first launch, click **Install & Download Models** in the 3-step onboarding screen — Silent Whisper automatically installs `uv` (if missing), sets up an isolated Python 3.12 + ONNX runtime in AppData, and pulls the SHA-256 verified Silent Whisper 2 models (~708 MB) with 6-stream parallel acceleration from [HuggingFace (`alisharjeell/silent-whisper-v2`)](https://huggingface.co/alisharjeell/silent-whisper-v2). Zero manual terminal setup required.
4. Future updates arrive automatically via the built-in **GitHub Releases auto-updater** (checks every 2 hours + manual **Check for updates** in Settings).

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

---

## Architecture

Silent Whisper 2 pairs a native **Tauri (Rust + React)** desktop shell with a warm **Python + ONNX Runtime** multimodal decoder communicating over a private local JSON pipe.

```mermaid
flowchart LR
    A["Laptop Webcam (25 FPS)"] --> B["MediaPipe Lip + Jaw Mesh"]
    B --> C["88x88 Stabilized Crop + CLAHE"]
    C --> D["Jaw+Lip Motion Endpointing"]
    D --> E["SW 2 Conformer Encoder + CTC (INT8 ONNX)"]
    E --> F["6-Layer Attention + Watanabe CTC Prefix"]
    M["Optional Local Mic (In-Memory Ring)"] --> W["180 Hz HPF + Fricative DSP"]
    W --> FA["39M Faint-Whisper-Tiny (INT8 ONNX)"]
    F --> AV["SmolLM2-360M Confidence-Calibrated AV Fusion"]
    FA --> AV
    AV --> G["Floating Top Notch + Focused Windows App (UIA)"]
```

- **Visual Backbone (`sw2_encoder_ctc.int8.onnx` + `sw2_decoder_attn.int8.onnx`):** Fine-tuned 12-layer Conformer encoder + 6-layer Transformer Attention decoder with Watanabe in-beam CTC prefix scoring, CTC silence gate, and CTC-capped length normalization (`per_channel=True` INT8 with FP32 output heads).
- **Faint Whisper Boost (`sw2_faint_whisper_encoder/decoder.int8.onnx`):** Fine-tuned 39M `whisper-tiny.en` trained on real laptop-mic whispers (`Hebrish/Whispered-Sentences`, `ylacombe/expresso`, and real laptop-mic calibration clips) with pure-NumPy 180 Hz HPF + 1.5–6.5 kHz fricative boost, repetition-loop breaker, and SmolLM2-guided confidence fusion. **ON by default**; toggle OFF in the sidebar anytime for pure camera-only mode.
- **Language Rescoring (`smollm2_360m_int8.onnx`):** Local 360M INT8 language model conditioned on rolling context plus a 131,290-word spoken-English, coding-agent, and gaming lexicon (`lipreader/spoken-en.npz`).

---

## Roadmap

**Silent Whisper 2.0.0 is available for Windows.** The next two releases are in planning. Their performance targets are goals for testing.

| Version | Status | What changes for you |
| --- | --- | --- |
| [Silent Whisper 2](https://github.com/AliSharjeell/SilentWhisper/releases/tag/v2.0.0) | Released | Live drafts, lip and jaw tracking, optional Faint Whisper Boost and custom vocabulary |
| [Silent Whisper 2.1](docs/silent-whisper-2.1.md) | Planned | Keep dictating through long sentences, reduce repeated or missing words at pauses and keep the webcam responsive while earlier words are checked |
| [Silent Whisper 3](docs/silent-whisper-3.md) | Proposed | Train for genuine silent mouthing and faint whispers, combine camera and microphone evidence over time and learn from corrections you choose to save |
| Silent Whisper 4 | Exploring | Hardware acceleration, additional desktop platforms and hands-free editing commands |

### [Silent Whisper 2.1 — Reliable long-form dictation](docs/silent-whisper-2.1.md)

The first priority is the live experience with the models you already have. During uninterrupted speech, v2 can skip its stronger final pass when it splits a long recording into smaller windows. The plan covers synchronized capture, overlap handling, safer text revisions and [tests for continuous dictation](docs/silent-whisper-2.1.md#verification).

### [Silent Whisper 3 — Learning from lips and faint whispers](docs/silent-whisper-3.md)

The next model will be evaluated on unseen speakers, spontaneous paragraphs, noisy rooms and technical vocabulary. The proposed design keeps a complete camera-only path. With Boost enabled, it can use different evidence for different parts of a phrase. The [evaluation plan](docs/silent-whisper-3.md#evaluation) measures mistakes, response time and how long it takes to finish editing a message.

---

## Privacy

- **100% local on CPU:** After the one-time SHA-256 verified model pull from HuggingFace, all lip reading, faint-whisper audio DSP, and LLM rescoring run offline on your PC.
- **Nothing recorded or uploaded:** Camera frames and (when Faint Whisper Boost is on) the in-memory 16 kHz audio ring buffer are never written to disk or sent anywhere.
- **Instant camera-only toggle:** Flip **Faint Whisper Boost** off in the sidebar anytime and Silent Whisper never opens your microphone.

---

## CLI, Internal SFT Lab & Development

```powershell
# Launch the built-in Internal SFT & Calibration Lab (multi-take webcam + landmarks + WER diagnostics)
uv run python -m lipreader.lab --port 8765 --pack 2 --faint-whisper

# Transcribe a short video clip
uv run python -m lipreader read clip.mp4

# Stream JSON draft/final events from webcam or video
uv run python -m lipreader stream
uv run python -m lipreader stream --video clip.mp4

# Run tests and linters
uv run pytest -q
uv run ruff check .
cargo test --manifest-path src-tauri/Cargo.toml
```

---

## Credits

- **Website & Interactive Demo:** [kespora.co](https://kespora.co)
- **Model Hub:** [alisharjeell/silent-whisper-v2](https://huggingface.co/alisharjeell/silent-whisper-v2) on HuggingFace (v1 archive: [alisharjeell/silent-whisper-v1](https://huggingface.co/alisharjeell/silent-whisper-v1)).
- **Visual Speech Backbone:** [Auto-AVSR](https://github.com/mpc001/auto_avsr) (Ma et al., research / non-commercial weights), fine-tuned with real silent-webcam corpora (`StormHacks`, `Confusable-100`, `Heard`, and `LRS3`).
- **Faint Whisper Boost:** Inspired by Hirotaka Hiraki, [*SilentWhisper* (CHI EA '25)](https://dl.acm.org/doi/10.1145/3706599.3721185); fine-tuned from `openai/whisper-tiny.en` on `Hebrish/Whispered-Sentences` and `ylacombe/expresso`.
- **Face Landmarks:** [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe).
- **Language Rescoring:** [SmolLM2-360M](https://huggingface.co/onnx-community/SmolLM2-360M-ONNX), [CMUdict](https://github.com/cmusphinx/cmudict), and [Claire Dialogue English 0.1](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-0.1).
- **Desktop & Runtime:** [Tauri](https://tauri.app/), [Glisse](https://github.com/0kzh/glisse), and [ONNX Runtime](https://onnxruntime.ai/).
- **Demo Video Excerpts:** [Wikitongues — James speaking West Riding Yorkshire English](https://commons.wikimedia.org/wiki/File:James_speaking_West_Riding_Yorkshire_English.webm) (CC0 1.0) & [Wikitongues — Sam speaking English](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Sam_speaking_English.webm) (CC BY-SA 4.0).
