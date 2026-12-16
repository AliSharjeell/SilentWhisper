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

**Silent Whisper 1** used a frozen visual model and ranked possible phrases. **Silent Whisper 2** fine-tunes the visual model, checks whole phrases with a second decoder and adds optional help from a faint whisper.

Word error rate (WER) counts words inserted, deleted or substituted per 100 reference words. Lower is better. These are historical release measurements. A prepared talk and a silent webcam recording are different tasks.

```mermaid
xychart-beta
    title "Word error rate by recording set"
    x-axis ["TED dev v1", "TED dev v2", "TED test v1", "TED test v2", "Silent v1", "Silent v2"]
    y-axis "Word error rate (%)" 0 --> 60
    bar [19.28, 11.23, 29.45, 27.19, 54.49, 44.94]
```

| Recording set | Silent Whisper 1 | Silent Whisper 2 | How to read it |
| --- | ---: | ---: | --- |
| TED validation, 1,059 clips | 19.28% | 11.23% | Development results on visible, voiced speech |
| TED test, 561 clips | 29.45% | 27.19% | 176 vs 233 exact transcripts in the respective evaluations |
| Silent webcam, 80 clips from speaker `p3` | 54.49% | 44.94% | 7 vs 21 exact transcripts from one speaker |

The TED evaluations used different scoring pipelines. The [v1 measurement notes](MEASUREMENTS.md) describe the original evaluation, and the [v2 training script](training/kaggle/sw2_personal_visual_sft/train_personal_visual.py) used a TED test threshold when selecting checkpoints. Treat these as development evidence. They cannot predict your everyday dictation accuracy.

### Additional Silent Whisper 2 results

| Evaluation | Reported result | Scope |
| --- | ---: | --- |
| Personal laptop recordings, camera only | 39.30% WER | 69 validation takes, including both silent and whispered articulation with audio excluded |
| Faint Whisper Boost | 25.74% WER | 21 of 41 whispered validation takes were exact |
| Noisy whisper audio at −22 dB | 41.15% WER | The original `tiny.en` audio model scored 66.92% in this test |
| Resting without speaking | 0 false transcripts | 11 short silence clips |

Boost first appeared in v2. The personal results above come from an earlier evaluation with different input groups. For a comparison on the **same recordings**, see the [73-take diagnostic replay](docs/silent-whisper-2.1.md#evidence), including a long coding prompt that remained difficult even with Boost.

---

## How It Works

**From lips to text.** Face your webcam and mouth the words you want to type. The floating notch shows a draft while Silent Whisper updates the focused text field. Faint Whisper Boost is on by default. Turn it off before starting a session to use the camera alone.

<div align="center">
  <a href="https://kespora.co/#how-it-works">
    <img src="docs/walkthrough.gif" alt="Silent Whisper 3-step walkthrough: press Ctrl + Space, mouth your words, and watch live text flow into any focused app" width="860" />
  </a>
</div>

| Step | Action | What Happens |
| :---: | --- | --- |
| **01** | **Press `Ctrl + Space`** | Click into any text field (chat, email, docs, coding agent, terminal) and press your global shortcut. The non-focus-stealing notch drops down from the top of your screen. |
| **02** | **Mouth or softly whisper** | Face your webcam and speak silently or with a faint whisper. MediaPipe tracks your lips + jaw and Silent Whisper 2 streams live drafts locally on CPU. |
| **03** | **Watch words appear** | Drafts can change as the model sees more of the phrase. Pause to finish a phrase or press the shortcut again to finish the paragraph. |

**Tip for v2.0.0** — For long messages, pause briefly between phrases. During continuous speech the app can fall back to its first-pass prediction when a window fills. The [2.1 plan](docs/silent-whisper-2.1.md#implementation) addresses this behavior.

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

The Windows app uses Tauri, Rust and React. A local Python process runs the recognition models with ONNX Runtime and sends drafts and final text to the desktop app.

```mermaid
flowchart TD
    A["Webcam sampled at 25 Hz"] --> B["MediaPipe lip and jaw tracking"]
    B --> C["88 x 88 mouth crops and motion detection"]
    C --> D["Conformer encoder and CTC"]
    D --> E["Live draft or overlap fallback"]
    D --> F["Full phrase with six-layer attention and English scoring"]
    M["Optional local microphone"] --> W["Whisper audio processing and tiny.en"]
    F --> AV["Choose a supported transcript"]
    W --> AV
    E --> G["Notch and focused text field"]
    AV --> G
```

- **Camera.** Lip and jaw movement helps detect when a phrase starts and ends. The fine-tuned visual encoder predicts words from the sequence of mouth crops. A fast decoder called CTC supplies the first pass.
- **Final pass.** For complete, untrimmed phrases, a six-layer attention decoder compares several possible readings. SmolLM2-360M scores alternatives using recent text. The [streaming code](lipreader/stream.py) uses timestamped first-pass words at overlap boundaries.
- **Faint Whisper Boost.** A 39M-parameter whisper model processes microphone audio locally. When it has enough evidence, v2 chooses between complete audio and visual transcripts. The [v3 proposal](docs/silent-whisper-3.md#architecture) explores combining evidence within a phrase.
- **Typing.** The [desktop bridge](lipreader/bridge.py) sends revisions to the notch and, in live mode, to the focused editor. Use test mode to try recognition without typing into another application.

### Model files in v2.0.0

The [asset manifest](lipreader/assets.py) pins the file sizes and SHA-256 checksums. The installer downloads the INT8 models and their tokenizers.

| Component | ONNX files | Role |
| --- | --- | --- |
| Visual recognition | `sw2_encoder_ctc.int8.onnx`, `sw2_decoder_attn.int8.onnx` | A 12-layer Conformer and six-layer attention decoder combine visual evidence with CTC prefix scores. |
| Faint Whisper Boost | `sw2_faint_whisper_encoder.int8.onnx`, `sw2_faint_whisper_decoder.int8.onnx` | A fine-tuned `whisper-tiny.en` processes [filtered 16 kHz audio](lipreader/faint_whisper.py) when Boost is enabled. |
| English scoring | `smollm2_360m_int8.onnx` | [SmolLM2](lipreader/language.py) scores alternatives in context. The [word ranker](lipreader/ranking.py) also uses a local English lexicon. |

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

- **Local inference.** Once the models are installed, recognition runs offline on your computer. Model downloads and app update checks use the network.
- **Ordinary dictation.** Camera frames and optional microphone audio are processed in memory. Disable Faint Whisper Boost before starting a session to keep the microphone closed.
- **Training and calibration.** The [SFT Lab](lipreader/lab.py) saves intentional recordings locally, including mouth crops, landmarks, transcripts and optional audio. Keep those files private. The lab runs separately from normal dictation.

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
