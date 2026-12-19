<div align="center">

<a href="https://kespora.co">
  <img src="docs/logo.png" alt="Kespora Silent Whisper logo" width="92" />
</a>

# Kespora Silent Whisper 3.5

### Speak silently. *Type anywhere.*

**Mouth words to your webcam &amp; dictate without speaking to type in any Windows app. Caption a local video, a screen or a window. Recognition runs locally on your CPU.**

<p>
  <a href="https://kespora.co"><b>Website</b></a> &nbsp;·&nbsp;
  <a href="https://huggingface.co/alisharjeell/SilentWhisper3.5"><b>Hugging Face (3.5)</b></a> &nbsp;·&nbsp;
  <a href="https://github.com/AliSharjeell/SilentWhisper/releases/latest"><b>Windows Installer (v3.5.0)</b></a> &nbsp;·&nbsp;
  <a href="#progress-across-generations"><b>SW 1 → SW 3.5 Benchmarks</b></a> &nbsp;·&nbsp;
  <a href="#architecture-evolution"><b>Architecture</b></a> &nbsp;·&nbsp;
  <a href="#roadmap"><b>Roadmap</b></a>
</p>

<sub>Choose 3.5 or 3 Flash on first launch. Open the sidebar model menu to switch among 3.5, 3 Pro, 3 Flash, 2 and 1.</sub>

<br />

<a href="https://kespora.co/#demo">
  <img src="docs/demo.gif" alt="Kespora Silent Whisper live desktop app UI showing translucent sidebar, floating top notch, real-time lip tracking, and streaming dictation across Light and Dark modes" width="860" />
</a>

<sub>Live app UI &amp; dictation preview from <a href="https://kespora.co"><b>kespora.co</b></a> — translucent sidebar with in-app model manager, floating top notch, live lip &amp; jaw tracking, streaming transcript, and Light / Dark themes.</sub>

</div>

---

## What's new in 3.5

**Video** reads lip movements from a local video, a display or a selected window. Pick a file and press play, or choose a screen or window and start capture. Keep one face clearly visible. Stop to review and copy the transcript. Video mode does not transcribe the soundtrack or use the microphone. Codec support depends on the Windows player and OpenCV. Use footage you have permission to process.

**Grid1** pairs an adapted visual Conformer with its matching attention decoder and reuses 3 Pro's optional whisper model. The English scorer accounts for candidate length. The experimental mixed ranker and long-form second pass remain research features.

| Development replay | 3 Pro errors | 3.5 errors | 3.5 word error rate |
|---|---:|---:|---:|
| Silent, 58 personal takes | 274 / 400 | 233 / 400 | 58.25% |
| Silent, 57 takes from another speaker | 212 / 410 | 164 / 410 | 40.00% |
| Short whispers with Boost, 41 takes | 10 / 237 | 9 / 237 | 3.80% |
| Long whispers with Boost, four repeats | 45 / 112 | 45 / 112 | 40.18% |

Lower is better. These are offline development replays with the same standard scoring policy. The first speaker supplied calibration data. The last row repeats one prompt. Results do not establish accuracy for new speakers or live Video capture. Check names, numbers and negations before sending.


<a id="progress-across-generations"></a>
## Progress Across Generations (SW 1 → SW 2 → SW 2.1 → SW 3)

The following historical tables use a separate Windows benchmark. Compare models within each panel only.

```mermaid
xychart-beta
    title "Error rate drop across Silent Whisper generations (lower is better)"
    x-axis ["Faint SW2.1", "Faint 3 Flash", "Faint 3 Pro", "Coding SW2.1", "Coding 3 Pro", "Noisy SW2", "Noisy 3 Pro", "Bystander SW2.1", "Bystander 3 Pro"]
    y-axis "Word Error Rate (%)" 0 --> 80
    bar [18.57, 9.28, 4.22, 66.96, 40.18, 41.15, 23.68, 73.28, 31.03]
```

### Complete Benchmark History (SW 1 → SW 2 → SW 2.1 → SW 3 Flash → SW 3 Pro)

| Benchmark | SW 1 | SW 2 / SW 2.1 | **SW 3 Flash** *(Fast `<1s`)* | **SW 3 Pro** | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| **Unseen Faint-Whisper Boost** *(41 clips · 237w)* | N/A | `18.57%` *(44/237 · 24 exact)* | **`9.28%`** *(22/237 · 32 exact)* | **`4.22%`** *(10/237 · **36/41 exact**)* | **4.4× fewer word errors** than SW 2.1 on strictly unseen prompts |
| **Unseen Long 2-Line Coding Boost** *(4 clips · 112w)* | N/A | `66.96%` *(75/112)* | `72.32%` *(81/112)* | **`40.18%`** *(45/112)* | Multi-sentence coding-agent prompts, strictly unseen |
| **Unseen Cross-Speaker `-22 dB / 4 dB SNR`** *(Hebrish)* | N/A | `41.15%` *(SW 2)* / `66.72%` stock | `34.37%` | **`23.68%`** | Unseen speakers in heavy background noise |
| **Bystander Robustness** *(20 clips · unrelated voice)* | N/A | `73.28%` *(unguarded)* | Guarded (8-class viseme) | **`31.03%`** *(**18/20** blocked)* | Blocks someone else's voice from overriding your lips |
| **Unseen Silent Speaker `p3`** *(80 clips · 535w · camera only)* | `54.49%` | `46.36%` *(248/535)* | **`46.17%`** *(247/535)* | **`46.17%`** *(247/535)* | Strictly unseen silent webcam speaker, mic completely off |
| **Unseen Silent Personal** *(28 clips · 165w · camera only)* | — | `38.79%` *(64/165)* | **`38.79%`** *(64/165)* | **`38.79%`** *(64/165)* | Zero regression on pure silent camera-only dictation |
| **Visual CTC on Unseen `fw41`** *(237w · camera only)* | — | `52.74%` *(125/237)* | **`50.21%`** *(119/237)* | **`50.21%`** *(119/237)* | Stage 1B visual backbone alone, audio stripped |
| **Long Overlap Cuts** *(9 seen `>160f` clips · 253w · camera only)* | — | `66.80%` CTC / `74.31%` hyb | **`45.45%`** *(115/253 hyb)* | **`45.45%`** *(115/253 hyb)* | Diagnostic on seen long takes; SW 2.1 hybrid regressed here, SW 3 cuts errors sharply |
| **Long-Clip `50362` Control-Token Bug** *(17 clips)* | N/A | `13 / 17` | **`0 / 17`** | **`0 / 17`** | Eliminated via exact fixed-prefix training/inference parity |
| **Standalone Silence Hallucinations** *(11 clips)* | `0 / 11` | `5 / 11` | **`0 / 11`** | **`0 / 11`** | Zero phantom sentences while resting silently |
| **End-to-End Boost CPU Latency (p50)** | — | `~850 ms` | **`763 ms`** *(`1.00s` p95)* | `1,714 ms` *(`1.30s` audio)* | Parallel visual + KV-cached Whisper execution on CPU |

### Historical Voiced TED / LRS3 Reference Splits

| Recording set | Silent Whisper 1 | Silent Whisper 2 | Silent Whisper 3 *(Stage 1B Visual)* | Notes |
| --- | ---: | ---: | ---: | --- |
| TED / LRS3 Validation *(1,059 clips)* | `19.28%` | `11.23%` | — | Historical v1 vs v2 development milestone ([v1 measurement notes](MEASUREMENTS.md)) |
| TED / LRS3 Test *(561 clips · 4,207w)* | `29.45%` | `27.19%` *(v2)* / `27.43%` *(v2.1)* | `27.98%` | Voiced broadcast talks — tracked as a non-regression anchor while optimizing for silent/whispered webcam dictation |

> **Honest Engineering Note on Split Scope & Milestone C (Neural AV Fusion):**
> - Every headline number above (`fw41`, `coding_4`, `Hebrish -22 dB`, `bystander_20`, `p3_80`, `silent_28`) is evaluated on **strictly unseen utterances**. The 9 `>160f` long-overlap clips come from the training set and are reported explicitly as a streaming-overlap diagnostic (on the 4 strictly unseen coding takes, Stage 1B visual-only also improved from `79.46%` → `71.43%`).
> - We also trained and verified a **11.1 MB INT8 neural Time-Aligned AV Fusion** module (`lipreader/av_fusion.py`) that cut locked 561-clip LRS3 noisy AV (`-22 dB / 4 dB SNR`) from `27.45%` → **`14.55%` WER** with `0.0` camera-only regression. However, local laptop testing exposed partial-dropout (`46.4%` vs `40.9%`) and bystander (`94.0%` vs `31.0%`) regressions, so it is kept opt-in and held back from default shipping in favor of our verified `< 0.2 ms` **8-class viseme-agreement bystander guard**.

---

## How It Works

**From lips to text.** Face your webcam and mouth English words silently (or whisper softly). The floating top notch shows live drafts while Silent Whisper streams text directly into whatever app you focused. Turn off **Faint Whisper Boost** anytime to run pure camera-only dictation with the microphone completely closed.

<div align="center">
  <a href="https://kespora.co/#how-it-works">
    <img src="docs/walkthrough.gif" alt="Silent Whisper 3-step walkthrough: press Ctrl + Space, mouth your words, and watch live text flow into any focused app" width="860" />
  </a>
</div>

| Step | Action | What Happens |
| :---: | --- | --- |
| **01** | **Press `Ctrl + Space`** | Click into any text field (chat, email, docs, coding agent, terminal) and press your global shortcut. The non-focus-stealing notch drops down from the top of your screen. |
| **02** | **Mouth or softly whisper** | Face your webcam and speak silently or with a faint whisper. MediaPipe tracks your lips + jaw while Silent Whisper 3.5 runs visual and KV-cached acoustic decoding in parallel on CPU. |
| **03** | **Watch words appear** | Live drafts refine as you finish each phrase. Pause naturally or press the shortcut again to finalize your paragraph. |

### Built-In Model Selector & Storage Manager

- **First run.** Choose 3.5 for the new lip reader or 3 Flash for a smaller download.
- **Upgrading.** Your existing choice stays selected. Open the model menu at the bottom of the sidebar and select **Silent Whisper 3.5**. Switching from a complete 3 Pro installation downloads only the two new visual graphs (421 MB).
- **Incremental downloads &amp; safe deletion:** Switching between **3 Pro** and **3 Flash** only downloads the incremental acoustic model (`~170 MB` or `~447 MB`) because Stage 1B visual weights and SmolLM2-360M are shared. Clicking the trash icon on any installed non-active model safely deletes **only files unique to that model**, preserving shared weights for your active model.

---

<a id="architecture-evolution"></a>
## Architecture Evolution

### How Each Generation Improved

| Generation | Visual Backbone | Faint-Whisper Acoustic Model | Streaming, Fusion &amp; Safety |
| --- | --- | --- | --- |
| **Silent Whisper 1** ([HF v1](https://huggingface.co/alisharjeell/SilentWhisper1)) | Frozen Auto-AVSR 12-layer Conformer CTC (`lipread_ctc.int8.onnx`) + SmolLM2-360M candidate ranker | None *(camera-only)* | Fixed-window CTC beam shortlist rescored by SmolLM2-360M |
| **Silent Whisper 2** ([HF v2](https://huggingface.co/alisharjeell/SilentWhisper2)) | LoRA fine-tuned 12-layer Conformer + 6-layer Attention Decoder (`sw2_encoder_ctc` + `sw2_decoder_attn`) | Fine-tuned `whisper-tiny.en` (39M, non-KV ONNX) with whisper-band DSP (`180 Hz` HP + `1.5–6.5 kHz` fricative shelf) | Lip + jaw endpointing, joint CTC + Attention beam search, utterance-level audio/visual selection |
| **Silent Whisper 2.1** ([Plan](docs/silent-whisper-2.1.md)) | Same SW 2 INT8 weights *(frozen control baseline)* | Same SW 2 `tiny.en` moved off the capture thread onto a warm worker pool | Unified monotonic 25 Hz `UniformSampler`, continuous windowed-sinc `StreamingResampler`, monotonic CTC overlap alignment, fair raw-CTC scoring, immutable paragraph history &amp; session cancellation |
| **Silent Whisper 3 Flash** *(Fast `<1s`)* ([HF v3](https://huggingface.co/alisharjeell/SilentWhisper3)) | **Stage 1B Unified Visual Conformer + 6-layer Attention** trained cleanly from base Auto-AVSR with synchronized 2× T4 DDP, **2-phase warmed 41-class ARPAbet Phoneme CTC**, and **same-speaker long-form stitching** (`0.00%` FP32→INT8 drift) | **Fixed-Prefix KV-Cached `whisper-base.en` (74M INT8 ONNX)** (`encoder` + `decoder_init` + `decoder_step`) trained with exact `[50257, 50362]` label-shift parity + silence/fan negative controls | Parallel visual + Whisper CPU threads (`763 ms` p50 / `1.00s` p95), `< 0.2 ms` **8-class viseme-agreement bystander guard**, automatic SW 3 hybrid overlap alignment |
| **Silent Whisper 3 Pro** ([HF v3](https://huggingface.co/alisharjeell/SilentWhisper3)) | Same **Stage 1B Unified Visual Conformer + 6-layer Attention** *(shared with 3 Flash)* | **Fixed-Prefix KV-Cached `whisper-small.en` (244M INT8 ONNX)** (`encoder` + `decoder_init` + `decoder_step`) with exact prefix parity + silence/fan negatives (`0.00%` FP32→INT8 drift) | Same parallel execution, **8-class viseme-agreement bystander guard** (`18/20` unrelated speakers blocked), `0/17` control-token glitches, `0/11` silence hallucinations |
| **Silent Whisper 3.5** *(Recommended)* | Grid1 INT8 visual encoder with merged low-rank updates and Experiment 2 attention decoder | Shares the Pro `small.en` acoustic files | Length-aware English scores, visual-only video captions and optional webcam Boost |

### Silent Whisper 3 Runtime Pipeline

```mermaid
flowchart TD
    A["Webcam (Uniform 25 Hz Sampler)"] --> B["MediaPipe Lip & Jaw Tracker"]
    B --> C["88×88 Mouth Crops + Motion Endpointing"]
    C --> D["Stage 1B Conformer Encoder + CTC (INT8)"]
    D --> E["Live Drafts + Monotonic Hybrid Overlap"]
    D --> F["6-Layer Attention Decoder + SmolLM2-360M"]
    M["Optional Local Mic (16 kHz Windowed-Sinc)"] --> W["Whisper-Band DSP + KV-Cached SW 3 Pro / Flash (INT8)"]
    F --> G["8-Class Viseme-Agreement Bystander Guard (<0.2 ms)"]
    W --> G
    E --> H["Floating Notch + Focused Windows App"]
    G --> H
```

- **Why SW 3 fixed SW 2's biggest bugs:**
  1. **Zero `50362` long-clip corruption (`13/17 → 0/17`):** SW 2's Whisper fine-tuning let the decoder emit stray `<|notimestamps|>` control tokens on longer utterances. SW 3 trains and exports with strict fixed-prefix `[50257, 50362]` label-shift parity verified at `0.00%` FP32 → INT8 drift.
  2. **Zero silence hallucinations (`5/11 → 0/11`):** Hard-negative silence and room/fan noise samples during acoustic training plus strict silence gating eliminate phantom phrases when you pause or sit still.
  3. **True KV-cached ONNX decoding:** Splitting the decoder into `decoder_init` (prefill) + `decoder_step` (cached single-token step) unlocks **6× larger `small.en` (244M)** at interactive CPU latency and **sub-second `base.en` (74M)** at `763 ms` p50 when run in parallel with visual decoding.
  4. **8-class viseme bystander guard:** Before accepting a microphone whisper transcript, SW 3 compares the acoustic text's predicted mouth shapes (bilabial `P/B/M`, labiodental `F/V`, rounded `W/OO`, spread `EE`, open `AA`, etc.) against the camera's visual CTC hypothesis — rejecting `18/20` bystander interferences in `< 0.2 ms` with zero extra neural weights.
  5. **Clean Stage 1B visual backbone:** Trained from base Auto-AVSR with a 2-phase warmed 41-class ARPAbet phoneme auxiliary CTC head and same-speaker stitched long clips, allowing SW 3's hybrid decoder to improve long overlap windows instead of regressing.

### Selectable Model Catalog (`lipreader/assets.py`)

Every file's byte length and SHA-256 checksum is pinned in [`lipreader/assets.py`](lipreader/assets.py).

| Model ID | Display Name | Visual Weights | Acoustic Weights | Shared English LM | Total Size |
| --- | --- | --- | --- | --- | ---: |
| `sw35` *(default)* | **Silent Whisper 3.5** | Grid1 INT8 encoder and matched decoder (421 MB) | Shares 3 Pro small.en | SmolLM2-360M | **1,260 MB** |
| `sw3-pro` | **Silent Whisper 3 Pro** | `sw3_encoder_ctc` + `sw3_decoder_attn` (311 MB) | `sw3_small_en_{encoder,decoder_init,decoder_step}` (469 MB) | `smollm2_360m_int8` (367 MB) | **1.07 GB** *(1,151 MB)* |
| `sw3-flash` | **Silent Whisper 3 Flash** | `sw3_encoder_ctc` + `sw3_decoder_attn` (311 MB) | `sw3_base_en_{encoder,decoder_init,decoder_step}` (179 MB) | `smollm2_360m_int8` (367 MB) | **821 MB** *(861 MB)* |
| `sw2` | **Silent Whisper 2** | `sw2_encoder_ctc` + `sw2_decoder_attn` (311 MB) | `sw2_faint_whisper_{encoder,decoder}` (60 MB) | `smollm2_360m_int8` (367 MB) | **708 MB** *(742 MB)* |
| `sw1` | **Silent Whisper 1** | `lipread_ctc` (203 MB) | None *(camera-only)* | `smollm2_360m_int8` (367 MB) | **544 MB** *(570 MB)* |

---

## Download &amp; Install (Windows)

### Option 1: Windows Installer (Recommended)

**Updating from an older version?** If Update does nothing, quit Silent Whisper from the system tray and run the installer once in the existing folder. [Windows upgrade help](docs/windows-updates.md)

1. Download **`Silent.Whisper_3.5.0_x64-setup.exe`** from [**GitHub Releases (`v3.5.0`)**](https://github.com/AliSharjeell/SilentWhisper/releases/latest) (or visit [**kespora.co**](https://kespora.co)).
2. Run the installer and launch **Silent Whisper** from your Start Menu.
3. Choose **Silent Whisper 3.5** or **3 Flash** and click **Install**. The app sets up its own Python runtime and verifies the model files against SHA-256 hashes.
4. Future app updates arrive automatically via the built-in **GitHub Releases auto-updater** (checks every 2 hours + manual **Check for updates** in Settings).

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

## Roadmap

| Version | Status | What Changes for You |
| --- | --- | --- |
| [Silent Whisper 1](https://huggingface.co/alisharjeell/SilentWhisper1) | Archived *(in-app)* | Original camera-only Auto-AVSR CTC + SmolLM2-360M shortlist ranker |
| [Silent Whisper 2](https://github.com/AliSharjeell/SilentWhisper/releases/tag/v2.0.0) | Released *(in-app)* | LoRA visual Conformer + 6-layer attention decoder, lip+jaw endpointing, initial `tiny.en` Faint Whisper Boost |
| [Silent Whisper 2.1](docs/silent-whisper-2.1.md) | Integrated into SW 3 | Monotonic 25 Hz sampler, anti-aliased audio resampler, off-thread decode worker, monotonic overlap stitching &amp; safe cancellations |
| [Silent Whisper 3.5](https://huggingface.co/alisharjeell/SilentWhisper3.5) | **Current** | Grid1 lip reader, length-aware English scoring, 3 Pro Boost and Video workspace |
| [Silent Whisper 3](https://huggingface.co/alisharjeell/SilentWhisper3) | Pro &amp; Flash | Stage 1B phoneme-guided visual backbone, KV-cached `small.en` (4.22% WER) &amp; `base.en` (`763 ms` CPU), 8-class viseme bystander guard, in-app 4-model switcher &amp; storage manager |
| Silent Whisper 4 | Exploring | GPU/NPU acceleration (DirectML / CoreML), real-world multi-speaker neural AV fusion with partial-drop robustness, macOS &amp; Linux desktop builds, hands-free editing commands |

---

## Privacy

- **Local inference:** Once models are downloaded, recognition runs completely offline on your computer. Only model downloads and optional GitHub update checks use the network.
- **Ordinary dictation:** Camera frames and optional faint-whisper audio are processed in memory and never saved or uploaded. Disable **Faint Whisper Boost** before starting a session to keep the microphone completely closed.
- **Personal calibration:** The local [SFT Lab](lipreader/lab.py) stores intentional calibration recordings privately on your machine and runs separately from normal dictation.

---

## CLI, Internal SFT Lab &amp; Development

```powershell
# Launch the built-in Internal SFT & Calibration Lab (multi-take webcam + landmarks + WER diagnostics)
uv run python -m lipreader.lab --port 8765 --pack 2 --faint-whisper

# Transcribe a short video clip
uv run python -m lipreader read clip.mp4

# Stream JSON draft/final events from webcam or video
uv run python -m lipreader stream
uv run python -m lipreader stream --video clip.mp4

# Run tests, linters, and builds
uv run pytest -q
uv run ruff check lipreader/ tests/
npm run build
cargo test --manifest-path src-tauri/Cargo.toml
```

---

## Credits

- **Website &amp; Interactive Demo:** [kespora.co](https://kespora.co)
- **Model Hub:** [Silent Whisper 3 (`alisharjeell/SilentWhisper3`)](https://huggingface.co/alisharjeell/SilentWhisper3) · [Silent Whisper 2 (`alisharjeell/SilentWhisper2`)](https://huggingface.co/alisharjeell/SilentWhisper2) · [Silent Whisper 1 (`alisharjeell/SilentWhisper1`)](https://huggingface.co/alisharjeell/SilentWhisper1).
- **Visual Speech Backbone:** [Auto-AVSR](https://github.com/mpc001/auto_avsr) (Ma et al., research / non-commercial weights), fine-tuned with real silent-webcam corpora (`StormHacks`, `Confusable-100`, `Heard`) and `LRS3` with CMUdict ARPAbet phoneme guidance.
- **Faint Whisper Boost:** Inspired by Hirotaka Hiraki, [*SilentWhisper* (CHI EA '25)](https://dl.acm.org/doi/10.1145/3706599.3721185); fine-tuned from `openai/whisper-small.en` &amp; `openai/whisper-base.en` on `Hebrish/Whispered-Sentences`, `ylacombe/expresso`, and faint-degraded `openslr/librispeech_asr`.
- **Face Landmarks:** [MediaPipe Face Mesh](https://github.com/google-ai-edge/mediapipe).
- **Language Rescoring:** [SmolLM2-360M](https://huggingface.co/onnx-community/SmolLM2-360M-ONNX), [CMUdict](https://github.com/cmusphinx/cmudict), and [Claire Dialogue English 0.1](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-0.1).
- **Desktop &amp; Runtime:** [Tauri](https://tauri.app/), [Glisse](https://github.com/0kzh/glisse), and [ONNX Runtime](https://onnxruntime.ai/).
- **Demo Video Excerpts:** [Wikitongues — James speaking West Riding Yorkshire English](https://commons.wikimedia.org/wiki/File:James_speaking_West_Riding_Yorkshire_English.webm) (CC0 1.0) &amp; [Wikitongues — Sam speaking English](https://commons.wikimedia.org/wiki/File:WIKITONGUES-_Sam_speaking_English.webm) (CC BY-SA 4.0).
