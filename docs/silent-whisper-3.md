# Silent Whisper 3 — Learning from lips and faint whispers

[Roadmap](../README.md#roadmap) · [Architecture](#architecture) · [Data](#data) · [Training](#training) · [Personalization](#personalization) · [Evaluation](#evaluation) · [Delivery](#delivery)

**Status** — Proposed research and release plan. Silent Whisper 2.0.0 is the shipped baseline. Start model experiments once the [2.1 replay and timing work](silent-whisper-2.1.md#implementation) is available. Freeze a verified 2.1 configuration before the final comparison.

**Goal** — Make a quietly dictated message faster to finish, including corrections. The hardest case is a spontaneous paragraph with pauses, names, numbers and technical terms. A fluent sentence that changes “do not deploy” to “deploy” is a failure even if almost every word is correct.

## What changes in 3

| Area | Starting point | Proposed change |
| --- | --- | --- |
| Long speech | 2.1 joins bounded windows and protects text already typed | Carry a bounded history of encoder states across chunks and refine only the unresolved tail |
| Silent use | Visual encoder plus CTC and attention | Train on real mouthing, retain an independent camera-only decoder and test a phoneme prediction task |
| Faint whispers | Choose between visual and audio transcripts | Learn when each input is reliable at a particular time |
| Vocabulary | User entries and previous text | Bias decoding toward supported terms, learn from explicit corrections and preserve exact spelling |
| Formatting | Basic capitalization | Add conservative punctuation and reversible corrections after recognition |
| Hardware | Windows CPU with local ONNX inference | Keep CPU as the release baseline and profile each component before considering accelerators |

## Architecture

### Proposed inference path

```mermaid
flowchart TD
    Cam["Webcam at native rate"] --> Crop["Timestamped mouth crops at 25 Hz"]
    Crop --> V["Streaming visual Conformer"]
    V --> C["Camera-only CTC and attention"]
    Mic["Optional microphone at 16 kHz"] --> A["Whisper speech encoder"]
    V --> F["Time alignment and learned reliability weights"]
    A --> F
    F --> AV["Audiovisual decoder"]
    C --> S["Select supported words and align time spans"]
    AV --> S
    Terms["Local vocabulary and committed text"] --> S
    S --> D["Replaceable draft"]
    D --> R["Optional final rescoring and punctuation"]
    R --> Out["Stable prefix and revised tail"]
    Out --> UI["Notch and verified editor target"]
```

The camera-only path must work with the audio models absent. With Boost off, skip microphone initialization, audio inference and fusion. With Boost enabled, use lip movement, audio quality and timing agreement to decide which signals to trust. If tracking fails, finish the supported tail and pause. Background speech alone must never start dictation.

### Streaming contract

1. **Input.** Reuse [2.1 capture and window timing](silent-whisper-2.1.md#implementation). A chunk carries session ID, monotonic start time, frame indices, valid-frame mask, optional audio sample range and audio validity. Reject stale session IDs before inference and again before writing.
2. **Visual encoder.** Start from the existing 88 × 88 grayscale mouth crop. Train a Conformer with chunked attention, causal convolutions and cached left context. Start with eight new frames per step, or 320 ms. Compare 0, 8 and 16 frames of future context while holding the chunk size fixed.
3. **Acoustic encoder.** Compare the current [faint-whisper model](../lipreader/faint_whisper.py) with a stronger whisper-trained candidate using identical microphone clips. Measure whispered speech, fans, keyboard noise, bystanders and near-silence. Require time-indexed features for fusion. A sentence score alone cannot locate a disputed word.
4. **Alignment and fusion.** Project both streams onto a common timeline and mask gaps before combining them. Compare a small reliability gate with local cross-attention. Include timing offsets during training. Examine confidence under missing audio, occlusion and unrelated speech. Fall back to vision when alignment is unreliable.
5. **Draft and final.** Emit timestamped CTC drafts as evidence arrives. At a pause, rescore alternatives using attention and recent committed text. Retain the unmodified CTC candidate. Limit changes to the unresolved tail. Avoid a second language-model pass when the candidates already agree.
6. **State lifetime.** Bound cached history by time, then profile memory over long sessions. Reset acoustic and visual state on device changes, discontinuities and session end. Carry over only explicitly allowed vocabulary and committed context. Test incremental output against offline execution with the same lookahead and masks.

Measure latency from the user’s action through the actual field update. Lookahead, batching, endpoint detection, compute and editor acknowledgement all consume that budget. Future frames cannot be counted as free compute.

### Which model should ship?

Keep a compact streaming student as the main candidate. Treat **500 million to 1 billion parameters** as an exploratory budget for the combined inference models. Count the visual, acoustic and language components separately. Prefer a smaller candidate if it matches quality while reducing memory, startup or correction time.

| Candidate | Question | Decision |
| --- | --- | --- |
| Hybrid streaming model | Can cached CTC and attention preserve accuracy on long speech? | Establish this baseline first |
| Auxiliary phoneme head | Do extra pronunciation targets improve confusing sounds and unseen names? | Retain only if they improve the relevant test slices |
| Visual-to-language-model decoder | Can continuous visual features or phoneme sequences improve genuine silent use? | Compare against hybrid decoding at the same latency and memory budget |
| Full-context teacher | Can a larger offline model teach the streaming candidate better alignments? | Use offline and measure the student independently |

The [earlier visual-to-LLM prototype](../training/kaggle/sw2_vsr_llm_train/sw2_vsr_llm_train.py) is a starting point for the experiment. Require a complete evaluation, including silence and meaning-changing errors, before replacing the hybrid path.

## Data

### Collect the failures the product actually sees

The previous personal coding set contributed 13 training takes across four prompts. Its four validation takes repeat a fifth prompt. The [visual trainer](../training/kaggle/sw2_personal_visual_sft/train_personal_visual.py) repeated each long training example 20 times. Repetition changes training weight but adds no new speakers or wording.

| Source | Purpose | Required distinctions |
| --- | --- | --- |
| Genuine silent mouthing | Learn articulation without voice | Separate relaxed, subtle and exaggerated movements. Include natural pauses. |
| Paired webcam and whispered audio | Train synchronization, fusion and fallback | Record faint through ordinary whisper, laptop distance, room noise and camera angle. Retain the camera-only version of the same take for comparisons. |
| Voiced video with usable speech and captions | Pretrain visual features and alignment | Identify the visible speaker, reject off-screen narration and mark automatic labels. Muting a voiced clip does not make it genuine mouthing. |
| Spontaneous tasks | Evaluate useful text | Dictate email, chat, bug reports, code changes, names, dates, numbers and corrections. Include 10–60 second turns. |
| Negative controls | Suppress insertions | Rest, smiles, chewing, typing, another speaker, no face, a moving camera and a muted microphone |

Begin with a pilot that covers every row. Inspect tracking, label quality, speaker coverage and usable hours before scaling collection. The original **50,000–100,000 clip** proposal is a data acquisition target to evaluate. Track unique speakers, prompt families, hours, conditions, duration distribution and rejection rate alongside clip count.

### Data contract and splits

- [ ] Use a versioned manifest with opaque recording, speaker, session, source and prompt-family IDs. Record mode, language, duration, device category, angle, light, noise, frame times, audio offsets, crop version, label provenance, consent or permitted use, split and content hash.
- [ ] Keep verbatim transcripts separate from normalized scoring labels and desired formatted output. Flag unintelligible spans. Manually review technical terms, negations and a sample of every automatic-label source.
- [ ] Deduplicate before splitting. Keep all crops, audio, re-encodes, repeated takes and augmented versions of a recording together. Reserve new speakers, sessions and prompt families for the generalization test. Exclude conflicting examples from training and audit overlap by source, speaker and normalized text.
- [ ] Create separate training, development, confidence-calibration and locked release sets. Choose checkpoints on development data, fit confidence thresholds on calibration data and open the locked set only after freezing the candidate. A test used to tune a model becomes development data for future comparisons.
- [ ] Evaluate personalization separately. Train on earlier sessions of one consenting speaker, test on later sessions with new wording and compare with the unadapted model on exactly the same takes.
- [ ] Keep raw recordings, transcripts, checkpoints and identifiable metadata outside Git. Ordinary dictation contributes no training data. Make lab capture, local adaptation and any external data contribution separate explicit choices. Record source usage restrictions and exclude material without suitable permissions.

**Data exit test** — Publish aggregate split counts, coverage gaps and deduplication checks. Reject a release evaluation with shared recordings or untracked provenance. Keep a fixed development replay set for everyday debugging.
