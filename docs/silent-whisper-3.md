# Silent Whisper 3 — Learning from lips and faint whispers

[Roadmap](../README.md#roadmap) · [Priorities](#accuracy-priorities) · [Architecture](#architecture) · [Data](#data) · [Training](#training) · [Personalization](#personalization) · [Evaluation](#evaluation) · [Delivery](#delivery)

**Status** — Proposed research and release plan. Silent Whisper 2.0.0 is the shipped baseline. Start model experiments once the [2.1 replay and timing work](silent-whisper-2.1.md#implementation) is available. Freeze a verified 2.1 configuration before the final comparison.

**Goal** — Make a quietly dictated message faster to finish, including corrections. The hardest case is a spontaneous paragraph with pauses, names, numbers and technical terms. A fluent sentence that changes “do not deploy” to “deploy” is a failure even if almost every word is correct.

## Accuracy priorities

The [2.1 candidate replay](silent-whisper-2.1.md#which-errors-can-a-better-selector-fix) changes the order of work. On four takes of one long prompt, the best complete transcript in each existing list still totaled 71 edits over 112 words. On 14 of 28 silent takes, the list already contained a better answer. These are clues from one speaker. Repeat the analysis on new speakers before scaling any run.

| Priority | First experiment | What would change the plan |
| --- | --- | --- |
| 1. Remove avoidable errors | Verify the training labels, runtime inputs and exported model against the same examples. Compare live and human-marked boundaries. | If a timing or export fix explains the gap, establish a corrected baseline before training a larger model. |
| 2. Recover missing words | Train on genuinely mouthed, whispered and continuous turns. Compare visual, audio and fused candidates for the same time spans. | If even the best candidate misses a word, improve its input, alignment or generation. Measure phrase coverage before changing the language model. |
| 3. Choose better alternatives | Compare the 2.1 selector against a learned selector on identical candidate lists. | If correct options already exist, improve selection. Reject gains that require extra omissions or change critical terms. |
| 4. Reduce correction time | Test supported technical vocabulary, formatting and optional personal adapters independently. | Retain the simplest option that helps on a later session. |

### What changes in 3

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
    D --> UI["Notch and verified editor target"]
    D --> R["Optional final rescoring and punctuation"]
    R --> Out["Accept verified changes in unresolved tail"]
    Out --> UI
```

The camera-only path must work with the audio models absent. With Boost off, skip microphone initialization, audio inference and fusion. With Boost enabled, use lip movement, audio quality and timing agreement to decide which signals to trust. If tracking fails, finish the supported tail and pause. Background speech alone must never start dictation.

### Streaming contract

1. **Input.** Reuse [2.1 capture and window timing](silent-whisper-2.1.md#implementation). A chunk carries session ID, monotonic start time, frame indices, valid-frame mask, optional audio sample range and audio validity. Reject stale session IDs before inference and again before writing.
2. **Visual encoder.** Start from the existing 88 × 88 grayscale mouth crop. Train a Conformer with chunked attention, causal convolutions and cached left context. Start with eight new frames per step, or 320 ms. Compare 0, 8 and 16 frames of future context while holding the chunk size fixed.
3. **Acoustic encoder.** Compare the current [faint-whisper model](../lipreader/faint_whisper.py) with a stronger whisper-trained candidate using identical microphone clips. Measure whispered speech, fans, keyboard noise, bystanders and near-silence. Require time-indexed features for fusion. A sentence score alone cannot locate a disputed word.
4. **Alignment and fusion.** Project both streams onto a common timeline and mask gaps before combining them. Compare a small reliability gate with local cross-attention. Include timing offsets during training. Examine confidence under missing audio, occlusion and unrelated speech. Fall back to vision when alignment is unreliable.
5. **Draft and final.** Emit timestamped CTC drafts as evidence arrives. At a pause, rescore alternatives using attention and recent committed text. Retain the unmodified CTC candidate. Limit changes to the unresolved tail. Avoid a second language-model pass when the candidates already agree.
6. **State lifetime.** Bound cached history by time, then profile memory over long sessions. Reset acoustic and visual state on device changes, discontinuities and session end. Carry over only explicitly allowed vocabulary and committed context. Test incremental output against offline execution with the same lookahead and masks.

**Check for future information.** Fix audio and video through the allowed lookahead and replace every later sample. Already committed words and cached states at the cut must remain unchanged within numerical tolerance. Repeat with different chunk boundaries and explicitly flush the final partial chunk. Apply the same future limit to normalization, audio features and the visual frontend. A bidirectional teacher may see the entire recording during training.

**Measure the complete delay.** Account for capture, batching, lookahead, endpoint detection, inference and editor acknowledgement. Report when each input becomes available and when the corresponding word becomes stable. Separate the price of future context from the time saved by caching.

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

### Pilot before scaling

Start with a small paired development collection. Ask consenting participants to **mouth, whisper and voice the same prompt** in separate takes, then collect a spontaneous equivalent in their own words. Rotate the order. Repeat on a later day with a different angle, microphone distance or lighting. Use separate speakers and wording for the locked evaluation. Include subtle mouth movement and ordinary laptops alongside clear frontal demonstrations.

Prioritize confusable pairs with different meanings. Examples include “can merge” and “cannot merge”, “fifteen” and “fifty”, “push” and “pull”, or a saved name and a common phrase. Balance both alternatives in similar contexts. Mark the critical span and record literal spelling separately from spoken words. Mix ordinary conversation into every batch of coding examples. Evaluate unfamiliar phrases to detect template memorization.

Build the next collection round from development errors. Tag missing starts, missing suffixes, timing drift, mistaken words, technical terms, noise intrusion and unsupported rewrites. Collect new speakers and paraphrases in the worst groups. Keep an untouched sample of everyday use to measure whether targeted fixes transfer.

The original 50,000–100,000 clip proposal is exploratory. Track usable hours, distinct speakers and prompts, rejection rates and gains per additional hour. Compare adding unique examples with repeating existing ones at the same training budget. Expand only when evidence supports it.

### Preserve time and labels

The [silent video importer](../training/harvest_silent_hf.py) samples an entire recording into at most 240 frames. A 20-second video then appears to last only 9.6 seconds at 25 Hz. The [hybrid trainer](../training/kaggle/sw2_hybrid_train/sw2_hybrid_train.py) also filters long examples from one source. Fix this before interpreting a long-speech experiment.

- [ ] Enforce the [2.1 long-session checks](silent-whisper-2.1.md#unblock-long-training-sessions). Sample by timestamp at the original pace. Cut long sequences into bounded windows and supervise each owned word once. Use reviewed timings or reliable forced alignments. Quarantine uncertain boundaries or train on intact utterances within limits. Never copy a paragraph label onto each window.
- [ ] For paired whisper training, draw one speed and crop interval per pair. Apply the same time transform to audio, video, masks and token boundaries. Restrict intentional offsets to labeled robustness experiments. Silent and voiced repetitions of one phrase have different durations and must be aligned separately.
- [ ] After augmentation, count valid encoder steps after subsampling. A CTC target needs at least its token count plus one step for each adjacent identical token pair. Resample the augmentation or omit the invalid loss and record the reason. Test repeated digits and fast speakers.
- [ ] Compare [runtime crops](../lipreader/vision.py) and training crops on identical frames including side views, glare and low light. Check crop center, scale, mirroring, grayscale, contrast, missing-frame handling and normalization. Compare a stable mouth crop with an auxiliary lip/jaw motion stream. Keep it only if it helps on new speakers and survives landmark dropout.

### Data contract and splits

- [ ] Use a versioned manifest with opaque recording, speaker, session, source and prompt-family IDs. Record mode, language, duration, device category, angle, light, noise, frame times, audio offsets, crop version, label provenance, consent or permitted use, split and content hash.
- [ ] Keep verbatim transcripts separate from normalized scoring labels and desired formatted output. Flag unintelligible spans. Manually review technical terms, negations and a sample of every automatic-label source.
- [ ] Deduplicate before splitting. Keep all crops, audio, re-encodes, repeated takes and augmented versions of a recording together. Reserve new speakers, sessions and prompt families for the generalization test. Exclude conflicting examples from training and audit overlap by source, speaker and normalized text.
- [ ] Create separate training, development, confidence-calibration and locked release sets. Choose checkpoints on development data, fit confidence thresholds on calibration data and open the locked set only after freezing the candidate. A test used to tune a model becomes development data for future comparisons.
- [ ] Replace row-based splits and first-250 or first-220 subsets in the [base](../training/kaggle/sw2_faint_whisper_asr/train_faint_whisper.py) and [personal](../training/kaggle/sw2_personal_whisper_sft/train_personal_whisper.py) whisper recipes. Sample by source, speaker, noise and duration. Compare counts before and after filtering. Where speaker identity cannot be verified, exclude the source from claims about unseen speakers.
- [ ] Record genuine faint speech, laptop fan noise, wind and competing speakers separately from simulations. The historical noisy whisper recipe attenuates the signal by 22 dB and adds synthetic pink noise at **+4 dB signal-to-noise ratio**. Report both parameters and keep that condition separate from recorded environments.
- [ ] Evaluate personalization separately. Train on earlier sessions of one consenting speaker, test on later sessions with new wording and compare with the unadapted model on exactly the same takes.
- [ ] Keep raw recordings, transcripts, checkpoints and identifiable metadata outside Git. Ordinary dictation contributes no training data. Make lab capture, local adaptation and any external data contribution separate explicit choices. Record source usage restrictions and exclude material without suitable permissions.

**Data exit test** — Publish aggregate split counts, coverage gaps and deduplication checks. Reject a release evaluation with shared recordings or untracked provenance. Keep a fixed development replay set for everyday debugging.

## Training

### Before the first full run

**Whisper inputs.** The [base trainer](../training/kaggle/sw2_faint_whisper_asr/train_faint_whisper.py) and [personal trainer](../training/kaggle/sw2_personal_whisper_sft/train_personal_whisper.py) collate full tokenizer outputs. The local tokenizer already adds a start token. If the model also prepends it when shifting labels, training and [desktop decoding](../lipreader/faint_whisper.py) see different prefixes. Inspect the actual shifted tensors for the pinned training version before concluding this happened.

A frozen-weight probe on the 45 whispered validation clips found a repeated no-timestamps control token as the first generated token on **15 takes**. Prepending one extra start token for diagnosis eliminated that repeat, yet audio-only edits rose from 55 to 57 on short whispers and fell from 81 to 75 on four long takes. The intervention changed multiple predictions in both directions. Keep the shipped prefix as the control. A duplicated start token is unsuitable as a default fix.

- [ ] Save a tiny, non-personal test fixture with the waveform, cleaned text, token IDs, labels, shifted inputs and expected end token. For the English no-timestamps setup, require one start token followed by one no-timestamps token and the first content token in the shifted input. Retain the end token in labels. Mask padding. Follow the [Whisper collation example](https://huggingface.co/blog/fine-tune-whisper) when the tokenizer supplies the start token.
- [ ] Compare training and desktop audio processing on silence, low-volume speech and real whispers. Check sample rate, filtering, gain, padding, window function, mel features and the first content-token logits. Feed identical prefixes into the training model and float ONNX before testing INT8. Compare generated control tokens, confidence, termination reason, edits and false speech on the same examples.
- [ ] Run a small matched training comparison if the shift is wrong. Change only label handling. Check that a corrected prefix improves actual word recognition and the downstream Boost decision. Filtering a control token out of displayed text can still leave confidence biased.

**Distributed training.** The [personal visual recipe](../training/kaggle/sw2_personal_visual_sft/train_personal_visual.py) initializes random low-rank matrices and manually averages gradients. Gradient averaging alone does not establish equal initial weights. Broadcast parameters and buffers after injecting adapters or wrap the completed model in distributed data parallel training. Compare trainable parameter hashes on every rank at initialization, after a step and after resuming. Synchronize skipped steps and mixed-precision state. Stop if ranks differ. Verify a single-process reload reproduces the expected outputs before any model export.

**What selects a checkpoint.** The visual trainer’s `hybrid_wer` uses attention search with CTC length limits. The [desktop decoder](../lipreader/attention.py) also scores CTC prefixes during search, then [ranks candidates](../lipreader/stream.py) with different evidence. Use training metrics to shortlist checkpoints only. Select finalists on **development** recordings through the deployed decoder, with identical normalization, language context, beam settings and microphone policy. Never use a test-set ceiling to select weights.

### Experiment order

Run the smallest experiment that can settle each decision. Keep the scorer, speaker splits, hardware, beam width and context policy fixed unless the experiment changes that variable.

| Stage | Work | Evidence required to continue |
| --- | --- | --- |
| 0. Reproduce | Replay the frozen 2.1 build with camera only, audio only and Boost on paired takes. Save raw CTC, final WER, editor latency and failure counts. | A second run matches word counts and model hashes. Explain timing variance. |
| 1. Visual baseline | Start from [hybrid training](../training/kaggle/sw2_hybrid_train/sw2_hybrid_train.py). Fine-tune on genuine mouthing and varied webcam conditions. Compare frozen layers, partial unfreezing and a phoneme head. | Improvements on new silent prompts and speakers persist without a language model. Measure voiced and whispered video regressions. |
| 2. Acoustic baseline | Extend [whisper training](../training/kaggle/sw2_faint_whisper_asr/train_faint_whisper.py). Compare current and stronger encoders on the same quiet, noisy and distant speech. | Lower whisper error at an acceptable CPU cost. Quantify bystander substitutions and hallucinations in silence. |
| 3. Fusion | Freeze both encoders, learn alignment and reliability, then selectively unfreeze upper layers. Compare sentence selection, aligned span selection and feature fusion. | Beat the stronger single input on the paired whisper set. Keep camera-only quality when audio disappears. |
| 4. Streaming student | Distill a full-context teacher into a chunked model. Vary lookahead, cache length and update stride one at a time. | A measured latency and quality curve with bounded memory on sustained speech. |
| 5. Language and adaptation | Test vocabulary bias, constrained rescoring, punctuation and personal adapters separately. Evaluate the visual-to-LLM challenger under the same conditions. | Measure exact terms, changed meanings, rejected revisions and manual corrections for each addition. |
| 6. Export | Compare floating point, mixed precision and INT8 from the chosen checkpoint. Test the actual Windows bundle. | Output parity on fixtures and a measured quality, memory and speed report for the shipped graph. |

### Experiments that can change accuracy

Run these comparisons independently. Match training steps, input hours and random seeds where possible. Keep a frozen baseline for every experiment.

| Question | Controlled experiment | Evidence to inspect |
| --- | --- | --- |
| Does voiced pretraining transfer to mouthing? | Compare genuine silent fine-tuning alone with adding a paired representation loss. Match corresponding phonetic or visual speech units across separately aligned takes. Mask unreliable matches. | Unseen silent WER, exact critical terms and errors on subtle movements. Include new speakers saying unfamiliar phrases. |
| Does the model use the correct face? | Compare matching audio with the same audio delayed, replaced by another speaker, masked or mixed with background conversation. Include a moving face with unrelated audio and a user mouthing silently near a talker. | Background words inserted, missed user words, and differences from the visual baseline. Keep the visual reference when audio is unrelated. |
| Does context help or invent words? | Decode identical evidence with no context, relevant prior text and deliberately misleading prior text. Add a valid and a confusable dictionary entry. | Count rescued and corrupted names, numbers and negations separately. Check that plausible but unsupported terms do not win. |
| Why do long prompts fail? | Compare human-marked phrases, automatic boundaries and continuous streaming on the same recording. Test short and long versions of a task with the same key terms. | First and last words, truncation, substitutions, insertions, deletions, exact key terms and the minimum edits among available candidates. |
| Is extra lookahead worth the wait? | Compare 0, 320 and 640 ms with the same chunk size. Then vary stride at fixed lookahead. | Plot paired word error against time to stable words and p95 stop-to-final delay. Reject extra delay without measurable benefit. |

### Training rules

- **Losses.** Start with visual CTC and attention. Train acoustic recognition on trustworthy audio and its own transcript. Apply fusion and alignment losses only to valid pairs. For unrelated audio, mask its transcript loss against the visible speaker’s words and teach the gate to ignore it. For no visible speech, target an empty output. Track each loss and its valid example count.
- **Distillation.** Compare an offline visual teacher for genuine silent takes and an audiovisual teacher for synchronized whispers against an otherwise identical student without teacher predictions. Keep human labels primary. Suppress uncertain teacher targets and disagreements on critical words. Never align the audio of a separately voiced take to silent frames by index.
- **Sampling.** Track hours and gradient contributions by speaker, source and mode. Cap repeated takes from one speaker, mix in ordinary English and test a targeted batch of hard cases against uniform sampling. Keep clean matched pairs present when introducing noise or missing inputs.
- **Reproducibility.** Save manifest hash, code revision, seeds, augmentation mix, losses, optimizer, scheduler, scaler and evaluation history. Test checkpoint resume and distributed evaluation on a pilot. Repeat close decisions with multiple seeds.
- **Selection.** Use calibration speakers to set fallback thresholds after choosing the model. Freeze the configuration, including preprocessing and prompts, before the locked evaluation. Reject regressions on silence, bystanders and critical meaning even if pooled WER improves.

## Personalization

### Start with words the user actually cares about

Use the existing [vocabulary UI](../ui/Settings.tsx) and [term matching](../lipreader/terms.py) as the baseline. Test a bounded bonus for supported names and phrases during search. A saved term must not cause unrelated phrases to turn into that term. Measure near-misses, such as “get help” turning into “GitHub”.

Feed the language scorer only the current dictation’s committed words and explicitly supplied vocabulary. Keep suggestions grounded in recognized candidates. Test formatting separately on “do not merge”, “port 8080”, “v2.1”, `getUserById` and filenames. Preserve case, symbols, digits and negations. Offer an undo action for the last automatic correction. Never execute dictated text as a command.

### Optional local adapters

1. The user opts into calibration and chooses which examples to retain. Keep paired input only when the user explicitly records it. Text-only corrections can teach spelling and phrase preferences. Updating a visual or audio adapter requires the matching input and a verified spoken transcript. Exclude edits that rephrase an idea or add unrelated content.
2. Compare a dictionary, [existing correction profiles](../lipreader/profile.py), a lightweight prediction head and low-rank adapters (LoRA) on the same later session. Test the original base model alongside each. Separate repeated names, previously unseen contexts and ordinary English. Increase the number of distinct examples and record when the gains level off.
3. Train adapters against a frozen compatible base. Budget training time, memory and battery independently from inference. Keep the standard model available while training and allow cancellation.
4. Version each adapter with the base model hash, tokenizer and preprocessing version. Evaluate on reserved personal examples and general regression fixtures. Activate only after a clear benefit. Otherwise keep the previous profile.
5. Offer disable, rollback and deletion. An incompatible update must load the base model safely. Erase opted-in training examples and derived adapters when the user requests deletion.

One-click adaptation remains experimental until the local training path, data controls and later-session benefit have all been demonstrated.

## Evaluation

Use the [common scorecard](silent-whisper-2.1.md#common-scorecard). Publish raw edit and reference word counts beside every word error rate (WER). Report the unweighted average across speakers as well as the pooled result. Compare identical turns and resample speakers with all of their takes together to estimate paired 95% confidence intervals. Single-speaker results remain diagnostics.

### How to decide whether accuracy improved

1. Freeze the 2.1 baseline, recording manifest, scorer, mode, hardware, timing budget and minimum worthwhile WER reduction before opening the release set. Use between-speaker variation from a separate pilot to size the test. More takes from one person cannot substitute for more speakers.
2. Measure the difference in WER in percentage points, **candidate minus baseline**. Evaluate genuine camera-only mouthing and Boost separately. Require the upper end of the paired interval to beat the predeclared improvement threshold for each claimed gain. If the result is inconclusive, report that uncertainty and retain the verified path for that mode.
3. Repeat on the exported Windows build. Check the text actually written after personalization and formatting. Block new critical meaning errors on the fixed negation, identifier, number and bystander tests. Count omissions and retries even when the app chose to abstain.
4. Compare with 2.1 at equal latency, then measure the benefit of extra time separately. Show short and long turns independently. Never let a large number of easy short clips hide a long-form regression.

### Proposed product targets

These are unverified product goals. Publish the measured gain against 2.1 independently of whether a goal was reached.

| Measure | Target | Where to measure |
| --- | --- | --- |
| True silent WER | Below 20% | Unseen speakers genuinely mouthing, microphone closed |
| Faint-whisper WER | Below 10% | Paired whisper recordings with Boost, with audio-only and camera-only controls |
| Draft updates | Every 300–500 ms while text changes | Actual notch and editor during sustained speech |
| Warm stop-to-final | 95% of turns within 1.5 seconds | Balanced mode on the reference Windows CPU, including any pending editor update |
| Reliability | Zero wrong-field writes, duplicate final events or microphone opens in camera-only mode | Deterministic fixtures and session lifecycle tests |
| User effort | Fewer corrections or faster time to accepted text, with meaning preserved | Matched daily tasks against 2.1, typing and voice dictation |

Report long-form coding, quiet rooms, outdoor noise, head angle and previously unseen hardware separately. Include failed starts, empty outputs, dropped jobs, false speech during rest and unsupported editor cases. Publish the slowest tested configuration alongside the reference CPU. Avoid a general accuracy claim when only a single condition reaches its target.

### Would someone use it instead of typing or Wispr Flow?

- [ ] Give each participant equivalent, previously unseen chat, email and coding tasks. Rotate tool order and task wording to reduce practice effects.
- [ ] In a quiet private room compare typing, conventional voiced dictation, Silent Whisper 2.1 and 3. In a silent setting compare typing with both camera-only versions. Evaluate faint whispers separately where a microphone is appropriate. Use non-sensitive test material and record tool settings.
- [ ] Start timing when the task is shown and stop after the participant accepts the corrected result. Record retries, corrections, accepted words per minute and critical meaning errors. Score spontaneous tasks against the intended facts and constraints. Use verbatim references for WER only when the original wording is known.
- [ ] Report paired differences per user. A tool that changes “do not deploy” into “deploy” fails that task regardless of speed. Do not claim parity with another tool from unrelated benchmark scores.

## Delivery

### Model packaging

- [ ] Define versioned ONNX inputs and outputs for cache tensors, masks, valid lengths, timing and resets. Keep [model loading](../lipreader/model.py), the [asset manifest](../lipreader/assets.py) and the [desktop bridge](../lipreader/bridge.py) compatible with the selected bundle.
- [ ] Export and compare modules separately. Measure WER drift after quantizing the visual encoder, audio encoder, fusion and decoder. Keep sensitive layers at higher precision where degradation is measurable.
- [ ] Publish component sizes, model hashes, tokenizer version, required runtime, peak memory, cold-start time and supported modes. Test camera-only installation without audio assets, interrupted download, corrupted cache, offline restart and upgrading an existing profile.
- [ ] Download into a staging directory, verify hashes and run a known-input check before switching versions. Keep a verified previous bundle until the new one starts successfully. Recover without deleting user settings or corrections.

### Milestones and decisions

| Milestone | Deliverable | If evidence is weak |
| --- | --- | --- |
| A. Baseline and data | Frozen 2.1 scorecard, split audit and timing pilot | Fix capture, labels or split leakage before adding data |
| B. Independent encoders | Silent and whisper reports with matched control runs | Keep the better existing component and investigate the failing conditions |
| C. Streaming fusion | Live replay, missing-input tests, latency curves and error analysis | Keep the independent camera path and 2.1 selector available |
| D. Windows candidate | Verified bundle, clean install, upgrade, rollback and editor tests | Disable any optional feature that fails independently |
| E. Release review | Locked evaluation, daily-task study, model card and known limitations | Keep 2.1 as the recommended build if everyday use regresses |

Require the [accuracy decision](#how-to-decide-whether-accuracy-improved), stability checks and privacy checks to pass for every promoted path. Keep the verified 2.1 path available for any mode that falls short. Publish the shipped model hashes, missed targets and known limitations. Keep hardware-specific acceleration and additional platforms as separate follow-up decisions.

## Research references

- [Streaming Audio-Visual Speech Recognition with Alignment Regularization](https://arxiv.org/abs/2211.02133) motivates testing synchronized chunked encoders.
- [Unified Streaming and Non-streaming Two-pass End-to-end Model for Speech Recognition](https://arxiv.org/abs/2012.05481) motivates the draft and final passes with tunable lookahead.
- [Kashiwagi et al., Interspeech 2023](https://www.isca-archive.org/interspeech_2023/kashiwagi23_interspeech.pdf) examines the gap between voiced and silent visual speech.
- [VALLR](https://arxiv.org/abs/2503.21408) motivates testing phoneme prediction before language-model decoding.

These papers inform the experiments. Silent Whisper needs its own measurements on laptop cameras, microphones and CPUs.
