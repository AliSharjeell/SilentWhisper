# Silent Whisper 4 — Dictation with the microphone off

**Research plan and v3 audit · 16 December 2026 · English · Windows laptop webcam**

**Spend the next training budget on the lip reader.** On the 80-clip webcam set, v3 got 18 sentences exactly right. Even if it could always pick the best sentence it already proposed, it would get only 25 right. For 55 clips the correct sentence was missing altogether. A better language model can help choose among alternatives, but we need to give it better alternatives first.

The product goal is to finish a message, email or coding request as quickly and accurately by mouthing it as by dictating aloud. Start by testing whether a new user can mouth a new sentence on an ordinary laptop with noticeably fewer corrections than v3.

**Experiment log.** See [the camera-only trials](silent-whisper-4-trials.md) for the 900-video training run, scoring protocol and limits of the evidence. The v3 numbers below describe the original release decoder.

**Next recording session.** Reserve fresh prompts and record 60 different silent sentences for calibration. Compare the existing model, vocabulary alone and a small visual adapter on another day. Keep camera capture at 25 Hz. A wider search cost time and yielded no extra perfect sentences in either replay.

[Results](#what-changed-in-v3) · [Data sources](#where-to-get-the-video) · [Recording plan](#build-a-real-silent-benchmark) · [Experiments](#what-to-build-first) · [Release criteria](#how-we-decide-whether-v4-wins)

## What changed in v3

[Flash and Pro load the same visual encoder and attention decoder](../lipreader/model.py). The larger Pro audio model only helps when a mic supplies sound. The [published Boost results](../README.md#progress-across-generations) show a useful improvement in that setting. Going from 44 errors to 10 over 237 words means **77.3% fewer errors** on the same 41 whispered takes. Those takes cover **10 distinct normalized prompts from one person**. The four long coding takes cover **one** prompt.

For camera-only dictation, compare the same clips, scores and runtime. Word error rate (WER) counts substitutions, missed words and added words per 100 reference words. An exact clip has zero such edits after normalization.

| Mic off | SW2 visual weights, v2.1 baseline | SW3 visual weights | Change in exact clips |
| --- | ---: | ---: | ---: |
| StormHacks p3, 80 clips, 535 words | 248 errors · 46.36% | 247 errors · 46.17% | 21 → 18 |
| Personal, 28 clips, 165 words | 64 errors · 38.79% | 64 errors · 38.79% | 13 → 12 |

The 15% headline is a relative reduction from **v1** at 54.49%. The incremental gain over v2.1 is **0.19 percentage points** on p3. On seven clips v3 saved 11 edits. On six others it added 10. On the other 67 the edit count stayed the same. All three formerly perfect clips that changed became imperfect. This is a practical tie in WER with fewer fully correct sentences.

### What a perfect selector could fix

I replayed both sets with the release weights. The raw path reads the most likely visual tokens with connectionist temporal classification (CTC). The hybrid decoder uses the surrounding frames to propose complete sentences. The local language model then helps pick a winner. The last column below lets a hypothetical selector see the correct answer and pick the nearest **whole** candidate per clip. This is an optimistic bound for that list only.

| V3, word edits | Raw CTC | Best model score before language scoring | Selected | Best available with answer key |
| --- | ---: | ---: | ---: | ---: |
| p3, 535 words | 266 | 244 | 247 | 188 (35.14% WER) |
| Personal, 165 words | 60 | 64 | 64 | 44 (26.67% WER) |

```mermaid
xychart-beta
    title "Silent p3 on v3, word edits across 535 words"
    x-axis ["Raw CTC", "Hybrid first choice", "Shipped selection", "Best with answer key"]
    y-axis "Edits, lower is better" 0 --> 280
    bar [266, 244, 247, 188]
```

- **Candidate generation.** Perfect selection could remove 59 of 247 edits. About 76% would remain. Getting below 20% on this particular set would require at most 106 edits, at least 82 fewer than even the best current list. Both v2.1 and v3 bottom out at 188 edits on p3 with their respective shortlists.
- **Word choice.** Of the 247 v3 edits, 196 were substitutions, 25 deletions and 26 insertions with the repository scorer. Check visual confusions, language bias and label quality before attributing every substitution to lip ambiguity.
- **Ranking.** Language scoring added three edits on one p3 clip and had no net effect on the personal set. On personal clips the *whole hybrid path* added four edits over raw CTC, but also produced two more exact clips. Keep the raw path available and measure both metrics before changing the default.

### Why we need a fresh test

1. **Model selection already used these scores.** The [Stage 1B trainer](../training/kaggle/sw3_visual_stage1b/train_sw3_visual_stage1b.py#L1111-L1121) chose checkpoints with 50% p3, 30% personal silent and 20% personal coding WER, with LRS3 test and silence checks as constraints. The clips can be outside gradient updates and still influence the chosen model. Use these sets for development and regression checks.
2. **Speaker separation did not ensure new wording.** The p3 export contains 78 distinct normalized sentences. On 23 takes the exact normalized reference also occurs in the webcam training partition. The split below compares the source manifests before any trainer filtering. It cannot tell us which examples the trainer actually sampled or prove memorization.
3. **Repetition hides the real data shortage.** The personal training partition has 84 silent takes but only **13 distinct normalized sentences**. The 28 validation takes cover five. A ranker can learn a handful of phrases without helping someone write a new paragraph.

| P3 wording compared with the webcam training partition | Clips | Words | V2.1 edits | V3 edits | V3 WER | V3 best with answer key |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Exact text match | 23 | 125 | 24 | 27 | 21.60% | 14 |
| No exact text match | 57 | 410 | 224 | 220 | **53.66%** | 174 |

The second group averages 7.2 words per take versus 5.4 in the first. It could also differ in vocabulary and difficulty. Treat the gap as a reason to balance the next test. Both groups still belong to one development speaker.

### Would giving the model more time help?

I reran the same 108 clips with a wider search. The beam is the number of alternative sequences the decoder keeps exploring. Increasing it from four to eight leaves capture and model weights unchanged. The decoder also expands its internal token shortlist as a function of beam width.

| V3 visual replay | Selected WER | Best list WER with answer key | Exact clips | Median / p95 decode time |
| --- | ---: | ---: | ---: | ---: |
| p3, beam 4 | 247/535 · 46.17% | 188/535 · 35.14% | 18/80 | 1.73 / 2.54 s |
| p3, beam 8 | 244/535 · 45.61% | 170/535 · 31.78% | 18/80 | 1.85 / 2.92 s |
| Personal, beam 4 | 64/165 · 38.79% | 44/165 · 26.67% | 12/28 | 0.53 / 0.82 s |
| Personal, beam 8 | 62/165 · 37.58% | 43/165 · 26.06% | 12/28 | 0.61 / 1.10 s |

**Keep the default fast for now.** Doubling the beam made 18 more edits avoidable on p3, yet the selector recovered only three. It returned zero extra perfect clips on either set. Try spending extra time on uncertain spans with a better selector. Measure the cost in the running app before offering a slower mode.

<details>
<summary>How to reproduce the audit</summary>

- Use the [v3.0.0 source](https://github.com/AliSharjeell/SilentWhisper/tree/e9fd2e5), matching local INT8 bundles, Windows 11, Intel i7-12700H, ONNX Runtime 1.32.0 CPU provider. I checked the two visual weight pairs against the frozen v2.1 and Stage 1B hashes. Both runs used the v3 runtime, once with `Reader(model_id="sw2")` and once with `Reader(model_id="sw3-pro")`. Flash shares the visual files. The Boost figures come from the existing scorecard.
- Use the original local webcam export (`split == "silent_test"`) and personal visual export (`split == "unseen_val"`, `mode == "silent"`, long coding excluded). Center-crop to 88 × 88, preserve frame order, reset English context each time and use [the repository normalizer](../lipreader/english.py) for both splits and prompt matching. Count exact normalized token-sequence matches against `silent_train` in the webcam archive.
- For each clip run the following with `reader` and `english` loaded once. For the width-eight probe only, override the width passed to [Reader.decode_hybrid_hyps](../lipreader/model.py) from [Window.recognize](../lipreader/stream.py). Keep decoding weights and all other options fixed. Sum edit counts before dividing by total reference words.

```python
from lipreader.replay import edit_breakdown
from lipreader.stream import Window

english.set_context("")
prediction = Window(crops, final=True).recognize(reader, english)
assert prediction.audio_result is None
pool = {*prediction.candidates, prediction.raw, prediction.ranked}
first = prediction.candidates[0] if prediction.candidates else prediction.ranked
raw = edit_breakdown(reference, prediction.raw)
before_lm = edit_breakdown(reference, first)
selected = edit_breakdown(reference, prediction.ranked)
best_possible_edits = min(edit_breakdown(reference, text).edits for text in pool)
```

One pass per condition, timing the whole final-window call after models loaded. These times include the complete crop sequence. They exclude capture, endpointing, text insertion and editor corrections. They are indicative, and cannot be compared directly to live stop-to-final latency. Only aggregate results are included here. Reproducing the personal set requires the private recordings.

</details>

## Where to get the video

**First choices.** Recruit people to mouth sentences silently, pilot CANDOR for natural laptop video, and use AMI for turn-taking and false activations. For streamers, start with a small creator-approved sample and the Shofo card below. Count usable seconds with an active, visible English speaker. A 100-hour livestream might yield very little after filtering.

Normal speech recorded with the sound removed is **muted voiced speech**. It teaches visual vocabulary, pose, compression and conversational timing. Silent articulation changes lip movement, so deleting audio cannot produce a true mouthing test. See [Kashiwagi et al. on the normal-to-silent gap](https://www.isca-archive.org/interspeech_2023/kashiwagi23_interspeech.html).

These are sourcing leads checked against their documentation. The sizes are provider totals before filtering. No external collection was imported for this review. Check the terms for the exact files, permitted training, evaluation, model distribution, deletion and attribution before ingest. Keep restricted experiments separate from releasable checkpoints, including teachers and distilled students.

### True silent articulation

| Source | What it gives us | Decision |
| --- | --- | --- |
| [iBUG normal, whispered and silent database](https://ibug.doc.ic.ac.uk/resources/av-database-normal-whispered-silent-speech/) · [study](https://ibug.doc.ic.ac.uk/media/uploads/documents/normalwhispersilentdb.pdf) | 53 people, three speech modes, front, 45° and profile views, digits and fixed phrases | Request access and confirm current terms. Compare modes on the same content and measure pose sensitivity. Too constrained for an open dictation claim. |
| [SSR7000](https://github.com/supernaiter/ssr7000) | 7,384 training utterances and 100 test utterances from one English speaker who silently articulated. Lip images and tongue ultrasound were recorded together. | CC BY-NC 4.0. In a permitted research experiment use only lip images and text. Verify the lip files, alignment and label coverage before committing compute. Useful for learning curves within one speaker. |
| [HearD pairs](https://huggingface.co/datasets/eschmechel/heard-lipread-pairs) | Opt-in 25 fps grayscale mouth crops with confirmed text, including picked, typed and accepted responses | Stage 1B already attempts a pinned revision. Check actual loaded counts, revision overlap, rights and correction provenance. Audit suggestion bias. Without reliable speaker grouping keep it out of the blind test. |
| [Existing webcam import](../training/harvest_silent_hf.py) · [Confusable-100](https://huggingface.co/datasets/diddmstjr/confusable-100-lipreading) | Three StormHacks speakers plus a separate isolated-word source. Already present in the local export. | Keep p3 for regression. Verify the original recording protocol. Confusable-100 uses CC BY-NC-SA 4.0. Review the lineage before reusing v3 weights or distributing a descendant. Train a clean comparison from independently cleared weights if needed. |

### Zoom, video calls and meetings

| Source | What is available | Best use and limits |
| --- | --- | --- |
| [BetterUp CANDOR raw](https://huggingface.co/datasets/betterup/candor-raw) · [transcript tables](https://huggingface.co/datasets/betterup/candor-tabular) · [license](https://huggingface.co/datasets/betterup/candor-raw/blob/main/LICENSE) | 1,656 conversations, 1,460 participants and about 860 conversation hours. Individual participant MP4s and separate audio channels. The 2024 transcript pass includes word confidence. | **First voiced pilot.** Take 20 calls from v1.1, apply participant offsets once, check lip sync, use the speaker track for positives and the listening track for negatives. The custom license has model-sharing conditions including recipient restrictions and notice. No identity matching, reusable biometric templates or raw redistribution. Track removals and test memorization before export. |
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/corpus/) | 100 hours of meetings, individual and room cameras, close microphones and transcriptions | Start with individual cameras and the CC BY 4.0 signals and annotations listed for release. Verify the selected annotation track. Use to measure overlap, turns, occlusion and silent listeners. These are meeting rooms, so measure webcam transfer separately. |
| [RoomReader](https://sigmedia.tv/datasets/room_reader/) · [paper](https://aclanthology.org/2022.lrec-1.268/) | More than eight hours of synchronized, transcribed Zoom sessions with 118 participants in 30 sessions | Non-commercial only. For permitted research, hold out whole sessions and test compression, interruptions and listeners. Keep the data and any resulting weights separate from the release. |
| [GEHM Zoom Corpus](https://aclanthology.org/2024.lrec-main.1038/) | Twelve English research meetings, about eight hours, five to nine people per meeting, WhisperX transcripts and motion features | Check access to original face video and usage terms with the authors. Head or wrist coordinates and text cannot substitute for mouth frames. Treat automatic transcripts as draft labels. |

**Google Meet.** I could not verify a downloadable English Meet collection with reusable individual face video, aligned labels and suitable terms. Run an opt-in mock code review instead. Have each volunteer record their own camera locally and, if everyone agrees, retain the received compressed view. Use fictional issues and a blank workspace. Capture normal, whispered and *genuinely mouthed* turns separately. Keep both views of each take in the same split. Use the clean view to study what compression removes. Exclude real private calls, screen contents, chat and nonparticipants.

### Facecams, livestreams and creator clips

| Lead | Why it is useful | What to check first |
| --- | --- | --- |
| [Shofo Talking Head EN](https://huggingface.co/datasets/Shofo/shofo-talking-head-en) | Gated sample of about 10,000 English social clips with timed transcripts. The curator reports a persistent single face, visible mouth activity and audio-to-face sync checks. | Request the permitted evaluation sample. Confirm video availability, creator permissions and downstream weight terms. Audit filters on 200 random clips before relying on reported quality. |
| [InteracVid](https://interacvid.github.io/) · [Parquet index](https://huggingface.co/datasets/Holomorphica/InteracVid-Parquet) | The project reports 59,000 source streams and 979 hours of response footage. The index includes gaming, split screens, off-camera speech and virtual avatars. | Treat this as a discovery index. Use only cleared original footage with a visible responding human. Verify speech independently. A chat query, generated reconstruction or scene caption is never the spoken transcript. |
| [Troveo Gaming Commentary](https://www.troveo.ai/datasets/gaming-commentary) | Commercial catalog covering solo narration, gameplay and multi-caster footage | Ask for a sample limited to English facecam, isolated creator mic and speaker timestamps. Require written rights for training and distribution. Reject voice-over-only gameplay. Budget per accepted hour. |
| [Streamer dataset](https://huggingface.co/datasets/mumuwei/Streamer/blob/main/README.md) | Audio and 3D motion from livestreamers | Skip for lip-reading unless original mouth video becomes available under suitable terms. The published gesture files cannot train the pixel encoder. |

**A practical creator pilot.** Recruit 10 consenting English-speaking streamers or short-form creators. Request 15 minutes each of their original facecam and isolated mic, plus five minutes of fresh silent mouthing of unscripted replies with immediately confirmed text. That gives at most 2.5 voiced hours and 50 silent minutes before filtering. Avoid broadcast overlays, third-party callers, clipped highlights, dubbed reactions and replayed donations. Split by creator and source recording before cutting clips. Compare against the same accepted duration of video calls to decide which source to expand.

### Turn raw footage into usable examples

1. **Record provenance.** Store source, revision, permitted uses, withdrawal key, collection-local speaker/session ID where available, prompt family, mode, source timestamps, label origin, quality flags and split. Maintain separate totals for downloaded, permitted, accepted and manually verified hours. Use source-provided IDs and file hashes for grouping. Exclude uncertain identities from cross-source test claims.
2. **Find the correct speaker.** Prefer a single local camera track. For voiced sources check the mic channel, mouth activity and audio-video offset per shot. Split at cuts, face switches and variable delay. Quarantine crosstalk, dubs, off-screen narration, missing mouths and freeze frames. Keep listening clips labelled as negatives. Never use a lack of sound to infer that a person is intentionally mouthing.
3. **Measure mouth pixels at source resolution.** As initial pilot thresholds, ask for a median mouth width of at least 64 native pixels, stable tracking on 95% of frames and residual voiced sync error within two 25 Hz frames. Log blur, face angle, beard, glare, frame gaps and occlusion. Keep a separate hard-condition evaluation slice. Upscaling a thumbnail cannot recover detail.
4. **Label once, then remove audio from the visual path.** For voiced clips compare transcript timing with an independent speech recognizer, flag disagreements for review and keep optional teacher targets isolated. For silent clips obtain text directly from the participant, then confirm deviations from the prompt. Never label silent footage with the model being evaluated. Require manual verification for all test references.
5. **Pilot before scaling.** Inspect 200 randomly selected kept segments per source, or all if fewer, plus rejected examples. Record wrong-speaker, sync and transcript failure rates separately. Pause ingestion for any unresolved permission issue, more than 2% wrong speakers or more than 5% materially incorrect transcripts. Revise filters on training data and repeat the audit. Keep these thresholds provisional until measured.

## Build a real silent benchmark

### The first recordings to make

For one person's laptop, the best next session is **new silent sentences on different days**. Record with the microphone disabled. Save training examples only inside an explicit opt-in recording session. Make the evaluation prompts first, then hide them during development.

| Session | Utterances | Purpose |
| --- | ---: | --- |
| A, ordinary desk | 60 distinct silent sentences | Everyday replies, names, dates and coding requests. Randomize order. Use the first 10, 30 and 60 for a calibration curve. |
| B, another day and lighting setup | 30 new silent sentences | Choose settings. Include difficult words from A in new contexts and entirely new terms. |
| C, later, held back | 50 new silent sentences plus 10 natural paragraphs | Compare v3, v4 without calibration and v4 calibrated on A. Run once after choices are frozen. |
| Separate optional collection | 20 more prompts, each voiced, whispered and silently mouthed | Estimate the mode gap and train alignment. Keep all three versions together in training. A silent-only volunteer never needs to enable audio. |

Include contrast pairs such as “push to staging” and “do **not** push to staging”, “change port 5173 to 5174”, identifiers like `userId` and `user_id`, and unconstrained replies. Define how identifiers are spoken before scoring. Keep every variant of a contrast pair, template and paraphrase in one partition. For open-ended turns, confirm the intended words immediately without showing a model suggestion first. If the user can only confirm intent, use task success and time, not verbatim WER.

### From one person to a general model

All counts below are **collection targets**, subject to pilot yield and consent.

1. **Learn cheaply.** Start with 24 volunteers, three separate sessions of 10 usable silent minutes each. This gives 12 hours. Assign 16 to training and eight to development before recording. Sample deliberately across laptops, lighting, facial hair, accents, head positions and articulation styles. Put raw capture, compressed view, all repeats and paired speech modes on the same side of a split.
2. **Balance the content.** Aim for 35% chat, 25% natural coding instructions, 20% email and notes, 10% numbers or identifiers and 10% corrections or negations by silent duration. Include 20–60 second multi-clause turns. Collect additional minutes of listening, thinking, chewing, head turns and face loss with empty references. Report false insertions per idle minute separately.
3. **Scale only effective data.** Compare 2, 5 and 8 training hours with nested subsets, fixed evaluation and equal compute. If the curve is still improving across speakers, grow toward 100 hours from at least 150 training speakers. Add new people before repeating easy scripts. Measure the value of each added hour of normal speech separately.
4. **Hold out a new panel.** Start planning for 40 independent test speakers with three sessions and at least 100 scored turns each. Size the final panel using the variation between pilot speakers and the smallest useful improvement. Recruit more if needed. Reserve other speakers for tuning. No test labels or summary scores enter checkpoint selection, early stopping, vocabulary building, quantization calibration or prompt design.
5. **Separate two promises.** Evaluate an untouched general model on a person it never saw. Then allow that user a fixed local enrollment budget and evaluate on later sessions with entirely different prompts. Never mix the two numbers. Keep the original four project clips, including `test.mp4`, out of v4 training and claims of blind performance.

Assign subject IDs only within the permitted study. Use group splits for people, households if known, creators, meetings and recording days. Allocate prompt families across splits **before** people record them. Check normalized text overlap, template substitutions and source hashes in CI. Quarantine ambiguous aliases and reused source clips. The release panel should come from a separately recruited study with no shared contributors. Publish aggregate counts, split rules and scorer version without exposing recordings or identifiable transcripts.

### Fix two training issues before a larger run

- **Stitching can mix speakers.** The [webcam importer](../training/harvest_silent_hf.py#L139-L148) creates IDs like `storm_p1_…`. The [trainer groups on the first underscore](../training/kaggle/sw3_visual_stage1b/train_sw3_visual_stage1b.py#L637-L643), which gives both p1 and p2 the key `storm`. This also misses the intended p1/p2 sampling branch. The [stitcher](../training/kaggle/sw3_visual_stage1b/train_sw3_visual_stage1b.py#L758-L791) can then join different people. Use explicit `speaker_id + session_id + camera_id + mode`. Skip stitching if any key is unavailable. Test that two speakers sharing an ID prefix cannot be joined. Prefer continuous recordings over synthetic transitions.
- **The existing holdouts shape training decisions.** Move checkpoint selection to a designated development panel. Split the training program from a sealed scoring job with a different manifest. Record the actual number of usable clips per source after filters, including optional downloads. Fail a comparison if a requested source silently falls out. Reproduce v3 with and without stitching on the new development set before changing the encoder.

## What to build first

### Architecture to test

```text
Webcam frames and capture timestamps, mic closed
  → stabilize the face and measure crop quality
  → mouth video encoder ──────────────┐
    optional lower-face motion path ─┴→ temporal visual encoder
                                        ├─ streaming CTC draft → provisional text
                                        ├─ visual speech units → alternative word paths
                                        └─ attention final pass with full phrase context
  → merge candidates with timings, estimate uncertainty and score word risk
  → apply permitted vocabulary, protect critical spans, write one final revision
```

Keep the existing 25 Hz timeline and native camera capture. Start with the [88 × 88 grayscale input](../lipreader/model.py) and the shipped visual network as the control. Any larger crop must be extracted from original frames. Preserve the camera-only path as an independent graph with no microphone initialization, audio tensors or dependency on installing a speech recognizer. Keep Flash and Pro Boost available as separate choices.

### Experiments in order

Each row changes one thing. Use the same speaker splits, equal updates, matched hardware and at least three seeds for finalists. Report median and range across seeds. Stop an expensive branch if it cannot beat the preceding control on new silent development speakers.

| Run | Change | What would justify continuing |
| --- | --- | --- |
| 0. Reproducible control | Pin v3 hashes and scorer. Replay fixed crops, then raw video through the tracker, then the full app with [replay](../lipreader/replay.py). Pin the same time boundaries when isolating tracking. | Reproduce the legacy figures. Quantify how much WER comes from bad crops, missing frames, early endpoints, overlap or field delivery before attributing it to the network. |
| 1. Same network, better data | Refit the current setup with corrected grouping and new silent recordings. At equal visual seconds compare silent-only, silent plus calls, and silent plus creator footage. Also run an additive trial holding silent exposure fixed. | Lower raw and best-list WER on unseen silent speakers. Drop any source that only improves muted broadcast video. |
| 2. Capture and motion | Compare existing crop, native 112 × 112 mouth crop, then a second low-resolution lower-face view. Test motion relative to nose and eyes and whether a quality score should gate the second view. | Gains on side angles and subtle movement survive unseen cameras. Run a static-frame and face-outside-mouth control to catch reliance on identity or background. |
| 3. Silent adaptation | Train on matched voiced and mouthed phrases. Add an alignment loss on visual speech units. Compare to identical examples without that loss. | The silent gap shrinks without more false text during rest. Report independently for people without paired audio. |
| 4. Stronger visual teacher | Compare the current Conformer with a larger self-supervised video encoder, then distill only if it wins. Keep the same decoder and crop first. | The teacher lowers the best-list error enough to justify compression. A bigger language model alone cannot do this on a fixed list. |
| 5. Selection and personalization | Evaluate a learned selector, then an optional local adapter and a user vocabulary separately. | Fewer errors on new wording, higher exact-turn rate, no new critical substitutions and lower correction time. |

### Training recipe for the winning branch

- **Control.** The [Stage 1B code](../training/kaggle/sw3_visual_stage1b/train_sw3_visual_stage1b.py) already uses rank-24 LoRA, an auxiliary phoneme head and a 0.25 CTC / 0.65 attention / 0.10 phoneme objective. Retain this as the starting point. Compare adapters with unfreezing the last encoder blocks at equal data exposure. Keep [CTC feasibility checks](../training/sw3_contracts.py) after speed augmentation and account for adjacent repeated targets.
- **Transfer from available speech.** Use synchronized voiced data to learn visual features. A speech teacher can supply timing and soft targets for those voiced recordings during training. Train a video-only student to predict the targets on masked spans. For actual silent footage use verified text and a visual teacher. Never generate acoustic labels from silence. [FLARE](https://arxiv.org/abs/2610.19559) motivates the face-plus-mouth and cross-modal distillation tests.
- **Align across speaking modes.** For each matched phrase, align the two takes monotonically by token or visible speech unit. The silent version can take longer. Ignore uncertain boundaries. Compare the baseline loss with an added, separately normalized alignment term, testing weights 0, 0.05 and 0.1 on development only. Train with different phrases from the same person as negatives to discourage speaker shortcuts. Keep an unpaired silent control.
- **Represent ambiguity.** A viseme groups sounds with a similar visible mouth shape. Compare phoneme supervision, viseme supervision and both. Keep uncertainty across alternatives such as /p/, /b/ and /m/. Test a phoneme-to-word decoder against the direct word path with the same language budget. [VALLR](https://arxiv.org/abs/2503.21408) and [VisG AV-HuBERT](https://arxiv.org/abs/2604.00982) motivate these ablations. Neither establishes performance on our silent webcam task.
- **Personalize locally.** Compare no calibration, vocabulary only, a small per-user visual adapter only and both. Test the 10/30/60-take curve on future sessions. Train only on explicit corrections, limit updates, retain a rollback copy and allow deletion. Never train on an accepted suggestion by default. [Speaker-adaptive lip reading](https://arxiv.org/abs/2208.04498) motivates measuring adaptation with the base frozen.
- **Deploy within the laptop budget.** Use an offline teacher only for training. Keep the total active student below the original preference of roughly one billion parameters. Record working memory, cold load, sustained CPU use and thermal slowdown. Compare FP32 and INT8 with identical decoding and verify that the export loses at most 0.5 WER points. Only pursue GPU or NPU acceleration after measuring the CPU bottleneck.

### How to spend extra inference time

1. Keep the fast CTC draft and [time ownership across overlapping windows](../lipreader/stream.py). Make draft text revisable. Keep a safe boundary so a late result cannot overwrite a new field or another user's edit.
2. Build a union of raw CTC, the attention beam and a diverse token or phoneme path. Retain time spans and native scores. On a development set, compare the first candidate, current fixed language bonus and a small calibrated ranker. Feed it visual likelihood, competing-word margins, duration, motion quality, context and vocabulary match.
3. Score expected word edits over supported alternatives instead of always taking the most fluent sentence. Permit user-approved terms as soft evidence. Measure regressions with irrelevant and conflicting terms. Do not let a language model silently invent an identifier, amount, recipient or negation.
4. Test three finalization budgets on the same trace, with zero, 300 or 800 ms of extra work. Trigger the wider search only for low-confidence spans. Reuse encoder features. Keep a faster fallback and abandon stale jobs. If uncertainty remains, offer a small choice in the notch and count that interaction as correction time.
5. Compare oracle and selected WER every time. If both stay high, work on data and visual features. If only the selected rate stays high, work on ranking. If both improve offline but typed text does not, isolate tracking, segmentation and editor delivery before another training run.

## How we decide whether v4 wins

### Set the bar before looking at the test

These are proposed engineering thresholds, not measured v4 results. Freeze the test, benchmark scripts, vocabulary, device configuration and decision rules before the final run. Use the same recordings for both Silent Whisper models. Report pooled WER and the mean of individual speaker WERs, plus exact-turn rate, substitutions, deletions, insertions and critical mistakes. Keep short chat, long coding, names, numbers, low light, side angles and spontaneous tasks separate.

| Decision | Proposed pass condition |
| --- | --- |
| Continue a model experiment | On new development speakers, reduce mean camera-only WER by at least 3 percentage points versus the matched control, or improve exact-turn rate by at least 5 points without worse WER. Verify at equal time budget. |
| Claim a useful v4 improvement | On the locked general-use panel, the upper end of the paired 95% interval for mean speaker WER difference (v4 minus v3) is below −5 percentage points. Exact-turn rate improves and long-turn WER does not regress. |
| Pursue daily-driver quality | Aim for under 20% speaker-average WER without enrollment and under 10% after calibration on new turns. Treat these as stretch targets. Report how many users meet them and how long corrections take. |
| Ship streaming | During sustained input, p95 time between changing draft updates at most 500 ms. Warm p95 hotkey-stop to last correct editor write at most 1.5 s on the reference laptop. Report cold starts, dropped frames, peak memory and a 20-minute run. |
| Protect meaning and privacy | Zero new failures on a fixed suite of negations, names, numbers, branches, wrong-field writes, duplicate commits and aborted sessions. Zero microphone opens or audio reads in camera-only mode, even if a mic is present. Test with audio devices disabled too. |
| Preserve Boost | Run the existing whisper, bystander, dropout and overlap checks separately. Retain the v3 visual path for Boost until the new combination passes. Never average these results into the camera-only headline. |

Use a paired bootstrap with at least 10,000 speaker resamples, keeping each person's sessions together. Calculate the primary difference on per-speaker WER, with the same speakers in each resample. For repeated scripts, also report one equally weighted result per prompt family. Use pilot variance to set the number of test speakers before enrollment. If uncertainty spans the target, report an inconclusive result. Count empty outputs as deletions, include retries, record false activations per idle minute and score the final text in the app as well as the model output.

### Beat Wispr Flow on a task people care about

[Wispr Flow takes microphone input](https://docs.wisprflow.ai/articles/8884408990). A fair test lets Flow hear normal speech in a private room while v4 uses only the webcam. That evaluates the **user experience** of two different input methods. A separate visual-only benchmark evaluates the scientific claim.

1. Give every participant matched but different messages, short emails and coding-agent requests with known facts. Rotate tasks and tool order across v3, v4, Flow and keyboard. Provide equal practice and comparable custom vocabulary. Record the app version, editing settings and hardware. Repeat v4 with enrollment as a separate condition and include setup time in the first-use report.
2. Start the clock when the task appears. Stop after the participant checks and accepts the delivered text. Include hotkeys, waiting, re-dictation, cursor repair and keyboard edits. Fix a timeout in advance, keep timed-out turns in the score and mark failures. Use fictional data. In a library-style no-speech condition compare v4 against typing and v3 only.
3. For verbatim tasks report initial WER before manual fixes and correct reference words per minute including correction time. For natural prompts, blinded reviewers score preservation of required facts, intent and exclusions. Do not penalize valid paraphrases or reward extra filler. Report failed tasks and serious meaning changes even if the user accepted them.
4. **Proposed win rule.** On a predefined task group, require the upper 95% paired confidence bound on the v4-to-Flow time ratio to be below 0.90, the lower bound on the completion-rate difference above −2 percentage points, and no increase in observed critical errors. Resample by participant. If it wins only on short chat, claim only short chat. No head-to-head trial has been run.

### What would support a state-of-the-art claim?

Compare v4 with v3 and the strongest reproducible visual-only baselines available at test time. Use the same genuinely mouthed English benchmark, archive versions, identical normalization and declared training-data and latency rules. Include an unconstrained offline comparison and a separate laptop comparison. Give each baseline its documented preprocessing, report any overlap or unavailable checkpoints and separate personalized from zero-enrollment runs.

For perspective, the [FLARE preprint](https://arxiv.org/abs/2610.19559) reports 13.2% WER on LRS3 and 34.3% on WildVSR. Those scores come from different video distributions. Neither establishes an expected error rate for silently mouthed webcam speech. Keep voiced benchmarks for transfer checks. If there is no independent, comparable silent leaderboard, publish the protocol and describe only the models actually compared. A win over Flow on editing time would be a separate result.

### First three deliverables

1. **Evaluation first.** Add split and stitching checks, freeze a reproducible replay manifest, and collect the first three personal sessions. Keep test references inaccessible to training. Capture development baseline numbers before fitting any adapter.
2. **One useful training run.** Compare the corrected v3 recipe with and without new silent data on the same development panel. In parallel, estimate accepted hours and label quality for the CANDOR, AMI and creator pilots. Stop expanding any source that does not help new silent speakers.
3. **A decision from the evidence.** Publish one row per experiment with source hours, unique speakers and prompts, raw and best-list WER, selected and delivered WER, exact turns, critical errors, p95 latency and correction time. Promote the smallest passing configuration. Keep the existing model selectable until the new one wins on delivered text.
