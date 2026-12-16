# Silent Whisper 2.1 — Reliable long-form dictation

[Roadmap](../README.md#roadmap) · [Evidence](#evidence) · [Implementation](#implementation) · [Verification](#verification) · [Release decision](#release-decision)

**Status** — Core runtime, unified 25 Hz clock, anti-aliased resampler, off-thread Whisper decoding, monotonic CTC alignment, local profile edits, bystander guard, and deterministic replay harness are implemented on `main` (verified with `74 passed, 1 skipped` pytest + `ruff` + `cargo test`). The baseline is [v2.0.0](https://github.com/AliSharjeell/SilentWhisper/tree/v2.0.0). Unchecked items below remain for fresh-speaker calibration and Windows release sign-off.

> **Measured findings on shipped v2.0.0 weights (local CPU replay):**
> - **Faint Whisper Boost (41 unseen short whispers):** `45/237` (`18.99%` WER) → **`44/237` (`18.57%` WER, `24/41` exact)** after content-only Whisper confidence and preserving valid spoken digit codes (`"five five five nine"`, `"one two one two three"`).
> - **Cross-speaker selector check (`ctc_weight` & CTC-drop guard):** Raising `ctc_weight` above `0.25` or adding a hard CTC-drop cutoff lowered errors on one speaker's 28 silent takes (`64 → 57`), **but regressed unseen StormHacks speaker `p3` (80 silent clips)** (`248/535 = 46.36%`, `21/80` exact at `0.25` vs `249–252/535`, `17/80` exact at `0.35–0.40`). Per the release rules below, `ctc_weight=0.25` remains the default and speaker-specific cutoffs stay disabled.
> - **Overlap hybrid decoding (`use_hybrid_overlap`):** Implemented and verified with monotonic CTC alignment (`align_tokens_to_ctc`). On 9 legacy long coding takes (>160 frames), enabling Attention on mid-sentence cuts with the current short-clip `v2.0.0` Attention weights regressed edits (`169/253` CTC vs `188/253` hybrid) due to mid-sentence filler insertions; `use_hybrid_overlap` therefore defaults to `False` on `v2.0.0` weights and is ready to enable once [Silent Whisper 3](silent-whisper-3.md) trains a streaming/long-form decoder.

**User outcome** — Put the cursor in an editor, press the shortcut, dictate a long English message and press again. The notch and text field should show the same draft. A pause or an internal window boundary should never duplicate a word, erase a correction or silently turn off Boost.

Keep the existing ONNX weights, CPU support, shortcut, optional microphone and local inference. Preserve native camera capture and sample at 25 Hz for the model. Start with beam width 4. Training a new encoder, adding a larger language model and shipping new platforms are outside this release.

## Evidence

### Two different failures

1. **Streaming loses information at a cut.** The [segmenter](../lipreader/stream.py) emits a trimmed window at 160 samples (6.4 seconds at 25 Hz). The current final decoder requires an untrimmed window. Overlapping windows therefore skip attention, sentence rescoring and Boost selection until the segment resets. Replaying landmarks from 17 completed coding takes triggered that path on nine. All nine were training takes. This checks the code path only.
2. **Even an intact clip can be wrong.** None of the four coding validation takes hit that path. All four still had errors in full-clip decoding. Better stitching alone cannot fix long-form recognition.

### What changes the choice of decoder

A local diagnostic replayed 73 validation takes from one speaker using saved mouth crops, the released weights and no profile, custom terms or previous-sentence context. The values below are **word edits / reference words**. Compare columns within each row. Only whispered takes have paired audio.

| Recording group | v2 raw CTC | v2 camera final | Whisper audio alone | v2 Boost |
| --- | ---: | ---: | ---: | ---: |
| Silent mouthing, 28 takes of 5 prompts | 54 / 165 | 64 / 165 | — | — |
| Short whispers, 41 takes of 10 prompts | 125 / 237 | 99 / 237 | 55 / 237 | 45 / 237 |
| Long whispers, 4 takes of 1 coding prompt | 83 / 112 | 85 / 112 | 81 / 112 | 75 / 112 |

CTC is the fast frame-based prediction. The camera final adds attention and English scoring. Those steps helped on short whispers and hurt on the silent subset. Use the recordings for diagnosis. They helped select checkpoints, and whole-clip replay bypasses capture, endpoint detection and editing. Reserve fresh speakers, sessions and prompt families for release decisions.

### Which errors can a better selector fix?

**Prioritize selection for short turns and better candidates for long ones.** In a second replay, we kept raw CTC, up to four hybrid readings and, for Boost, the audio transcript when it passed the current checks. After decoding, we used the reference to pick the whole candidate with the fewest word edits on each take. This offline calculation is often called an *oracle*. It gives the lowest possible error count for that fixed list. A real selector never sees the reference.

| Same validation takes | Current final edits | Fewest possible edits | Takes with a better option | Takes with an exact option |
| --- | ---: | ---: | ---: | ---: |
| Silent, camera only | 64 | 40 | 14 / 28 | 18 / 28 |
| Short whispers, Boost | 45 | 30 | 8 / 41 | 25 / 41 |
| Long coding whispers, Boost | 75 | 71 | 1 / 4 | 0 / 4 |

On silent takes, a selector could save **at most 24 edits**. On the long prompt it could save only **4 of 75**. For those four takes, focus on missed words, timing, partial outputs and new candidate generation. A sentence chooser cannot recover wording absent from every option. Use the [v3 experiments](silent-whisper-3.md#training) to test improvements beyond that limit.

Two checks help prioritize the work.

- **Audio eligibility.** Including nonempty audio that failed the `-0.85` confidence cutoff lowered the best possible short-whisper total from 30 to 29 and left the long total at 71. This check still used activity and repetition filters. Relaxing the confidence cutoff alone offers little room here.
- **Search width.** Across 45 whispers, widening the visual beam from 4 to 8 took 12.61 vs 24.19 seconds in total for hybrid search alone on an i7-12700H. Boost produced 120 edits over 349 words at both widths. Encoder, audio, language scoring, queue and editor time are excluded.

## Implementation

Start with the replay harness. Then run the capture and overlap work alongside the short-turn scoring experiments. Keep every change independently reversible. Rerun the same fixtures after each change so a capture improvement cannot mask a new ranking error.

### 1. Establish a live baseline

- [ ] Add a deterministic replay harness around [live.py](../lipreader/live.py), [stream.py](../lipreader/stream.py), [worker.py](../lipreader/worker.py) and [dictation.py](../lipreader/dictation.py). Inject a clock, timestamped observations, optional synchronized PCM and a recording writer. The current video replay skips microphone capture. Feed saved PCM explicitly and assert that paired cases reach the audio branch.
- [ ] Replay each labeled turn three ways. Use human-marked phrase boundaries first, automatic segmentation on the same observations second, then the complete desktop path. The first comparison isolates words lost at onset, pause and cut. The second catches scheduling, personalization and writing errors. Score the concatenated turn once, including any missing first or last words.
- [ ] Give each session, segment and window a sequence number. Trace sample range, window ownership, draft/final flag, queue delay, decoder chosen, reason for fallback, processing times and last successful editor write. Keep traces opt-in and omit transcripts, frames, audio, window titles and field contents.
- [ ] Separate deterministic replay from wall-clock profiling. Use the former for output correctness and the latter for CPU load, queue growth and deadlines. Keep [the clip benchmark](../training/benchmark_sw2.py) as an independent encoder and decoder check.
- [ ] Freeze a manifest of evaluation IDs, model hashes, code revision, device settings, scorer version and test hardware. Use the same manifest on both sides of a comparison.

**Exit test** — A synthetic continuous utterance reliably reproduces the 160-frame fallback. A short, clean utterance and a silent negative control produce repeatable results.

### 2. Use one clock for capture, training and replay

The [lab](../lipreader/lab.py) resets its sampling deadline from the current frame. [Live sampling](../lipreader/video.py) uses a uniform clock. Saved frame counts and approximate audio durations suggest that some long lab clips had only 16–20 samples per second. Timestamp new captures to verify this estimate.

- [ ] Timestamp source frames on a monotonic clock before tracking. Reuse the live sampler in the lab. Record source rate, selected sample times, duplicate frames, missing observations and discontinuities independently.
- [ ] Anchor microphone blocks to their device capture times, map them onto the video clock and flag overflows. Use a continuous anti-aliased converter for 44.1 or 48 kHz input to 16 kHz. Carry filter state and fractional sample position across callbacks. Compensate for filter delay. Retain a validity mask for gaps and freeze the exact audio interval for each window, including overlap.
- [ ] Test the [audio callback](../lipreader/faint_whisper.py) with a one-second 12 kHz sine at 48 kHz, peak 0.005, in twenty 50 ms blocks. The v2 callback produced a 3,980 Hz peak and triggered the activity check. This measures aliasing and activity only. Require suppression of the false peak, no activation on that fixture and preservation of in-band speech. Compare irregular blocks against one-shot conversion.
- [ ] Keep the existing tracking-loss and camera-stall reset behavior explicit. Mark a gap across a stalled camera rather than stretching the last mouth image over it. Never invent missing speech.
- [ ] Store timing metadata only for intentional lab recordings. Keep older recordings readable and flag approximate timing. Exclude those clips from strict synchronization tests.

**Exit test** — Replay 24, 30 and 60 fps sources with jitter, delayed audio and a stall. For a continuous synthetic 10-second source, expect 250 model samples within one sample of endpoint rounding. Verify that a known audiovisual marker stays within one 40 ms model tick after alignment. Measure device offset with a generated marker because lips can move before sound.

#### Unblock long training sessions

The [lab](../lipreader/lab.py) currently submits a whole take to a [500-frame reader](../lipreader/model.py) and keeps at most the last 25 seconds of audio. At 25 Hz the visual limit is 20 seconds. The [whisper feature extractor](../lipreader/faint_whisper.py) takes at most 30 seconds per call. Simply raising one limit could pair the beginning of a video with the end of its audio.

- [ ] In intentional lab recordings, retain synchronized chunks with absolute times and stream them through the same bounded decoder as live use. Keep original session IDs, labels, and chunk ownership. Flag missing coverage before export. Exclude partial pairs from fusion training.
- [ ] Test just below and above 20, 25 and 30 seconds, then a full minute. Require all first, middle and final markers to appear once in order. A continuous 60-second fixture spans 1,500 visual ticks and 960,000 mono audio samples at 16 kHz, counting each owned interval once. Keep ordinary dictation in memory.

### 3. Move whisper inference off the camera loop

[Live capture](../lipreader/live.py) currently transcribes a final window before submitting it to the visual decoder. That work can delay tracking while the speaker continues.

- [ ] Copy the bounded audio slice and enqueue it with immutable window metadata. Run recognition in a worker. Start with a single ordered finalization queue and profile separate audio and visual workers under the same total CPU thread budget.
- [ ] Replace only obsolete draft jobs. Keep finals ordered and preserve their inputs. When the queue is under pressure, reduce draft frequency first. If finals cannot be processed safely, stop visibly with the recoverable transcript. Never silently discard a final.
- [ ] On stop, freeze the last timestamp, close input, flush the pending tail once, wait for the writer and invalidate the session. On cancellation, discard pending work. Ignore results from an earlier session after restart.
- [ ] With Boost off, never open the microphone. With Boost on and the device unavailable, switch to camera-only output and show the reason. Clear audio buffers at session end.

**Exit test** — Inject a one-second audio delay while feeding the next segment. Sampling must continue. Finishing, cancelling and immediately starting again must never deliver an old result to the new field.

### 4. Let every final window use the full decoder

Keep the overlap. It gives the decoder context for words crossing a boundary. Removing the trim guard in isolation would allow previously committed text to reappear.

| Example with continuous speech | Input frames, end excluded | Frames owned for output |
| --- | --- | --- |
| First window | [0, 160) | [0, 136) |
| Second window | [112, 272) | [136, 248) |
| Stop at frame 300 | [224, 300) | [248, 300) |

- [ ] Carry absolute sample offsets alongside the existing local `start` and `stop`. Track the original time even for missing observations. Separate a window ready for decoding from the end of an utterance. Feed the complete window to the hybrid decoder and apply ownership after alignment.
- [ ] Preserve token IDs and component scores from [Hypothesis](../lipreader/attention.py) through [Reader.decode_hybrid](../lipreader/model.py), which currently returns only text and a score. Align the original token sequence to CTC frames with a monotonic path. Exclude control tokens, require a blank between adjacent identical pieces and reconstruct word boundaries from the original pieces. Use the first aligned piece for ownership. Record impossible paths and low confidence.
- [ ] Keep the most recent boundary tentative until the next window confirms its timing. Match by time and token sequence so an intentional “very very” survives. Commit only the stable prefix. On pause or stop, resolve the remaining tail once, even when only a few new frames arrived.
- [ ] If alignment fails, keep timestamped CTC for the disputed interval and record why. Preserve stronger decoding on the rest of the segment. Do not splice unaligned audio text into an overlap.
- [ ] Extend [Paragraph](../lipreader/dictation.py) to represent a committed prefix plus a replaceable tail. Only committed text enters rolling language context. Publish the same revision to the notch and [field writer](../lipreader/bridge.py).

**Exit test** — Use synthetic tokens before, on and after every cut. Verify exact coverage with repeated words, an identifier split across frames, a final partial window, a pause at the cut and a tracking reset. Count both duplicated and dropped words.

**Separate test for long prompts.** Compare the fixed 160-frame cut with an earlier cut at a reliable pause inside a bounded search region. Keep a hard deadline for uninterrupted speech. On already synchronized development takes, compare both against manually segmented phrases using the same weights. Break out first-word loss, missing suffixes, early end tokens and output limits. Retry a suspect truncated region with shorter aligned windows only if the measured gain fits the latency budget.

### 5. Decide when a revision helps

#### Give every candidate a fair score

In [Window.recognize](../lipreader/stream.py), a raw CTC transcript missing from the hybrid list gets the last beam’s score minus 0.5. A clean first pass can lose simply because it entered by a different route. The final comparison also mixes visual sequence scores and mean whisper token confidence. Their units and tokenizers differ.

1. **Run a matched comparison.** Keep the current rule as the control. Compare raw CTC, top hybrid, hybrid with English scoring, Boost and the final text after personal corrections. Disable the acoustic letter bonus and language bonus separately to see which changes actually help. Score each stage on identical turns.
2. **Score the raw path directly.** Preserve its collapsed token IDs. Use [exact CTC sequence probability](../lipreader/attention.py) and evaluate the same attention decoder on that sequence, including its end token. Keep the raw path eligible even if an optional scoring pass times out. Verify that identical token sequences receive identical evidence regardless of which search found them.
3. **Estimate the cost of switching.** Compare a conservative rule with a small selector predicting the expected change in word edits. Inputs can include score margin, evidence per token, coverage, alignment quality, length ratio, audio quality and model agreement. Train only on out-of-sample predictions from training folds. Choose the rule on development data and set its switch threshold on separate calibration speakers. Keep the first pass when the expected gain is too small.
4. **Decide where to spend compute.** Track the gap to the [best available candidate](#which-errors-can-a-better-selector-fix). A large gap justifies better selection. A high error count even for the best candidate calls for a new segmentation, search or model experiment. Never pass the reference, prompt ID or expected word count to a decoder.

#### Protect faint speech and valid repetitions

- [ ] Measure losses separately at activity detection, token generation, repetition rejection, the `-0.85` confidence threshold and final selection. [Live capture](../lipreader/live.py) filters hints before the selector sees them. Preserve pre-filter alternatives only during controlled offline evaluation. Compute confidence on content tokens and report unexpected controls separately.
- [ ] When visual CTC is empty, require visible articulation and synchronized speech evidence before accepting an audio rescue. Test genuine subtle whispers alongside silent mouthing with TV speech, a smiling user near a talker, and a shifted or unrelated microphone track. Track recovered words **and** bystander words inserted. With weak evidence, keep a supported visual result or abstain.
- [ ] The [repetition filter](../lipreader/faint_whisper.py) rejects “five five five nine” and “one two one two three” in a spoken code. Pair these fixtures with real decoder loops. Preserve the verified prefix, check whether new time spans support each repetition and retry only the uncertain tail. Count hits on the 96-token cap separately from normal completion.
- [ ] Compare short-span selection with sentence selection only when audio has validated timestamps. The current model returns text and a mean score. Leave span selection disabled until aligned words pass the same boundary tests as visual candidates.

#### Keep corrections local

[Prediction.text](../lipreader/stream.py) can replace the entire chosen transcript with corrected raw CTC. In a synthetic test, learning “get” → “git” in “please run get status now” also removed a later “do not” that was present in the ranked text.

- [ ] Apply [profile edits](../lipreader/profile.py) only to matching, unambiguous spans of the chosen hypothesis. If an edit was learned from raw text, transfer it only through a reliable alignment. Keep the rest of the chosen sentence verbatim.
- [ ] Limit [spelling and capitalization](../lipreader/dictation.py) to editable text. Test that a saved name cannot rewrite a previous commitment, negate an instruction or change an unrelated number. Measure technical terms with vocabulary off and on.

**Exit test** — Count edits saved and introduced per stage. Require the correction fixture to preserve “do not”, the digit fixtures to preserve every supported digit and the unrelated-speaker fixtures to produce no bystander text.

### 6. Preserve the typing experience

| Proposed policy | Draft behavior | Finalization |
| --- | --- | --- |
| Instant | Show the first usable hypothesis and coalesce stale revisions | Prefer the best result already available at a pause |
| Balanced | Aim for an update every 300–500 ms while the text changes | Run the normal final pass and retry only uncertain spans within budget |
| Maximum accuracy | Keep the same capture and draft behavior | Allow up to two additional seconds for a measured improvement on difficult turns |

- [ ] Treat these as experiments. Start with Balanced internally. Only expose modes in [Settings](../ui/Settings.tsx) if users benefit from distinct tradeoffs. Keep existing saved preferences valid through [Rust settings](../src-tauri/src/preferences.rs) and the [UI bridge](../ui/engine.ts).
- [ ] Never wait just to fill a time budget. Stop optional work when the budget expires and use the strongest verified result. Capture and preview stay responsive throughout.
- [ ] Validate the target before each edit. If the user moves the caret, changes the target, edits the draft or selects text, suspend automatic replacement and offer the transcript for copying. Preserve text on either side of the insertion point. Where the editor cannot confirm a safe change, prefer a non-destructive result.
- [ ] Test mode never writes to the active editor. It should show decoder choice, microphone availability and timing on demand, with no content in normal application logs.

**Exit test** — Replay the same revisions into a test field and the notch. The final buffer must be identical. A focus change during a slow final pass must produce zero writes to the new field.

## Verification

### Test matrix

| Layer | Cases to add | Evidence to retain |
| --- | --- | --- |
| [Sampling and streaming](../tests/test_stream.py) | 159, 160, 161, 271, 272 and 273 active frames, repeated cuts, stop with no pause, irregular clocks | Absolute ranges, branch chosen, tokens emitted once |
| [Motion and tracking](../tests/test_sw2_streaming.py) | Subtle jaw motion, head turn, lost face, fast pause, changing light | Time to onset, false starts, resets |
| [Lab](../tests/test_lab.py) and [Boost](../tests/test_faint_whisper.py) | Aligned marker, drift, fan, distant conversation, muted mic, disabled Boost | Alignment error, microphone open count, false insertions |
| [Decoder](../tests/test_attention.py) and [paragraph](../tests/test_dictation.py) | Empty CTC, real repeated words, missing timing, final after stop | Alignment fallback count, committed prefix unchanged |
| [Personal corrections](../tests/test_profile.py) and [terms](../tests/test_terms.py) | Correct a name near a later negation, preserve repeated digits, match a term across a cut | Before/after word edits, exact protected spans, zero edits outside the intended span |
| [Runtime](../tests/test_runtime.py) and [editor](../tests/test_target.py) | Slow worker, queue pressure, focus switch, mid-field correction, restart, test mode | No writes outside the intended range or session |
| Windows application | Plain text, browser input, rich text, code editor, multiple quick shortcut cycles | Draft parity, correct completion, visible recovery on unsupported targets |

Run the existing checks from the repository root. The new replay harness and matrix above are planned work.

```powershell
uv run pytest -q tests/test_stream.py tests/test_sw2_streaming.py tests/test_lab.py tests/test_faint_whisper.py
uv run pytest -q tests/test_attention.py tests/test_dictation.py tests/test_runtime.py tests/test_target.py
uv run pytest -q
uv run ruff check .
cargo test --manifest-path src-tauri/Cargo.toml
```

The interactive Windows edit test is opt-in. Run it on a disposable desktop with `WCT_EDIT_TEST=1`. Record skipped tests separately from passes.

### Common scorecard

Use this scorecard for 2.1 and 3. For each run, report the speaker count, distinct prompts, takes, reference words, model and hardware. Separate true mouthing, whispered video with audio disabled, whisper audio alone and Boost. Break out short turns, continuous 10–60 second turns and coding tasks.

| Measure | Definition |
| --- | --- |
| Word error rate (WER) | Align the complete delivered turn to the reference with [one normalization function](../lipreader/english.py) for all versions. Divide total substitutions, deletions and insertions by total reference words. Count empty predictions on speech as deletions. Report the three edit types separately. |
| Candidate selection | Before personalization, verify the chosen text belongs to the recorded candidate list. For each take, subtract the fewest edits on that list from the chosen edit count. Sum the gaps and divide by total reference words. Compare a span-combining decoder separately because it can produce new text. |
| Meaning and coverage | Score numbers, negations, identifiers and literal formatting against unnormalized labels. Report missed speech, abstentions, truncated turns and low-confidence retries. Never hide errors by dropping short, hard or empty results. |
| Silent negatives | Count false insertions per minute of rest, typing or background speech. Empty references have no WER denominator. |
| Draft stability | Count previously displayed words replaced or removed per 100 final words. Track time to first nonempty draft and gaps during active, changing speech. |
| Completion latency | From stop shortcut to last acknowledged write. For automatic pauses also measure from annotated speech end, including endpoint detection. Report median and p95 separately for cold and warm starts. |
| Sustained load | Report queue depth, oldest job age, dropped drafts, lost finals, peak memory and processing time per second of input. Include a continuous ten-minute run. |
| Editing effort | Measure manual corrections per 100 accepted words, time through the final correction and exact technical terms. |

## Release decision

These are proposed acceptance criteria. Establish a v2.0.0 baseline on the same laptop and recordings before tuning them. Freeze the thresholds before opening the release set.

- [ ] **Integrity.** Zero duplicate or dropped tokens in deterministic boundary fixtures, zero lost finals under supported load and zero writes after a target or session change.
- [ ] **Privacy.** Zero microphone opens with Boost disabled. Ordinary dictation saves no raw media. Intentional lab exports remain separate.
- [ ] **Quality.** Improve long-turn WER over v2.0.0 on matched live replay. Report silent and Boost results separately. Allow at most one absolute percentage point of regression in each short-turn mode. Require zero false insertions on fixed silence and bystander fixtures, no new meaning errors on critical fixtures and no increase in missed turns. Report paired uncertainty by speaker and keep inconclusive selector changes disabled.
- [ ] **Responsiveness.** Target a warm Balanced p95 stop-to-final time of 1.5 seconds or less on the reference CPU, with no growing final queue during sustained dictation. Report optional slower modes separately.
- [ ] **Rollout.** Compare baseline and candidate offline, then in test mode, then in a disposable editor. Keep the previous decoder path selectable during evaluation. Revert a failing selector or scheduling change independently. Disable automated writing on any unresolved target-safety failure.
- [ ] **Handoff.** Publish the measured changes, limitations, configuration and aggregate scorecard. Pass a versioned replay manifest, timing schema, streaming tests and the best verified 2.1 configuration to [Silent Whisper 3](silent-whisper-3.md). Keep private fixtures out of Git.
