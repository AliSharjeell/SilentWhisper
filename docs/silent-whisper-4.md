# Silent Whisper 4 — Dictation with the microphone off

**Research plan and v3 audit · 16 December 2026 · English · Windows laptop webcam**

**Decision. Spend the next training budget on the lip reader.** On the 80-clip webcam set, v3 got 18 sentences exactly right. Even if it could always pick the best sentence it already proposed, it would get only 25 right. For 55 clips the correct sentence was missing altogether. A better language model can help choose among alternatives, but we need to give it better alternatives first.

The product goal is to finish a message, email or coding request as quickly and accurately by mouthing it as someone else could by dictating aloud. The first milestone is much closer to home. Can a new user mouth a *new* sentence, on an ordinary laptop, with noticeably fewer corrections than v3?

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
