# Silent Whisper 4 camera-only trials

## What changes when we scale the video data?

Experiment 2 used the first 250 Shofo videos. Experiment 3 extended the source list to 900 videos across three archives, including standard-definition footage. The trainer accepted **7,253 training clips from 858 creators** and kept **109 development clips from 12 other creators** separate. Video counts describe the source list. Some recordings yielded no usable examples.

Shofo shows people speaking aloud. Ignoring the audio gives the model visual practice, but people can move their mouths differently when they speak silently. We therefore evaluate both kinds of input separately. The expanded training mix also includes 7,954 LRS3 examples, 239 personal training clips, 159 StormHacks clips, 100 confusable examples and 12 other examples.

## How we choose a checkpoint

The [Kaggle trainer](../training/kaggle/sw4_visual_exp3/train_sw4_exp3.py) updates the upper six encoder blocks, upper two decoder blocks and low-rank adapters. At the end of each of five epochs, it scores the visual decoder before English language rescoring.

1. Reject a checkpoint if it transcribes any of the 20 silence checks or exceeds the starting LRS3 word error rate by more than 1.5 percentage points.
2. Among the remaining checkpoints, minimize a weighted word error rate (WER) across p3 different wording (45%), Shofo development (35%) and personal silent clips (20%).
3. Merge adapters and quantize matrix multiplications in the selected encoder and decoder. Replay the exported pair with the same language model used for the other candidates.

These sets influence checkpoint selection. Even the LRS3 split called `test` in the trainer is a development check here. Reserve new speakers, prompts and recording days before claiming an improvement for new users.

### Training results on 17 December 2026

Kaggle ran five epochs using the training code at `7c2a24a`. All five passed the silence and LRS3 checks. Epoch 4 had the lowest weighted WER. Epoch 5 improved on Shofo but regressed on personal silent speech.

| Epoch | p3 | Different wording | Personal silent | Shofo | LRS3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 48.88% | 56.59% | 40.61% | 36.30% | 27.74% |
| 2 | 45.13% | 50.73% | 40.00% | 34.64% | 27.84% |
| 3 | 42.14% | 49.51% | 36.97% | 34.22% | 27.69% |
| **4** | **40.64%** | **48.05%** | **35.76%** | **34.05%** | **27.64%** |
| 5 | 40.82% | 48.05% | 36.97% | 33.80% | 27.74% |

Use these scores only for checkpoint selection. The trainer uses a simple word pattern (534 p3 words). The app expands numbers and contractions (535 words), runs quantized graphs and applies language rescoring. Future training should share the app's normalization rules and verify split membership before launch.

The trainer logged a learning-rate step before the first optimizer update. Mixed precision can skip an update on overflow. Subsequent code checks the gradient scale before advancing the schedule. This change was made after launch and did not affect the scores above.

## Final camera-only replay

**Keep Experiment 2 as the research baseline.** The 900-video run missed both targets. It improved slightly on muted voiced footage but lost ground on both silent sets. Neither candidate is ready to replace the installed app.

Each cell shows word errors and WER with the same decoder on one Kaggle CPU worker.

| Set | v3 rescored | Experiment 2 (250 videos) | Experiment 3 (900 videos) |
| --- | ---: | ---: | ---: |
| p3, 535 words | 231 (43.18%) | **200 (37.38%)** | 206 (38.50%) |
| ↳ Different wording, 410 words | 212 (51.71%) | **185 (45.12%)** | 189 (46.10%) |
| ↳ Repeated wording, 125 words | 19 (15.20%) | **15 (12.00%)** | 17 (13.60%) |
| Personal silent, 165 words | 56 (33.94%) | **52 (31.52%)** | 56 (33.94%) |
| Shofo, 1,251 words | 492 (39.33%) | 453 (36.21%) | **446 (35.65%)** |

Compared with Experiment 2, Experiment 3 improved 6 p3 clips, tied 63 and worsened 11. Exact sentences fell from 24 to 23. Both got only 8 of 57 different-wording clips exactly right. The 28 personal clips cover just five distinct prompts.

The paired intervals for changes in WER all cross zero. They span −1.62 to +3.95 percentage points for p3, −2.20 to +4.12 for different wording, −3.59 to +8.61 for personal and −1.73 to +0.55 for Shofo. These results do not establish that more footage hurts. The added videos also changed source quality and training mix.

**Next experiment.** Start from Experiment 2. Collect 60 genuinely silent prompts in session A. Compare no adaptation, vocabulary only and visual adapters trained on nested sets of 10, 30 and 60 prompts. Select on a separate day B and evaluate once on untouched day C with disjoint prompts. Keep training and scoring on Kaggle. Record both exact sentences and errors involving numbers or negations.

Investigate ranking separately. On the 57 different-wording clips, choosing the best available candidate with reference access would reduce Experiment 2 from 185 to 155 errors. Reaching 163 would require recovering 22 of those 30 errors. This is a diagnostic ceiling, not an achievable score guarantee. Fit any ranker on separate data.

The exported graphs total 421.04 MB at private revision `8a7709ac56eb67738ef93ab66acf1d7963a8af49`. The INT8 check added one edit over epoch 4 before language rescoring. The comparison used the evaluator at `e476ed5`.

## How to reproduce the comparison

Build the [private evaluation script](../training/kaggle/sw4_cpu_eval/evaluate.py) from the repository root. Building packages source only. The Kaggle CPU worker fetches the private inputs, runs inference and writes aggregate results.

```powershell
python training/kaggle/sw4_cpu_eval/build.py
kaggle kernels push -p .local/sw4_cpu_eval
kaggle kernels status alisharjeell/sw4-camera-only-cpu-eval
kaggle kernels output alisharjeell/sw4-camera-only-cpu-eval -p .local/sw4_staging/exp3_scores --file-pattern 'camera_scores.json'
```

The worker requires private dataset and checkpoint access. It pins baseline revisions and records the selected export revision, model hashes and runtime source digest. Keep the worker and research artifacts private.

Each run uses one final window per clip, no microphone, no vocabulary hints and empty prior text. The current decoder rescores all three models. This measures recognition on stored mouth crops. Live tracking, sentence boundaries, typing latency and laptop performance require separate tests.

Of the 80 p3 clips, 23 repeat training wording from that archive. The other 57 exclude those exact matches. This filter does not rule out similar text or matches elsewhere. Both slices come from the same speaker. The targets require **at most 187 edits across 535 words** overall and **at most 163 across 410 words** on the different-wording slice.

The paired comparison resamples normalized prompts for silent clips and creators for Shofo, keeping each group's clips together across models. It reports the middle 95% of 10,000 resampled WER differences. Negative changes favor Experiment 3. These intervals describe variation within the sampled groups and cannot measure uncertainty across new silent speakers.
