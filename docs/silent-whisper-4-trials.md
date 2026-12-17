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
