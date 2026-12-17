# Camera-only personal calibration

Experiment 2 stays frozen. The question is whether a small correction learned from your own silent speech reduces errors on a different day, with new sentences.

## What the low published numbers mean

[Llama-AVSR, Table I](https://arxiv.org/pdf/2409.12319#page=3) reports 0.79% audio only, 0.77% audio plus video and 24.0% video only on LRS3 with 1,756 hours. The system combines Whisper audio features, AV-HuBERT visual features and Llama 3.1 8B. Most of the information behind the sub-1% figure is already available in the sound.

[Whisper-Flamingo](https://arxiv.org/pdf/2406.10082#page=3) uses gated cross-attention to bring AV-HuBERT visual features into Whisper. On clean LRS3 the paper reports 0.76% for its clean-trained audiovisual model and 0.86% after noise training. The [authors' released checkpoint](https://github.com/roudimit/whisper-flamingo) lists 0.72%. These results all use audio.

Even a video-only LRS3 run observes people speaking out loud. Our p3 data is silent mouthing, a different task. [Petridis et al.](https://arxiv.org/abs/1802.06399) found differences in visible articulation across normal, whispered and silent speech. For a model comparison, use identical clips, input modalities, segmentation and normalization. Keep microphone-assisted scores separate.

## Frozen visual baseline and ranking pilot

Private Kaggle CPU replay with Experiment 2 revision `777dc69de3253270c46351d339231b9b07564a43`. We scored seven policies against the same candidate lists. Each cell gives word errors / exact clips. The 28 personal takes cover only five distinct prompts.

| Language weighting | p3 different wording (410 words, 57 clips) | Personal (165 words, 28 clips) |
| --- | ---: | ---: |
| 0.18 baseline | 185 / 8 | 52 / 14 |
| 0.12 | 186 / 7 | 52 / 14 |
| 0.24 | 189 / 8 | 51 / 15 |
| 0.30 | 189 / 8 | 51 / 16 |
| 0.24 with lower length bonus | 189 / 8 | 51 / 15 |
| 0.18 with candidate consensus | 187 / 8 | 52 / 14 |
| 0.24 with candidate consensus | 188 / 8 | 51 / 15 |

No policy won on both sets. Keep 0.18 and compare only 0.30 as a personal challenger on B. Choosing the best available candidate with access to the reference would still leave 155 of 410 errors on p3 (37.8% WER). Better candidate generation matters more than small weight changes.

## Protocol

- **A.** Launch `Silent Calibration.cmd`. Press Space to start and stop each prompt. Mouth 60 sentences naturally and follow both idle instructions. Redo mistakes before continuing. Close and reopen to resume. No microphone, speech inference or training runs in the recorder. The app keeps grayscale 88 × 88 mouth crops at 25 Hz and a report in `.local/silent-calibration/A`.
- **Fit.** Train independent rank-eight corrections from the same initialization on nested subsets of 10, 30 and 60 speech clips. Each maps 768 visual features through eight hidden units into bounded CTC logit changes. Hold the visual encoder and attention decoder fixed. Optimize CTC loss plus a penalty for departing from the original probabilities. Use 100 updates per subset. Two synthetic updates on Kaggle verified finite normalized outputs and 46,536 trainable parameters. That check contains no personal accuracy measurement.
- **B.** Record 30 new sentences on a different day. Score four adapter sizes including zero with both ranking weights. Keep only settings with no more critical errors, no fewer exact sentences and no more activations on the two A idle checks than the unadapted baseline. Select fewest edits, then prefer more exact sentences, fewer critical errors and less adaptation. Two idle examples cannot establish a reliable false-trigger rate.
- **C.** Once the choice is frozen, record 50 fresh sentences and ten longer prompts on another day. Compare the selected configuration against the original once. Test clips are separate from calibration archives. Each take must fit within 20 seconds. This tests bounded clips, not streaming paragraph boundaries.

### Reproduction on the private research branch

For B or C launch `.venv/Scripts/python.exe -m training.silent_recorder B` or substitute C. After each complete session, run the following from the repository root with A/adapt, B/select or C/sealed. Use the same source across all three runs. The private worker uses existing Kaggle credentials. The transfer command validates the session, then sends only approved crops and metadata to private storage.

```powershell
.venv/Scripts/python.exe -m training.publish_calibration A --upload
.venv/Scripts/python.exe training/kaggle/sw4_cpu_eval/build.py --study adapt
kaggle kernels push -p .local/sw4_adapt
kaggle kernels status alisharjeell/sw4-exp2-adapt
```

Wait for each private job to complete before proceeding. The selection and final reports stay private. Do not publish personal weights or recordings.
