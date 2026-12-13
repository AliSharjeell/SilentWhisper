# Whisper adaptation

The desktop app ships a 677-parameter residual network with a 22-input, 24-hidden-unit, 5-output architecture. It adjusts the CTC blank, token confidence and token shape contributions per frame. The visual encoder stays frozen. Training optimizes transcript-level CTC loss on the CPU. Inference uses NumPy and the exported numeric weights. This small adapter can reweight likely alternatives, but it cannot recover a sound with no visible cue.

## Sources and splits

| Source | Training clips | Validation | Held-out whisper test |
| --- | ---: | ---: | ---: |
| [LRS3 presenter crops](https://huggingface.co/datasets/TheNHz/ellipsis-lrs3-B-roicore) | 1,788 | 202 | — |
| [Heard silent webcam pairs](https://huggingface.co/datasets/eschmechel/heard-lipread-pairs) | 9 | — | — |
| [Close Whisper](https://archive.org/details/asmr-close-whisper-soft-whisper-random-ramble) and [Jules ASMR](https://archive.org/details/jules-asmr-helping-relieve-you-from-stress) | 105 | 31 | 28 |
| Total | 1,902 | 233 | 28 |

The training set has 161,405 video frames at 25 Hz, about 108 minutes before oversampling. Multiple excerpts come from the same recording. The presenter corpus contains natural changes in pose and speaking style. Camera angles were neither labeled nor evaluated separately. The two whisper sources contain about 26 minutes of footage before filtering. Only 10,884 frames, about 7.3 minutes, made it into the whisper training split. No user video or local personal profile enters this experiment.

Presenter splits are by talk. Identical silent crops are deduplicated. For the two external whisper recordings, the preparation step uses a local audio captioner for approximate English word timestamps and a periodicity filter to remove likely voiced passages. It rejects low-confidence captions, poor tracking, very little mouth motion and blurry or dark crops. Whisper labels can still be wrong. Visual training and runtime consume no audio. The final fifth of each whisper recording is reserved with a one-second exclusion on each side of the boundary. The validation subset is selected by hashing earlier clips. Test and training share speakers, so this experiment cannot measure performance on new speakers.

## Measurements

The run used 15 epochs, a fixed seed of 324, AdamW and fourfold sampling of whisper clips. The best combined validation loss was at epoch 15. Whisper validation loss went from 3.738 to 3.633, and ordinary speech validation loss from 1.048 to 1.057. A validation sweep chose adapter strength 0.5, English weight 0.25 and word bonus 8 for Whisper mode. On 245 validation words the chosen settings made 123 edits, tied with a configuration using no adapter. Default settings made 127 edits.

| Held-out decoding | Edits / 287 words | Word error rate |
| --- | ---: | ---: |
| Original visual draft | 179 | 62.4% |
| Adapted visual draft | 178 | 62.0% |
| Original final with English scoring | 179 | 62.4% |
| Whisper final with English scoring | 180 | 62.7% |

The held-out result shows **no demonstrated improvement in final accuracy**. The experiment uses 28 pre-segmented phrases and cached top-48 visual candidates. It excludes the live mouth-motion trigger and personal corrections. Whisper mode also lowers that trigger from 0.032 to 0.022 to pick up smaller movements. It may trigger on smiles or other motion. Normal mode remains the default.

## Reproduce locally

Run from the project root after installing the app dependencies and model assets. The sources are third-party research material. Review their terms before reuse. Raw videos, labels, checkpoints and caches remain outside Git. Start with a fresh cache if changing data or crop settings. The cache keys use clip identifiers.

```powershell
uv run python -m training.fetch
uv run python -m training.cache .local/train0.tar .local/train1.tar .local/heard
```

The original whisper sources are [ramble.mp4](https://archive.org/download/asmr-close-whisper-soft-whisper-random-ramble/ASMR%20CLOSE%20WHISPER%20%7Bsoft%20whisper%20random%20ramble%7D.mp4) and [jules.mp4](https://archive.org/download/jules-asmr-helping-relieve-you-from-stress/Jules_ASMR-Helping-Relieve-You-From-Stress-soft-whispers-rambles.ia.mp4). Place them in `.local/whisper` using those names. Use FFmpeg and place the four model files from [faster-whisper-base.en](https://huggingface.co/Systran/faster-whisper-base.en/tree/3d3d5dee26484f91867d81cb899cfcf72b96be6c) in `.local/labeler`. Only these third-party files require the audio preprocessing step.

```powershell
$ramble = ".local/whisper/ramble.mp4"
$jules = ".local/whisper/jules.mp4"
foreach ($video in @($ramble, $jules)) {
    uv run --with faster-whisper==1.2.1 python -m training.caption $video
}
uv run --with scipy python -m training.voices $ramble $jules
uv run python -m training.mouths $ramble --stride 2
uv run python -m training.mouths $jules --stride 3
uv run python -m training.whispers .local/whisper/ramble.jsonl .local/whisper/jules.jsonl
uv run --with torch==2.6.0 --with sentencepiece python -m training.train --epochs 15
uv run python -m training.tune
uv run python -m training.export .local/epochs/best.npz --scale 0.5 --output .local/candidate.json
uv run python -m training.evaluate --adapter .local/candidate.json --split whisper_dev
uv run python -m training.evaluate --adapter .local/candidate.json --split test
```

Use validation scores for model selection and reserve fresh recordings for future tests. The app loads `lipreader/whisper.json`. Exporting a candidate into `.local` leaves that file unchanged.
