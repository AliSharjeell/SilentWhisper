# Webcam to Text

Mouth a short English phrase to your laptop camera. A green draft changes as you speak. Pause with your lips still for about a second to move it into the editable transcript.

## Start on Windows

Double-click **Start Webcam to Text.cmd**. The camera turns on when the window opens. **Stop camera** releases it. **Keep on top** keeps the transcript visible while you use another app.

1. Sit facing the camera, with your mouth inside the white marks. They turn green when lip movement starts a phrase.
2. Use steady, even light. Outdoors, face open shade and avoid backlighting. Aim for 25–30 fps. Move closer if the app asks.
3. Mouth words at a natural pace. Brief pauses between phrases give the English model a chance to resolve ambiguous words.
4. Review the transcript. Use **Copy text** and paste with **Ctrl + V**. Copying excludes unfinished drafts. The app never sends messages or types into other applications on its own.

**Ctrl + Enter** toggles the camera and **Ctrl + Shift + C** copies the transcript while this window has focus. You can edit the text directly. **Correct last** also teaches the local profile a correction when enough surrounding words match.

Lip reading is ambiguous. Watch for missing or inserted words, names and numbers. The footer shows the original reading when the final text changes. Check important text before using it. See [measurements and limits](MEASUREMENTS.md).

## Privacy and local files

The recognition path uses only video. It reads no microphone or audio stream, saves no webcam recording, and sends no video or text to a service. The app keeps a short window of mouth crops in memory. Copied text goes to the system clipboard.

The first setup downloads dependencies and about 289 MB of model files. Once installed, the launcher works offline. The model loader verifies pinned SHA-256 hashes. Videos, weights, benchmarks and personal corrections are ignored by Git. The local profile stores **text fragments** from corrections in `.local/profile.json`. Close the app and move that file aside to disable personalization. **Clear** clears the current transcript while keeping learned corrections.

## Set up a fresh checkout

Install [uv](https://docs.astral.sh/uv/) on Windows. The launcher can create the environment, or run these commands in PowerShell from the project folder.

```powershell
uv sync --frozen --python 3.12
uv run python -m lipreader.assets
uv run python -m lipreader
```

Choose a different camera with `uv run python -m lipreader app --camera 1`. For a slower CPU, try `uv run python -m lipreader --threads 4 app`. If the camera fails to open, check Windows camera access for desktop apps and close other programs using it.

## Replay and integrate

```powershell
uv run python -m lipreader app --video test.mp4
uv run python -m lipreader read test.mp4
uv run python -m lipreader read test.mp4 --raw
uv run python -m lipreader stream --video test.mp4
uv run python -m lipreader stream
```

`read` treats up to 20 seconds as one phrase. `stream` works for longer files or live camera input. It emits one JSON object per update on stdout. Replace the current draft when `final` is false, then append the completed text once when `final` is true. `time` is the source time in seconds and `decode_ms` includes decoder queue time. `raw` is the greedy visual hypothesis. The `--raw` switch disables the English scorer and personal profile. Diagnostics go to stderr. Stop a terminal session with Ctrl + C.

## Teach personal vocabulary

Use **Correct last** or place short, clearly labeled MP4s in `recordings`. Each filename should contain exactly the words mouthed in the video, such as `please call rose tonight.mp4`. Include one phrase per file. Keep evaluation clips separate. The stem `test` is reserved.

```powershell
$clips = Get-ChildItem -File -Path .\recordings -Filter *.mp4
uv run python -m lipreader fit $clips.FullName
```

The default adds examples. Use `fit --reset` only to replace the entire profile. Training compares the filename with several visual decodes, including the pause detector's crop and a mirrored view. It learns small substitutions with neighboring word context. A correction can fail to match a new take or be applied in the wrong context. The pretrained neural weights remain fixed.

## Model sources

* [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al. provides the visual recognition architecture. This project uses [eschmechel's quantized ONNX encoder and CTC head](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx). Its model card restricts the weights to research and non-commercial use.
* [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face Mesh provides local landmarks. The app estimates roll and scale from the eyes, smooths the mouth position and extracts grayscale 88 × 88 patches at 25 Hz.
* [DistilGPT2](https://huggingface.co/distilbert/distilgpt2) via [Xenova's ONNX export](https://huggingface.co/Xenova/distilgpt2) scores a limited set of visual candidates at phrase boundaries. It cannot freely generate completions. A learned personal correction takes precedence when it matches.
* [ONNX Runtime](https://onnxruntime.ai/) runs both models on CPU. No GPU or API key is required.

## Development

```powershell
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

The test suite runs without a camera, downloads or personal recordings after dependency installation.
