# Silent Whisper

Mouth English words to a laptop webcam and watch the draft update in a focused Windows text field. A Tauri app runs a local visual decoder with no microphone.

## Start on Windows

Double-click **Start Webcam to Text.cmd** and wait for **Model ready**. The camera stays off until a session starts.

1. **Check framing.** Choose **Preview camera** or **Test mode**. Face the camera in even light. Outdoors, try open shade. The white lip markers turn green when speech starts. Stop the test before switching to another app.
2. **Start typing.** Focus an empty text field or place a single caret in a draft. Press the shortcut displayed in the sidebar. The app tries Ctrl+Space, Ctrl+Shift+Space and Alt+Shift+Space in order if a key is taken. Click the shortcut to record a different combination. Press Escape to cancel.
3. **Wait for the notch to say it is ready**, then mouth short phrases at a natural pace. Brief pauses give the English scorer time to revise the words. Live text in the field can change substantially as more frames arrive.
4. **Press the shortcut again.** The last phrase is finalized in place. Review it before sending anything. The app never presses Enter. Closing the window keeps the shortcut available from the tray. Choose **Quit** in the tray menu to exit completely.

The shortcut starts an isolated camera test when the app itself is in focus. **Replay test.mp4** appears in Test mode when that file is in the project root. Neither test path types externally. **Settings** lets you choose a camera index, mirrored preview, light, dark or Windows appearance, and a local **Personal vocabulary** list of preferred names and compounds (such as `GitHub` or `New York`) that bias visually matching candidates without inventing unrelated words.

Windows UI Automation verifies the original window, focused edit control, selection and nearby text before each revision. Classic Edit controls use native text replacement. Other compatible editors use selected text ranges and Unicode keyboard input. Keep the caret still and avoid typing or changing focus while dictating. Password fields, selected text, inaccessible controls, elevated apps and some rich text editors may be unsupported. A warning means external typing stopped. Finish the session, check the partial text, then use **Copy** if needed. Live drafts are visible to the destination application, which may autosave them.

**Whisper mode** is experimental. It lowers the mouth movement threshold and enables a small trained visual adapter. The held-out evaluation found no reliable accuracy gain. Start with normal mode and try Whisper if small movements go undetected. See [training and evaluation](training/README.md).

Lip reading is ambiguous. Watch for missing or inserted words, names and numbers. Check important text before using it. See [measurements and limits](MEASUREMENTS.md).

## Privacy and local files

The recognition path uses only video. It reads no microphone or audio stream, saves no webcam recording, and sends no video or text to a service. The app keeps a short window of mouth crops in memory. Copied text goes to the system clipboard.

The first setup downloads dependencies and about 289 MB of model files. Once installed, the launcher works offline. The model loader verifies pinned SHA-256 hashes. Recordings, pretrained models and personal profiles are excluded from Git. The small shared whisper adapter ships as numeric weights. The app stores explicit correction fragments in `.local/profile.json` and `.local/whisper-profile.json`. Move these aside while the app is closed to reset personalization. **Clear transcript** keeps learned corrections. The latest session stays in memory until another begins or the app quits. Preferences live in `%APPDATA%\com.alisharjeell.webcamtotext\settings.json`. Model startup diagnostics go to `.local/engine.log`.

## Set up a fresh checkout

Use Windows 11 with WebView2, [uv](https://docs.astral.sh/uv/), Node.js 22.12 or newer, Rust MSVC and Visual Studio C++ Build Tools with a Windows SDK. The launcher can build the app on first run. To build manually, run these commands from the project folder.

```powershell
uv sync --frozen --python 3.12
uv run python -m lipreader.assets
npm ci
npm run release
& ".\Start Webcam to Text.cmd"
```

The executable expects the project, Python environment and local models together. After native or frontend changes, quit the app and run `npm run release` again. For a development build use `npm start`. The earlier standalone Python viewer remains available via `uv run python -m lipreader app`. If the camera fails to open, check Windows camera access for desktop apps and close other camera programs.

Run `.\scripts\install-shortcut.ps1` after the release build to add **Silent Whisper** to the current user's Windows Start menu. The shortcut points to this checkout. Keep the project in place.

## Replay and integrate

```powershell
uv run python -m lipreader app --video test.mp4
uv run python -m lipreader read test.mp4
uv run python -m lipreader read test.mp4 --raw
uv run python -m lipreader stream --video test.mp4
uv run python -m lipreader stream --whisper
uv run python -m lipreader stream
```

`read` treats up to 20 seconds as one phrase. `stream` works for longer files or live camera input. It emits one JSON object per update on stdout. Replace the current draft when `final` is false, then append the completed text once when `final` is true. `time` is the source time in seconds and `decode_ms` includes decoder queue time. `raw` is the greedy visual hypothesis. The `--raw` switch disables the English scorer and personal profile. Diagnostics go to stderr. Stop a terminal session with Ctrl + C.

## Teach personal vocabulary

In **Test mode**, start a webcam test, mouth one short phrase and stop. Edit an incorrect word in the transcript and choose **Save correction**. Matching context around the correction helps it generalize. Whisper tests teach a separate text profile that is used only for Whisper mode in the desktop app. Replay and live typing sessions cannot save corrections.

For batch training, place short, clearly labeled MP4s in `recordings`. Each filename should contain exactly the words mouthed in the video, such as `please call rose tonight.mp4`. Include one phrase per file. Keep evaluation clips separate. The stem `test` is reserved.

```powershell
$clips = Get-ChildItem -File -Path .\recordings -Filter *.mp4
uv run python -m lipreader fit $clips.FullName
```

The default adds examples. Use `fit --reset` only to replace the entire profile. Training compares the filename with several visual decodes, including the pause detector's crop and a mirrored view. It learns small substitutions with neighboring word context. A correction can fail to match a new take or be applied in the wrong context. The pretrained neural weights remain fixed.

## Model sources

* [Auto-AVSR](https://github.com/mpc001/auto_avsr) by Ma et al. provides the visual recognition architecture. This project uses [eschmechel's quantized ONNX encoder and CTC head](https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx). Its model card restricts the weights to research and non-commercial use.
* [MediaPipe](https://github.com/google-ai-edge/mediapipe) Face Mesh provides local landmarks. The app estimates roll and scale from the eyes, smooths the mouth position and extracts grayscale 88 × 88 patches at 25 Hz.
* [DistilGPT2](https://huggingface.co/distilbert/distilgpt2) via [Xenova's ONNX export](https://huggingface.co/Xenova/distilgpt2) combines with a compact spoken-English lexicon (`lipreader/spoken-en.npz`, 131,086 spellings from CMUdict and Claire Dialogue English) and learned two-stage ranker (`lipreader/ranking.json`) to score visual candidates. Live drafts run the fast lexical ranker directly, and pauses run neural fusion over up to eight shortlisted alternatives. It cannot freely generate completions. A learned personal correction takes precedence when it matches.
* [ONNX Runtime](https://onnxruntime.ai/) runs both models on CPU. No GPU or API key is required.

## Development

```powershell
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
cargo fmt --manifest-path src-tauri/Cargo.toml --check
npm run desktop
```

The Python suite runs without a camera, downloads or personal recordings after dependency installation. Set `$env:WCT_EDIT_TEST='1'` on an interactive Windows desktop to also exercise live revisions in a disposable native edit window.
