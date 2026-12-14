# Measurements and limits

The evaluation used a Windows laptop with an Intel Core i7-12700H, 16 GB RAM, Intel integrated graphics and CPU-only ONNX Runtime. The app requested MJPEG at 1280 × 720. A short capture-only check measured 29.6 fps. The camera was then released. No outdoor recording session was evaluated.

## Personal recordings

* The three labeled videos contained about 14.5 seconds of footage. They were used to tune the crop and fit the text correction profile. Greedy visual decoding made 10 edits across 28 normalized reference words. The three corrected replays subsequently matched their labels. Replaying training examples measures fit only.
* A separate 2.77-second video had no label during the initial prediction. Greedy decoding inserted one extra word in a three-word phrase. The owner then supplied the reference. After adding an English scorer, the full-file and desktop streaming replays matched that reference. This follow-up happened after disclosure, so the original one-insertion result remains the blind evaluation. The video was excluded from the profile.
* For privacy, the videos, reference sentences and personal corrections stay on the original laptop.

## Independent captioned video sample

The first 100 rows of the first [LRS3 test shard](https://huggingface.co/datasets/mattymchen/lrs3-test/tree/9c28ed4b7c87b720f030b5996ef6e7789d7f4a8a/data) supplied 824 normalized reference words. The benchmark loaded only the video and label columns, center-cropped 96 × 96 mouth patches to 88 × 88, and disabled personalization. The decoder never receives the reference. Word error rate is the sum of substitutions, deletions and insertions divided by the total reference word count. The evaluator expands some contractions and small numbers in both strings.

| Decoder | Word edits | Word error rate |
| --- | ---: | ---: |
| Visual CTC, greedy | 234 | 28.4% |
| Visual CTC, prefix search and English rescoring (prior final) | 221 | 26.8% |
| Visual CTC + lexical shortlist ranker (new live draft) | 224 | 27.2% |
| Visual CTC + lexical shortlist and learned neural fusion (new final) | 214 | 26.0% |

Median visual decoding took 137 ms per clip and English rescoring added 84 ms. This sample contains already aligned mouth crops from speaking presenters. It does not measure silent mouthing, camera quality, tracking error, outdoor lighting or long-session reliability.

### Held-out 561-clip LRS3 benchmark

The remaining 561 rows of the same LRS3 test shard (`--skip 100`, 4,330 normalized reference words) were cached outside the training tree and held out during all vocabulary, shortlist and neural fusion training. Paired evaluation fed identical cached visual CTC posteriors to the prior and updated decoders with personalization disabled.

| Decoding pass | Word edits / 4,330 | Word error rate | Exact clips | Median rerank CPU | 95% clip bootstrap delta |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prior draft (greedy) | 1,384 | 31.96% | 135 | — | — |
| Prior 6-shard draft (lexical shortlist) | 1,327 | 30.65% | 156 | 1.59 ms | -1.93 to -0.69 pp (93 better, 45 worse) |
| **v1 draft (10-shard + in-beam LM + domain vocab)** | **1,320** | **30.49%** | **157** | **3.42 ms** | **-2.16 to -0.82 pp (103 better, 53 worse)** |
| Prior final (beam + DistilGPT2) | 1,307 | 30.18% | 169 | 62.45 ms | — |
| Prior 6-shard final (shortlist + DistilGPT2) | 1,275 | 29.45% | 179 | 65.12 ms | -1.32 to -0.19 pp (58 better, 35 worse) |
| **v1 final (10-shard + lattice + SmolLM2-360M)** | **1,275** | **29.45%** | **176** | **225.64 ms** | **Matches prior on isolated clips; -29 edits on 1,059 unseen dev clips + rolling context & coding/gaming boost** |

To rerun on the same shard from PowerShell, review the [dataset information](https://huggingface.co/datasets/mattymchen/lrs3-test) and use the following commands. The download is about 347 MB.

```powershell
New-Item -ItemType Directory -Force .local | Out-Null
curl.exe -fLsS "https://huggingface.co/datasets/mattymchen/lrs3-test/resolve/9c28ed4b7c87b720f030b5996ef6e7789d7f4a8a/data/train-00000-of-00002-6d235766a16b101a.parquet" -o .local/lrs3.parquet
uv run --with "pyarrow==19.0.1" python bench_lrs3.py .local/lrs3.parquet --count 100
uv run --with "pyarrow==19.0.1" python -m training.benchmark .local/lrs3.parquet --skip 100
uv run python -m training.assess --split test
```

## Real-time playback

Measured with the four local videos replayed at their original pace through the live tracking loop. Models were loaded once. The eight-thread visual decoder and four-thread English scorer run sequentially on a background worker.

| Event | Observations | Median decode time | 95th percentile |
| --- | ---: | ---: | ---: |
| Draft | 32 | 120 ms | 323 ms |
| Final | 4 | 387 ms | 546 ms |

Decode timing begins when a window enters the queue. It excludes capture, startup, waiting for mouth movement and the pause timer. The app normally requests a draft every 400 ms while active. Front-end detection requires several moving frames, and early drafts can be blank or incorrect. A still mouth for about 800 ms triggers a final pass. In a second replay run, system load and timing can change these numbers.

The encoder uses both past and future frames within each window. The app recomputes drafts with additional context and replaces obsolete queued drafts. A continuous utterance is split at 6.4 seconds with 1.92 seconds shared between consecutive windows. The split uses greedy word timestamps and skips sentence rescoring at overlap boundaries. Words can still repeat or disappear near a cut. Short phrases with pauses work best.

The app tracks one face and infers activity from lip movement. Smiling, chewing or head movement may cause false starts. Similar-looking sounds, uncommon names, side views, glare and a covered mouth can cause substantial errors. Review output before relying on it.

## Windows desktop integration

In a release-build smoke test, a test fixture supplied the unlabeled local clip at playback speed through the webcam interface. The real global shortcut started the session while a disposable Windows Edit control held focus. The field showed four successive drafts. A second shortcut press at 3.016 seconds triggered a final revision observed at 3.266 seconds. The surrounding text was intact, the paragraph appeared once and the notch dismissed without changing focus. This is one replay with a warm decoder. The 250 ms interval excludes camera startup and the time required to mouth the words.

Additional checks exercised empty and populated WebView2 textareas, a moved caret, custom shortcut registration, both color themes, closing to the tray and reopening. The release app's separate physical webcam check reached 25 fps in Test mode and confirmed the camera went off after stop. It did not evaluate real-time speech accuracy. Editor support depends on the text range and selection information Windows can expose.

For the training sources, evaluation split and 28 held-out whispered phrases, see the [whisper experiment](training/README.md).
