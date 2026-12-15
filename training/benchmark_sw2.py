"""Benchmark Silent Whisper 2 (Hybrid CTC + Attention + SmolLM2) on local CPU.

Measures:
  - Exact WER & exact-clip count on the untouched 561-clip LRS3 held-out test set
  - Effective throughput (WPM) & median CPU latency (encoder, attention beam, SmolLM2)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq

from lipreader.assets import MODELS
from lipreader.english import errors, normalize
from lipreader.language import English
from lipreader.model import FPS, Reader, greedy

from .data import center
from .fetch import DATA


def load_held_out(parquet_path: Path, skip: int = 100, limit: int | None = None):
    source = pq.ParquetFile(parquet_path)
    count = 0
    for idx, batch in enumerate(source.iter_batches(batch_size=1, columns=["video", "label"])):
        if idx < skip:
            continue
        video = batch.column("video")[0]
        shape = (len(video), len(video[0]), len(video[0][0]))
        pixels = video.values.flatten().flatten().to_numpy().reshape(shape).astype(np.uint8)
        yield center(pixels), batch.column("label")[0].as_py()
        count += 1
        if limit is not None and count >= limit:
            break


def run_benchmark(
    parquet_path: Path,
    models_dir: Path,
    *,
    beam_size: int = 4,
    threads: int = 8,
    limit: int | None = None,
    use_lm: bool = True,
):
    reader = Reader(threads=threads, directory=models_dir)
    english = English() if use_lm else None
    if reader.attention is None:
        raise RuntimeError(
            f"SW2 ONNX models not found in {models_dir}. "
            "Expected sw2_encoder_ctc.int8.onnx and sw2_decoder_attn.int8.onnx."
        )

    total_words = 0
    total_frames = 0
    ctc_edits = hybrid_edits = lm_edits = 0
    ctc_exact = hybrid_exact = lm_exact = 0
    enc_ms, att_ms, lm_ms = [], [], []
    n_clips = 0

    for idx, (crops, ref_text) in enumerate(load_held_out(parquet_path, limit=limit), 1):
        ref = normalize(ref_text)
        t0 = perf_counter()
        enc_feat, log_probs = reader.predict_features(crops)
        t1 = perf_counter()
        ctc_text = greedy(log_probs, reader.tokens)
        hyps = reader.decode_hybrid(enc_feat, log_probs, beam_size=beam_size)
        t2 = perf_counter()
        hybrid_text = hyps[0][0] if hyps else ctc_text

        final_text = hybrid_text
        if english and len(hyps) > 1:
            scores = english.scores([t for t, _ in hyps])
            if scores is not None:
                best = int(
                    np.argmax(
                        [
                            sc + 0.06 * (float(lm) / max(1, len(txt.split())))
                            for (txt, sc), lm in zip(hyps, scores, strict=True)
                        ]
                    )
                )
                final_text = hyps[best][0]
        t3 = perf_counter()

        enc_ms.append((t1 - t0) * 1000.0)
        att_ms.append((t2 - t1) * 1000.0)
        lm_ms.append((t3 - t2) * 1000.0)

        e_c = errors(ref, normalize(ctc_text))
        e_h = errors(ref, normalize(hybrid_text))
        e_l = errors(ref, normalize(final_text))
        ctc_edits += e_c
        hybrid_edits += e_h
        lm_edits += e_l
        ctc_exact += int(e_c == 0)
        hybrid_exact += int(e_h == 0)
        lm_exact += int(e_l == 0)
        total_words += len(ref)
        total_frames += len(crops)
        n_clips = idx

        if idx % 25 == 0:
            print(
                f"[{idx}] CTC={100*ctc_edits/total_words:.2f}% | "
                f"Hybrid={100*hybrid_edits/total_words:.2f}% | "
                f"Hybrid+SmolLM2={100*lm_edits/total_words:.2f}% | "
                f"med_ms enc={np.median(enc_ms):.1f} att={np.median(att_ms):.1f} lm={np.median(lm_ms):.1f}",
                flush=True,
            )

    total_compute_s = (sum(enc_ms) + sum(att_ms) + sum(lm_ms)) / 1000.0
    total_video_s = total_frames / float(FPS)
    max_cpu_wpm = (total_words / max(1e-6, total_compute_s)) * 60.0
    rtf = total_compute_s / max(1e-6, total_video_s)
    summary = {
        "clips": n_clips,
        "words": total_words,
        "ctc_wer": round(100.0 * ctc_edits / max(1, total_words), 3),
        "ctc_exact": ctc_exact,
        "hybrid_wer": round(100.0 * hybrid_edits / max(1, total_words), 3),
        "hybrid_exact": hybrid_exact,
        "hybrid_lm_wer": round(100.0 * lm_edits / max(1, total_words), 3),
        "hybrid_lm_exact": lm_exact,
        "median_enc_ms": round(float(np.median(enc_ms)), 2),
        "median_att_ms": round(float(np.median(att_ms)), 2),
        "median_lm_ms": round(float(np.median(lm_ms)), 2),
        "cpu_rtf": round(rtf, 3),
        "max_cpu_throughput_wpm": round(max_cpu_wpm, 1),
    }
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, default=DATA / "lrs3.parquet")
    parser.add_argument("--models", type=Path, default=MODELS)
    parser.add_argument("--beam", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-lm", action="store_true")
    args = parser.parse_args()
    run_benchmark(
        args.parquet,
        args.models,
        beam_size=args.beam,
        threads=args.threads,
        limit=args.limit,
        use_lm=not args.no_lm,
    )
