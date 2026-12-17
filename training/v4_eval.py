"""Silent Whisper 4 reproducible camera-only evaluation harness (Run 0 control & experiment ledger).

Replays fixed 88x88 crops (or v4 SFT Lab sessions) strictly camera-only (`audio_result is None`),
pinning exact ONNX file SHA-256 hashes, reporting raw CTC, hybrid pre-LM top-1, shipped selected,
oracle best-list WER, exact-turn rate, S/D/I breakdown, critical meaning errors, idle false
activations, and p50/p95 decode latency.

Usage:
  uv run python training/v4_eval.py --models sw3-pro --cohorts p3 personal --out .local/v4_control_baseline.json
  uv run python training/v4_eval.py --models sw3-pro --lab-dir .local/sft_lab/session_YYYYMMDD_HHMMSS
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
import sys
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from lipreader.assets import MODELS, ROOT, model_file_specs, normalize_model_id
from lipreader.english import normalize
from lipreader.language import English
from lipreader.model import Reader
from lipreader.replay import edit_breakdown
from lipreader.stream import Window
from lipreader.terms import Terms
from training.v4_contracts import detect_critical_errors, normalized_prompt_key

DEFAULT_P3_TAR = ROOT / ".local" / "unseen_silent" / "unseen_silent_webcam.tar"
DEFAULT_PERSONAL_TAR = ROOT / ".local" / "sft_lab" / "export" / "personal_sft_v2_visual.tar"
DEFAULT_SHOFO_TAR = ROOT / ".local" / "v4_pilots" / "shofo" / "shofo_pilot.tar"


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _center_crop_88(arr: np.ndarray) -> np.ndarray:
    _, h, w = arr.shape
    if h == 88 and w == 88:
        return arr
    y = max(0, (h - 88) // 2)
    x = max(0, (w - 88) // 2)
    return arr[:, y : y + 88, x : x + 88]


def load_p3_cohort(tar_path: Path = DEFAULT_P3_TAR) -> list[dict[str, Any]]:
    seen_train_prompts: set[tuple[str, ...]] = set()
    rows: list[dict[str, Any]] = []
    with tarfile.open(tar_path, "r:") as arch:
        members = {m.name: m for m in arch.getmembers()}
        for name, m in sorted(members.items()):
            if not name.endswith(".json"):
                continue
            stem = name[:-5]
            meta = json.loads(arch.extractfile(m).read().decode("utf-8"))
            txt = arch.extractfile(members[stem + ".txt"]).read().decode("utf-8").strip()
            pk = normalized_prompt_key(txt)
            if meta.get("split") in ("silent_train", "train", "seen_train"):
                seen_train_prompts.add(pk)
            if meta.get("split") != "silent_test":
                continue
            arr = np.load(io.BytesIO(arch.extractfile(members[stem + ".roi.npy"]).read()), allow_pickle=False)
            rows.append(
                {
                    "id": stem,
                    "speaker_id": str(meta.get("speaker_id") or f"storm_{meta.get('speaker', 'p3')}"),
                    "reference": txt,
                    "crops": _center_crop_88(arr),
                    "prompt_key": pk,
                }
            )
    for r in rows:
        r["exact_train_match"] = r["prompt_key"] in seen_train_prompts
    return rows


def load_personal_silent_cohort(tar_path: Path = DEFAULT_PERSONAL_TAR) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tarfile.open(tar_path, "r:") as arch:
        members = {m.name: m for m in arch.getmembers()}
        for name, m in sorted(members.items()):
            if not name.endswith(".json"):
                continue
            stem = name[:-5]
            meta = json.loads(arch.extractfile(m).read().decode("utf-8"))
            if not (
                meta.get("split") == "unseen_val"
                and meta.get("mode") == "silent"
                and not meta.get("is_dev_long")
            ):
                continue
            txt = arch.extractfile(members[stem + ".txt"]).read().decode("utf-8").strip()
            arr = np.load(io.BytesIO(arch.extractfile(members[stem + ".npy"]).read()), allow_pickle=False)
            rows.append(
                {
                    "id": stem,
                    "speaker_id": str(meta.get("speaker_id") or "personal_1"),
                    "reference": txt,
                    "crops": _center_crop_88(arr),
                    "prompt_key": normalized_prompt_key(txt),
                    "exact_train_match": False,
                }
            )
    return rows


def load_shofo_dev_cohort(tar_path: Path = DEFAULT_SHOFO_TAR) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with tarfile.open(tar_path, "r:") as arch:
        members = {m.name: m for m in arch.getmembers()}
        for name, m in sorted(members.items()):
            if not name.endswith(".json"):
                continue
            stem = name[:-5]
            meta = json.loads(arch.extractfile(m).read().decode("utf-8"))
            if meta.get("split") != "shofo_dev":
                continue
            txt = arch.extractfile(members[stem + ".txt"]).read().decode("utf-8").strip()
            arr = np.load(io.BytesIO(arch.extractfile(members[stem + ".roi.npy"]).read()), allow_pickle=False)
            rows.append(
                {
                    "id": stem,
                    "speaker_id": str(meta.get("speaker_id") or stem),
                    "reference": txt,
                    "crops": _center_crop_88(arr),
                    "prompt_key": normalized_prompt_key(txt),
                    "exact_train_match": False,
                }
            )
    return rows


def load_lab_session_cohort(lab_dir: Path, *, mode_filter: str = "silent") -> list[dict[str, Any]]:
    report_path = lab_dir / "report.json"
    if not report_path.is_file():
        raise FileNotFoundError(f"Missing report.json in {lab_dir}")
    data = json.loads(report_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for sample in data.get("samples", []):
        if mode_filter and sample.get("mode") != mode_filter:
            continue
        crops_file = Path(sample["cropsFile"])
        if not crops_file.is_file():
            crops_file = lab_dir / crops_file.name
        arr = np.load(crops_file, allow_pickle=False)
        txt = str(sample.get("target") or "").strip()
        rows.append(
            {
                "id": f"clip_{int(sample['clipIndex']):03d}_{sample.get('id', 'custom')}",
                "speaker_id": str(sample.get("speaker_id") or "personal_1"),
                "reference": txt,
                "crops": _center_crop_88(arr),
                "prompt_key": normalized_prompt_key(txt),
                "exact_train_match": False,
                "split": str(sample.get("split") or ""),
                "calibration_bucket": int(sample.get("calibrationBucket") or 0),
            }
        )
    return rows


def summarize_observations(obs: list[dict[str, Any]]) -> dict[str, Any]:
    speech = [r for r in obs if r["refWords"] > 0]
    idle = [r for r in obs if r["refWords"] == 0]
    words = sum(r["refWords"] for r in speech)
    times = [r["seconds"] * 1000.0 for r in speech]

    def _agg(field: str) -> dict[str, Any]:
        edits = sum(r[field] for r in speech)
        exact = sum(1 for r in speech if r[field] == 0)
        return {
            "edits": edits,
            "wer": round(100.0 * edits / words, 2) if words else 0.0,
            "exactClips": exact,
            "exactRate": round(100.0 * exact / len(speech), 2) if speech else 0.0,
        }

    return {
        "clips": len(speech),
        "idleClips": len(idle),
        "idleFalseActivations": sum(1 for r in idle if bool(r["selectedText"].strip())),
        "words": words,
        "distinctPrompts": len({tuple(normalize(r["reference"])) for r in speech}),
        "rawCtc": _agg("rawEdits"),
        "hybridTop1": _agg("top1Edits"),
        "selected": _agg("selectedEdits"),
        "oracleBestList": _agg("oracleEdits"),
        "substitutions": sum(r["substitutions"] for r in speech),
        "deletions": sum(r["deletions"] for r in speech),
        "insertions": sum(r["insertions"] for r in speech),
        "criticalErrors": sum(1 for r in speech if r["critical"]["critical"]),
        "negationFlips": sum(1 for r in speech if r["critical"]["negationFlip"]),
        "numberMismatches": sum(1 for r in speech if r["critical"]["numberMismatch"]),
        "medianMs": round(float(np.median(times)), 1) if times else 0.0,
        "p95Ms": round(float(np.percentile(times, 95)), 1) if times else 0.0,
    }


def evaluate_cohort(
    reader: Reader,
    english: English,
    rows: list[dict[str, Any]],
    *,
    vocabulary: list[str] | None = None,
) -> dict[str, Any]:
    english.set_terms(Terms(vocabulary or []))
    obs: list[dict[str, Any]] = []
    for idx, row in enumerate(rows, start=1):
        english.set_context("")
        t0 = time.perf_counter()
        pred = Window(row["crops"], final=True).recognize(reader, english)
        dt = time.perf_counter() - t0
        assert pred.audio_result is None, "Camera-only evaluation must never invoke audio!"
        ref = row["reference"]
        ref_norm = normalize(ref)
        top1 = pred.candidates[0] if pred.candidates else pred.ranked
        pool = {*pred.candidates, pred.raw, pred.ranked}

        bd_sel = edit_breakdown(ref, pred.ranked)
        bd_raw = edit_breakdown(ref, pred.raw)
        bd_top = edit_breakdown(ref, top1)
        oracle_edits = min(edit_breakdown(ref, cand).edits for cand in pool) if pool else bd_sel.edits
        crit = detect_critical_errors(ref, pred.ranked) if ref_norm else {
            "critical": False,
            "negationFlip": False,
            "numberMismatch": False,
            "missingIdentifiers": [],
        }
        obs.append(
            {
                "id": row["id"],
                "speaker_id": row["speaker_id"],
                "frames": len(row["crops"]),
                "refWords": len(ref_norm),
                "reference": ref,
                "rawText": pred.raw,
                "top1Text": top1,
                "selectedText": pred.ranked,
                "rawEdits": bd_raw.edits,
                "top1Edits": bd_top.edits,
                "selectedEdits": bd_sel.edits,
                "oracleEdits": oracle_edits,
                "substitutions": bd_sel.substitutions,
                "deletions": bd_sel.deletions,
                "insertions": bd_sel.insertions,
                "candidateCount": len(pred.candidates),
                "branch": pred.branch,
                "critical": crit,
                "exactTrainMatch": bool(row.get("exact_train_match", False)),
                "seconds": round(dt, 4),
            }
        )
        if idx % 20 == 0 or idx == len(rows):
            print(f"  [{idx}/{len(rows)}] evaluated", flush=True)

    result: dict[str, Any] = {"summary": summarize_observations(obs)}
    if any(r["exactTrainMatch"] for r in obs) and any(not r["exactTrainMatch"] for r in obs):
        result["byOverlap"] = {
            "exactTextMatch": summarize_observations([r for r in obs if r["exactTrainMatch"]]),
            "unseenWording": summarize_observations([r for r in obs if not r["exactTrainMatch"]]),
        }
    result["clips"] = obs
    return result


def collect_model_hashes(model_id: str, directory: Path = MODELS) -> dict[str, str | None]:
    mid = normalize_model_id(model_id)
    hashes: dict[str, str | None] = {}
    for _base, _remote, _digest, local_name, _size, _mirror in model_file_specs(mid):
        if "small_en" in local_name or "base_en" in local_name or "faint_whisper" in local_name:
            continue
        p = directory / local_name
        hashes[local_name] = _sha256_file(p if p.is_file() else MODELS / local_name)
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description="Silent Whisper 4 reproducible camera-only evaluation harness")
    parser.add_argument("--models", nargs="+", default=["sw3-pro"], help="Model IDs to evaluate (e.g. sw2 sw3-pro)")
    parser.add_argument("--models-dir", type=Path, default=MODELS, help="Optional staged models directory for visual ONNX")
    parser.add_argument(
        "--cohorts",
        nargs="*",
        default=["p3", "personal"],
        choices=["p3", "personal", "shofo"],
        help="Built-in development cohorts to replay",
    )
    parser.add_argument("--lab-dir", type=Path, default=None, help="Optional v4 SFT Lab session folder to evaluate")
    parser.add_argument("--vocab", nargs="*", default=[], help="Optional personal vocabulary terms for ablation")
    parser.add_argument("--out", type=Path, default=ROOT / ".local" / "v4_control_baseline.json")
    args = parser.parse_args()

    cohorts: dict[str, list[dict[str, Any]]] = {}
    if "p3" in args.cohorts and DEFAULT_P3_TAR.is_file():
        cohorts["p3"] = load_p3_cohort(DEFAULT_P3_TAR)
    if "personal" in args.cohorts and DEFAULT_PERSONAL_TAR.is_file():
        cohorts["personal_silent"] = load_personal_silent_cohort(DEFAULT_PERSONAL_TAR)
    if "shofo" in args.cohorts and DEFAULT_SHOFO_TAR.is_file():
        cohorts["shofo_dev"] = load_shofo_dev_cohort(DEFAULT_SHOFO_TAR)
    if args.lab_dir is not None:
        cohorts[args.lab_dir.name] = load_lab_session_cohort(args.lab_dir, mode_filter="silent")

    if not cohorts:
        raise SystemExit("No evaluation cohorts found.")

    english = English()
    payload: dict[str, Any] = {
        "createdAt": datetime.now().isoformat(timespec="seconds"),
        "gitHead": _git_head(),
        "onnxruntime": ort.__version__,
        "modelsDir": str(args.models_dir),
        "vocabulary": list(args.vocab),
        "results": {},
    }

    for model_id in args.models:
        mid = normalize_model_id(model_id)
        print(f"[v4-eval] Loading {mid} from {args.models_dir} (camera-only)...", flush=True)
        reader = Reader(directory=args.models_dir, model_id=mid)
        model_entry: dict[str, Any] = {
            "modelId": mid,
            "modelVersion": reader.model_version,
            "hashes": collect_model_hashes(mid, args.models_dir),
            "cohorts": {},
        }
        for cname, rows in cohorts.items():
            print(f"[v4-eval] Running {mid} on {cname} ({len(rows)} clips)...", flush=True)
            res = evaluate_cohort(reader, english, rows, vocabulary=args.vocab)
            s = res["summary"]
            print(
                f"  -> {cname}: raw={s['rawCtc']['wer']}% top1={s['hybridTop1']['wer']}% "
                f"sel={s['selected']['wer']}% ({s['selected']['exactClips']}/{s['clips']} exact) "
                f"oracle={s['oracleBestList']['wer']}% crit={s['criticalErrors']} "
                f"p50={s['medianMs']}ms p95={s['p95Ms']}ms",
                flush=True,
            )
            model_entry["cohorts"][cname] = res
        payload["results"][mid] = model_entry

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[v4-eval] Saved reproducible scorecard -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
