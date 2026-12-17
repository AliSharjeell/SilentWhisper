"""Private Kaggle replay of v3 and two v4 visual exports. Persist only aggregate counts."""

import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

SOURCES = {}
BUILD_ID = None
STUDY = None
OWNER = "alisharjeell/"
CHECKPOINTS = OWNER + "silent-whisper-v4-checkpoints"
V3 = "8f6470de5c30bda13b1f3fe28d9b89a022bda71a"
EXP2 = "777dc69de3253270c46351d339231b9b07564a43"
SETS = {
    "p3": (
        "silent-whisper-v2-unseen-web",
        "cebb2df3b29ce5fe03c0f3da8d6b2486f03b4227",
        "unseen_silent_webcam.tar",
    ),
    "personal": (
        "silent-whisper-v2-personal-sft",
        "3900068c2fea8de3a2476b7a9b3f30b675027049",
        "personal_sft_v2_visual.tar",
    ),
    "shofo": (
        "silent-whisper-v4-shofo-pilot",
        "0b89db3b61220cd87cffd022c85c3531b3589d90",
        "shofo_pilot.tar",
    ),
}


def paired_change(rows, previous, current, group):
    """Resample paired prompts (or creators) so repeated takes stay together."""
    import numpy as np

    groups = {}
    gains = []
    for row, old, new in zip(rows, previous, current, strict=True):
        if old["reference"] != row["reference"] or new["reference"] != row["reference"]:
            raise ValueError("Mismatched replay order")
        delta = new["selectedEdits"] - old["selectedEdits"]
        gains.append(delta)
        totals = groups.setdefault(row[group], [0, 0])
        totals[0] += delta
        totals[1] += old["refWords"]
    counts = np.array(list(groups.values()))
    draws = np.random.default_rng(42).integers(len(groups), size=(10000, len(groups)))
    diffs, words = counts[draws].sum(axis=1).T
    return {
        "groupBy": group,
        "groups": len(groups),
        "improved": sum(d < 0 for d in gains),
        "tied": gains.count(0),
        "worsened": sum(d > 0 for d in gains),
        "werChangePoints": round(100 * sum(gains) / int(counts[:, 1].sum()), 2),
        "interval95": np.percentile(100 * diffs / words, [2.5, 97.5]).round(2).tolist(),
    }


def replay(tmp):
    for name, source in SOURCES.items():
        path = tmp / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source, encoding="utf-8")
    sys.path.insert(0, str(tmp))
    os.environ["HF_HOME"] = str(tmp / "hf")
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from huggingface_hub import HfApi, hf_hub_download

    from lipreader.language import English
    from lipreader.model import Reader
    from training import v4_eval as ev

    auth = next(Path("/kaggle/input").rglob("sw2-hf-auth/hf_token.txt"))
    token = auth.read_text().strip()
    api = HfApi(token=token)
    prefix = "exp3_shofo_full_unfreeze"
    if not api.model_info(CHECKPOINTS).private:
        raise RuntimeError("Require private checkpoints")

    def exported_revision():
        required = {
            prefix + "/onnx_parity.json",
            prefix + "/best/sw4_encoder_ctc.int8.onnx",
            prefix + "/best/sw4_decoder_attn.int8.onnx",
        }
        for _ in range(45):
            info = api.model_info(CHECKPOINTS)
            if not info.private:
                raise RuntimeError("Require private checkpoints")
            if required.issubset(f.rfilename for f in info.siblings):
                return info.sha
            print("Baselines scored. Waiting for the private export.", flush=True)
            time.sleep(60)
        raise TimeoutError("Experiment 3 export incomplete")

    def fetch(repo, name, revision, kind="model"):
        return Path(hf_hub_download(repo, name, repo_type=kind, token=token, revision=revision))

    shared = tmp / "shared"
    shared.mkdir()
    for name in [
        "smollm2_360m_int8.onnx",
        "smollm2_config.json",
        "smollm2_tokenizer.json",
        "tokens.json",
    ]:
        (shared / name).symlink_to(fetch(OWNER + "SilentWhisper3", name, V3))
    english = English(directory=shared, threads=2)
    if STUDY:
        from training.sw4_study import run

        for part in ("encoder_ctc", "decoder_attn"):
            path = fetch(CHECKPOINTS, f"exp2_unfreeze_shofo250/best/sw4_{part}.int8.onnx", EXP2)
            (shared / f"sw3_{part}.int8.onnx").symlink_to(path)
        reader = Reader(threads=2, directory=shared, model_id="sw3-pro")
        if reader.attention is None:
            raise RuntimeError("Missing visual decoder")
        run(STUDY, reader, english, fetch, SETS, api, BUILD_ID, EXP2)
        return
    cohorts = {}
    loaders = {
        "p3": ev.load_p3_cohort,
        "personal": ev.load_personal_silent_cohort,
        "shofo": ev.load_shofo_dev_cohort,
    }
    for name, (dataset, sha, filename) in SETS.items():
        cohorts[name] = loaders[name](fetch(OWNER + dataset, filename, sha, "dataset"))
    if [len(cohorts[k]) for k in ("p3", "personal", "shofo")] != [80, 28, 109]:
        raise RuntimeError("Unexpected evaluation manifest")
    if len({row["speaker_id"] for row in cohorts["shofo"]}) != 12:
        raise RuntimeError("Unexpected Shofo development creator count")
    if sum(r["exact_train_match"] for r in cohorts["p3"]) != 23:
        raise RuntimeError("Unexpected p3 prompt overlap")

    report = {
        "source": BUILD_ID,
        "onnxruntime": ev.ort.__version__,
        "datasets": SETS,
        "language": V3,
    }
    observations = {}
    for label, directory, sha in [
        ("v3_rescored", None, V3),
        ("exp2", "exp2_unfreeze_shofo250", EXP2),
        ("exp3", prefix, None),
    ]:
        if sha is None:
            sha = exported_revision()
        bundle = tmp / label
        bundle.mkdir()
        (bundle / "tokens.json").symlink_to(shared / "tokens.json")
        result = {"revision": sha, "hashes": {}, "scores": {}}
        for part in ("encoder_ctc", "decoder_attn"):
            name = f"sw3_{part}.int8.onnx"
            if directory:
                file = fetch(CHECKPOINTS, f"{directory}/best/sw4_{part}.int8.onnx", sha)
            else:
                file = fetch(OWNER + "SilentWhisper3", name, sha)
            result["hashes"][name] = ev._sha256_file(file)
            (bundle / name).symlink_to(file)
        reader = Reader(threads=2, directory=bundle, model_id="sw3-pro")
        if reader.attention is None:
            raise RuntimeError("Missing attention decoder")
        for key, rows in cohorts.items():
            scored = ev.evaluate_cohort(reader, english, rows)
            observations[label, key] = scored["clips"]
            result["scores"][key] = scored["summary"]
            if key == "p3":
                result["scores"].update(scored["byOverlap"])
            print(label, key, scored["summary"]["selected"], flush=True)
        report[label] = result
        del reader
        if label == "exp3":
            for baseline in ["v3_rescored", "exp2"]:
                changes = report[f"exp3_vs_{baseline}"] = {}
                for key, rows in cohorts.items():
                    old = observations[baseline, key]
                    new = observations[label, key]
                    group = "speaker_id" if key == "shofo" else "prompt_key"
                    changes[key] = paired_change(rows, old, new, group)
                    if key == "p3":
                        unseen = [i for i, r in enumerate(rows) if not r["exact_train_match"]]
                        changes["unseenWording"] = paired_change(
                            [rows[i] for i in unseen],
                            [old[i] for i in unseen],
                            [new[i] for i in unseen],
                            group,
                        )
        Path("/kaggle/working/camera_scores.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    if not Path("/kaggle/input").is_dir() or not SOURCES:
        raise SystemExit("Build with build.py and run exclusively on Kaggle")
    if hashlib.sha256(json.dumps(SOURCES, sort_keys=True).encode()).hexdigest() != BUILD_ID:
        raise RuntimeError("Bundled source mismatch")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "onnxruntime>=1.21,<2",
            "tokenizers",
            "sentencepiece",
            "huggingface_hub",
        ],
        check=True,
    )
    with TemporaryDirectory() as workspace:
        replay(Path(workspace))
