"""Private Kaggle study of Exp 2 visual features and ranking. Never log utterances."""

import json
import math
from pathlib import Path

BASE = "lm18"
# Only this challenger improved personal exact matches by two in the 85-clip pilot.
DEV_POLICIES = [BASE, "lm30"]
POLICIES = [BASE, "lm12", "lm24", "lm30", "lm24-short", "lm18-vote", "lm24-vote"]


def choose(candidates, fallback, policy):
    # No reference text is available here. Reweight only existing hypotheses.
    if not candidates:
        return fallback
    weight = int(policy[2:4]) / 100
    prior = 2.0 if policy.endswith("-short") else 2.5
    scores = []
    for text, visual, lm in candidates:
        n = max(1, len(text.split()))
        scores.append(visual + weight * (lm + prior * n) / (n**0.45))
    if policy.endswith("-vote"):
        from lipreader.replay import edit_breakdown

        peak = max(scores)
        probs = [math.exp((s - peak) / 0.5) for s in scores]
        risks = [
            sum(
                p * edit_breakdown(other, text).edits
                for (other, _, _), p in zip(candidates, probs, strict=True)
            )
            / sum(probs)
            for text, _, _ in candidates
        ]
        scores = [s - 0.25 * r for s, r in zip(scores, risks, strict=True)]
    return candidates[max(range(len(scores)), key=scores.__getitem__)][0]


def compare(rows, reader, english, policies, adapter=None):
    from lipreader.english import normalize
    from lipreader.replay import edit_breakdown
    from lipreader.stream import Window
    from training.v4_contracts import detect_critical_errors

    report = {
        p: {
            "words": 0,
            "edits": 0,
            "exact": 0,
            "critical": 0,
            "idleErrors": 0,
            "speech": 0,
            "idle": 0,
        }
        for p in policies
    }
    for i, row in enumerate(rows, 1):
        english.set_context("")
        candidates = []
        frames = row["crops"]
        if len(frames) > 500:
            raise ValueError("Long clip requires a separate streaming test")
        pred = Window(frames, final=True).recognize(
            adapter or reader, english, rank_observer=candidates.extend
        )
        if pred.audio_result is not None or choose(candidates, pred.ranked, BASE) != pred.ranked:
            raise ValueError("Decoder parity failure")
        for p in policies:
            hyp = choose(candidates, pred.ranked, p)
            ref = row["reference"]
            s = report[p]
            if not ref:
                s["idle"] += 1
                s["idleErrors"] += int(bool(hyp.strip()))
                continue
            edits = edit_breakdown(ref, hyp).edits
            s["edits"] += edits
            s["words"] += len(normalize(ref))
            s["exact"] += int(edits == 0)
            s["speech"] += 1
            s["critical"] += int(detect_critical_errors(ref, hyp)["critical"])
        if i % 10 == 0:
            print("Scored", i, "of", len(rows), flush=True)
    for s in report.values():
        s["wer"] = round(100 * s["edits"] / s["words"], 2)
    return report


def run(study, reader, english, fetch, sets, api, digest, revision):
    if not Path("/kaggle/input").is_dir():
        raise RuntimeError("Kaggle only")
    from training import v4_eval as ev

    report = {"source": digest, "baseline": revision}
    if study == "rank":
        for name, loader in [
            ("p3", ev.load_p3_cohort),
            ("personal", ev.load_personal_silent_cohort),
        ]:
            dataset, sha, filename = sets[name]
            rows = loader(fetch("alisharjeell/" + dataset, filename, sha, "dataset"))
            if name == "p3":
                rows = [r for r in rows if not r["exact_train_match"]]
            if len(rows) != {"p3": 57, "personal": 28}[name]:
                raise ValueError("Cohort mismatch")
            report[name] = compare(rows, reader, english, POLICIES)
            print(name, report[name], flush=True)
    elif study == "smoke":
        import numpy as np

        from training.sw4_adapter import VisualResidual, train

        rng = np.random.default_rng(123)
        rows = [
            {
                "split": "synthetic",
                "reference": t,
                "crops": rng.integers(20, 220, (40, 88, 88), dtype=np.uint8),
            }
            for t in ["please help", "send it", "hello there", "close the window"]
        ]
        down, up = train(rows, reader, smoke=True)
        _, scores = VisualResidual(reader, (down, up)).predict_features(rows[0]["crops"])
        if (
            not np.isfinite(scores).all()
            or not np.any(up)
            or not np.allclose(np.exp(scores).sum(1), 1, atol=1e-4)
        ):
            raise ValueError("Invalid adapter outputs")
        report["smoke"] = {"parameters": int(down.size + up.size), "synthetic": True}
    else:
        calibration(study, reader, english, api, fetch, report)
    Path("/kaggle/working/study.json").write_text(json.dumps(report, indent=2))


def select(scores):
    original = scores["0"][BASE]
    options = []
    for size, policies in scores.items():
        for policy, m in policies.items():
            if (
                m["critical"] <= original["critical"]
                and m["exact"] >= original["exact"]
                and m["idleErrors"] <= original["idleErrors"]
            ):
                options.append(
                    (m["edits"], -m["exact"], m["critical"], int(size), policy != BASE, policy)
                )
    _, _, _, size, _, policy = min(options)
    return {"size": size, "policy": policy}


def calibration(study, reader, english, api, fetch, report):
    import io

    import numpy as np
    from huggingface_hub import CommitOperationAdd

    from training.sw4_adapter import DATA, VisualResidual, load, train

    info = api.dataset_info(DATA)
    if not info.private:
        raise RuntimeError("Private calibration storage required")
    files = {f.rfilename for f in info.siblings}

    def read(name):
        return fetch(DATA, "exp2/" + name, info.sha, "dataset")

    def upload(items):
        api.create_commit(
            repo_id=DATA,
            repo_type="dataset",
            parent_commit=info.sha,
            operations=[
                CommitOperationAdd(path_in_repo="exp2/" + k, path_or_fileobj=v)
                for k, v in items.items()
            ],
            commit_message="Camera-only personal calibration " + study,
        )

    def adapted(size):
        if not size:
            return reader
        with np.load(read(f"adapter-{size}.npz"), allow_pickle=False) as a:
            return VisualResidual(reader, (a["down"], a["up"]))

    def check(parent):
        if parent["baseline"] != report["baseline"] or parent["source"] != report["source"]:
            raise ValueError("Frozen model or source changed")

    report["inputRevision"] = info.sha
    if study == "adapt":
        if "exp2/fit.json" in files:
            raise ValueError("Adapters already frozen")
        rows = load(read("A.tar"), "A")
        outputs = {}
        for size in (10, 30, 60):
            subset = [r for r in rows if r["reference"] and 0 < r["bucket"] <= size]
            if len(subset) != size:
                raise ValueError("Invalid bucket membership")
            down, up = train(subset, reader)
            buf = io.BytesIO()
            np.savez(buf, down=down, up=up)
            outputs[f"adapter-{size}.npz"] = buf.getvalue()
            print("Trained", size, flush=True)
        report["hashes"] = [r["hash"] for r in rows]
        outputs["fit.json"] = json.dumps(report).encode()
        upload(outputs)
        del report["hashes"]
    elif study == "select":
        if "exp2/selection.json" in files or "exp2/C.tar" in files:
            raise ValueError("Selection closed")
        fit = json.loads(read("fit.json").read_text())
        check(fit)
        dev = load(read("B.tar"), "B")
        if set(fit["hashes"]).intersection(r["hash"] for r in dev):
            raise ValueError("Repeated clips")
        idle = [r for r in load(read("A.tar"), "A") if not r["reference"]]
        report["results"] = {
            str(size): compare(dev + idle, reader, english, DEV_POLICIES, adapted(size))
            for size in (0, 10, 30, 60)
        }
        report["winner"] = select(report["results"])
        report["hashes"] = fit["hashes"] + [r["hash"] for r in dev]
        upload({"selection.json": json.dumps(report).encode()})
        del report["hashes"]
    elif study == "sealed":
        if "exp2/final.json" in files:
            raise ValueError("Test already scored")
        frozen = json.loads(read("selection.json").read_text())
        check(frozen)
        test = load(read("C.tar"), "C")
        if set(frozen["hashes"]).intersection(r["hash"] for r in test):
            raise ValueError("Repeated clips")
        winner = frozen["winner"]
        report["winner"] = winner
        report["control"] = compare(test, reader, english, [BASE])
        report["selected"] = compare(
            test, reader, english, [winner["policy"]], adapted(winner["size"])
        )
        upload({"final.json": json.dumps(report).encode()})
    else:
        raise ValueError("Unknown experiment")
