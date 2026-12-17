"""Private Kaggle study of Exp 2 visual features and ranking. Never log utterances."""

import json
import math
from pathlib import Path

BASE = "lm18"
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
        raise ValueError("Study unavailable")
    Path("/kaggle/working/study.json").write_text(json.dumps(report, indent=2))
