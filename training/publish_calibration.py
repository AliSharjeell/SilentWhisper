"""Explicit private transfer of one completed silent session. Never export full frames."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from training.silent_recorder import ROOT
from training.sw4_adapter import DATA, PACKS, validate
from training.v4_export_calibration import _load_session_records, write_calibration_tar


def collect(session):
    folder = ROOT / session
    data = json.loads((folder / "report.json").read_text())
    allowed = {p["id"] for p in PACKS[session]}
    for sample in data["samples"]:
        if sample["id"] not in allowed or sample["split"] != PACKS[session][0]["split"]:
            raise ValueError("Prompt from a different session")
        if (
            sample.get("mode") != "silent"
            or sample.get("audioFile")
            or sample.get("faintWhisperEnabled")
        ):
            raise ValueError("Audio is not allowed")
        if (
            sample.get("crops112File")
            or sample.get("lowerFace64File")
            or Path(sample["cropsFile"]).resolve() != (folder.resolve() / (sample["id"] + ".npy"))
        ):
            raise ValueError("Only local 88px mouth crops are eligible")
    records = _load_session_records(folder, PACKS[session][0]["split"])
    validate([(r["meta"], r["arr88"]) for r in records], session)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", choices=PACKS)
    parser.add_argument("--upload", action="store_true")
    args = parser.parse_args()
    sessions = "ABC"[: "ABC".index(args.session) + 1]
    records = {s: collect(s) for s in sessions}
    validate([(r["meta"], r["arr88"]) for pack in records.values() for r in pack], sessions)
    print("Validated", args.session, len(records[args.session]), "takes")
    if args.upload:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(DATA, repo_type="dataset", private=True, exist_ok=True)
        info = api.dataset_info(DATA)
        if not info.private:
            raise RuntimeError("Private storage required")
        filename = f"exp2/{args.session}.tar"
        if any(f.rfilename == filename for f in info.siblings):
            raise RuntimeError("Refusing to overwrite an existing session")
        if args.session == "C" and not any(
            f.rfilename == "exp2/selection.json" for f in info.siblings
        ):
            raise RuntimeError("Freeze selection on B before transferring C")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mouth.tar"
            write_calibration_tar(records[args.session], path)
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=filename,
                repo_id=DATA,
                repo_type="dataset",
                parent_commit=info.sha,
            )


if __name__ == "__main__":
    main()
