"""Check status of Silent Whisper 2 Kaggle 2x T4 jobs and HuggingFace checkpoints."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

HF_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
KERNELS = [
    "alisharjeell/sw2-faint-whisper-asr",
    "alisharjeell/sw2-smollm2-ger",
    "alisharjeell/sw2-silent-webcam-ft",
    "alisharjeell/sw2-hybrid-ctc-attention-train",
    "alisharjeell/sw2-vsr-llm-train",
]


def main() -> None:
    print("=== Kaggle 2x T4 Jobs ===")
    for kernel in KERNELS:
        proc = subprocess.run(
            ["kaggle", "kernels", "status", kernel],
            capture_output=True,
            text=True,
            check=False,
        )
        line = (proc.stdout or proc.stderr).strip()
        print(f"  {line}")

    print(f"\n=== HuggingFace Checkpoints ({HF_REPO}) ===")
    api = HfApi()
    info = api.model_info(HF_REPO, files_metadata=True)
    for sib in info.siblings:
        if sib.rfilename == ".gitattributes":
            continue
        print(f"  {sib.rfilename:52s} {(sib.size or 0) / 1e6:7.2f} MB")

    print("\n=== Latest Metrics ===")
    for remote in [
        "faint_whisper_v2/baseline_metrics.json",
        "faint_whisper_v2/train_metrics.json",
        "ger_v2/train_metrics.json",
        "silent_webcam_v2/baseline_metrics.json",
        "silent_webcam_v2/train_metrics.json",
        "hybrid_v2_bnfix/train_metrics.json",
    ]:
        try:
            path = Path(hf_hub_download(HF_REPO, remote))
            data = json.loads(path.read_text(encoding="utf-8"))
            print(f"--- {remote} ---")
            print(json.dumps(data, indent=2))
        except Exception as exc:  # noqa: BLE001
            print(f"--- {remote} (pending: {type(exc).__name__}) ---")


if __name__ == "__main__":
    main()
