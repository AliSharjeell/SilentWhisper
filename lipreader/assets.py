"""Fetch the pinned Auto-AVSR visual encoder and its exact token vocabulary."""

import hashlib
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
REVISION = "9359b251b8d9b8e2d63bada99013bb92eee3b087"
BASE = f"https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/{REVISION}"
FILES = {
    "tokens.json": "97f0f20cfebadaf51f7cdb9e7a26835fa0fbd6a956701434e899a4f9934d979c",
    "lipread_ctc.int8.onnx": "da02d72ee472eb3d7d50f7dd309bfe81973acb4cac8bb770dd86aa97872f195b",
}


def verify(path: Path, expected: str) -> bool:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def ensure_models(directory: Path = MODELS) -> None:
    directory.mkdir(exist_ok=True, parents=True)
    for name, digest in FILES.items():
        target = directory / name
        if target.is_file() and verify(target, digest):
            continue
        print(f"Downloading {name} (research / non-commercial weights)", file=sys.stderr)
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".part", delete=False) as out:
            temp = Path(out.name)
        try:
            with urlopen(f"{BASE}/{name}", timeout=90) as src, temp.open("wb") as out:
                while block := src.read(1024 * 1024):
                    out.write(block)
            if not verify(temp, digest):
                raise ValueError(f"SHA-256 mismatch for {name}, retry setup")
            temp.replace(target)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    ensure_models()
