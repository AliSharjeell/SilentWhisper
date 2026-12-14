"""Download pinned training sources into the ignored local workspace."""

import hashlib
import json
import re
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen

from lipreader.assets import ROOT, verify

DATA = ROOT / ".local"
LRS = "TheNHz/ellipsis-lrs3-B-roicore"
LRS_REV = "659df956a0e9ab3d302bcb151dac446bb3b4ca31"
HEARD = "eschmechel/heard-lipread-pairs"
HEARD_REV = "765c9c4a8831c32a9e0f099a587bd2705f616cc4"
SHARDS = [
    "fb92e4016d5537e5ff4b980a4b50973abfeb668bc1b61293cfbe1d907715a16d",
    "e2b338194a604e2ca92683c9aa499e70d9e5c79e829bab13cf7280bec89f86bc",
]
EXTRA_SHARDS = [
    "996ddc67550e1dc5c980070c76ba5ab6bcfd43c5b51d2319841c505d138bb2ea",
    "6a06ace4a901a5ba12f5f5e2d21ad0500787807c8b4cc612658bf328794263e3",
    "2089dfc6a9e09d991b6fec7d8c5a9db11ac0dadfeff2ad81641ebb3c64fe1895",
    "4f7e35e352536586d229a4709521cfeac2addfb4620dd8715d4af840508d1966",
    "a8a77326a495d42028c2e9bcef722625bb62ba616f286073f424b2d1c183c678",
    "6de23ab12d7d851248f0c52f59174d870e800575b2733bbee98af489deebbbfb",
    "05d69b3bfc71ccdbe3bca3aec0db015bcb3c126246ddb415d10e72825e95b7fc",
    "d1b3548259b845ed1eb3c88577a7c25812b8bbccf13fff671c8feaa2cd033402",
]


def fetch(url: str, target: Path, sha: str):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and verify(target, sha):
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, suffix=".part", delete=False) as stream:
        temp = Path(stream.name)
    try:
        print("Downloading", target.name, flush=True)
        with urlopen(url, timeout=180) as src, temp.open("wb") as out:
            shutil.copyfileobj(src, out, length=1024 * 1024)
        if not verify(temp, sha):
            raise ValueError(f"Digest mismatch for {target.name}")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def videos(start=0, end=2):
    for i in range(start, end):
        digest = (SHARDS + EXTRA_SHARDS)[i]
        fetch(
            f"https://huggingface.co/datasets/{LRS}/resolve/{LRS_REV}/gate_off/shard-{i:06}.tar",
            DATA / f"train{i}.tar",
            digest,
        )


def main():
    videos()
    fetch(
        "https://raw.githubusercontent.com/mpc001/auto_avsr/"
        "182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model",
        DATA / "unigram.model",
        "2c1d648ccf5fdce6612ecbea2ffbd1cab5aabc90458781186175c3911c4bdb1e",
    )
    api = f"https://huggingface.co/api/datasets/{HEARD}/revision/{HEARD_REV}?blobs=true"
    with urlopen(api, timeout=45) as src:
        files = json.load(src)["siblings"]
    for item in files:
        name = item["rfilename"]
        if not re.fullmatch(r"pairs/[a-f0-9T-]+\.(json|npz)", name):
            continue
        url = f"https://huggingface.co/datasets/{HEARD}/resolve/{HEARD_REV}/{name}"
        target = DATA / "heard" / Path(name).name
        if "lfs" in item:
            fetch(url, target, item["lfs"]["sha256"])
        else:
            with urlopen(url, timeout=45) as src:
                data = src.read()
            header = f"blob {len(data)}\0".encode()
            if hashlib.sha1(header + data).hexdigest() != item["blobId"]:
                raise ValueError(f"Bad annotation {name}")
            target.parent.mkdir(exist_ok=True)
            target.write_bytes(data)


if __name__ == "__main__":
    main()
