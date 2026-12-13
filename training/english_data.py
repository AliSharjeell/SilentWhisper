"""Pinned sources for the English vocabulary and conversational context model."""

from .fetch import DATA, fetch, videos

TEXT = DATA / "english"
CLAIRE = (
    "https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-0.1/"
    "resolve/549b9247e47043cd4272108d38388af7ea7241fb/EN/"
)
CMU = "https://raw.githubusercontent.com/cmusphinx/cmudict/74790861f652b15e4ac49015a90074ad62a27690"
CORPORA = {
    "AMI": "b7dd8cf60fefe484e14536d4565aa1aa7669aae14d0568d44eb8a503f8068eb5",
    "ICSI": "7299d98111d989ebc0c4c3a08f7253a86bee17d986193e249aaa1992480ac3c1",
    "DailyDialog": "3a6b8cdc2abd198c38e8060fac0c09848a0ce680e31c0ed9de8f4afbbc575ba2",
    "OANC_Switchboard": "bc82bc023bfff7408cf5996e240f9caf996ee9e55a500b7f1bebce998f3e4f4b",
    "BNC": "e13ebd6682b9a84b898b2e4a4e1d07c386272147be5ad66098c730929880b2b3",
}


def fetch_text():
    fetch(
        CMU + "/cmudict.dict",
        TEXT / "cmudict.txt",
        "81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22",
    )
    for name, digest in CORPORA.items():
        fetch(CLAIRE + name + "/train.txt", TEXT / f"{name}.txt", digest)


if __name__ == "__main__":
    fetch_text()
    videos(0, 6)
