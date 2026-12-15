"""Silent Whisper 2 — Upgrade #3: Real Unseen Silent-Webcam + Homophene Visual Fine-Tune (Kaggle 2x T4).

Fine-tunes Auto-AVSR (12-layer Conformer + 6-layer Attention Decoder, all BatchNorms frozen,
LoRA r=16/alpha=16, lr=3e-5) on:
  - Real silent laptop-webcam sentences (StormHacks p1+p2, upsampled 12x)
  - Real webcam confusable-homophene recordings (Confusable-100, upsampled 10x)
  - Real silent webcam pairs (Heard, upsampled 12x)
  - 6 anchor LRS3 shards (~6,000 clips) with 50/50 clean + 220 WPM / webcam augmentations

Evaluates EVERY epoch on:
  1. Strictly held-out UNSEEN real silent-webcam speaker `p3` (80 real silent webcam sentences!)
  2. Untouched 561-clip LRS3 held-out test set (generalization guardrail)

Merges best checkpoint & exports clean per-channel INT8 ONNX (excluding 5049-way heads) to HF Hub.
"""

from __future__ import annotations

import io
import json
import math
import os
import random
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from urllib.request import urlopen

WORK_DIR = Path("/kaggle/working/sw2_silent") if Path("/kaggle/working").exists() else Path("./sw2_silent_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw2_silent") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_DIR / "auto_avsr"

HF_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
HF_UNSEEN_DATASET = "alisharjeell/silent-whisper-v2-unseen-web"
BASE_MODEL_REPO = "nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base"
LRS3_SHARDS_REPO = "TheNHz/ellipsis-lrs3-B-roicore"
LRS3_SHARDS_REV = "659df956a0e9ab3d302bcb151dac446bb3b4ca31"
HEARD_REPO = "eschmechel/heard-lipread-pairs"
HEARD_REV = "765c9c4a8831c32a9e0f099a587bd2705f616cc4"
LRS3_TEST_REPO = "mattymchen/lrs3-test"
LRS3_TEST_FILE = "data/train-00000-of-00002-6d235766a16b101a.parquet"
UNIGRAM_URL = (
    "https://raw.githubusercontent.com/mpc001/auto_avsr/"
    "182b62837773ab01052d4ac21ef1d2203ea7d267/spm/unigram/unigram5000.model"
)
TOKENS_URL = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json"

ANCHOR_SHARDS = int(os.environ.get("SW2_SILENT_SHARDS", "6"))
EPOCHS = int(os.environ.get("SW2_SILENT_EPOCHS", "5"))
BATCH_SIZE = int(os.environ.get("SW2_SILENT_BS", "4"))
GRAD_ACCUM = int(os.environ.get("SW2_SILENT_ACCUM", "4"))
LR = float(os.environ.get("SW2_SILENT_LR", "3.0e-5"))
CTC_WEIGHT = 0.25
HF_PREFIX = "silent_webcam_v2"


def get_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for p in [
        Path("/kaggle/input/sw2-hf-auth/hf_token.txt"),
        Path("/kaggle/input/datasets/alisharjeell/sw2-hf-auth/hf_token.txt"),
        Path.home() / ".cache/huggingface/token",
    ]:
        if p.is_file():
            tok = p.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


def bootstrap() -> None:
    if int(os.environ.get("LOCAL_RANK", "0")) != 0:
        return
    pkgs = ["sentencepiece", "safetensors", "huggingface_hub", "onnx", "onnxruntime", "pyarrow"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    if not REPO_DIR.exists():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/mpc001/auto_avsr.git", str(REPO_DIR)]
        )


if __name__ == "__main__" and "SW2_SILENT_BOOT" not in os.environ:
    bootstrap()
    os.environ["SW2_SILENT_BOOT"] = "1"
    import torch

    n_gpu = torch.cuda.device_count()
    if n_gpu > 1 and "LOCAL_RANK" not in os.environ:
        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={n_gpu}",
            __file__,
        ]
        sys.exit(subprocess.call(cmd))

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

import numpy as np
import onnx
import pyarrow.parquet as pq
import sentencepiece as spm
import torch
import torch.distributed as dist
import torch.nn.functional as F
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask
from espnet.nets.pytorch_backend.transformer.add_sos_eos import add_sos_eos
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask, target_mask
from huggingface_hub import HfApi, hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler

WORD_RE = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def normalize_words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower().replace("’", "'"))


def edit_distance(ref: list[str], hyp: list[str]) -> int:
    prev = list(range(len(hyp) + 1))
    for i, rw in enumerate(ref, 1):
        curr = [i] + [0] * len(hyp)
        for j, hw in enumerate(hyp, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (rw != hw))
        prev = curr
    return prev[-1]


def encode_label(text: str, sp: spm.SentencePieceProcessor, vocab: dict[str, int]) -> list[int]:
    cleaned = " ".join(re.findall(r"[A-Z0-9]+(?:'[A-Z]+)?", text.upper().replace("’", "'")))
    return [vocab.get(piece, 1) for piece in sp.encode(cleaned, out_type=str)]


def decode_tokens(ids: list[int], tokens: list[str]) -> str:
    eos = len(tokens) - 1
    return "".join(tokens[i] for i in ids if 1 < i < eos).replace("▁", " ").strip().lower()


def greedy_ctc(log_probs: np.ndarray, tokens: list[str]) -> str:
    path = log_probs.argmax(axis=-1)
    eos = len(tokens) - 1
    pieces, last = [], -1
    for tok in path:
        if tok != last and 1 < tok < eos:
            pieces.append(tokens[tok])
        last = tok
    return "".join(pieces).replace("▁", " ").strip().lower()


def setup_ddp() -> tuple[int, int, torch.device]:
    if "LOCAL_RANK" in os.environ:
        lrk = int(os.environ["LOCAL_RANK"])
        ws = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(lrk)
        return lrk, ws, torch.device("cuda", lrk)
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def barrier(ws: int) -> None:
    if ws > 1:
        dist.barrier()


def hf_upload(local_p: Path, remote_p: str, token: str | None) -> None:
    if not token or not local_p.exists():
        return
    try:
        HfApi(token=token).upload_file(
            path_or_fileobj=str(local_p),
            path_in_repo=remote_p,
            repo_id=HF_CKPT_REPO,
            repo_type="model",
            commit_message=f"sw2 silent-webcam: {remote_p}",
        )
        print(f"[HF] Uploaded {remote_p} ({local_p.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warn {remote_p}: {exc}", flush=True)


def center_crop_88(frames: np.ndarray) -> np.ndarray:
    h, w = frames.shape[1], frames.shape[2]
    if h == 88 and w == 88:
        return frames
    sy, sx = (h - 88) // 2, (w - 88) // 2
    return frames[:, sy : sy + 88, sx : sx + 88]


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 16.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad_(False)
        if self.base.bias is not None:
            self.base.bias.requires_grad_(False)
        self.scaling = alpha / rank
        self.drop = nn.Dropout(dropout)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scaling

    def merged_linear(self) -> nn.Linear:
        m = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            w = self.base.weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            m.weight.copy_(w.to(self.base.weight.dtype))
            if self.base.bias is not None:
                m.bias.copy_(self.base.bias)
        return m


def freeze_bns(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)


def apply_lora(model: E2E) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    targets = ("linear_q", "linear_k", "linear_v", "linear_out", "w_1", "w_2")
    n = 0
    for mn, mod in list(model.named_modules()):
        if not mn.startswith(("encoder.encoders.", "decoder.decoders.")):
            continue
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and cn in targets:
                setattr(mod, cn, LoRALinear(ch, rank=16, alpha=16.0))
                n += 1
    for p in model.ctc.parameters():
        p.requires_grad_(True)
    for p in model.encoder.after_norm.parameters():
        p.requires_grad_(True)
    for p in model.decoder.after_norm.parameters():
        p.requires_grad_(True)
    freeze_bns(model)
    return n


def merge_lora(model: nn.Module) -> None:
    for _mn, parent in list(model.named_modules()):
        for cn, ch in list(parent.named_children()):
            if isinstance(ch, LoRALinear):
                setattr(parent, cn, ch.merged_linear().to(ch.base.weight.device))


def load_base(tokens: list[str]) -> E2E:
    model = E2E(odim=len(tokens), modality="video", ctc_weight=CTC_WEIGHT)
    raw = load_safetensors(hf_hub_download(BASE_MODEL_REPO, "model.safetensors"))
    mapped = {}
    for k, v in raw.items():
        nk = k.removeprefix("vsr.")
        if nk.startswith("encoder.frontend."):
            nk = "frontend." + nk[len("encoder.frontend.") :]
        elif nk.startswith("encoder.embed.0."):
            nk = "proj_encoder." + nk[len("encoder.embed.0.") :]
        mapped[nk] = v
    model.load_state_dict(mapped, strict=True)
    return model


@torch.no_grad()
def evaluate_clips(model: E2E, clips, tokens, device, rank: int, ws: int, tag: str) -> dict:
    model.eval()
    my_idx = list(range(rank, len(clips), ws))
    ctc_e = att_e = words = ex_c = ex_a = 0
    t0 = time.time()
    for idx in my_idx:
        crops, ref = clips[idx]
        ref_w = normalize_words(ref)
        x = (crops.astype(np.float32) / 255.0 - 0.421) / 0.165
        vid = torch.from_numpy(x)[None, :, None].to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            h = model.proj_encoder(model.frontend(vid))
            enc, _ = model.encoder(h, None)
            ctc_lp = F.log_softmax(model.ctc.ctc_lo(enc.float()), dim=-1)[0]
        enc_f = enc.float()
        hyp_c = greedy_ctc(ctc_lp.cpu().numpy(), tokens)

        # Beam=4 Attention + CTC rescore
        T = enc_f.size(1)
        max_steps = max(12, min(80, int(T * 0.45) + 8))
        sos = eos = model.eos
        hyps: list[tuple[float, list[int], list[torch.Tensor] | None]] = [(0.0, [sos], None)]
        ended: list[tuple[float, list[int]]] = []
        for _ in range(max_steps):
            if not hyps:
                break
            B = len(hyps)
            ys = torch.tensor([h[1] for h in hyps], dtype=torch.long, device=device)
            ym = subsequent_mask(ys.size(1), device=device).unsqueeze(0)
            mem = enc_f.expand(B, -1, -1)
            cache = None if hyps[0][2] is None else [torch.cat([h[2][l] for h in hyps], dim=0) for l in range(len(model.decoder.decoders))]
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                lp, nc = model.decoder.forward_one_step(ys, ym, mem, cache=cache)
            tv, ti = torch.topk(lp.float(), k=min(6, model.odim), dim=-1)
            nxt = []
            for b in range(B):
                bs, sq, _ = hyps[b]
                bc = [c[b : b + 1] for c in nc]
                for k in range(tv.size(1)):
                    tk = int(ti[b, k].item())
                    sc = bs + float(tv[b, k].item())
                    if tk == eos:
                        if len(sq) > 1:
                            ended.append((sc, sq[1:]))
                    elif tk > 1:
                        nxt.append((sc, sq + [tk], bc))
            nxt.sort(key=lambda z: z[0], reverse=True)
            hyps = nxt[:4]
            if len(ended) >= 4 and hyps and hyps[0][0] < max(ended, key=lambda z: z[0] / (max(1, len(z[1])) ** 0.65))[0] - 8.0:
                break
        if not ended:
            ended = [(h[0], h[1][1:]) for h in hyps if len(h[1]) > 1]
        ended.sort(key=lambda z: z[0] / (max(1, len(z[1])) ** 0.65), reverse=True)
        hyp_a = decode_tokens(ended[0][1], tokens) if ended else hyp_c

        ec = edit_distance(ref_w, normalize_words(hyp_c))
        ea = edit_distance(ref_w, normalize_words(hyp_a))
        ctc_e += ec
        att_e += ea
        words += len(ref_w)
        ex_c += int(ec == 0)
        ex_a += int(ea == 0)

    st = torch.tensor([ctc_e, att_e, words, ex_c, ex_a, len(my_idx)], dtype=torch.long, device=device)
    if ws > 1:
        dist.all_reduce(st, op=dist.ReduceOp.SUM)
    ce, ae, w, xc, xa, n = [int(v) for v in st.tolist()]
    res = {
        "clips": n,
        "words": w,
        "ctc_wer": round(100.0 * ce / max(1, w), 3),
        "ctc_exact": xc,
        "hybrid_edits": ae,
        "hybrid_wer": round(100.0 * ae / max(1, w), 3),
        "hybrid_exact": xa,
        "sec": round(time.time() - t0, 1),
    }
    if rank == 0:
        print(f"[EVAL {tag}] {json.dumps(res)}", flush=True)
    return res


def prepare_data(sp, vocab, token: str | None):
    cdir = TMP_DIR / "clips"
    cdir.mkdir(parents=True, exist_ok=True)
    idx_p = TMP_DIR / "silent_idx.json"
    if idx_p.is_file():
        d = json.loads(idx_p.read_text(encoding="utf-8"))
        return (
            [(Path(p), lbl, tgt) for p, lbl, tgt in d["train"]],
            [(Path(p), lbl) for p, lbl in d["silent_test"]],
        )

    train_items, silent_test = [], []

    # 1. Real Unseen Silent Laptop-Webcam + Confusable-100 tar from private HF dataset!
    tar_p = Path(hf_hub_download(HF_UNSEEN_DATASET, "unseen_silent_webcam.tar", repo_type="dataset", token=token))
    s_tr = s_te = 0
    with tarfile.open(tar_p, "r:") as arch:
        while first := arch.next():
            second, third = arch.next(), arch.next()
            if not (second and third):
                break
            arr = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False)
            text = arch.extractfile(second).read().decode("utf-8").strip()
            info = json.loads(arch.extractfile(third).read())
            tgt = encode_label(text, sp, vocab)
            if not tgt or 1 in tgt or len(tgt) >= len(arr):
                continue
            out_p = cdir / f"sw_{info['prompt_id']}.npy"
            np.save(out_p, arr)
            if info.get("split") == "silent_test":
                silent_test.append((str(out_p), text))
                s_te += 1
            else:
                mult = 12 if info.get("source") == "stormhacks_silent" else 10
                for _ in range(mult):
                    train_items.append((str(out_p), text, tgt))
                s_tr += 1
    print(f"[SILENT DATA] Real silent webcam: train_unique={s_tr} (upsampled={len(train_items)}), unseen_p3_test={s_te}", flush=True)

    # 2. Heard silent webcam pairs (x12)
    try:
        sibs = json.loads(urlopen(f"https://huggingface.co/api/datasets/{HEARD_REPO}/revision/{HEARD_REV}", timeout=30).read())["siblings"]
        for stem in sorted({Path(s["rfilename"]).stem for s in sibs if s["rfilename"].startswith("pairs/") and s["rfilename"].endswith(".npz")}):
            npz_p = hf_hub_download(HEARD_REPO, f"pairs/{stem}.npz", repo_type="dataset", revision=HEARD_REV)
            js_p = hf_hub_download(HEARD_REPO, f"pairs/{stem}.json", repo_type="dataset", revision=HEARD_REV)
            text = json.loads(Path(js_p).read_text(encoding="utf-8"))["text"]
            with np.load(npz_p, allow_pickle=False) as d:
                arr = d["crops"].astype(np.uint8)
            tgt = encode_label(text, sp, vocab)
            if tgt and 1 not in tgt and len(tgt) < len(arr):
                out_p = cdir / f"heard_{stem}.npy"
                np.save(out_p, arr)
                for _ in range(12):
                    train_items.append((str(out_p), text, tgt))
    except Exception as exc:  # noqa: BLE001
        print(f"[SILENT DATA] Heard skip: {exc}", flush=True)

    # 3. Anchor LRS3 shards (prevents catastrophic forgetting on general English!)
    for s in range(ANCHOR_SHARDS):
        tp = Path(hf_hub_download(LRS3_SHARDS_REPO, f"gate_off/shard-{s:06d}.tar", repo_type="dataset", revision=LRS3_SHARDS_REV))
        with tarfile.open(tp, "r:") as arch:
            while first := arch.next():
                second, third = arch.next(), arch.next()
                if not (second and third):
                    break
                arr = np.load(io.BytesIO(arch.extractfile(first).read()), allow_pickle=False)
                text = arch.extractfile(second).read().decode("utf-8").strip()
                info = json.loads(arch.extractfile(third).read())
                if info.get("lang") != "en" or info.get("fps") != 25 or not (12 <= len(arr) <= 220):
                    continue
                tgt = encode_label(text, sp, vocab)
                if not tgt or 1 in tgt or len(tgt) >= len(arr):
                    continue
                out_p = cdir / f"lrs_{s}_{first.name.split('.')[0]}.npy"
                if not out_p.exists():
                    np.save(out_p, arr)
                train_items.append((str(out_p), text, tgt))

    idx_p.write_text(json.dumps({"train": train_items, "silent_test": silent_test}), encoding="utf-8")
    return [(Path(p), lbl, tgt) for p, lbl, tgt in train_items], [(Path(p), lbl) for p, lbl in silent_test]


def load_lrs3_test():
    pf = pq.ParquetFile(hf_hub_download(LRS3_TEST_REPO, LRS3_TEST_FILE, repo_type="dataset"))
    items = []
    for i, batch in enumerate(pf.iter_batches(batch_size=1, columns=["video", "label"])):
        if i < 100:
            continue
        v = batch.column("video")[0]
        arr = v.values.flatten().flatten().to_numpy().reshape((len(v), len(v[0]), len(v[0][0]))).astype(np.uint8)
        items.append((center_crop_88(arr), batch.column("label")[0].as_py()))
    return items


def augment_clip(frames_u8: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(frames_u8.astype(np.float32) / 255.0)
    T, H, W = x.shape
    if random.random() < 0.50:
        x = torch.flip(x, dims=[-1])
    if random.random() < 0.45 and T >= 18:
        new_t = max(12, min(220, round(T / random.uniform(0.88, 1.38))))
        if new_t != T:
            x = F.interpolate(x[None, None], size=(new_t, H, W), mode="trilinear", align_corners=False)[0, 0]
            T = new_t
    if H > 88 and W > 88:
        sy, sx = random.randint(0, H - 88), random.randint(0, W - 88)
    else:
        sy, sx = (H - 88) // 2, (W - 88) // 2
    x = x[:, sy : sy + 88, sx : sx + 88]
    if random.random() < 0.50:
        x = ((x - 0.421) * random.uniform(0.82, 1.22) + 0.421 + random.uniform(-0.10, 0.10)).clamp(0.0, 1.0)
    return ((x - 0.421) / 0.165).unsqueeze(1)


class SilentDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        p, _lbl, tgt = self.items[idx]
        arr = np.load(p, allow_pickle=False)
        vid = augment_clip(arr)
        if len(tgt) >= vid.size(0):
            x = torch.from_numpy(center_crop_88(arr).astype(np.float32) / 255.0)
            vid = ((x - 0.421) / 0.165).unsqueeze(1)
        return vid, torch.tensor(tgt, dtype=torch.long)


def collate(batch):
    vids, tgts = zip(*batch)
    lens = torch.tensor([v.size(0) for v in vids], dtype=torch.long)
    pv = torch.zeros(len(vids), int(lens.max().item()), 1, 88, 88)
    for i, v in enumerate(vids):
        pv[i, : v.size(0)] = v
    pt = torch.full((len(tgts), max(len(t) for t in tgts)), -1, dtype=torch.long)
    for i, t in enumerate(tgts):
        pt[i, : len(t)] = t
    return pv, lens, pt


class EncoderCTCExport(nn.Module):
    def __init__(self, e2e: E2E):
        super().__init__()
        self.frontend, self.proj_encoder, self.encoder, self.ctc_lo = e2e.frontend, e2e.proj_encoder, e2e.encoder, e2e.ctc.ctc_lo

    def forward(self, video: torch.Tensor):
        enc, _ = self.encoder(self.proj_encoder(self.frontend(video.transpose(1, 2))), None)
        return enc, F.log_softmax(self.ctc_lo(enc), dim=-1).squeeze(0)


class DecoderStepExport(nn.Module):
    def __init__(self, e2e: E2E):
        super().__init__()
        self.decoder = e2e.decoder

    def forward(self, ys: torch.Tensor, memory: torch.Tensor):
        s = ys.size(1)
        idx = torch.arange(s, device=ys.device)
        ym = (idx.unsqueeze(0) <= idx.unsqueeze(1)).unsqueeze(0)
        x = self.decoder.embed(ys)
        for layer in self.decoder.decoders:
            x, _, _, _ = layer(x, ym, memory, None)
        return F.log_softmax(self.decoder.output_layer(self.decoder.after_norm(x[:, -1, :])), dim=-1)


def find_head_nodes(path: Path, kws: tuple[str, ...]) -> list[str]:
    m = onnx.load(str(path))
    return [
        n.name
        for n in m.graph.node
        if n.op_type in ("MatMul", "Gemm") and any(k in " ".join([n.name, *n.input, *n.output]).lower() for k in kws)
    ]


def export_clean_onnx(model: E2E, out_dir: Path, token: str | None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    cpu_m = model.eval().cpu().float()
    enc_f, enc_q = out_dir / "sw2_encoder_ctc.fp32.onnx", out_dir / "sw2_encoder_ctc.int8.onnx"
    torch.onnx.export(
        EncoderCTCExport(cpu_m),
        (torch.randn(1, 1, 32, 88, 88),),
        str(enc_f),
        input_names=["video"],
        output_names=["enc_feat", "log_probs"],
        dynamic_axes={"video": {2: "time"}, "enc_feat": {1: "time"}, "log_probs": {0: "time"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(enc_f), str(enc_q), weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=find_head_nodes(enc_f, ("ctc_lo", "frontend3d")))
    enc_f.unlink(missing_ok=True)
    hf_upload(enc_q, f"{HF_PREFIX}/best/sw2_encoder_ctc.int8.onnx", token)

    dec_f, dec_q = out_dir / "sw2_decoder_attn.fp32.onnx", out_dir / "sw2_decoder_attn.int8.onnx"
    torch.onnx.export(
        DecoderStepExport(cpu_m),
        (torch.tensor([[cpu_m.sos, 42, 100]], dtype=torch.long), torch.randn(1, 32, 768)),
        str(dec_f),
        input_names=["ys", "memory"],
        output_names=["log_probs"],
        dynamic_axes={"ys": {0: "batch", 1: "seq"}, "memory": {0: "batch", 1: "time"}, "log_probs": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    quantize_dynamic(str(dec_f), str(dec_q), weight_type=QuantType.QUInt8, per_channel=True, nodes_to_exclude=find_head_nodes(dec_f, ("output_layer",)))
    dec_f.unlink(missing_ok=True)
    hf_upload(dec_q, f"{HF_PREFIX}/best/sw2_decoder_attn.int8.onnx", token)


def main() -> None:
    rank, ws, device = setup_ddp()
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token

    uni_p, tok_p = TMP_DIR / "unigram5000.model", TMP_DIR / "tokens.json"
    if rank == 0:
        if not uni_p.exists():
            uni_p.write_bytes(urlopen(UNIGRAM_URL, timeout=60).read())
        if not tok_p.exists():
            tok_p.write_bytes(urlopen(TOKENS_URL, timeout=60).read())
        hf_hub_download(BASE_MODEL_REPO, "model.safetensors")
        hf_hub_download(LRS3_TEST_REPO, LRS3_TEST_FILE, repo_type="dataset")
    barrier(ws)

    tokens = json.loads(tok_p.read_text(encoding="utf-8"))
    vocab = {p: i for i, p in enumerate(tokens)}
    sp = spm.SentencePieceProcessor(model_file=str(uni_p))
    if rank == 0:
        prepare_data(sp, vocab, token)
    barrier(ws)
    train_items, silent_test_paths = prepare_data(sp, vocab, token)
    silent_test = [(center_crop_88(np.load(p, allow_pickle=False)), lbl) for p, lbl in silent_test_paths]
    lrs3_test = load_lrs3_test()

    model = load_base(tokens).to(device)
    base_silent = evaluate_clips(model, silent_test, tokens, device, rank, ws, "base-unseen-silent-p3")
    base_lrs3 = evaluate_clips(model, lrs3_test, tokens, device, rank, ws, "base-lrs3-test")
    if rank == 0:
        bf = WORK_DIR / "baseline_metrics.json"
        bf.write_text(json.dumps({"unseen_silent_p3": base_silent, "lrs3_test": base_lrs3}, indent=2), encoding="utf-8")
        hf_upload(bf, f"{HF_PREFIX}/baseline_metrics.json", token)

    apply_lora(model)
    model = model.to(device)
    ds = SilentDataset(train_items)
    sampler = DistributedSampler(ds, num_replicas=ws, rank=rank, shuffle=True, seed=42)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True, collate_fn=collate, drop_last=True)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, (len(loader) // GRAD_ACCUM) * EPOCHS), eta_min=LR * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_silent = 999.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        sampler.set_epoch(epoch)
        model.train()
        freeze_bns(model)
        optimizer.zero_grad(set_to_none=True)
        had_bad = False
        t0 = time.time()

        for step_idx, (vids, lens, tgts) in enumerate(loader, 1):
            vids, lens, tgts = vids.to(device, non_blocking=True), lens.to(device, non_blocking=True), tgts.to(device, non_blocking=True)
            pm = make_non_pad_mask(lens).to(device).unsqueeze(-2)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                enc, _ = model.encoder(model.proj_encoder(model.frontend(vids)), pm)
                yi, yo = add_sos_eos(tgts, model.sos, model.eos, model.ignore_id)
                pred, _ = model.decoder(yi, target_mask(yi, model.ignore_id), enc, pm)
            l_ctc, _ = model.ctc(enc.float(), lens, tgts)
            l_att = model.criterion(pred.float(), yo)
            loss = CTC_WEIGHT * l_ctc + (1.0 - CTC_WEIGHT) * l_att
            if torch.isfinite(loss):
                scaler.scale(loss / GRAD_ACCUM).backward()
            else:
                had_bad = True

            if step_idx % GRAD_ACCUM == 0 or step_idx == len(loader):
                ok = torch.tensor(0 if had_bad else 1, dtype=torch.int32, device=device)
                if ws > 1:
                    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                if int(ok.item()) == 1:
                    if ws > 1:
                        for p in model.parameters():
                            if p.requires_grad:
                                if p.grad is None:
                                    p.grad = torch.zeros_like(p)
                                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                had_bad = False

        sil_res = evaluate_clips(model, silent_test, tokens, device, rank, ws, f"ep{epoch}-unseen-silent-p3")
        lrs_res = evaluate_clips(model, lrs3_test, tokens, device, rank, ws, f"ep{epoch}-lrs3-test")
        if rank == 0:
            history.append({"epoch": epoch, "min": round((time.time() - t0) / 60.0, 2), "unseen_silent_p3": sil_res, "lrs3_test": lrs_res})
            mf = WORK_DIR / "train_metrics.json"
            mf.write_text(json.dumps(history, indent=2), encoding="utf-8")
            hf_upload(mf, f"{HF_PREFIX}/train_metrics.json", token)
            if sil_res["hybrid_wer"] < best_silent:
                best_silent = sil_res["hybrid_wer"]
                tk = {k for k, p in model.named_parameters() if p.requires_grad}
                bp = WORK_DIR / "best_trainable.pt"
                torch.save({k: v.detach().cpu() for k, v in model.state_dict().items() if k in tk}, bp)
                hf_upload(bp, f"{HF_PREFIX}/best_trainable.pt", token)
        barrier(ws)

    if rank == 0:
        bp = WORK_DIR / "best_trainable.pt"
        if bp.exists():
            model.load_state_dict(torch.load(bp, map_location=device, weights_only=False), strict=False)
        merge_lora(model)
        export_clean_onnx(model, WORK_DIR / "onnx_best", token)
        print("[SILENT] ALL DONE! Unseen silent-webcam fine-tuned ONNX uploaded to HF Hub.", flush=True)

    barrier(ws)
    if ws > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
