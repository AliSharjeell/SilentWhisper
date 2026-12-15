"""Silent Whisper 2 (SW 2) — End-to-End VSR-LLM (~566M total params) on Kaggle 2x T4.

Architecture (inspired by Llama-AVSR / VSP-LLM, built for local laptop CPU):
  - Visual Backbone (~200M): Auto-AVSR Conformer Encoder (auto-loads our SW2 fine-tuned
    weights from HF `hybrid_v2/best/sw2_best_merged.pt` if present, else base Auto-AVSR)
    emitting continuous 768-dim lip/jaw frame features at 25 Hz.
  - Temporal Visual Projector (~3.7M): Conv1d(768->960, k=3, s=2) + GELU + Linear(960->960)
    + LayerNorm(960) mapping 25 Hz visual frames to 12.5 Hz embeddings in SmolLM2-360M space.
  - Language Decoder (362M): HuggingFaceTB/SmolLM2-360M with LoRA (r=16, alpha=32) reading
    continuous visual speech tokens directly (no discrete CTC error bottleneck!).

Two-stage training across 2x T4 GPUs with frequent HF Hub checkpointing:
  - Stage 1 (2 epochs): Align VisualProjector only (encoder + LLM frozen, lr=5e-4).
  - Stage 2 (3 epochs): Jointly fine-tune VisualProjector + SmolLM2-360M LoRA (lr=1e-4)
    with 200+ WPM speed perturbation & real-world webcam augmentations.
  - Evaluates untouched 561-clip LRS3 held-out test set every epoch & exports projector ONNX.
"""

from __future__ import annotations

import hashlib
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

WORK_DIR = Path("/kaggle/working/sw2_llm") if Path("/kaggle/working").exists() else Path("./sw2_llm_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw2_llm") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_DIR / "auto_avsr"

HF_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
BASE_VSR_REPO = "nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base"
LLM_REPO = "HuggingFaceTB/SmolLM2-360M"
LRS3_SHARDS_REPO = "TheNHz/ellipsis-lrs3-B-roicore"
LRS3_SHARDS_REV = "659df956a0e9ab3d302bcb151dac446bb3b4ca31"
HEARD_REPO = "eschmechel/heard-lipread-pairs"
HEARD_REV = "765c9c4a8831c32a9e0f099a587bd2705f616cc4"
LRS3_TEST_REPO = "mattymchen/lrs3-test"
LRS3_TEST_FILE = "data/train-00000-of-00002-6d235766a16b101a.parquet"

NUM_SHARDS = int(os.environ.get("SW2_LLM_SHARDS", "16"))
STAGE1_EPOCHS = int(os.environ.get("SW2_LLM_STAGE1_EPOCHS", "1"))
STAGE2_EPOCHS = int(os.environ.get("SW2_LLM_STAGE2_EPOCHS", "4"))
BATCH_SIZE = int(os.environ.get("SW2_LLM_BATCH_SIZE", "4"))
GRAD_ACCUM = int(os.environ.get("SW2_LLM_GRAD_ACCUM", "4"))
SAVE_EVERY_STEPS = int(os.environ.get("SW2_LLM_SAVE_EVERY", "200"))
MAX_WALL_HOURS = float(os.environ.get("SW2_LLM_MAX_WALL_HOURS", "10.0"))
PROMPT_TEXT = "Transcribe silent lip speech: "
START_TIME = time.time()


def get_hf_token() -> str | None:
    if os.environ.get("HF_TOKEN"):
        return os.environ["HF_TOKEN"].strip()
    for candidate in [
        Path("/kaggle/input/sw2-hf-auth/hf_token.txt"),
        Path("/kaggle/input/datasets/alisharjeell/sw2-hf-auth/hf_token.txt"),
        Path.home() / ".cache/huggingface/token",
    ]:
        if candidate.is_file():
            tok = candidate.read_text(encoding="utf-8").strip()
            if tok:
                return tok
    return None


def bootstrap_env() -> None:
    if int(os.environ.get("LOCAL_RANK", "0")) != 0:
        return
    pkgs = ["safetensors", "huggingface_hub", "transformers", "onnx", "onnxruntime", "pyarrow"]
    missing = []
    for p in pkgs:
        try:
            __import__(p)
        except ImportError:
            missing.append(p)
    if missing:
        print(f"[SW2-LLM] Installing: {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])
    if not REPO_DIR.exists():
        subprocess.check_call(
            ["git", "clone", "--depth", "1", "https://github.com/mpc001/auto_avsr.git", str(REPO_DIR)]
        )


if __name__ == "__main__" and "SW2_LLM_BOOTSTRAPPED" not in os.environ:
    bootstrap_env()
    os.environ["SW2_LLM_BOOTSTRAPPED"] = "1"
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

from urllib.request import urlopen

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
from espnet.nets.pytorch_backend.nets_utils import make_non_pad_mask
from huggingface_hub import HfApi, hf_hub_download
from safetensors.torch import load_file as load_safetensors
from torch import nn
from torch.utils.data import DataLoader, Dataset, DistributedSampler
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def setup_ddp() -> tuple[int, int, torch.device]:
    if "LOCAL_RANK" in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
        return local_rank, world_size, torch.device("cuda", local_rank)
    return 0, 1, torch.device("cuda" if torch.cuda.is_available() else "cpu")


def barrier(world_size: int) -> None:
    if world_size > 1:
        dist.barrier()


def hf_upload(local_path: Path, remote_path: str, token: str | None) -> None:
    if not token or not local_path.exists():
        return
    try:
        HfApi(token=token).upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=HF_CKPT_REPO,
            repo_type="model",
            commit_message=f"sw2 vsr-llm: {remote_path}",
        )
        print(f"[HF] Uploaded {remote_path} ({local_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warning {remote_path}: {exc}", flush=True)


# ---------------------------------------------------------------------------
# Visual Encoder + 2x Temporal Projector + LoRA SmolLM2-360M
# ---------------------------------------------------------------------------
class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05):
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
        out = self.base(x)
        delta = F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scaling
        return out + delta


class VisualProjector(nn.Module):
    """2x temporal downsampling Conv1d + MLP bridging 768-dim Conformer -> 960-dim SmolLM2."""

    def __init__(self, in_dim: int = 768, out_dim: int = 960):
        super().__init__()
        self.conv = nn.Conv1d(in_dim, out_dim, kernel_size=3, stride=2, padding=1)
        self.act = nn.GELU()
        self.proj = nn.Linear(out_dim, out_dim)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, enc_feat: torch.Tensor) -> torch.Tensor:
        # enc_feat: [B, T, 768] -> [B, ceil(T/2), 960]
        x = self.conv(enc_feat.transpose(1, 2)).transpose(1, 2)
        return self.norm(self.proj(self.act(x)))


def load_visual_encoder(token: str | None) -> E2E:
    e2e = E2E(odim=5049, modality="video", ctc_weight=0.30)
    # Prefer our SW2 fine-tuned visual backbone from HF Hub if ready!
    if token:
        try:
            merged_p = hf_hub_download(HF_CKPT_REPO, "hybrid_v2/best/sw2_best_merged.pt", token=token)
            e2e.load_state_dict(torch.load(merged_p, map_location="cpu", weights_only=False), strict=True)
            print("[SW2-LLM] Loaded SW2 fine-tuned visual encoder from HF Hub!", flush=True)
            return e2e
        except Exception as exc:  # noqa: BLE001
            print(f"[SW2-LLM] Using base Auto-AVSR visual encoder ({type(exc).__name__})", flush=True)
    ckpt_path = hf_hub_download(repo_id=BASE_VSR_REPO, filename="model.safetensors")
    raw = load_safetensors(ckpt_path)
    mapped = {}
    for k, v in raw.items():
        nk = k.removeprefix("vsr.")
        if nk.startswith("encoder.frontend."):
            nk = "frontend." + nk[len("encoder.frontend.") :]
        elif nk.startswith("encoder.embed.0."):
            nk = "proj_encoder." + nk[len("encoder.embed.0.") :]
        mapped[nk] = v
    e2e.load_state_dict(mapped, strict=True)
    return e2e


def inject_llm_lora(llm: nn.Module, rank: int = 16, alpha: float = 32.0) -> int:
    for p in llm.parameters():
        p.requires_grad_(False)
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    count = 0
    for _name, mod in list(llm.named_modules()):
        for child_name, child in list(mod.named_children()):
            if isinstance(child, nn.Linear) and child_name in targets:
                setattr(mod, child_name, LoRALinear(child, rank=rank, alpha=alpha))
                count += 1
    return count


class VSRLLM(nn.Module):
    def __init__(self, visual: E2E, llm: nn.Module, prompt_ids: torch.Tensor):
        super().__init__()
        self.visual = visual
        for p in self.visual.parameters():
            p.requires_grad_(False)
        self.visual.eval()
        self.llm = llm
        hidden = llm.config.hidden_size
        self.projector = VisualProjector(768, hidden)
        self.register_buffer("prompt_ids", prompt_ids.long())

    @torch.no_grad()
    def encode_visual(self, vids: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mask = make_non_pad_mask(lengths).to(vids.device).unsqueeze(-2)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=vids.is_cuda):
            h = self.visual.frontend(vids)
            h = self.visual.proj_encoder(h)
            enc, _ = self.visual.encoder(h, mask)
        v_lens = (lengths + 1) // 2
        return enc.float(), v_lens

    def forward(
        self,
        vids: torch.Tensor,
        lengths: torch.Tensor,
        target_ids: list[torch.Tensor],
    ) -> torch.Tensor:
        device = vids.device
        enc, v_lens = self.encode_visual(vids, lengths)
        embed_layer = self.llm.get_input_embeddings()
        prompt_emb = embed_layer(self.prompt_ids)  # [P, H]
        p_len = prompt_emb.size(0)

        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            vis_emb = self.projector(enc)  # [B, T', H]
            seqs, labels, attn_lens = [], [], []
            for b, tgt in enumerate(target_ids):
                vl = int(v_lens[b].item())
                t_emb = embed_layer(tgt)
                seq = torch.cat([vis_emb[b, :vl], prompt_emb, t_emb], dim=0)
                lbl = torch.cat(
                    [torch.full((vl + p_len,), -100, dtype=torch.long, device=device), tgt],
                    dim=0,
                )
                seqs.append(seq)
                labels.append(lbl)
                attn_lens.append(seq.size(0))

            max_l = max(attn_lens)
            h_dim = vis_emb.size(-1)
            batch_emb = torch.zeros(len(seqs), max_l, h_dim, dtype=vis_emb.dtype, device=device)
            batch_lbl = torch.full((len(seqs), max_l), -100, dtype=torch.long, device=device)
            batch_mask = torch.zeros(len(seqs), max_l, dtype=torch.long, device=device)
            for b, (seq, lbl, ln) in enumerate(zip(seqs, labels, attn_lens, strict=True)):
                batch_emb[b, :ln] = seq
                batch_lbl[b, :ln] = lbl
                batch_mask[b, :ln] = 1

            out = self.llm(inputs_embeds=batch_emb, attention_mask=batch_mask, labels=batch_lbl)
        return out.loss

    @torch.no_grad()
    def transcribe(self, crops_u8: np.ndarray, tokenizer, device: torch.device, max_new: int = 48) -> str:
        x = (crops_u8.astype(np.float32) / 255.0 - 0.421) / 0.165
        vid = torch.from_numpy(x)[None, :, None].to(device)
        lengths = torch.tensor([len(crops_u8)], dtype=torch.long, device=device)
        enc, _ = self.encode_visual(vid, lengths)
        embed_layer = self.llm.get_input_embeddings()
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            vis_emb = self.projector(enc)
            prompt_emb = embed_layer(self.prompt_ids).unsqueeze(0)
            inp = torch.cat([vis_emb, prompt_emb], dim=1)
            mask = torch.ones(1, inp.size(1), dtype=torch.long, device=device)
            prev_cache = self.llm.config.use_cache
            self.llm.config.use_cache = True
            gen = self.llm.generate(
                inputs_embeds=inp,
                attention_mask=mask,
                max_new_tokens=max_new,
                do_sample=False,
                repetition_penalty=1.15,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            self.llm.config.use_cache = prev_cache
        return tokenizer.decode(gen[0], skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Data Loading + Augmentations
# ---------------------------------------------------------------------------
def center_crop_88(frames: np.ndarray) -> np.ndarray:
    h, w = frames.shape[1], frames.shape[2]
    if h == 88 and w == 88:
        return frames
    sy, sx = (h - 88) // 2, (w - 88) // 2
    return frames[:, sy : sy + 88, sx : sx + 88]


def load_held_out_test() -> list[tuple[np.ndarray, str]]:
    pq_path = hf_hub_download(repo_id=LRS3_TEST_REPO, repo_type="dataset", filename=LRS3_TEST_FILE)
    source = pq.ParquetFile(pq_path)
    items = []
    for idx, batch in enumerate(source.iter_batches(batch_size=1, columns=["video", "label"])):
        if idx < 100:
            continue
        video = batch.column("video")[0]
        shape = (len(video), len(video[0]), len(video[0][0]))
        pixels = video.values.flatten().flatten().to_numpy().reshape(shape).astype(np.uint8)
        items.append((center_crop_88(pixels), batch.column("label")[0].as_py()))
    return items


def prepare_data(num_shards: int) -> tuple[list[tuple[Path, str]], list[tuple[Path, str]]]:
    cache_dir = TMP_DIR / "clips"
    idx_file = TMP_DIR / f"idx_s{num_shards}.json"
    if idx_file.is_file():
        d = json.loads(idx_file.read_text(encoding="utf-8"))
        return [(Path(p), t) for p, t in d["train"]], [(Path(p), t) for p, t in d["dev"]]

    cache_dir.mkdir(parents=True, exist_ok=True)
    train_items, dev_items = [], []
    for i in range(num_shards):
        tar_p = Path(
            hf_hub_download(
                LRS3_SHARDS_REPO,
                f"gate_off/shard-{i:06d}.tar",
                repo_type="dataset",
                revision=LRS3_SHARDS_REV,
            )
        )
        with tarfile.open(tar_p, "r:") as arch:
            while first := arch.next():
                second, third = arch.next(), arch.next()
                if not (second and third):
                    break
                pixels = arch.extractfile(first).read()
                text = " ".join(normalize_words(arch.extractfile(second).read().decode("utf-8")))
                info = json.loads(arch.extractfile(third).read())
                if not text or info.get("lang") != "en" or info.get("fps") != 25:
                    continue
                frames = np.load(io.BytesIO(pixels), allow_pickle=False)
                if frames.dtype != np.uint8 or frames.ndim != 3 or not (12 <= len(frames) <= 220):
                    continue
                cid = hashlib.md5(f"{i}:{first.name}".encode()).hexdigest()[:16]
                out_p = cache_dir / f"{cid}.npy"
                if not out_p.exists():
                    np.save(out_p, frames)
                bucket = int(hashlib.sha256(info["session_key"].encode()).hexdigest()[:8], 16) % 10
                (dev_items if bucket == 0 else train_items).append((str(out_p), text))
        print(f"[SW2-LLM DATA] Shard {i:02d}: train={len(train_items)} dev={len(dev_items)}", flush=True)

    # Include real silent webcam clips (Heard) x8
    try:
        siblings = json.loads(urlopen(f"https://huggingface.co/api/datasets/{HEARD_REPO}/revision/{HEARD_REV}", timeout=30).read())["siblings"]
        stems = sorted({Path(s["rfilename"]).stem for s in siblings if s["rfilename"].startswith("pairs/") and s["rfilename"].endswith(".npz")})
        for stem in stems:
            npz_p = hf_hub_download(HEARD_REPO, f"pairs/{stem}.npz", repo_type="dataset", revision=HEARD_REV)
            js_p = hf_hub_download(HEARD_REPO, f"pairs/{stem}.json", repo_type="dataset", revision=HEARD_REV)
            text = " ".join(normalize_words(json.loads(Path(js_p).read_text(encoding="utf-8"))["text"]))
            if not text:
                continue
            with np.load(npz_p, allow_pickle=False) as d:
                frames = d["crops"].astype(np.uint8)
            out_p = cache_dir / f"heard_{stem}.npy"
            np.save(out_p, frames)
            for _ in range(8):
                train_items.append((str(out_p), text))
    except Exception as exc:  # noqa: BLE001
        print(f"[SW2-LLM DATA] Heard skip: {exc}", flush=True)

    idx_file.write_text(json.dumps({"train": train_items, "dev": dev_items}), encoding="utf-8")
    return [(Path(p), t) for p, t in train_items], [(Path(p), t) for p, t in dev_items]


def augment_video(frames_u8: np.ndarray, training: bool) -> torch.Tensor:
    x = torch.from_numpy(frames_u8.astype(np.float32) / 255.0)
    T, H, W = x.shape
    if training:
        if random.random() < 0.38 and T >= 18:
            new_t = max(12, min(220, round(T / random.uniform(0.85, 1.45))))
            if new_t != T:
                x = F.interpolate(x[None, None], size=(new_t, H, W), mode="trilinear", align_corners=False)[0, 0]
                T = new_t
        if random.random() < 0.50:
            x = torch.flip(x, dims=[-1])
        if H > 88 and W > 88:
            sy, sx = random.randint(0, H - 88), random.randint(0, W - 88)
        else:
            sy, sx = (H - 88) // 2, (W - 88) // 2
        x = x[:, sy : sy + 88, sx : sx + 88]
        if random.random() < 0.55:
            x = ((x - 0.421) * random.uniform(0.80, 1.25) + 0.421 + random.uniform(-0.12, 0.12)).clamp(0.0, 1.0)
    else:
        sy, sx = (H - 88) // 2, (W - 88) // 2
        x = x[:, sy : sy + 88, sx : sx + 88]
    return ((x - 0.421) / 0.165).unsqueeze(1)


class VSRLLMDataset(Dataset):
    def __init__(self, items: list[tuple[Path, str]], tokenizer, training: bool):
        self.items = items
        self.tokenizer = tokenizer
        self.training = training

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, text = self.items[idx]
        vid = augment_video(np.load(path, allow_pickle=False), self.training)
        ids = self.tokenizer.encode(text, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        return vid, torch.tensor(ids, dtype=torch.long)


def collate_fn(batch):
    vids, tgts = zip(*batch)
    lengths = torch.tensor([v.size(0) for v in vids], dtype=torch.long)
    max_t = int(lengths.max().item())
    padded = torch.zeros(len(vids), max_t, 1, 88, 88, dtype=torch.float32)
    for i, v in enumerate(vids):
        padded[i, : v.size(0)] = v
    return padded, lengths, list(tgts)


@torch.no_grad()
def eval_vsr_llm(model: VSRLLM, clips, tokenizer, device, rank: int, world_size: int, tag: str) -> dict:
    model.eval()
    edits = words = exact = 0
    my_idx = list(range(rank, len(clips), world_size))
    t0 = time.time()
    for i, idx in enumerate(my_idx, 1):
        crops, ref = clips[idx]
        ref_w = normalize_words(ref)
        hyp_w = normalize_words(model.transcribe(crops, tokenizer, device))
        e = edit_distance(ref_w, hyp_w)
        edits += e
        words += len(ref_w)
        exact += int(e == 0)
        if rank == 0 and i % 60 == 0:
            print(f"[EVAL {tag}] {i}/{len(my_idx)} partial WER={100*edits/max(1,words):.2f}%", flush=True)
    st = torch.tensor([edits, words, exact, len(my_idx)], dtype=torch.long, device=device)
    if world_size > 1:
        dist.all_reduce(st, op=dist.ReduceOp.SUM)
    e, w, ex, n = [int(v) for v in st.tolist()]
    res = {"clips": n, "words": w, "edits": e, "wer": round(100.0 * e / max(1, w), 3), "exact": ex, "sec": round(time.time() - t0, 1)}
    if rank == 0:
        print(f"[EVAL {tag} DONE] {json.dumps(res)}", flush=True)
    return res


def trainable_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    keys = {k for k, p in model.named_parameters() if p.requires_grad}
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if k in keys}


def main() -> None:
    rank, world_size, device = setup_ddp()
    hf_token = get_hf_token()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token

    if rank == 0:
        hf_hub_download(repo_id=LRS3_TEST_REPO, repo_type="dataset", filename=LRS3_TEST_FILE)
        prepare_data(NUM_SHARDS)
    barrier(world_size)

    tokenizer = AutoTokenizer.from_pretrained(LLM_REPO)
    prompt_ids = torch.tensor(tokenizer.encode(PROMPT_TEXT, add_special_tokens=False), dtype=torch.long)
    visual = load_visual_encoder(hf_token)
    llm = AutoModelForCausalLM.from_pretrained(LLM_REPO, torch_dtype=torch.float16)
    llm.gradient_checkpointing_enable()
    n_lora = inject_llm_lora(llm, rank=24, alpha=48.0)

    model = VSRLLM(visual, llm, prompt_ids).to(device)
    train_items, dev_items = prepare_data(NUM_SHARDS)
    held_out = load_held_out_test()
    dev_eval = [(center_crop_88(np.load(p, allow_pickle=False)), t) for p, t in dev_items[:200]]

    if rank == 0:
        print(f"[SW2-LLM] Ready on {world_size} GPU(s) | LoRA layers={n_lora} | train={len(train_items)} dev={len(dev_items)}", flush=True)

    train_ds = VSRLLMDataset(train_items, tokenizer, training=True)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=101)
    loader = DataLoader(train_ds, batch_size=BATCH_SIZE, sampler=sampler, num_workers=2, pin_memory=True, collate_fn=collate_fn, drop_last=True)

    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    best_dev = 999.0
    history = []
    global_step = 0
    total_epochs = STAGE1_EPOCHS + STAGE2_EPOCHS

    for epoch in range(total_epochs):
        stage = 1 if epoch < STAGE1_EPOCHS else 2
        # Stage 1: Projector only; Stage 2: Projector + SmolLM2 LoRA
        for name, p in model.named_parameters():
            if name.startswith("projector.") or (stage == 2 and ("lora_a" in name or "lora_b" in name)):
                p.requires_grad_(True)
            else:
                p.requires_grad_(False)

        lr = 6e-4 if stage == 1 else 2e-4
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
        sampler.set_epoch(epoch)
        model.train()
        model.visual.eval()
        model.llm.config.use_cache = False
        optimizer.zero_grad(set_to_none=True)
        run_loss = 0.0
        micro = 0
        had_bad = False

        for step_idx, (vids, lengths, tgts) in enumerate(loader, 1):
            vids = vids.to(device, non_blocking=True)
            lengths = lengths.to(device, non_blocking=True)
            tgts = [t.to(device, non_blocking=True) for t in tgts]
            loss = model(vids, lengths, tgts)
            if torch.isfinite(loss):
                scaler.scale(loss / GRAD_ACCUM).backward()
                run_loss += float(loss.item())
                micro += 1
            else:
                had_bad = True

            if step_idx % GRAD_ACCUM == 0 or step_idx == len(loader):
                # Synchronize finite status across all ranks so NCCL collectives NEVER desync!
                ok = torch.tensor(0 if had_bad else 1, dtype=torch.int32, device=device)
                if world_size > 1:
                    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                if int(ok.item()) == 1:
                    if world_size > 1:
                        for p in model.parameters():
                            if p.requires_grad:
                                if p.grad is None:
                                    p.grad = torch.zeros_like(p)
                                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.5)
                    scaler.step(optimizer)
                    scaler.update()
                optimizer.zero_grad(set_to_none=True)
                had_bad = False
                global_step += 1

                if rank == 0 and global_step % 50 == 0:
                    print(
                        f"[SW2-LLM S{stage} EP {epoch+1}/{total_epochs} | step {global_step}] "
                        f"loss={run_loss/max(1,micro):.4f} elapsed={(time.time()-START_TIME)/60:.1f}m",
                        flush=True,
                    )
                    run_loss = 0.0
                    micro = 0

                if global_step % SAVE_EVERY_STEPS == 0:
                    barrier(world_size)
                    if rank == 0:
                        ck = WORK_DIR / "checkpoint_latest.pt"
                        torch.save({"epoch": epoch, "stage": stage, "step": global_step, "state": trainable_dict(model)}, ck)
                        hf_upload(ck, "vsr_llm_v2/checkpoint_latest.pt", hf_token)
                    barrier(world_size)

                if (time.time() - START_TIME) / 3600.0 >= MAX_WALL_HOURS:
                    break

        if stage == 1:
            if rank == 0:
                ck = WORK_DIR / "checkpoint_latest.pt"
                torch.save({"epoch": epoch + 1, "stage": stage, "step": global_step, "state": trainable_dict(model)}, ck)
                hf_upload(ck, "vsr_llm_v2/checkpoint_latest.pt", hf_token)
                print(f"[SW2-LLM] Stage 1 projector warmup done (step {global_step}), starting Stage 2 LoRA...", flush=True)
            barrier(world_size)
            continue

        dev_res = eval_vsr_llm(model, dev_eval, tokenizer, device, rank, world_size, f"ep{epoch+1}-dev")
        test_res = eval_vsr_llm(model, held_out, tokenizer, device, rank, world_size, f"ep{epoch+1}-test")
        if rank == 0:
            history.append({"epoch": epoch + 1, "stage": stage, "step": global_step, "dev": dev_res, "test": test_res})
            mf = WORK_DIR / "train_metrics.json"
            mf.write_text(json.dumps(history, indent=2), encoding="utf-8")
            hf_upload(mf, "vsr_llm_v2/train_metrics.json", hf_token)
            if dev_res["wer"] < best_dev:
                best_dev = dev_res["wer"]
                bp = WORK_DIR / "best_vsr_llm.pt"
                torch.save({"epoch": epoch + 1, "stage": stage, "state": trainable_dict(model), "dev": dev_res, "test": test_res}, bp)
                hf_upload(bp, "vsr_llm_v2/best_vsr_llm.pt", hf_token)
                # Export standalone VisualProjector ONNX
                proj_onnx = WORK_DIR / "sw2_visual_projector.onnx"
                torch.onnx.export(
                    model.projector.eval().cpu().float(),
                    (torch.randn(1, 32, 768),),
                    str(proj_onnx),
                    input_names=["enc_feat"],
                    output_names=["visual_embeds"],
                    dynamic_axes={"enc_feat": {1: "time"}, "visual_embeds": {1: "vis_tokens"}},
                    opset_version=17,
                    dynamo=False,
                )
                model.projector.to(device)
                hf_upload(proj_onnx, "vsr_llm_v2/best/sw2_visual_projector.onnx", hf_token)
        barrier(world_size)
        if (time.time() - START_TIME) / 3600.0 >= MAX_WALL_HOURS:
            break

    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
