"""Silent Whisper 2 — Upgrade #2: SmolLM2-360M Visual N-Best Generative Error Corrector (GER).

Pipeline (2x T4 GPU on Kaggle):
  Phase 1 (~8 min): Run our fine-tuned SW 2 Hybrid CTC+Attention visual encoder across
    ~9,000 talk-disjoint LRS3 training clips, 240 unseen dev clips, and the untouched
    561-clip held-out LRS3 test set to collect authentic top-4 Attention beams + CTC greedy.
    Saves `ger_v2/nbest_dataset.jsonl` to HF Hub so Phase 2 can resume/re-train anytime.
  Phase 2 (~18 min): Fine-tune `HuggingFaceTB/SmolLM2-360M-Instruct` with LoRA (r=24, alpha=48)
    to synthesize the exact corrected English sentence from the 5 visual hypotheses, fixing
    homophenes (p/b/m, t/d/n, k/g, f/v, s/z) and recombining partial words across beams.
  Phase 3: Evaluate exact WER on unseen dev + untouched 561-clip held-out test every epoch,
    merge LoRA into SmolLM2-360M, and upload checkpoints & merged weights to HF Hub (`ger_v2/`).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from urllib.request import urlopen

WORK_DIR = Path("/kaggle/working/sw2_ger") if Path("/kaggle/working").exists() else Path("./sw2_ger_work")
WORK_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = Path("/tmp/sw2_ger") if Path("/kaggle/working").exists() else WORK_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_DIR / "auto_avsr"

HF_CKPT_REPO = "alisharjeell/silent-whisper-v2-checkpoints"
BASE_VSR_REPO = "nguyenvulebinh/auto_avsr_visual_trlrwlrs2lrs3vox2avsp_base"
LLM_REPO = "HuggingFaceTB/SmolLM2-360M-Instruct"
LRS3_SHARDS_REPO = "TheNHz/ellipsis-lrs3-B-roicore"
LRS3_SHARDS_REV = "659df956a0e9ab3d302bcb151dac446bb3b4ca31"
LRS3_TEST_REPO = "mattymchen/lrs3-test"
LRS3_TEST_FILE = "data/train-00000-of-00002-6d235766a16b101a.parquet"
TOKENS_URL = "https://huggingface.co/eschmechel/auto-avsr-lrs3-vsr-int8-onnx/resolve/main/tokens.json"

NUM_SHARDS = int(os.environ.get("SW2_GER_SHARDS", "10"))
EPOCHS = int(os.environ.get("SW2_GER_EPOCHS", "4"))
BATCH_SIZE = int(os.environ.get("SW2_GER_BATCH_SIZE", "8"))
GRAD_ACCUM = int(os.environ.get("SW2_GER_GRAD_ACCUM", "4"))
LR = float(os.environ.get("SW2_GER_LR", "1.5e-4"))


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
    pkgs = ["safetensors", "huggingface_hub", "transformers", "pyarrow"]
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


if __name__ == "__main__" and "SW2_GER_BOOT" not in os.environ:
    bootstrap()
    os.environ["SW2_GER_BOOT"] = "1"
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
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E
from espnet.nets.pytorch_backend.transformer.mask import subsequent_mask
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
            commit_message=f"sw2 ger: {remote_path}",
        )
        print(f"[HF] Uploaded {remote_path} ({local_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    except Exception as exc:  # noqa: BLE001
        print(f"[HF] Upload warn {remote_path}: {exc}", flush=True)


def center_crop_88(frames: np.ndarray) -> np.ndarray:
    h, w = frames.shape[1], frames.shape[2]
    if h == 88 and w == 88:
        return frames
    sy, sx = (h - 88) // 2, (w - 88) // 2
    return frames[:, sy : sy + 88, sx : sx + 88]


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


@torch.no_grad()
def extract_top4_beams(model: E2E, crops_u8: np.ndarray, tokens: list[str], device: torch.device) -> tuple[list[str], str]:
    x = (crops_u8.astype(np.float32) / 255.0 - 0.421) / 0.165
    vid = torch.from_numpy(x)[None, :, None].to(device)
    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
        h = model.frontend(vid)
        h = model.proj_encoder(h)
        enc, _ = model.encoder(h, None)
        ctc_logp = F.log_softmax(model.ctc.ctc_lo(enc.float()), dim=-1)[0]
    enc_f = enc.float()
    ctc_text = greedy_ctc(ctc_logp.cpu().numpy(), tokens)

    # Beam=4 Attention search returning top-4 unique hypotheses
    T = enc_f.size(1)
    max_steps = max(12, min(80, int(T * 0.45) + 8))
    sos = eos = model.eos
    V = model.odim
    hyps: list[tuple[float, list[int], list[torch.Tensor] | None]] = [(0.0, [sos], None)]
    ended: list[tuple[float, list[int]]] = []

    for _ in range(max_steps):
        if not hyps:
            break
        B = len(hyps)
        ys = torch.tensor([h[1] for h in hyps], dtype=torch.long, device=device)
        ys_mask = subsequent_mask(ys.size(1), device=device).unsqueeze(0)
        memory = enc_f.expand(B, -1, -1)
        cache = None if hyps[0][2] is None else [torch.cat([h[2][l] for h in hyps], dim=0) for l in range(len(model.decoder.decoders))]
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            logp, new_cache = model.decoder.forward_one_step(ys, ys_mask, memory, cache=cache)
        logp = logp.float()
        top_vals, top_ids = torch.topk(logp, k=min(6, V), dim=-1)
        next_hyps = []
        for b in range(B):
            base_sc, seq, _ = hyps[b]
            b_cache = [c[b : b + 1] for c in new_cache]
            for k in range(top_vals.size(1)):
                tok = int(top_ids[b, k].item())
                sc = base_sc + float(top_vals[b, k].item())
                if tok == eos:
                    if len(seq) > 1:
                        ended.append((sc, seq[1:]))
                elif tok > 1:
                    next_hyps.append((sc, seq + [tok], b_cache))
        next_hyps.sort(key=lambda item: item[0], reverse=True)
        hyps = next_hyps[:4]
        if len(ended) >= 4 and hyps:
            best_end = max(ended, key=lambda x: x[0] / (max(1, len(x[1])) ** 0.65))[0]
            if hyps[0][0] < best_end - 8.0:
                break

    if not ended:
        ended = [(h[0], h[1][1:]) for h in hyps if len(h[1]) > 1]
    ended.sort(key=lambda x: x[0] / (max(1, len(x[1])) ** 0.65), reverse=True)
    beams: list[str] = []
    for _, seq in ended:
        txt = decode_tokens(seq, tokens)
        if txt and txt not in beams:
            beams.append(txt)
        if len(beams) >= 4:
            break
    if not beams:
        beams = [ctc_text]
    return beams, ctc_text


def load_vsr_model(tokens: list[str], token: str | None) -> E2E:
    model = E2E(odim=len(tokens), modality="video", ctc_weight=0.25)
    try:
        merged_p = hf_hub_download(HF_CKPT_REPO, "hybrid_v2_bnfix/best/sw2_best_merged.pt", token=token)
        model.load_state_dict(torch.load(merged_p, map_location="cpu", weights_only=False), strict=True)
        print("[GER] Loaded SW2 fine-tuned hybrid_v2_bnfix/best/sw2_best_merged.pt!", flush=True)
        return model
    except Exception as exc:  # noqa: BLE001
        print(f"[GER] Fallback to base Auto-AVSR ({type(exc).__name__})", flush=True)
    ckpt_p = hf_hub_download(BASE_VSR_REPO, "model.safetensors")
    raw = load_safetensors(ckpt_p)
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


def build_or_load_nbest(
    tokens: list[str], device: torch.device, rank: int, world_size: int, token: str | None
) -> tuple[list[dict], list[dict], list[dict]]:
    cache_file = WORK_DIR / "nbest_dataset.jsonl"
    if rank == 0 and token and not cache_file.exists():
        try:
            dl = hf_hub_download(HF_CKPT_REPO, "ger_v2/nbest_dataset.jsonl", token=token)
            cache_file.write_bytes(Path(dl).read_bytes())
            print("[GER] Loaded cached nbest_dataset.jsonl from HF Hub!", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[GER] Building fresh N-best dataset ({type(exc).__name__})", flush=True)
    barrier(world_size)

    if not cache_file.exists():
        # Collect clips on rank 0 -> index -> shard across GPUs for fast N-best generation!
        clips_dir = TMP_DIR / "ger_clips"
        meta_file = TMP_DIR / "ger_clip_list.json"
        if rank == 0:
            clips_dir.mkdir(parents=True, exist_ok=True)
            clip_list = []
            # 1. Held-out 561-clip LRS3 test set
            pq_p = hf_hub_download(LRS3_TEST_REPO, LRS3_TEST_FILE, repo_type="dataset")
            pf = pq.ParquetFile(pq_p)
            for idx, batch in enumerate(pf.iter_batches(batch_size=1, columns=["video", "label"])):
                if idx < 100:
                    continue
                video = batch.column("video")[0]
                shape = (len(video), len(video[0]), len(video[0][0]))
                arr = center_crop_88(video.values.flatten().flatten().to_numpy().reshape(shape).astype(np.uint8))
                out_p = clips_dir / f"test_{idx:05d}.npy"
                np.save(out_p, arr)
                clip_list.append((str(out_p), " ".join(normalize_words(batch.column("label")[0].as_py())), "test"))
            # 2. LRS3 train + dev shards
            for s in range(NUM_SHARDS):
                tar_p = Path(
                    hf_hub_download(
                        LRS3_SHARDS_REPO,
                        f"gate_off/shard-{s:06d}.tar",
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
                        arr = center_crop_88(np.load(io.BytesIO(pixels), allow_pickle=False))
                        if not (12 <= len(arr) <= 200):
                            continue
                        cid = hashlib.md5(f"{s}:{first.name}".encode()).hexdigest()[:14]
                        out_p = clips_dir / f"lrs_{cid}.npy"
                        np.save(out_p, arr)
                        bucket = int(hashlib.sha256(info["session_key"].encode()).hexdigest()[:8], 16) % 10
                        clip_list.append((str(out_p), text, "dev" if bucket == 0 else "train"))
                print(f"[GER] Indexed shard {s:02d}/{NUM_SHARDS - 1:02d} -> total={len(clip_list)}", flush=True)
            meta_file.write_text(json.dumps(clip_list), encoding="utf-8")
        barrier(world_size)

        clip_list = json.loads(meta_file.read_text(encoding="utf-8"))
        vsr = load_vsr_model(tokens, token).to(device).eval()
        part_file = WORK_DIR / f"nbest_rank{rank}.jsonl"
        t0 = time.time()
        my_rows = []
        my_indices = list(range(rank, len(clip_list), world_size))
        for local_i, idx in enumerate(my_indices, 1):
            path_s, ref, split = clip_list[idx]
            crops = np.load(path_s, allow_pickle=False)
            beams, ctc = extract_top4_beams(vsr, crops, tokens, device)
            my_rows.append({"split": split, "ref": ref, "beams": beams, "ctc": ctc})
            if rank == 0 and local_i % 400 == 0:
                print(f"[GER Phase 1] {local_i}/{len(my_indices)} clips decoded ({(time.time()-t0)/60:.1f}m)", flush=True)
        part_file.write_text("\n".join(json.dumps(r) for r in my_rows) + "\n", encoding="utf-8")
        del vsr
        torch.cuda.empty_cache()
        barrier(world_size)

        if rank == 0:
            merged_lines = []
            for r in range(world_size):
                pf = WORK_DIR / f"nbest_rank{r}.jsonl"
                merged_lines.extend(pf.read_text(encoding="utf-8").splitlines())
            cache_file.write_text("\n".join(merged_lines) + "\n", encoding="utf-8")
            hf_upload(cache_file, "ger_v2/nbest_dataset.jsonl", token)
        barrier(world_size)

    rows = [json.loads(line) for line in cache_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    train_r = [r for r in rows if r["split"] == "train"]
    dev_r = [r for r in rows if r["split"] == "dev"]
    test_r = [r for r in rows if r["split"] == "test"]
    return train_r, dev_r, test_r


# ---------------------------------------------------------------------------
# Phase 2: SmolLM2-360M-Instruct LoRA Generative Error Corrector
# ---------------------------------------------------------------------------
def format_ger_prompt(row: dict) -> str:
    beams = row["beams"][:4]
    lines = ["Correct the English lip-reading hypotheses below. Return only the clean phrase:"]
    for idx, b in enumerate(beams, 1):
        lines.append(f"{idx}: {b}")
    if row.get("ctc") and row["ctc"] not in beams:
        lines.append(f"C: {row['ctc']}")
    lines.append("Corrected:")
    return "\n".join(lines) + " "


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 24, alpha: float = 48.0, dropout: float = 0.05):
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
        return out + F.linear(F.linear(self.drop(x), self.lora_a), self.lora_b) * self.scaling

    def merged_linear(self) -> nn.Linear:
        m = nn.Linear(self.base.in_features, self.base.out_features, bias=self.base.bias is not None)
        with torch.no_grad():
            w = self.base.weight.float() + (self.lora_b.float() @ self.lora_a.float()) * self.scaling
            m.weight.copy_(w.to(self.base.weight.dtype))
            if self.base.bias is not None:
                m.bias.copy_(self.base.bias)
        return m


def inject_lora(llm: nn.Module, rank: int = 24, alpha: float = 48.0) -> int:
    for p in llm.parameters():
        p.requires_grad_(False)
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    count = 0
    for _n, mod in list(llm.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, nn.Linear) and cn in targets:
                setattr(mod, cn, LoRALinear(ch, rank=rank, alpha=alpha))
                count += 1
    return count


def merge_lora(llm: nn.Module) -> None:
    for _n, mod in list(llm.named_modules()):
        for cn, ch in list(mod.named_children()):
            if isinstance(ch, LoRALinear):
                setattr(mod, cn, ch.merged_linear().to(ch.base.weight.device))


class GERDataset(Dataset):
    def __init__(self, rows: list[dict], tokenizer):
        self.rows = rows
        self.tok = tokenizer

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        p_ids = self.tok.encode(format_ger_prompt(row), add_special_tokens=True)
        t_ids = self.tok.encode(row["ref"], add_special_tokens=False) + [self.tok.eos_token_id]
        input_ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + t_ids
        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(labels, dtype=torch.long)


def collate_ger(batch, pad_id: int):
    inps, lbls = zip(*batch)
    max_l = max(len(x) for x in inps)
    x = torch.full((len(inps), max_l), pad_id, dtype=torch.long)
    y = torch.full((len(inps), max_l), -100, dtype=torch.long)
    m = torch.zeros((len(inps), max_l), dtype=torch.long)
    for i, (inp, lbl) in enumerate(zip(inps, lbls, strict=True)):
        x[i, : len(inp)] = inp
        y[i, : len(lbl)] = lbl
        m[i, : len(inp)] = 1
    return x, m, y


@torch.no_grad()
def evaluate_ger(model, tokenizer, rows: list[dict], device: torch.device, rank: int, world_size: int, tag: str) -> dict:
    model.eval()
    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    my_rows = rows[rank::world_size]
    base_edits = ger_edits = words = base_exact = ger_exact = 0
    t0 = time.time()

    for i in range(0, len(my_rows), 16):
        chunk = my_rows[i : i + 16]
        prompts = [format_ger_prompt(r) for r in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
            gen = model.generate(
                **enc,
                max_new_tokens=36,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        prompt_len = enc["input_ids"].size(1)
        outs = tokenizer.batch_decode(gen[:, prompt_len:], skip_special_tokens=True)
        for row, pred in zip(chunk, outs, strict=True):
            ref_w = normalize_words(row["ref"])
            b1_w = normalize_words(row["beams"][0])
            # Guardrail: fall back to beam 1 if generated output is wildly off-length
            pred_clean = pred.splitlines()[0].strip() if pred.strip() else row["beams"][0]
            p_w = normalize_words(pred_clean)
            if not p_w or len(p_w) > max(len(b1_w) * 2 + 3, 28):
                p_w = b1_w
            eb = edit_distance(ref_w, b1_w)
            eg = edit_distance(ref_w, p_w)
            base_edits += eb
            ger_edits += eg
            words += len(ref_w)
            base_exact += int(eb == 0)
            ger_exact += int(eg == 0)

    tokenizer.padding_side = prev_side
    st = torch.tensor([base_edits, ger_edits, words, base_exact, ger_exact, len(my_rows)], dtype=torch.long, device=device)
    if world_size > 1:
        dist.all_reduce(st, op=dist.ReduceOp.SUM)
    be, ge, w, bx, gx, n = [int(v) for v in st.tolist()]
    res = {
        "clips": n,
        "words": w,
        "base_edits": be,
        "base_wer": round(100.0 * be / max(1, w), 3),
        "base_exact": bx,
        "ger_edits": ge,
        "ger_wer": round(100.0 * ge / max(1, w), 3),
        "ger_exact": gx,
        "delta_pp": round(100.0 * (ge - be) / max(1, w), 3),
        "sec": round(time.time() - t0, 1),
    }
    if rank == 0:
        print(f"[EVAL {tag}] {json.dumps(res)}", flush=True)
    return res


def main() -> None:
    rank, world_size, device = setup_ddp()
    token = get_hf_token()
    if token:
        os.environ["HF_TOKEN"] = token

    tokens_p = TMP_DIR / "tokens.json"
    if rank == 0 and not tokens_p.exists():
        tokens_p.write_bytes(urlopen(TOKENS_URL, timeout=30).read())
    barrier(world_size)
    tokens = json.loads(tokens_p.read_text(encoding="utf-8"))

    # Phase 1: Build / load visual N-best beams from our SW2 Hybrid model
    train_r, dev_r, test_r = build_or_load_nbest(tokens, device, rank, world_size, token)
    if rank == 0:
        print(f"[GER] Dataset ready: train={len(train_r)} dev={len(dev_r)} held_out_test={len(test_r)}", flush=True)

    # Phase 2: Load SmolLM2-360M-Instruct + LoRA
    tokenizer = AutoTokenizer.from_pretrained(LLM_REPO)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    llm = AutoModelForCausalLM.from_pretrained(LLM_REPO, torch_dtype=torch.float32).to(device)
    n_lora = inject_lora(llm, rank=24, alpha=48.0)
    llm = llm.to(device)
    if rank == 0:
        print(f"[GER] Injected LoRA into {n_lora} Linear layers of {LLM_REPO}", flush=True)

    train_ds = GERDataset(train_r, tokenizer)
    sampler = DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42)
    loader = DataLoader(
        train_ds,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=2,
        pin_memory=True,
        collate_fn=lambda b: collate_ger(b, tokenizer.pad_token_id),
        drop_last=True,
    )

    optimizer = torch.optim.AdamW([p for p in llm.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    total_steps = max(1, (len(loader) // GRAD_ACCUM) * EPOCHS)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=LR * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    best_dev = 999.0
    history = []
    for epoch in range(1, EPOCHS + 1):
        sampler.set_epoch(epoch)
        llm.train()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        had_bad = False
        t0 = time.time()

        for step_idx, (x, m, y) in enumerate(loader, 1):
            x, m, y = x.to(device, non_blocking=True), m.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                loss = llm(input_ids=x, attention_mask=m, labels=y).loss
            if torch.isfinite(loss):
                scaler.scale(loss / GRAD_ACCUM).backward()
                losses.append(float(loss.item()))
            else:
                had_bad = True

            if step_idx % GRAD_ACCUM == 0 or step_idx == len(loader):
                ok = torch.tensor(0 if had_bad else 1, dtype=torch.int32, device=device)
                if world_size > 1:
                    dist.all_reduce(ok, op=dist.ReduceOp.MIN)
                if int(ok.item()) == 1:
                    if world_size > 1:
                        for p in llm.parameters():
                            if p.requires_grad:
                                if p.grad is None:
                                    p.grad = torch.zeros_like(p)
                                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_([p for p in llm.parameters() if p.requires_grad], 1.5)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                had_bad = False

        dev_res = evaluate_ger(llm, tokenizer, dev_r[:300], device, rank, world_size, f"ep{epoch}-dev")
        test_res = evaluate_ger(llm, tokenizer, test_r, device, rank, world_size, f"ep{epoch}-test")
        if rank == 0:
            entry = {
                "epoch": epoch,
                "train_loss": round(float(np.mean(losses)) if losses else 0.0, 4),
                "epoch_min": round((time.time() - t0) / 60.0, 2),
                "dev": dev_res,
                "test": test_res,
            }
            history.append(entry)
            mf = WORK_DIR / "train_metrics.json"
            mf.write_text(json.dumps(history, indent=2), encoding="utf-8")
            hf_upload(mf, "ger_v2/train_metrics.json", token)

            if dev_res["ger_wer"] < best_dev:
                best_dev = dev_res["ger_wer"]
                trainable_k = {k for k, p in llm.named_parameters() if p.requires_grad}
                bp = WORK_DIR / "best_ger_lora.pt"
                torch.save({k: v.detach().cpu() for k, v in llm.state_dict().items() if k in trainable_k}, bp)
                hf_upload(bp, "ger_v2/best_ger_lora.pt", token)
        barrier(world_size)

    if rank == 0:
        bp = WORK_DIR / "best_ger_lora.pt"
        if bp.exists():
            llm.load_state_dict(torch.load(bp, map_location=device, weights_only=False), strict=False)
        merge_lora(llm)
        merged_dir = WORK_DIR / "smollm2_ger_merged"
        llm.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        # Upload merged safetensors + config + tokenizer for clean local ONNX export
        for fname in ("model.safetensors", "config.json", "tokenizer.json", "tokenizer_config.json"):
            fp = merged_dir / fname
            if fp.is_file():
                hf_upload(fp, f"ger_v2/best/{fname}", token)
        print("[GER] ALL DONE! SmolLM2-360M GER uploaded to HF Hub.", flush=True)

    barrier(world_size)
    if world_size > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
