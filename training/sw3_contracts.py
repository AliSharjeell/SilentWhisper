"""Shared training & export parity contracts for Silent Whisper 3.

Pure-Python / NumPy invariants enforced both in local unit tests and inside every Kaggle GPU
training script so training labels, CTC length limits, and phoneme targets match desktop runtime.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

WHISPER_SOT = 50257
WHISPER_NO_TIMESTAMPS = 50362
WHISPER_EOT = 50256

# 39 standard stress-stripped ARPAbet phonemes + <blank> (0) + word boundary '|' (40) = 41 classes.
ARPABET_PHONEMES: tuple[str, ...] = (
    "<blank>",
    "AA", "AE", "AH", "AO", "AW", "AY",
    "B", "CH", "D", "DH", "EH", "ER", "EY",
    "F", "G", "HH", "IH", "IY", "JH", "K",
    "L", "M", "N", "NG", "OW", "OY", "P",
    "R", "S", "SH", "T", "TH", "UH", "UW",
    "V", "W", "Y", "Z", "ZH",
    "|",
)
PHONEME_TO_ID: dict[str, int] = {p: i for i, p in enumerate(ARPABET_PHONEMES)}

# Deterministic grapheme-to-ARPAbet fallback for OOV technical/coding terms.
_G2P_DIGRAPHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tion", ("SH", "AH", "N")),
    ("sion", ("ZH", "AH", "N")),
    ("ch", ("CH",)),
    ("sh", ("SH",)),
    ("th", ("TH",)),
    ("ph", ("F",)),
    ("ng", ("NG",)),
    ("ck", ("K",)),
    ("qu", ("K", "W")),
    ("ee", ("IY",)),
    ("ea", ("IY",)),
    ("oo", ("UW",)),
    ("ou", ("AW",)),
    ("ow", ("OW",)),
    ("ai", ("EY",)),
    ("ay", ("EY",)),
    ("oi", ("OY",)),
    ("oy", ("OY",)),
    ("er", ("ER",)),
    ("ir", ("ER",)),
    ("ur", ("ER",)),
    ("ar", ("AA", "R")),
    ("or", ("AO", "R")),
)
_G2P_SINGLE: dict[str, tuple[str, ...]] = {
    "a": ("AE",), "b": ("B",), "c": ("K",), "d": ("D",), "e": ("EH",),
    "f": ("F",), "g": ("G",), "h": ("HH",), "i": ("IH",), "j": ("JH",),
    "k": ("K",), "l": ("L",), "m": ("M",), "n": ("N",), "o": ("AA",),
    "p": ("P",), "q": ("K",), "r": ("R",), "s": ("S",), "t": ("T",),
    "u": ("AH",), "v": ("V",), "w": ("W",), "x": ("K", "S"), "y": ("Y",),
    "z": ("Z",),
}
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)?")


def format_whisper_training_labels(
    raw_token_ids: Sequence[int],
    *,
    sot_id: int = WHISPER_SOT,
    no_timestamps_id: int = WHISPER_NO_TIMESTAMPS,
    eot_id: int = WHISPER_EOT,
) -> list[int]:
    """Convert tokenizer output or content IDs into exact Whisper `labels` for `shift_tokens_right`.

    HuggingFace WhisperForConditionalGeneration shifts `labels` right by prepending
    `decoder_start_token_id` (`50257`). Therefore `labels` MUST NOT begin with `50257`:
      - labels:            [50362, tok1, tok2, ..., 50256]
      - decoder_input_ids: [50257, 50362, tok1, tok2, ...]
    For silence negative controls (empty content), returns `[50362, 50256]`, whose shifted input
    is `[50257, 50362]` supervising `<|endoftext|>` immediately on step 1.
    """
    content = [int(t) for t in raw_token_ids if int(t) not in (sot_id, no_timestamps_id, eot_id)]
    return [no_timestamps_id, *content, eot_id]


def shift_whisper_tokens_right(
    labels: Sequence[int],
    *,
    decoder_start_token_id: int = WHISPER_SOT,
    pad_token_id: int = WHISPER_EOT,
) -> list[int]:
    """Exact mirror of HF `transformers.models.whisper.modeling_whisper.shift_tokens_right`."""
    if not labels:
        return []
    shifted = [decoder_start_token_id] + [
        pad_token_id if int(t) == -100 else int(t) for t in labels[:-1]
    ]
    return shifted


def verify_whisper_label_parity(
    labels: Sequence[int],
    *,
    sot_id: int = WHISPER_SOT,
    no_timestamps_id: int = WHISPER_NO_TIMESTAMPS,
    eot_id: int = WHISPER_EOT,
) -> tuple[list[int], list[int]]:
    """Assert training labels produce exact desktop prefix `[50257, 50362, content...]`."""
    lbl = [int(t) for t in labels if int(t) != -100]
    if len(lbl) < 2:
        raise ValueError(f"Whisper labels too short: {lbl}")
    if lbl[0] == sot_id:
        raise ValueError("Whisper labels must not start with <|startoftranscript|> (causes duplicate SOT!)")
    if lbl[0] != no_timestamps_id:
        raise ValueError(f"Expected labels[0]={no_timestamps_id}, got {lbl[0]}")
    if lbl[-1] != eot_id:
        raise ValueError(f"Expected labels[-1]={eot_id}, got {lbl[-1]}")
    if any(t in (sot_id, no_timestamps_id, eot_id) for t in lbl[1:-1]):
        raise ValueError(f"Unexpected control token inside Whisper content labels: {lbl}")
    shifted = shift_whisper_tokens_right(lbl, decoder_start_token_id=sot_id, pad_token_id=eot_id)
    if shifted[:2] != [sot_id, no_timestamps_id]:
        raise ValueError(f"Shifted decoder_input_ids mismatch desktop prefix: {shifted[:4]}")
    return shifted, lbl


def min_ctc_frames(token_ids: Sequence[int]) -> int:
    """Minimum encoder steps required by CTC (includes 1 blank per adjacent identical token)."""
    seq = [int(t) for t in token_ids if int(t) != 0]
    if not seq:
        return 0
    repeats = sum(1 for i in range(1, len(seq)) if seq[i] == seq[i - 1])
    return len(seq) + repeats


def validate_ctc_length(token_ids: Sequence[int], enc_steps: int) -> bool:
    """Return True iff `token_ids` can align validly to `enc_steps` under CTC."""
    return min_ctc_frames(token_ids) <= int(enc_steps)


def word_to_phonemes(word: str, cmudict: dict[str, tuple[str, ...]] | None = None) -> tuple[str, ...]:
    w = word.lower().strip("'")
    if not w:
        return ()
    if cmudict and w in cmudict:
        return cmudict[w]
    out: list[str] = []
    i = 0
    while i < len(w):
        matched = False
        for grapheme, phones in _G2P_DIGRAPHS:
            if w.startswith(grapheme, i):
                out.extend(phones)
                i += len(grapheme)
                matched = True
                break
        if matched:
            continue
        ch = w[i]
        if ch in _G2P_SINGLE:
            out.extend(_G2P_SINGLE[ch])
        i += 1
    return tuple(out)


def text_to_phoneme_ids(
    text: str, cmudict: dict[str, tuple[str, ...]] | None = None
) -> list[int]:
    """Encode English text to 41-class ARPAbet phoneme IDs with word boundaries `|`."""
    words = _WORD_RE.findall(text.lower().replace("’", "'"))
    ids: list[int] = []
    boundary_id = PHONEME_TO_ID["|"]
    for idx, word in enumerate(words):
        phones = word_to_phonemes(word, cmudict)
        if not phones:
            continue
        if idx > 0 and ids:
            ids.append(boundary_id)
        for p in phones:
            pid = PHONEME_TO_ID.get(p)
            if pid is not None and pid > 0:
                ids.append(pid)
    return ids
