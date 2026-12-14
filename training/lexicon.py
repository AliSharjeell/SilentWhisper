"""Estimate pruned English n-grams from spoken dialogue, without cross-speaker joins."""

import re
from array import array
from collections import Counter
from pathlib import Path

import numpy as np

from lipreader.vocabulary import SHIFT, VOCAB, fingerprint

from .domain_vocab import DOMAIN_PHONES, DOMAIN_UTTERANCES
from .english_data import CORPORA, TEXT, fetch_text

WORDS = re.compile("[a-z]+(?:'[a-z]+)*")
ANNOTATION = re.compile(r"\[[^\]]*\]|\([^)]*\)")
SUFFIX = re.compile(r" '(s|re|ve|d|ll|m|t)\b")


def utterances(paths):
    for path in paths:
        with path.open(encoding="utf-8") as source:
            for line in source:
                line = ANNOTATION.sub(" ", line.lower().replace("’", "'"))
                words = WORDS.findall(SUFFIX.sub(r"'\1", line))
                if words:
                    yield words


def ngrams(tokens, order, minimum):
    # Zero separators break context at every speaker turn or out-of-vocabulary word.
    length = len(tokens) - order + 1
    packed = np.zeros(length, dtype=np.uint64)
    good = np.ones(length, dtype=bool)
    for i in range(order):
        ids = tokens[i : i + length]
        good &= ids != 0
        packed <<= SHIFT
        packed |= ids
    packed[~good] = 0
    packed.sort()
    starts = np.flatnonzero(packed[1:] != packed[:-1]) + 1
    counts = np.diff(starts, append=len(packed))
    keep = counts >= minimum
    return packed[starts[keep]], counts[keep].astype(np.uint32)


def fit(paths: list[Path], dictionary: Path, output: Path, *, include_domain: bool = False):
    phones = {}
    for row in dictionary.read_text(encoding="utf-8").splitlines():
        entry = row.split("#")[0].split()
        if entry and WORDS.fullmatch(entry[0]):
            phones[entry[0]] = len(entry) - 1
    if include_domain:
        for word, count in DOMAIN_PHONES.items():
            phones.setdefault(word, count)
    counts = Counter()
    for words in utterances(paths):
        counts.update(words)
    domain_lines: list[list[str]] = []
    if include_domain:
        # Modest weight so coding-agent and gaming vocabulary is well-supported
        # without distorting everyday English word frequencies.
        for word in DOMAIN_PHONES:
            counts[word] += 12
        for line in DOMAIN_UTTERANCES:
            words = WORDS.findall(line.lower())
            if words:
                domain_lines.append(words)
                for _ in range(8):
                    counts.update(words)
    vocab = set(phones) | {w for w, n in counts.items() if n >= 3}
    keys = sorted((fingerprint(w), w) for w in vocab)
    ids = {word: i for i, (_, word) in enumerate(keys, 1)}
    if len({k for k, _ in keys}) != len(ids) or len(ids) >= (1 << SHIFT):
        raise ValueError("Vocabulary does not fit the lookup tables")
    print(
        "Tokens", counts.total(), "vocabulary", len(ids), "pronunciations", len(phones), flush=True
    )
    rows = array("I", [0])
    for words in utterances(paths):
        rows.extend(ids.get(w, 0) for w in words)
        rows.append(0)
    if include_domain:
        for _ in range(8):
            for words in domain_lines:
                rows.extend(ids.get(w, 0) for w in words)
                rows.append(0)
    tokens = np.frombuffer(rows, dtype=np.uint32)
    pairs, pc = ngrams(tokens, 2, 2)
    triples, tc = ngrams(tokens, 3, 4)
    print("Pairs", len(pairs), "triples", len(triples), flush=True)
    np.savez_compressed(
        output,
        keys=np.array([k for k, _ in keys], dtype=np.uint64),
        count=np.array([0] + [counts[w] for w in ids], dtype=np.uint32),
        phones=np.array([0] + [phones.get(w, 0) for w in ids], dtype=np.uint8),
        pairs=pairs,
        pc=pc,
        triples=triples,
        tc=tc,
    )


if __name__ == "__main__":
    fetch_text()
    fit(
        [TEXT / f"{name}.txt" for name in CORPORA],
        TEXT / "cmudict.txt",
        VOCAB,
        include_domain=True,
    )
