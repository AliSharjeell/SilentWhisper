"""Compact English word, phoneme and context statistics for visual candidates."""

import hashlib
import math
from bisect import bisect_left
from functools import lru_cache
from pathlib import Path

import numpy as np

VOCAB = Path(__file__).with_name("spoken-en.npz")
SHIFT = 20


def fingerprint(word):
    return int.from_bytes(hashlib.blake2b(word.encode("ascii"), digest_size=8).digest(), "little")


class Vocabulary:
    def __init__(self, source=VOCAB):
        with np.load(source, allow_pickle=False) as data:
            self.keys = memoryview(data["keys"])
            self.count = memoryview(data["count"])
            self.phones = memoryview(data["phones"])
            self.pairs = memoryview(data["pairs"])
            self.pc = memoryview(data["pc"])
            self.triples = memoryview(data["triples"])
            self.tc = memoryview(data["tc"])
            self.total = int(data["count"].sum()) + len(self.keys)
        self.lookup = lru_cache(maxsize=32768)(self.lookup)
        self.context = lru_cache(maxsize=32768)(self.context)

    def lookup(self, word):
        if not word.isascii():
            return 0
        key = fingerprint(word)
        pos = bisect_left(self.keys, key)
        return pos + 1 if pos < len(self.keys) and self.keys[pos] == key else 0

    @staticmethod
    def _get(keys, counts, key):
        pos = bisect_left(keys, key)
        return counts[pos] if pos < len(keys) and keys[pos] == key else 0

    def context(self, a, b, c):
        """Interpolated log probabilities with backoff for unseen histories."""
        unigram = (self.count[c] + 0.5) / self.total
        bigram = trigram = unigram
        if b:
            pair = self._get(self.pairs, self.pc, (b << SHIFT) | c)
            # Pruned contexts back off strongly, even for frequent function words.
            prior = 12 + 0.15 * self.count[b]
            bigram = (max(pair - 1, 0) + prior * unigram) / (self.count[b] + prior)
            trigram = bigram
            if a:
                prev = (a << SHIFT) | b
                seen = self._get(self.pairs, self.pc, prev)
                if seen >= 4:
                    match = self._get(self.triples, self.tc, (prev << SHIFT) | c)
                    prior = 6 + 0.25 * seen
                    trigram = (max(match - 2, 0) + prior * bigram) / (seen + prior)
        return math.log(unigram), math.log(bigram), math.log(trigram)
