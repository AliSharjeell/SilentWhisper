"""Small text utilities for English dictation and reproducible error counts."""

import re

SMALL = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
]
TENS = ["_", "_", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
CONTRACTIONS = {
    "i'm": "i am",
    "it's": "it is",
    "we're": "we are",
    "they're": "they are",
    "you're": "you are",
    "i've": "i have",
    "i'll": "i will",
    "can't": "cannot",
    "don't": "do not",
    "didn't": "did not",
    "isn't": "is not",
}


def number(match: re.Match) -> str:
    whole, _, decimal = match.group().partition(".")
    n = int(whole)
    if n < 20:
        result = SMALL[n]
    else:
        result = TENS[n // 10] + (" " + SMALL[n % 10] if n % 10 else "")
    if decimal:
        result += " point " + " ".join(SMALL[int(digit)] for digit in decimal)
    return result


def normalize(text: str) -> list[str]:
    text = text.lower().replace("’", "'")
    text = re.sub(r"\b\d{1,2}(?:\.\d+)?\b", number, text)
    words = re.findall(r"[a-z0-9]+(?:'[a-z]+)?", text)
    return " ".join(CONTRACTIONS.get(word, word) for word in words).split()


def errors(reference: list[str], hypothesis: list[str]) -> int:
    """Word-level Levenshtein distance."""
    previous = list(range(len(hypothesis) + 1))
    for index, expected in enumerate(reference, 1):
        row = [index]
        for j, actual in enumerate(hypothesis, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (expected != actual)))
        previous = row
    return previous[-1]


def sentence(text: str) -> str:
    text = re.sub(r"\bi\b", "I", text.strip())
    return text[:1].upper() + text[1:]
