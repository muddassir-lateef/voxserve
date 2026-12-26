"""Word error rate for German, treating "vierzehn" and "14" as the same word."""

import re
from collections.abc import Sequence
from itertools import pairwise

_UNITS = ["null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"]
_TEENS = [
    "zehn",
    "elf",
    "zwölf",
    "dreizehn",
    "vierzehn",
    "fünfzehn",
    "sechzehn",
    "siebzehn",
    "achtzehn",
    "neunzehn",
]
_TENS = ["zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"]


def _numbers() -> dict[str, str]:
    known = {word: str(n) for n, word in enumerate(_UNITS + _TEENS)} | {"zwo": "2"}
    for ten, tens in enumerate(_TENS, start=2):
        known[tens] = str(ten * 10)
        for unit, word in enumerate(_UNITS[1:], start=1):
            known[f"{'ein' if unit == 1 else word}und{tens}"] = str(ten * 10 + unit)
    return {word.replace("ß", "ss"): digits for word, digits in known.items()}


_NUMBERS = _numbers()


def words(text: str) -> list[str]:
    """Lower case, no punctuation, numbers as digits. Digits read out one by one
    are joined, so "vier sieben eins eins", "4 7 1 1" and "4711" are equal."""
    found = re.findall(r"[^\W_]+", text.lower().replace("ß", "ss"))
    out: list[str] = []
    spelling = False
    for word in (_NUMBERS.get(w, w) for w in found):
        digit = len(word) == 1 and word.isdigit()
        if digit and spelling:
            out[-1] += word
        else:
            out.append(word)
        spelling = digit
    return out


def errors(reference: Sequence[str], heard: Sequence[str]) -> int:
    """The fewest insertions, deletions and substitutions between the two."""
    row = list(range(len(heard) + 1))
    for i, expected in enumerate(reference, start=1):
        new = [i]
        for j, ((diagonal, above), got) in enumerate(zip(pairwise(row), heard, strict=True)):
            new.append(min(diagonal + (expected != got), above + 1, new[j] + 1))
        row = new
    return row[-1]


def error_rate(references: Sequence[str], heard: Sequence[str]) -> float:
    """Errors over all sentences, divided by all reference words."""
    pairs = [(words(r), words(h)) for r, h in zip(references, heard, strict=True)]
    return sum(errors(r, h) for r, h in pairs) / sum(len(r) for r, _ in pairs)
