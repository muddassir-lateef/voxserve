"""Split a streamed reply into sentences, so speech can start before it ends."""

import re

_END = re.compile(r"[.!?…]+[\"“”)]*\s+|\n+")
_ABBREVIATIONS = frozenset(
    {
        "bzw",
        "ca",
        "dr",
        "evtl",
        "ggf",
        "inkl",
        "mio",
        "mrd",
        "nr",
        "prof",
        "str",
        "tel",
        "usw",
        "vgl",
        "z.b",
        "d.h",
        "u.a",
    }
)


class SentenceSplitter:
    """German-aware enough for short spoken replies."""

    def __init__(self) -> None:
        self._buffer = ""

    def push(self, text: str) -> list[str]:
        """Add text and return the sentences it completed."""
        self._buffer += text
        done, start = [], 0
        for match in _END.finditer(self._buffer):
            sentence = self._buffer[start : match.end()].strip()
            if sentence and not self._continues(sentence):
                done.append(sentence)
                start = match.end()
        self._buffer = self._buffer[start:]
        return done

    def flush(self) -> list[str]:
        rest, self._buffer = self._buffer.strip(), ""
        return [rest] if rest else []

    @staticmethod
    def _continues(sentence: str) -> bool:
        """Whether the final full stop belongs to an abbreviation or an ordinal."""
        if not sentence.endswith("."):
            return False
        last = sentence.split()[-1].rstrip(".").lower()
        # "am 3. Januar", but not a tracking number at the end of a sentence.
        ordinal = last.isdigit() and len(last) <= 2
        return ordinal or last in _ABBREVIATIONS or (len(last) == 1 and last.isalpha())
