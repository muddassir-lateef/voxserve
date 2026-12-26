import pytest

from tests.helpers import VAD
from voxserve.sentences import SentenceSplitter
from voxserve.vad import Endpointer, VadEvent


def events(scores: list[float]) -> list[tuple[int, VadEvent]]:
    endpointer = Endpointer(VAD)
    return [(i, e) for i, s in enumerate(scores) if (e := endpointer.push(s))]


def test_finds_one_utterance() -> None:
    # 160 ms of speech is 5 windows; 500 ms of silence is 16.
    found = events([0.0] * 3 + [0.9] * 20 + [0.0] * 30)
    assert found == [(7, VadEvent.SPEECH_START), (38, VadEvent.SPEECH_END)]


def test_ignores_clicks_and_short_pauses() -> None:
    assert events([0.9] * 3 + [0.0] * 30) == []
    assert len(events([0.9] * 10 + [0.0] * 10 + [0.9] * 10)) == 1


def test_does_not_flicker_near_the_threshold() -> None:
    assert len(events([0.9] * 5 + [0.45] * 40)) == 1


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hallo! Wie geht es? Gut.", ["Hallo!", "Wie geht es?", "Gut."]),
        ("Es kommt am 3. Januar an. Bis dann.", ["Es kommt am 3. Januar an.", "Bis dann."]),
        ("Die Nummer ist 4711. Danke.", ["Die Nummer ist 4711.", "Danke."]),
        ("Das ist z.B. morgen. Ja.", ["Das ist z.B. morgen.", "Ja."]),
        ("Ohne Punkt", ["Ohne Punkt"]),
        ("", []),
    ],
)
def test_sentences_do_not_depend_on_chunking(text: str, expected: list[str]) -> None:
    for size in (1, 3, len(text) or 1):
        splitter = SentenceSplitter("German")
        parts = [text[i : i + size] for i in range(0, len(text), size)]
        done = [s for part in parts for s in splitter.push(part)]
        assert done + splitter.flush() == expected


def test_english_sentences() -> None:
    splitter = SentenceSplitter("English")
    text = "Ask Mr. Smith at no. 12. It comes by 4 p.m. Goodbye."
    # "12." ends a sentence in English, but would be an ordinal in German.
    assert splitter.push(text) + splitter.flush() == [
        "Ask Mr. Smith at no.",
        "12.",
        "It comes by 4 p.m.",
        "Goodbye.",
    ]
