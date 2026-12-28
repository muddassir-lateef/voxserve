import pytest

from bench.llm_speed import totals
from bench.speech_copies import OWN, SHARED, kinds, most_at_once
from bench.traces import Row, match


def test_a_copy_shares_its_card_if_any_other_process_is_on_it() -> None:
    placement = ["GPU-a, 1", "GPU-a, 2", "GPU-b, 3", ""]
    assert kinds(placement, ["1", "3", "9"]) == {"1": SHARED, "3": OWN}


def trace(name: str, start_s: float, first_audio: float) -> list[Row]:
    base = {"trace_id": name, "turn": "1", "start_ns": str(int(start_s * 1e9))}
    return [
        base | {"name": "turn", "duration_ms": "0"},
        base | {"name": "asr.final", "duration_ms": "100"},
        base | {"name": "playback.start", "duration_ms": str(first_audio)},
    ]


def turn(calls: int, began: float, first_audio: float) -> Row:
    values = {"calls": calls, "call": 0, "turn": 1, "asr_ms": 100, "silence_ms": 0}
    return {k: str(v) for k, v in values.items()} | {
        "call_began_s": str(began),
        "first_audio_ms": str(first_audio),
    }


def test_a_reply_with_the_same_times_in_another_level_is_not_mixed_up() -> None:
    spans = [
        *trace("early", 1000, 700),
        *trace("early2", 1010, 800),
        *trace("early3", 1020, 900),
        *trace("late", 5000, 700.4),
    ]
    turns = [turn(1, 0, 700.3), turn(1, 10, 800), turn(1, 20, 900)]
    everything = {"early", "early2", "early3", "late"}
    assert match(turns, spans, everything) == ["early", "early2", "early3"]


def test_a_reply_without_a_fitting_trace_is_an_error() -> None:
    with pytest.raises(SystemExit, match="no trace fits"):
        match([turn(1, 0, 700)], trace("other", 1000, 900), {"other"})


def test_both_requests_of_a_lookup_count_towards_the_llms_speed() -> None:
    base = {"name": "llm.infer", "trace_id": "a"}
    spans = [
        base | {"tokens": "20", "duration_ms": "300"},
        base | {"tokens": "30", "duration_ms": "500"},
        base | {"tokens": "", "duration_ms": "50"},
    ]
    assert totals(spans) == {"a": (50, 800.0)}


def test_only_sentences_that_overlap_count_as_made_at_once() -> None:
    def sentence(trace: str, start_ms: int, length_ms: int) -> Row:
        return {
            "trace_id": trace,
            "start_ns": str(start_ms * 1_000_000),
            "duration_ms": str(length_ms),
        }

    sentences = [
        sentence("a", 0, 100),
        sentence("b", 90, 100),
        sentence("c", 180, 100),
        sentence("d", 500, 10),
    ]
    assert most_at_once(sentences) == {"a": 2, "b": 2, "c": 2, "d": 1}
