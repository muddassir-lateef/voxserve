import pytest

from bench.speech_copies import OWN, SHARED, Row, kinds, match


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
    copies = {"early": OWN, "early2": OWN, "early3": OWN, "late": SHARED}
    turns = [turn(1, 0, 700.3), turn(1, 10, 800), turn(1, 20, 900)]
    assert [r["copy"] for r in match(turns, spans, copies)] == [OWN, OWN, OWN]


def test_a_reply_without_a_fitting_trace_is_an_error() -> None:
    with pytest.raises(SystemExit, match="no trace fits"):
        match([turn(1, 0, 700)], trace("other", 1000, 900), {"other": OWN})
