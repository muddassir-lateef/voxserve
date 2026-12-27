import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bench.load import (
    Playback,
    Turn,
    first_over_target,
    fresh,
    gpu_summary,
    percentile,
    summarise,
    turns_of,
)
from voxserve.config import load_config

CONFIGS = Path(__file__).parents[1] / "configs"


def events(turn: int, **marks: float) -> list[dict[str, Any]]:
    return [{"turn": turn, "name": n.replace("_", "."), "ms": ms} for n, ms in marks.items()]


ANSWERED = {"asr_final": 100.0, "reply": 250.0, "playback_start": 400.0, "turn_complete": 900.0}


def ended(turn: int) -> dict[str, Any]:
    return {"turn": turn, "name": "vad.speech_end", "ms": 0.0}


def test_percentiles_are_measured_values() -> None:
    values = [float(v) for v in range(1, 101)]
    assert [percentile(values, p) for p in (50, 95, 99)] == [50, 95, 99]
    assert percentile([7.0], 99) == 7


def test_stages_add_up_and_later_sentences_do_not_move_them() -> None:
    log = [ended(1), *events(1, **ANSWERED), *events(1, reply=700.0)]
    [turn] = turns_of(log, calls=5, call=2, expected=1, failure=None)
    assert turn == Turn(5, 2, 1, "complete", 100, 150, 150, 400)


def test_a_resumed_turn_is_not_an_extra_utterance() -> None:
    log = [ended(1), *events(1, turn_resumed=50.0), ended(2), *events(2, **ANSWERED)]
    [turn] = turns_of(log, 1, 0, expected=1, failure=None)
    assert turn.outcome == "complete"


def test_unanswered_turns_count_as_the_slowest() -> None:
    log = [ended(1), *events(1, **ANSWERED), ended(2)]
    turns = turns_of(log, 1, 0, expected=3, failure="TimeoutError")
    assert [t.outcome for t in turns] == ["complete", "TimeoutError", "TimeoutError"]
    assert math.isinf(turns[1].first_audio_ms)
    summary = summarise(turns)
    assert (summary["turns"], summary["answered"]) == (3, 1)
    assert summary["first_audio_ms"]["p95"] is None


def test_the_level_that_misses_the_target() -> None:
    def level(calls: int, p95: float | None) -> dict[str, Any]:
        return {"calls": calls, "first_audio_ms": {"p95": p95}}

    assert first_over_target([level(1, 500), level(5, 800)]) is None
    assert first_over_target([level(1, 500), level(5, 801), level(10, None)]) == 5
    assert first_over_target([level(1, 500), level(5, None)]) == 5


def test_the_stub_config_differs_from_the_real_one_only_in_the_llm() -> None:
    real, stub = (
        yaml.safe_load((CONFIGS / name).read_text("utf-8"))
        for name in ("cpu.yaml", "cpu-stub.yaml")
    )
    assert load_config(CONFIGS / "cpu-stub.yaml").llm.model.model_id == "stub"
    del real["llm"]["model"], stub["llm"]["model"]
    assert real == stub


def test_playback_finds_the_silence_a_caller_would_hear() -> None:
    second = bytes(24_000 * 2)
    playback = Playback()
    playback.event({"name": "vad.speech_end", "turn": 1})
    playback.audio(second, 10.0)
    playback.audio(second, 10.5)  # early: plays until 12.0
    playback.audio(second, 12.25)  # 250 ms late
    playback.event({"name": "vad.speech_end", "turn": 2})
    playback.audio(second, 60.0)  # the caller's own turn is not a gap
    assert playback.silence_ms == {1: 250.0}


def test_replayed_audio_differs_inaudibly() -> None:
    pcm = np.array([-32768, 0, 1000, 32767] * 100, dtype="<i2").tobytes()
    first, second = fresh(pcm), fresh(pcm)
    assert first != second
    heard, spoken = (np.frombuffer(b, "<i2").astype(int) for b in (first, pcm))
    assert abs(heard - spoken).max() <= 1


def test_two_cards_are_reported_apart() -> None:
    samples = [([90, 10], [100, 500], True), ([20, 0], [300, 400], False)]
    both = gpu_summary(samples)
    assert both["utilisation_percent_p50_while_replying"] == 90
    assert both["peak_memory_mib"] == 500
    assert [card["peak_memory_mib"] for card in both["cards"]] == [300, 500]
    assert "cards" not in gpu_summary([([90], [100], True)])
