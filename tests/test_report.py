import math
from xml.etree import ElementTree

import pytest

from bench.report import budget_chart, concurrency_chart, fill, turn_at


def turn(number: int, asr: float, llm: float, tts: float) -> dict[str, float]:
    total = asr + llm + tts
    return {"turn": number, "asr_ms": asr, "llm_ms": llm, "tts_ms": tts, "first_audio_ms": total}


def test_the_chosen_turn_is_a_real_one() -> None:
    turns = [turn(1, 100, 10 * i, 50) for i in range(1, 21)]
    assert turn_at(turns, 95) == turns[18]


def test_charts_are_valid_svg_even_with_unanswered_levels() -> None:
    turns = [turn(q, 100, 200 * q * i, 200) for q in (1, 2) for i in range(1, 5)]
    ElementTree.fromstring(budget_chart(turns))
    levels = [
        {"calls": 1, "first_audio_ms": {"p50": 600, "p95": 1400, "p99": 1500}},
        {"calls": 100, "first_audio_ms": {"p50": 30_000, "p95": None, "p99": None}},
    ]
    chart = concurrency_chart(levels)
    ElementTree.fromstring(chart)
    assert "nan" not in chart and str(math.inf) not in chart


def test_only_the_named_block_changes() -> None:
    end = "<!-- /results -->"
    readme = f"a\n<!-- results:x -->\nold\n{end}\nb\n<!-- results:y -->\nkeep\n{end}"
    assert fill(readme, "x", "new") == readme.replace("old", "new")
    with pytest.raises(SystemExit):
        fill(readme, "z", "new")
