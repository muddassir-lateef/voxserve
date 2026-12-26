import json
import math
from pathlib import Path
from xml.etree import ElementTree

import pytest

from bench.report import (
    budget_chart,
    concurrency_chart,
    fill,
    languages,
    replicas_note,
    turn_at,
)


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


def test_a_replica_cap_is_not_presented_as_a_scaling_result() -> None:
    config = {leg: {"scaling": {"max_replicas": 1}} for leg in ("asr", "llm", "tts")}
    assert "does not test autoscaling" in replicas_note(config)
    config["tts"] = {"scaling": {"max_replicas": 2}}
    assert replicas_note(config) == "Most replicas the config allows: ASR 1, LLM 1, TTS 2."


def test_only_the_named_block_changes() -> None:
    end = "<!-- /results -->"
    readme = f"a\n<!-- results:x -->\nold\n{end}\nb\n<!-- results:y -->\nkeep\n{end}"
    assert fill(readme, "x", "new") == readme.replace("old", "new")
    with pytest.raises(SystemExit):
        fill(readme, "z", "new")


def test_languages_are_not_mixed_up(tmp_path: Path) -> None:
    level = {"first_audio_ms": {"p50": 700, "p95": 1400}, "turns": 2, "replies_with_silence": 0}
    for name, language in (("demo", "German"), ("demo_en", "German")):
        folder = tmp_path / name
        folder.mkdir()
        config = {"session": {"language": language}}
        summary = {"hardware": "a card", "config": config, "levels": [level]}
        (folder / "summary.json").write_text(json.dumps(summary), "utf-8")
        (folder / "turns.csv").write_text(
            "turn,outcome,first_audio_ms\n1,x,700\n2,x,1400\n", "utf-8"
        )
    with pytest.raises(SystemExit, match="demo_en was measured in German"):
        languages(tmp_path)
    english = tmp_path / "demo_en/summary.json"
    english.write_text(english.read_text("utf-8").replace("German", "English"), "utf-8")
    assert "| English | 700 ms | 1,400 ms | 700 ms | 1,400 ms | 0 of 2 |" in languages(tmp_path)
