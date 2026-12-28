import json
import math
from pathlib import Path
from xml.etree import ElementTree

import pytest

from bench.report import (
    budget_chart,
    comparison,
    concurrency_chart,
    fill,
    gapless,
    languages,
    llm_speeds,
    pairs,
    replicas_note,
    scaling,
    speed_needed,
    turn_at,
)
from voxserve.backends._codec import Chunking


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


def test_the_second_chunk_sets_the_speed_playback_needs() -> None:
    # 3 frames play while 4 more are made.
    assert speed_needed(Chunking(first=3, most=12)) == pytest.approx(4 / 3)
    # Equal chunks only have to keep up.
    assert speed_needed(Chunking(first=12, most=12)) == 1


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


def test_scaling_reports_when_the_second_copy_was_ready(tmp_path: Path) -> None:
    def save(name: str, hardware: str, changes: list[dict[str, object]]) -> None:
        level = {
            "calls": 10,
            "seconds": 300.0,
            "turns": 20,
            "answered": 20,
            "replies_with_silence": 3,
            "first_audio_ms": {"p50": 900, "p95": None},
            "gpu": {"utilisation_percent_p50_while_replying": 70, "peak_memory_mib": 2048},
            "replica_changes": changes,
        }
        (tmp_path / name).mkdir(exist_ok=True)
        summary = {"hardware": hardware, "levels": [level]}
        (tmp_path / name / "summary.json").write_text(json.dumps(summary), "utf-8")

    ready = {"at_s": 95.2, "deployment": "TTSDeployment", "running": 2}
    save("scale_1", "a card", [])
    save("scale_2", "a card", [])
    save("scale_auto", "a card", [ready])
    (tmp_path / "scale_auto/turns.csv").write_text(
        "call_began_s,first_audio_ms\n0,2000\n95.1,3000\n96,1000\n", "utf-8"
    )
    text = scaling(tmp_path)
    assert "ready 95 s after" in text
    assert "before it was ready: p50 2,000 ms, p95 3,000 ms" in text
    assert "Calls after: p50 1,000 ms" in text
    save("scale_auto", "a card", [])
    assert "no second copy became ready in 300 s" in scaling(tmp_path)
    save("scale_auto", "another card", [ready])
    with pytest.raises(SystemExit, match="different machines"):
        scaling(tmp_path)


def test_gapless_stops_at_the_first_gap_or_lost_reply() -> None:
    def level(calls: int, gaps: int, answered: int = 10) -> dict[str, int]:
        return {"calls": calls, "turns": 10, "answered": answered, "replies_with_silence": gaps}

    assert gapless([level(2, 0), level(3, 0), level(4, 1), level(5, 0)]) == 3
    assert gapless([level(2, 0), level(3, 0, answered=9)]) == 2
    assert gapless([level(2, 1)]) == 0


def test_a_comparison_names_the_callers_served_without_a_gap(tmp_path: Path) -> None:
    def level(calls: int, gaps: int) -> dict[str, object]:
        return {
            "calls": calls,
            "turns": 10,
            "answered": 10,
            "replies_with_silence": gaps,
            "first_audio_ms": {"p50": 700},
            "tts_ms": {"p50": 200},
            "gpu": {"peak_memory_mib": 20480},
        }

    for name, gaps in {"a": (0, 3), "b": (1, 9)}.items():
        (tmp_path / name).mkdir()
        run = {"hardware": "a card", "levels": [level(2, gaps[0]), level(3, gaps[1])]}
        (tmp_path / name / "summary.json").write_text(json.dumps(run), "utf-8")
    text = comparison(tmp_path, {"a": "One", "b": "Two"})
    assert "| 3 | 3/10 | 9/10 |" in text
    assert "without a single audible gap: one: 2; two: fewer than 2." in text
    assert "fullest card: 20.0 GiB" in text


def test_llm_speed_is_tokens_per_second_for_each_level(tmp_path: Path) -> None:
    (tmp_path / "a").mkdir()
    rows = ["calls,call,turn,tokens,llm_infer_ms", "2,0,1,50,500", "2,1,1,30,600", "5,0,1,10,1000"]
    (tmp_path / "a/llm.csv").write_text("\n".join(rows), "utf-8")
    assert llm_speeds(tmp_path, ["a"]) == [["2", "50"], ["5", "10"]]


def test_the_pairs_add_up_to_what_the_readme_says() -> None:
    root = Path(__file__).parents[1]
    block = pairs(root / "bench/results")
    assert "| All | 124/408 | **0/408** | 1/312 |" in block
    readme = (root / "README.md").read_text("utf-8")
    assert "one audible gap in 312 replies" in readme and "124 in 408" in readme
