"""Find the trace of each reply in a load test.

The load test measures from the caller's side and does not know the trace. Both record
the same times, so each reply gets the trace with the closest ones, among the traces from
the same moment.
"""

import csv
import statistics
from collections import defaultdict
from collections.abc import Collection
from pathlib import Path

MAX_ERROR_MS = 5
WINDOW_S = 20
"""Callers start within a few seconds of each other, so this covers one level's clock."""


Row = dict[str, str]


def read(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def match(turns: list[Row], spans: list[Row], wanted: Collection[str]) -> list[str]:
    """The trace of each turn. `spans` come from the ingress, `wanted` is this run."""
    traces: dict[str, dict[str, Row]] = defaultdict(dict)
    for span in spans:
        if span["trace_id"] in wanted:
            traces[span["trace_id"]][span["name"]] = span
    whole = {
        trace: named
        for trace, named in traces.items()
        if {"turn", "asr.final", "playback.start"} <= named.keys()
    }

    def error(turn: Row, trace: str) -> float:
        named = whole[trace]
        return abs(
            float(named["playback.start"]["duration_ms"]) - float(turn["first_audio_ms"])
        ) + abs(float(named["asr.final"]["duration_ms"]) - float(turn["asr_ms"]))

    def clock(turn: Row, trace: str) -> float:
        return int(whole[trace]["turn"]["start_ns"]) / 1e9 - float(turn["call_began_s"])

    def same_question(turn: Row) -> list[str]:
        return [t for t, named in whole.items() if named["turn"]["turn"] == turn["turn"]]

    found: list[str] = []
    for calls in dict.fromkeys(turn["calls"] for turn in turns):
        level = [t for t in turns if t["calls"] == calls]
        began = statistics.median(
            clock(t, min(same_question(t), key=lambda trace, t=t: error(t, trace)))  # type: ignore[misc]
            for t in level
        )
        for turn in level:
            near = [
                trace
                for trace in same_question(turn)
                if trace not in found and abs(clock(turn, trace) - began) < WINDOW_S
            ]
            best = min(near, key=lambda trace: error(turn, trace), default=None)
            if best is None or error(turn, best) > MAX_ERROR_MS:
                raise SystemExit(f"no trace fits call {turn['call']} with {calls} callers")
            found.append(best)
    return found
