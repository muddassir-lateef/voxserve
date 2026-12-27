"""Which copy of the speech model spoke each reply of a load test, and did it have gaps?

    python -m bench.speech_copies --placement runs/bench/cards_2.cards \\
        --traces runs/traces bench/results/cards_2

The load test measures from the caller's side and does not know the copy. The traces do.
Both record the same times, so each reply is matched to the trace with the closest ones,
among the traces from the same moment. Writes `copies.csv` next to the results.
"""

import argparse
import csv
import statistics
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

OWN, SHARED, BOTH = "own card", "shared card", "both"
MAX_ERROR_MS = 5
WINDOW_S = 20
"""Callers start within a few seconds of each other, so this covers one level's clock."""

Row = dict[str, str]


def read(path: Path) -> list[Row]:
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def kinds(placement: Iterable[str], speech: Iterable[str]) -> dict[str, str]:
    """Process id of each speech copy -> whether other processes use its card.

    `placement` holds lines of "card, process id", as nvidia-smi prints them."""
    cards: dict[str, set[str]] = defaultdict(set)
    for line in placement:
        if line.strip():
            card, pid = (part.strip() for part in line.split(","))
            cards[card].add(pid)
    wanted = set(speech)
    return {
        pid: OWN if len(pids) == 1 else SHARED
        for pids in cards.values()
        for pid in pids
        if pid in wanted
    }


def match(turns: list[Row], spans: list[Row], copy_of: dict[str, str]) -> list[Row]:
    """`spans` come from the ingress, `copy_of` maps a trace to its speech copy."""
    traces: dict[str, dict[str, Row]] = defaultdict(dict)
    for span in spans:
        if span["trace_id"] in copy_of:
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

    found, used = [], set()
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
                if trace not in used and abs(clock(turn, trace) - began) < WINDOW_S
            ]
            best = min(near, key=lambda trace: error(turn, trace), default=None)
            if best is None or error(turn, best) > MAX_ERROR_MS:
                raise SystemExit(f"no trace fits call {turn['call']} with {calls} callers")
            used.add(best)
            kept = {k: turn[k] for k in ("calls", "call", "turn", "silence_ms")}
            found.append(kept | {"copy": copy_of[best]})
    return found


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="folder with the load test's turns.csv")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--placement", type=Path, required=True)
    args = parser.parse_args()

    files = {path.name.split("-")[1]: path for path in args.traces.glob("tts-*.csv")}
    copies = kinds(args.placement.read_text("utf-8").splitlines(), files)
    copy_of: dict[str, str] = {}
    for pid, kind in copies.items():
        for span in read(files[pid]):
            if span["name"] == "tts.infer":
                known = copy_of.setdefault(span["trace_id"], kind)
                if known != kind:
                    copy_of[span["trace_id"]] = BOTH
    spans = [span for path in args.traces.glob("ingress-*.csv") for span in read(path)]
    rows = match(read(args.result / "turns.csv"), spans, copy_of)
    with (args.result / "copies.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"matched {len(rows)} replies to {len(copies)} copies")


if __name__ == "__main__":
    main()
