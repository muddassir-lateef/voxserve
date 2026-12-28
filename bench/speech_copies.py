"""Which copy of the speech model spoke each reply of a load test, and did it have gaps?

    python -m bench.speech_copies --placement runs/bench/cards_2.cards \\
        --traces runs/traces bench/results/cards_2

The load test does not know the copy, but the traces do. Writes `copies.csv` next to the
results, with the most sentences that copy was making at once during the reply.
"""

import argparse
import csv
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

from bench.traces import Row, match, read

OWN, SHARED, BOTH = "own card", "shared card", "both"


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


def most_at_once(sentences: list[Row]) -> dict[str, int]:
    """Per trace: the most sentences one copy was making at once during its own."""
    times = [
        (start := int(s["start_ns"]), start + float(s["duration_ms"]) * 1e6, s["trace_id"])
        for s in sentences
    ]
    most: dict[str, int] = defaultdict(int)
    for start, end, trace in times:
        # The number only rises when a sentence begins, so those moments are enough.
        for moment in (began for began, _, _ in times if start <= began < end):
            busy = sum(began <= moment < ended for began, ended, _ in times)
            most[trace] = max(most[trace], busy)
    return dict(most)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="folder with the load test's turns.csv")
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--placement", type=Path, required=True)
    args = parser.parse_args()

    files = {path.name.split("-")[1]: path for path in args.traces.glob("tts-*.csv")}
    copies = kinds(args.placement.read_text("utf-8").splitlines(), files)
    copy_of: dict[str, str] = {}
    at_once: dict[str, int] = {}
    for pid, kind in copies.items():
        sentences = [span for span in read(files[pid]) if span["name"] == "tts.infer"]
        for trace, most in most_at_once(sentences).items():
            copy_of[trace] = BOTH if trace in copy_of else kind
            at_once[trace] = max(most, at_once.get(trace, 0))
    spans = [span for path in args.traces.glob("ingress-*.csv") for span in read(path)]
    turns = read(args.result / "turns.csv")
    rows = [
        {k: turn[k] for k in ("calls", "call", "turn", "silence_ms")}
        | {"copy": copy_of[trace], "at_once": str(at_once[trace])}
        for turn, trace in zip(turns, match(turns, spans, copy_of), strict=True)
    ]
    with (args.result / "copies.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"matched {len(rows)} replies to {len(copies)} copies")


if __name__ == "__main__":
    main()
