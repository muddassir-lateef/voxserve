"""How fast the LLM wrote each reply of a load test, from the traces.

    python -m bench.llm_speed --traces runs/traces bench/results/mps_off

Writes `llm.csv` next to the results. A reply with a lookup takes two requests, which
are added up. The time runs from the request to the last token, waiting included.
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

from bench.traces import Row, match, read


def totals(spans: list[Row]) -> dict[str, tuple[int, float]]:
    """Tokens and milliseconds per trace. Requests that were cut off count for nothing."""
    found: dict[str, tuple[int, float]] = defaultdict(lambda: (0, 0.0))
    for span in spans:
        if span["name"] == "llm.infer" and span.get("tokens"):
            tokens, busy = found[span["trace_id"]]
            found[span["trace_id"]] = (
                tokens + int(span["tokens"]),
                busy + float(span["duration_ms"]),
            )
    return dict(found)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result", type=Path, help="folder with the load test's turns.csv")
    parser.add_argument("--traces", type=Path, required=True)
    args = parser.parse_args()

    def spans(service: str) -> list[Row]:
        return [span for path in args.traces.glob(f"{service}-*.csv") for span in read(path)]

    written = totals(spans("llm"))
    turns = read(args.result / "turns.csv")
    with (args.result / "llm.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(("calls", "call", "turn", "tokens", "llm_infer_ms"))
        for turn, trace in zip(turns, match(turns, spans("ingress"), written), strict=True):
            tokens, busy = written[trace]
            writer.writerow((turn["calls"], turn["call"], turn["turn"], tokens, round(busy, 1)))
    print(f"wrote the LLM's speed for {len(turns)} replies")


if __name__ == "__main__":
    main()
