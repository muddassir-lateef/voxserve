"""How long do the models keep working after the caller interrupts?

    python -m bench.cancel --hardware "..." --traces runs/traces --out bench/results/cancel.json \\
        runs/caller/1_where.wav runs/caller/3_interrupt.wav

Two kinds of interruption. The caller talks over the reply, which stops the
speech model. Or the caller pauses and goes on before the reply starts, which
stops the LLM. Measured from the moment the app decides to stop until the
replica reports the model idle, both from the spans of the turn.
"""

import argparse
import asyncio
import csv
import json
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from bench.load import fresh, percentile
from voxserve.client import RATE_IN, call, read_wav

STOPS = ("barge_in", "turn.resumed")
WORK = {"asr.infer": "asr", "llm.infer": "llm", "tts.infer": "tts"}


def stop_times(rows: Iterable[Mapping[str, str]]) -> dict[str, list[float]]:
    """Milliseconds from the decision to stop until each cancelled model was idle."""
    decided: dict[str, int] = {}
    ended: list[tuple[str, str, float]] = []
    for row in rows:
        start = int(row["start_ns"])
        if row["name"] in STOPS:
            decided[row["trace_id"]] = start
        elif row["name"] in WORK and row["cancelled"] == "True":
            ended.append(
                (WORK[row["name"]], row["trace_id"], start + float(row["duration_ms"]) * 1e6)
            )
    found: dict[str, list[float]] = defaultdict(list)
    for leg, trace, end in ended:
        if trace in decided:
            found[leg].append((end - decided[trace]) / 1e6)
    return dict(found)


def read_spans(directory: Path, since_ns: int) -> list[dict[str, str]]:
    rows = []
    for path in directory.glob("*.csv"):
        with path.open(newline="", encoding="utf-8") as f:
            rows += [row for row in csv.DictReader(f) if int(row["start_ns"]) >= since_ns]
    return rows


async def run(args: argparse.Namespace) -> None:
    question, interruption = (read_wav(f) for f in args.files)
    seen: Counter[str] = Counter()

    async def one(utterances: list[bytes], interrupt_after_s: float | None) -> None:
        await call(
            args.url,
            [fresh(u) for u in utterances],
            interrupt_after_s=interrupt_after_s,
            timeout_s=60,
            on_event=lambda e: seen.update([e["name"]]),
        )

    await one([question], None)  # warm up
    seen.clear()
    began = time.time_ns()
    # Five interruptions per call, so the history stays as short as in a real one.
    for i in range(args.rounds // 5):
        await one([question, interruption] * 3, 0.1 + 0.1 * (i % 5))
    for i in range(args.rounds):
        silence = bytes(2 * int(RATE_IN * (0.45 + 0.05 * (i % 8))))
        await one([question + silence + interruption], None)
    await asyncio.sleep(4)  # replicas write their spans about once a second

    times = stop_times(read_spans(args.traces, began))
    result: dict[str, Any] = {
        "hardware": args.hardware,
        "interruptions": {name: seen[name] for name in STOPS},
        "stop_ms": {
            leg: {"count": len(v)} | {f"p{p}": round(percentile(v, p), 1) for p in (50, 95, 99)}
            for leg, v in sorted(times.items())
        },
        "samples_ms": {leg: [round(x, 1) for x in v] for leg, v in sorted(times.items())},
    }
    args.out.write_text(json.dumps(result, indent=1) + "\n", "utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "samples_ms"}, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://localhost:8000/call")
    parser.add_argument("--hardware", required=True)
    parser.add_argument("--traces", type=Path, default=Path("runs/traces"))
    parser.add_argument("--rounds", type=int, default=50, help="interruptions of each kind")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("files", type=Path, nargs=2)
    asyncio.run(run(parser.parse_args()))
