import asyncio
import csv
from collections.abc import AsyncGenerator
from pathlib import Path

import pytest

from voxserve.telemetry import CsvSpanExporter, ReplicaMeter, ServedBy, TurnTrace, make_provider


def test_replica_spans_join_the_turn_and_record_cancellation(tmp_path: Path) -> None:
    ingress = make_provider("ingress", [CsvSpanExporter(tmp_path, "ingress")])
    replica = make_provider("tts", [CsvSpanExporter(tmp_path, "tts")])
    meter = ReplicaMeter(replica.get_tracer("t"), "onnx", "m", "r1")
    turn = TurnTrace(ingress.get_tracer("t"), ServedBy("ingress", "", "i"), 1, silence_ms=500)

    async def work(steps: int) -> AsyncGenerator[int]:
        with meter.work("tts.infer", turn.carrier):
            for i in range(steps):
                yield i

    async def scenario() -> None:
        assert [i async for i in work(2)] == [0, 1]
        interrupted = work(100)
        await anext(interrupted)
        assert meter.by().concurrency == 1
        await interrupted.aclose()

    asyncio.run(scenario())
    with pytest.raises(ValueError, match="broken"), meter.work("tts.infer", turn.carrier):
        raise ValueError("broken")
    turn.finish("complete")
    turn.finish("error")  # too late to change the outcome
    ingress.shutdown()
    replica.shutdown()

    rows = [r for f in sorted(tmp_path.glob("*.csv")) for r in csv.DictReader(f.open("r"))]
    assert len({r["trace_id"] for r in rows}) == 1
    parent = next(r for r in rows if r["name"] == "turn")
    assert parent["outcome"] == "complete"
    assert float(parent["duration_ms"]) >= 500
    work_rows = [r for r in rows if r["name"] == "tts.infer"]
    assert [r["cancelled"] for r in work_rows] == ["False", "True", "False"]
    assert [r["status"] for r in work_rows] == ["UNSET", "UNSET", "ERROR"]
    assert {r["parent_id"] for r in work_rows} == {parent["span_id"]}
