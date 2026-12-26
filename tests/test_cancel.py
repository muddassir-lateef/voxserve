from bench.cancel import stop_times


def row(trace: str, name: str, start_ms: float, ms: float, cancelled: str = "") -> dict[str, str]:
    return {
        "trace_id": trace,
        "name": name,
        "start_ns": str(int(start_ms * 1e6)),
        "duration_ms": str(ms),
        "cancelled": cancelled,
    }


def test_measures_from_the_decision_until_the_model_is_idle() -> None:
    rows = [
        row("a", "tts.infer", 100, 450, "True"),
        row("a", "barge_in", 500, 2),
        row("b", "llm.infer", 100, 130, "True"),
        row("b", "turn.resumed", 200, 1),
    ]
    assert stop_times(rows) == {"tts": [50.0], "llm": [30.0]}


def test_ignores_work_that_finished_or_was_not_interrupted() -> None:
    rows = [
        row("a", "llm.infer", 0, 100, "False"),
        row("a", "barge_in", 500, 2),
        row("b", "tts.infer", 0, 100, "True"),  # the caller hung up
    ]
    assert stop_times(rows) == {}
