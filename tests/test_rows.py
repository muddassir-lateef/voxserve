import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor

import pytest

from voxserve.backends._rows import Rows


class Counter:
    """Each prompt is (name, length); its frames are (name, 0), (name, 1), ..."""

    def __init__(self) -> None:
        self.held: dict[int, tuple[str, int, int]] = {}
        self.widest = self.steps = 0
        self.seen: list[set[str]] = []
        self.fail_step = False

    def prefill(self, row: int, prompt: tuple[str, int]) -> None:
        if prompt[1] < 0:
            raise ValueError("bad prompt")
        self.held[row] = (*prompt, 0)

    def step(self, active: Sequence[int]) -> tuple[list[tuple[str, int]], list[bool]]:
        time.sleep(0.001)
        if self.fail_step:
            raise RuntimeError("out of memory")
        self.steps += 1
        self.widest = max(self.widest, len(active))
        self.seen.append({self.held[row][0] for row in active})
        frames, last = [], []
        for row in active:
            name, length, done = self.held[row]
            frames.append((name, done))
            last.append(done + 1 == length)
            self.held[row] = (name, length, done + 1)
        return frames, last


def test_sentences_share_steps_without_mixing() -> None:
    model = Counter()
    rows = Rows(model, 3)
    lengths = {"a": 40, "b": 25, "c": 60, "d": 30, "e": 1}
    with ThreadPoolExecutor(5) as pool:
        got = dict(
            zip(
                lengths,
                pool.map(lambda job: list(rows.frames(job, 100)), lengths.items()),
                strict=True,
            )
        )
    assert got == {name: [(name, i) for i in range(n)] for name, n in lengths.items()}
    assert model.widest == 3
    assert model.steps < sum(lengths.values()) * 0.7, "steps were shared"


def test_a_sentence_that_never_ends_is_cut_off() -> None:
    assert len(list(Rows(Counter(), 1).frames(("a", 1000), 7))) == 7


def test_closing_frees_the_row_for_those_waiting() -> None:
    model = Counter()
    rows = Rows(model, 1)
    running = rows.frames(("a", 100_000), 100_000)
    next(running)
    stop = threading.Event()
    with ThreadPoolExecutor(2) as pool:
        given_up = pool.submit(lambda: list(rows.frames(("b", 5), 100, stop)))
        waiting = pool.submit(lambda: list(rows.frames(("c", 5), 100)))
        time.sleep(0.03)
        stop.set()
        assert given_up.result(1) == [], "stopped while still waiting"
        running.close()
        steps = len(model.seen)
        assert len(waiting.result(1)) == 5
    assert all("a" not in names for names in model.seen[steps:]), "idle once closed"
    assert all("b" not in names for names in model.seen)


def test_errors_reach_only_those_affected() -> None:
    model = Counter()
    rows = Rows(model, 2)
    good = rows.frames(("a", 50), 100)
    next(good)
    with pytest.raises(ValueError, match="bad prompt"):
        list(rows.frames(("b", -1), 100))
    next(good)
    model.fail_step = True
    with pytest.raises(RuntimeError, match="out of memory"):
        list(good)
    model.fail_step = False
    assert len(list(rows.frames(("c", 3), 100))) == 3, "still usable"


def test_unloading_ends_everything() -> None:
    rows = Rows(Counter(), 1)
    running = rows.frames(("a", 100_000), 100_000)
    next(running)
    rows.close()
    with pytest.raises(RuntimeError, match="unloaded"):
        list(running)
    with pytest.raises(RuntimeError, match="unloaded"):
        next(rows.frames(("b", 1), 1))
