"""Continuous batching: sentences share every model step, joining and leaving
between steps. Holds no model code, so it is tested without one."""

import threading
from collections import deque
from collections.abc import Generator, Sequence
from queue import SimpleQueue
from typing import Any, Protocol


class StepModel(Protocol):
    def prefill(self, row: int, prompt: Any) -> None:
        """Start a sentence in this row, replacing whatever it held."""

    def step(self, active: Sequence[int]) -> tuple[Sequence[Any], Sequence[bool]]:
        """Advance these rows by one frame. Returns, per active row, the frame and
        whether it was the last."""


class _Job:
    def __init__(self, prompt: Any, max_frames: int) -> None:
        self.prompt = prompt
        self.frames_left = max_frames
        self.out: SimpleQueue[Any] = SimpleQueue()
        self.cancelled = threading.Event()
        self.released = threading.Event()


class _End:
    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error


class Rows:
    """One thread owns the model and advances up to `count` sentences together.
    Later ones wait their turn, first come, first served."""

    def __init__(self, model: StepModel, count: int) -> None:
        self._model = model
        self._rows: list[_Job | None] = [None] * count
        self._waiting: deque[_Job] = deque()
        self._changed = threading.Condition()
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def frames(
        self, prompt: Any, max_frames: int, stop: threading.Event | None = None
    ) -> Generator[Any]:
        """Yield one sentence's frames. Once closed, the model no longer works on it."""
        job = _Job(prompt, max_frames)
        if stop:
            job.cancelled = stop
        with self._changed:
            if self._closed:
                raise RuntimeError("the model has been unloaded")
            self._waiting.append(job)
            self._changed.notify()
        try:
            while not isinstance(item := job.out.get(), _End):
                yield item
            if item.error:
                raise item.error
        finally:
            job.cancelled.set()
            with self._changed:
                self._changed.notify()
            job.released.wait()

    def close(self) -> None:
        with self._changed:
            self._closed = True
            self._changed.notify()
        self._thread.join()

    def _finish(self, job: _Job, error: BaseException | None = None) -> None:
        if job in self._rows:
            self._rows[self._rows.index(job)] = None
        job.released.set()
        job.out.put(_End(error))

    def _admit(self) -> None:
        """Drop cancelled sentences, then fill free rows, lowest first."""
        for job in (*self._rows, *self._waiting):
            if job and job.cancelled.is_set():
                if job in self._waiting:
                    self._waiting.remove(job)
                self._finish(job)
        while self._waiting and None in self._rows:
            job = self._waiting.popleft()
            row = self._rows.index(None)
            self._rows[row] = job
            try:
                self._model.prefill(row, job.prompt)
            except Exception as exc:  # this sentence's fault; the others go on
                self._finish(job, exc)

    def _run(self) -> None:
        while True:
            with self._changed:
                while not (self._closed or self._waiting or any(self._rows)):
                    self._changed.wait()
                if self._closed:
                    for job in (*self._rows, *self._waiting):
                        if job:
                            self._finish(job, RuntimeError("the model has been unloaded"))
                    return
                self._admit()
            active = [(row, job) for row, job in enumerate(self._rows) if job]
            if not active:
                continue
            try:
                frames, last = self._model.step([row for row, _ in active])
            except Exception as exc:  # shared step: every sentence in it is lost
                for _, job in active:
                    self._finish(job, exc)
                continue
            for (_, job), frame, ended in zip(active, frames, last, strict=True):
                job.out.put(frame)
                job.frames_left -= 1
                if ended or job.frames_left <= 0:
                    self._finish(job)
