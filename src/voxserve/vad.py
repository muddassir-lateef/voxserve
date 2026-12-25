"""Voice activity detection: a small model, and the logic that finds turns."""

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

import numpy as np
from numpy.typing import NDArray

from voxserve.backends.types import Pcm
from voxserve.config import VadConfig

SAMPLE_RATE = 16_000
WINDOW = 512
"""Samples per decision (32 ms). Fixed by the model."""
CONTEXT = 64
"""Samples of the previous window that the model expects in front of each one."""


@dataclass(frozen=True, slots=True)
class VadState:
    """The model's memory of one call. The caller keeps it, so any replica can serve any call."""

    recurrent: NDArray[np.float32] = field(
        default_factory=lambda: np.zeros((2, 1, 128), dtype=np.float32)
    )
    context: Pcm = field(default_factory=lambda: np.zeros(CONTEXT, dtype=np.float32))


class SileroVad:
    def __init__(self, cfg: VadConfig) -> None:
        from huggingface_hub import hf_hub_download

        from voxserve.backends._onnx import open_session

        path = hf_hub_download(cfg.model_id, cfg.filename, revision=cfg.revision)
        self._session: Any = open_session(path, ["CPUExecutionProvider"], threads=1)
        self.speech_probabilities(np.zeros(WINDOW, dtype=np.float32), VadState())

    def speech_probabilities(self, audio: Pcm, state: VadState) -> tuple[list[float], VadState]:
        """Score each window of `audio`, whose length must be a multiple of `WINDOW`."""
        if len(audio) % WINDOW:
            raise ValueError(f"expected a multiple of {WINDOW} samples, got {len(audio)}")
        recurrent, context = state.recurrent, state.context
        probabilities = []
        for window in audio.reshape(-1, WINDOW):
            feed = {
                "input": np.concatenate([context, window])[None],
                "state": recurrent,
                "sr": np.array(SAMPLE_RATE, dtype=np.int64),
            }
            score, recurrent = self._session.run(None, feed)
            probabilities.append(float(score[0, 0]))
            context = window[-CONTEXT:]
        return probabilities, VadState(recurrent, context.copy())


class VadEvent(StrEnum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


class Endpointer:
    """Turn window probabilities into the start and end of an utterance."""

    def __init__(self, cfg: VadConfig) -> None:
        self._cfg = cfg
        window_ms = 1000 * WINDOW / SAMPLE_RATE
        self._need_speech = max(1, round(cfg.min_speech_ms / window_ms))
        self._need_silence = max(1, round(cfg.min_silence_ms / window_ms))
        self._run = 0
        self.speaking = False

    def push(self, probability: float) -> VadEvent | None:
        # Two thresholds, so a probability hovering near one does not flicker.
        if self.speaking:
            changed = probability < self._cfg.threshold - 0.15
        else:
            changed = probability >= self._cfg.threshold
        self._run = self._run + 1 if changed else 0
        if self._run < (self._need_silence if self.speaking else self._need_speech):
            return None
        self._run = 0
        self.speaking = not self.speaking
        return VadEvent.SPEECH_START if self.speaking else VadEvent.SPEECH_END
