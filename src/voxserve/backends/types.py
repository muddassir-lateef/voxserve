"""Requests and chunks for each leg of the pipeline.

A request states which features it needs through `required_features`, so the
registry can refuse it before any model code runs.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

type Pcm = NDArray[np.float32]
"""Mono float32 samples in [-1, 1]."""


class Leg(StrEnum):
    ASR = "asr"
    LLM = "llm"
    TTS = "tts"


class Feature(StrEnum):
    """Something a backend may or may not be able to do."""

    STREAMING = "streaming"
    """Emits results before the work is complete. For ASR this means partial
    transcripts while the caller is still speaking, without holding up other
    callers. Splitting text into sentences and synthesising each one whole does
    not count for TTS."""

    BATCHING = "batching"
    """Runs several requests in one model call."""

    TIMESTAMPS = "timestamps"
    """Returns word-level timings."""

    TOOLS = "tools"
    """Can emit tool calls."""


type Features = frozenset[Feature]


class BackendRequest(Protocol):
    @property
    def required_features(self) -> Features: ...


@dataclass(frozen=True, slots=True)
class AsrRequest:
    """`audio` is a whole utterance or, if `partial`, all of it so far.

    Sending everything again each time keeps the replicas stateless, and Qwen's
    own streaming does the same.
    """

    audio: Pcm
    sample_rate: int
    language: str
    timestamps: bool = False
    partial: bool = False

    @property
    def required_features(self) -> Features:
        needed = set()
        if self.partial:
            needed.add(Feature.STREAMING)
        if self.timestamps:
            needed.add(Feature.TIMESTAMPS)
        return frozenset(needed)


@dataclass(frozen=True, slots=True)
class Word:
    text: str
    start_s: float
    end_s: float


@dataclass(frozen=True, slots=True)
class AsrChunk:
    """`text` is the full transcript so far, not a delta."""

    text: str
    is_final: bool
    words: tuple[Word, ...] | None = None


@dataclass(frozen=True, slots=True)
class LlmRequest:
    """`messages` and `tools` use the OpenAI chat-completions shape."""

    messages: tuple[Mapping[str, Any], ...]
    tools: tuple[Mapping[str, Any], ...] = ()
    max_tokens: int = 256
    temperature: float = 0.2

    @property
    def required_features(self) -> Features:
        needed = {Feature.STREAMING}
        if self.tools:
            needed.add(Feature.TOOLS)
        return frozenset(needed)


@dataclass(frozen=True, slots=True)
class ToolCall:
    id: str
    name: str
    arguments: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LlmChunk:
    """`text` is a delta. Tool calls are emitted once, complete."""

    text: str = ""
    tool_call: ToolCall | None = None
    is_final: bool = False
    tokens: int | None = None
    """Length of the whole reply, on the final chunk, if the runtime counts it."""


@dataclass(frozen=True, slots=True)
class TtsRequest:
    text: str
    language: str
    voice: str
    stream: bool = False

    @property
    def required_features(self) -> Features:
        return frozenset({Feature.STREAMING}) if self.stream else frozenset()


@dataclass(frozen=True, slots=True)
class TtsChunk:
    audio: Pcm
    sample_rate: int
    is_final: bool
