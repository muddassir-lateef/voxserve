"""The single config file. CPU and GPU runs differ only in which one is loaded."""

from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from voxserve.backends.types import Feature, Features

type CommitSha = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]

HOSTED_BACKENDS = frozenset({"openai_compatible"})
"""Backends that call a remote endpoint, so there are no weights to pin."""


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())


class BatchConfig(_Strict):
    """Arguments for `@serve.batch`."""

    max_batch_size: int = Field(gt=1)
    batch_wait_timeout_s: float = Field(ge=0)


class ModelConfig(_Strict):
    backend: str
    model_id: str
    revision: CommitSha | None = None
    requires: Features = frozenset()
    """Features this deployment must have. Checked before anything loads."""
    batch: BatchConfig | None = None
    options: dict[str, Any] = Field(default_factory=dict)
    """Runtime-specific settings, validated by the backend itself."""

    @property
    def required_features(self) -> Features:
        return self.requires | {Feature.BATCHING} if self.batch else self.requires

    @model_validator(mode="after")
    def _pin_weights(self) -> Self:
        hosted = self.backend in HOSTED_BACKENDS
        if hosted and self.revision:
            raise ValueError(f"{self.backend} is hosted, so a revision cannot be enforced")
        if not hosted and not self.revision:
            raise ValueError(f"{self.model_id}: self-hosted models need a pinned revision")
        return self


class ScalingConfig(_Strict):
    min_replicas: int = Field(default=1, ge=1)
    max_replicas: int = Field(default=1, ge=1)
    num_cpus: float = Field(default=1, ge=0)
    num_gpus: float = Field(default=0, ge=0)
    """Scheduling only. Ray does not enforce GPU memory."""
    gpu_percent: int | None = Field(default=None, ge=1, le=100)
    """Most of the card's compute each replica may use at once. Needs NVIDIA MPS."""
    max_ongoing_requests: int = Field(default=8, ge=1)
    """Per replica. Must reach the batch size, or batches never fill."""
    target_ongoing_requests: float = Field(default=2, gt=0)
    """Load per replica that autoscaling aims for."""

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if self.max_replicas < self.min_replicas:
            raise ValueError("max_replicas is below min_replicas")
        return self


class DeploymentConfig(_Strict):
    model: ModelConfig
    scaling: ScalingConfig = ScalingConfig()
    python: str | None = None
    """Interpreter for the replicas, because runtimes have conflicting pins."""

    @model_validator(mode="after")
    def _batches_can_fill(self) -> Self:
        batch = self.model.batch
        if batch and self.scaling.max_ongoing_requests < batch.max_batch_size:
            raise ValueError("max_ongoing_requests is below max_batch_size")
        return self


class VadConfig(_Strict):
    model_id: str
    filename: str
    revision: CommitSha
    threshold: float = Field(default=0.5, gt=0.15, lt=1)
    min_speech_ms: int = Field(default=160, gt=0)
    """Speech needed before it counts. Also how long a barge-in takes to notice."""
    min_silence_ms: int = Field(default=500, gt=0)
    """Silence that ends a turn. This wait comes before `vad.speech_end`."""
    speech_pad_ms: int = Field(default=200, ge=0)


class SessionConfig(_Strict):
    language: str
    voice: str
    stream_speech: bool
    partial_every_ms: int | None = Field(default=None, ge=100)
    """New speech between partial transcripts. Off when unset."""


class TelemetryConfig(_Strict):
    csv_dir: str | None = None
    """Where each process writes its spans. Off when unset."""


class AppConfig(_Strict):
    session: SessionConfig
    vad: VadConfig
    telemetry: TelemetryConfig = TelemetryConfig()
    asr: DeploymentConfig
    llm: DeploymentConfig
    tts: DeploymentConfig

    @model_validator(mode="after")
    def _streaming_is_required(self) -> Self:
        # So that a backend that cannot stream is refused at startup.
        if self.session.stream_speech and Feature.STREAMING not in self.tts.model.requires:
            raise ValueError("stream_speech needs `requires: [streaming]` on the TTS model")
        if self.session.partial_every_ms and Feature.STREAMING not in self.asr.model.requires:
            raise ValueError("partial_every_ms needs `requires: [streaming]` on the ASR model")
        return self


def load_config(path: Path) -> AppConfig:
    return AppConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
