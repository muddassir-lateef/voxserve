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


class AppConfig(_Strict):
    language: str
    voice: str
    asr: DeploymentConfig
    llm: DeploymentConfig
    tts: DeploymentConfig


def load_config(path: Path) -> AppConfig:
    return AppConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
