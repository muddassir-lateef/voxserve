"""Choose a runtime by config, and refuse what it cannot do.

`Registry.create` checks a config against the backend's reported capabilities
before anything loads. It returns a `BoundBackend`, which repeats the check on
every request, so no backend can forget to do it. Nothing here ever falls back
to a different backend or a weaker mode.
"""

from collections.abc import AsyncGenerator, Iterable, Sequence
from contextlib import aclosing
from enum import Enum, auto
from importlib import import_module
from typing import Any

from voxserve.backends.base import Backend, BatchingBackend, Capabilities
from voxserve.backends.errors import (
    BackendContractError,
    BackendError,
    BackendUnavailable,
    UnknownBackend,
    UnsupportedCapability,
)
from voxserve.backends.types import BackendRequest, Feature, Leg
from voxserve.config import ModelConfig


class _State(Enum):
    CREATED = auto()
    READY = auto()
    UNLOADED = auto()


class Registry:
    """Maps (leg, name) to an import path such as `package.module:Class`."""

    def __init__(self) -> None:
        self._targets: dict[tuple[Leg, str], str] = {}

    def register(self, leg: Leg, name: str, target: str) -> None:
        if (leg, name) in self._targets:
            raise ValueError(f"{leg} backend {name!r} is already registered")
        self._targets[leg, name] = target

    def names(self, leg: Leg) -> list[str]:
        return sorted(name for registered, name in self._targets if registered is leg)

    def capabilities(self, leg: Leg, name: str) -> Capabilities:
        return self._instantiate(leg, name).capabilities()

    def supporting(self, leg: Leg, required: Iterable[Feature]) -> list[str]:
        """Backends for `leg` that can serve all of `required` at once."""
        needed = frozenset(required)
        return [n for n in self.names(leg) if self.capabilities(leg, n).supports(needed)]

    def create(self, leg: Leg, cfg: ModelConfig) -> "BoundBackend[Any, Any]":
        """Build the configured backend, or raise if it cannot meet the config."""
        bound = BoundBackend(self, self._instantiate(leg, cfg.backend), cfg)
        bound.require(cfg.required_features)
        return bound

    def _instantiate(self, leg: Leg, name: str) -> Backend[Any, Any]:
        try:
            target = self._targets[leg, name]
        except KeyError:
            known = ", ".join(self.names(leg)) or "none"
            raise UnknownBackend(f"no {leg} backend named {name!r}; registered: {known}") from None
        module, _, attribute = target.partition(":")
        backend = getattr(import_module(module), attribute)()
        if not isinstance(backend, Backend):
            raise BackendContractError(f"{target} does not implement Backend")
        if (backend.leg, backend.name) != (leg, name):
            raise BackendContractError(
                f"{target} is {backend.leg}/{backend.name}, registered as {leg}/{name}"
            )
        batches = backend.capabilities().supports({Feature.BATCHING})
        if batches and not isinstance(backend, BatchingBackend):
            raise BackendContractError(f"{target} reports batching but has no infer_batch")
        return backend


class BoundBackend[Req: BackendRequest, Chunk]:
    """A backend plus its config. The only way the application calls a model."""

    def __init__(self, registry: Registry, backend: Backend[Req, Chunk], cfg: ModelConfig) -> None:
        self._registry = registry
        self._backend = backend
        self._state = _State.CREATED
        self.cfg = cfg
        self.capabilities = backend.capabilities()

    @property
    def name(self) -> str:
        return self._backend.name

    @property
    def leg(self) -> Leg:
        return self._backend.leg

    def require(self, required: Iterable[Feature]) -> None:
        """Raise `UnsupportedCapability` unless one mode covers `required`."""
        needed = frozenset(required)
        if self.capabilities.supports(needed):
            return
        able = self._registry.supporting(self.leg, needed)
        hint = f"backends that do: {', '.join(able)}" if able else "no registered backend does"
        raise UnsupportedCapability(
            f"{self.leg} backend {self.name!r} {self.capabilities.explain(needed)} "
            f"(modes: {self.capabilities}); {hint}"
        )

    def start(self) -> None:
        """Load and warm up. Must finish before the first request."""
        if self._state is not _State.CREATED:
            raise BackendError(f"{self.leg} backend {self.name!r} was already started")
        try:
            self._backend.load(self.cfg)
        except ImportError as exc:
            raise BackendUnavailable(
                f"{self.leg} backend {self.name!r} needs {exc.name!r}, "
                "which is not installed in this environment"
            ) from exc
        self._backend.warmup()
        self._state = _State.READY

    def stop(self) -> None:
        if self._state is _State.READY:
            self._backend.unload()
        self._state = _State.UNLOADED

    def infer(self, req: Req) -> AsyncGenerator[Chunk]:
        """Check the request now, not on first iteration, then run it."""
        self._ensure_ready()
        self.require(req.required_features)
        return self._run(req)

    async def infer_batch(self, reqs: Sequence[Req]) -> list[Chunk]:
        """Run `reqs` in one model call. Every request must allow batching."""
        self._ensure_ready()
        for req in reqs:
            self.require(req.required_features | {Feature.BATCHING})
        if not isinstance(self._backend, BatchingBackend):
            raise BackendContractError(f"{self.name!r} reports batching but has no infer_batch")
        out: list[Chunk] = await self._backend.infer_batch(reqs)
        if len(out) != len(reqs):
            raise BackendContractError(
                f"{self.name!r} returned {len(out)} results for {len(reqs)} requests"
            )
        return out

    async def _run(self, req: Req) -> AsyncGenerator[Chunk]:
        async with aclosing(self._backend.infer(req)) as chunks:
            async for chunk in chunks:
                yield chunk

    def _ensure_ready(self) -> None:
        if self._state is not _State.READY:
            raise BackendError(f"{self.leg} backend {self.name!r} is not started")
