"""The contract every backend implements, and how it describes its limits."""

from collections.abc import AsyncGenerator, Iterable, Sequence
from dataclasses import dataclass
from typing import ClassVar, Protocol, Self, runtime_checkable

from voxserve.backends.types import BackendRequest, Feature, Features, Leg
from voxserve.config import ModelConfig


def _names(features: Iterable[Feature]) -> str:
    return " + ".join(sorted(features)) or "basic"


@dataclass(frozen=True, slots=True)
class Capabilities:
    """The feature combinations a backend can serve.

    Each mode is a set of features that work *together*. Independent booleans
    would be dishonest: Qwen3-ASR on vLLM can stream and can batch, but not in
    the same call.
    """

    modes: tuple[Features, ...]

    def __post_init__(self) -> None:
        if not self.modes:
            raise ValueError("a backend must support at least one mode")

    @classmethod
    def of(cls, *modes: Iterable[Feature]) -> Self:
        return cls(tuple(frozenset(m) for m in modes))

    def supports(self, required: Iterable[Feature]) -> bool:
        needed = frozenset(required)
        return any(needed <= mode for mode in self.modes)

    def explain(self, required: Iterable[Feature]) -> str:
        """Say why `required` cannot be served."""
        needed = frozenset(required)
        missing = needed - frozenset().union(*self.modes)
        if missing:
            return f"does not support {_names(missing)}"
        return f"supports {_names(needed)} separately but not together"

    def __str__(self) -> str:
        return ", ".join(f"[{_names(m)}]" for m in self.modes)


@runtime_checkable
class Backend[Req: BackendRequest, Chunk](Protocol):
    """One runtime serving one leg.

    Rules the types cannot express, checked by `tests/backend_contract.py`:

    - Importing the module, constructing the class and calling `capabilities`
      are cheap. Heavy runtimes are imported inside `load`, so an environment
      without them can still validate a config.
    - `infer` ends with exactly one chunk whose `is_final` is true.
    - Closing the `infer` generator early stops the underlying work before
      `aclose` returns. Barge-in depends on this.
    """

    leg: ClassVar[Leg]
    name: ClassVar[str]

    def load(self, cfg: ModelConfig) -> None: ...
    def warmup(self) -> None: ...
    def infer(self, req: Req) -> AsyncGenerator[Chunk]: ...
    def capabilities(self) -> Capabilities: ...
    def unload(self) -> None: ...


@runtime_checkable
class BatchingBackend[Req: BackendRequest, Chunk](Protocol):
    """Extra method required of any backend that reports `Feature.BATCHING`."""

    async def infer_batch(self, reqs: Sequence[Req]) -> list[Chunk]:
        """Run one model call and return one final chunk per request, in order."""
        ...
