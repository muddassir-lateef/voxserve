"""Behaviour every backend must have. Reused for fakes and for real models."""

from typing import Any

from voxserve.backends.registry import BoundBackend


async def check_ends_with_one_final_chunk(backend: BoundBackend[Any, Any], req: Any) -> None:
    chunks = [chunk async for chunk in backend.infer(req)]
    assert [chunk.is_final for chunk in chunks].count(True) == 1
    assert chunks[-1].is_final


async def check_close_after_first_chunk(backend: BoundBackend[Any, Any], req: Any) -> None:
    """The caller asserts that the work stopped; how to see that is backend-specific."""
    stream = backend.infer(req)
    await anext(stream)
    await stream.aclose()
