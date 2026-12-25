import asyncio
import threading
from collections.abc import Iterator

import pytest

from bench.stub_llm import StubServer
from voxserve.backends.builtin import default_registry
from voxserve.backends.types import Leg, LlmChunk, LlmRequest
from voxserve.config import ModelConfig


@pytest.fixture
def stub(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    server = StubServer(("127.0.0.1", 0), first_token_s=0, token_s=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LLM_BASE_URL", f"http://127.0.0.1:{server.server_address[1]}/v1")
    monkeypatch.setenv("LLM_API_KEY", "unused")
    yield
    server.shutdown()
    server.server_close()


def ask(message: dict[str, str]) -> list[LlmChunk]:
    async def run() -> list[LlmChunk]:
        cfg = ModelConfig(backend="openai_compatible", model_id="stub")
        backend = default_registry().create(Leg.LLM, cfg)
        backend.start()
        return [chunk async for chunk in backend.infer(LlmRequest((message,)))]

    return asyncio.run(run())


def text(chunks: list[LlmChunk]) -> str:
    return "".join(c.text for c in chunks)


def test_the_stub_plays_the_scenario_through_the_real_backend(stub: None) -> None:
    assert "Sendungsnummer" in text(ask({"role": "user", "content": "Wo ist mein Paket?"}))
    call = ask({"role": "user", "content": "Sie lautet vier sieben eins eins."})[0].tool_call
    assert call is not None
    assert call.arguments == {"tracking_number": "4711"}
    result = '{"status": "in Zustellung", "lieferung": "heute"}'
    assert "heute" in text(ask({"role": "tool", "content": result}))
