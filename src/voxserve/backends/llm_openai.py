"""Any OpenAI-compatible chat endpoint. Used locally, where no LLM is hosted."""

import json
import os
from collections.abc import AsyncGenerator
from typing import Any

import httpx

from voxserve.backends.base import Capabilities
from voxserve.backends.errors import BackendError
from voxserve.backends.types import Feature, Leg, LlmChunk, LlmRequest, ToolCall
from voxserve.config import ModelConfig


class OpenAiCompatibleLlm:
    leg = Leg.LLM
    name = "openai_compatible"

    transport: httpx.AsyncBaseTransport | None = None
    """Replaced in tests."""

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.STREAMING, Feature.TOOLS})

    def load(self, cfg: ModelConfig) -> None:
        missing = [k for k in ("LLM_BASE_URL", "LLM_API_KEY") if not os.environ.get(k)]
        if missing:
            raise BackendError(f"set {' and '.join(missing)} in .env (see .env.example)")
        self._cfg = cfg
        self._client = httpx.AsyncClient(
            base_url=os.environ["LLM_BASE_URL"].rstrip("/") + "/",
            headers={"Authorization": f"Bearer {os.environ['LLM_API_KEY']}"},
            timeout=httpx.Timeout(30, connect=10),
            transport=self.transport,
        )

    def warmup(self) -> None:
        """Nothing to warm: the weights are remote."""

    def unload(self) -> None:
        del self._client

    async def infer(self, req: LlmRequest) -> AsyncGenerator[LlmChunk]:
        body: dict[str, Any] = {
            **self._cfg.options,
            "model": self._cfg.model_id,
            "messages": list(req.messages),
            "max_tokens": req.max_tokens,
            "temperature": req.temperature,
            "stream": True,
        }
        if req.tools:
            body["tools"] = list(req.tools)

        calls: dict[int, dict[str, str]] = {}
        finished = False
        # Leaving this block closes the connection, which is what stops
        # generation on the server when the caller interrupts.
        async with self._client.stream("POST", "chat/completions", json=body) as response:
            if response.is_error:
                detail = (await response.aread()).decode(errors="replace")[:300]
                raise BackendError(f"LLM endpoint returned {response.status_code}: {detail}")
            async for line in response.aiter_lines():
                data = line.removeprefix("data:").strip()
                if not line.startswith("data:") or data == "[DONE]":
                    continue
                for choice in json.loads(data).get("choices") or []:
                    delta = choice.get("delta") or {}
                    for part in delta.get("tool_calls") or []:
                        call = calls.setdefault(part["index"], {"id": "", "name": "", "args": ""})
                        function = part.get("function") or {}
                        call["id"] = part.get("id") or call["id"]
                        call["name"] += function.get("name") or ""
                        call["args"] += function.get("arguments") or ""
                    if text := delta.get("content"):
                        yield LlmChunk(text=text)
                    finished = finished or bool(choice.get("finish_reason"))
        if not finished:
            raise BackendError("LLM stream ended before the reply was complete")
        for _, call in sorted(calls.items()):
            try:
                arguments = json.loads(call["args"] or "{}")
            except json.JSONDecodeError as exc:
                raise BackendError(f"LLM sent invalid arguments for {call['name']!r}") from exc
            yield LlmChunk(tool_call=ToolCall(call["id"], call["name"], arguments))
        yield LlmChunk(is_final=True)
