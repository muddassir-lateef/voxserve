"""Qwen3.5 on vLLM, inside the replica."""

import json
import re
import uuid
from collections.abc import AsyncGenerator, Iterator, Mapping, Sequence
from contextlib import aclosing
from typing import Any

from voxserve.backends._loop import run_apart
from voxserve.backends._vllm import Engine, EngineOptions
from voxserve.backends.base import Capabilities
from voxserve.backends.errors import BackendError
from voxserve.backends.types import Feature, Leg, LlmChunk, LlmRequest, ToolCall
from voxserve.config import ModelConfig

OPEN, CLOSE = "<tool_call>", "</tool_call>"
_FUNCTION = re.compile(r"\s*<function=([^>\s]+)>(.*)</function>\s*", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.DOTALL)


class ToolCallParser:
    """Separates Qwen3.5's XML tool calls from the text around them."""

    def __init__(self, tools: Sequence[Mapping[str, Any]]) -> None:
        self._schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
        self._buffer = ""
        self._inside = False

    def push(self, text: str) -> Iterator[str | ToolCall]:
        self._buffer += text
        while True:
            tag = CLOSE if self._inside else OPEN
            before, found, after = self._buffer.partition(tag)
            if not found:
                break
            self._buffer = after
            if self._inside:
                yield self._parse(before)
            elif before.strip():
                yield before
            self._inside = not self._inside
        if not self._inside:
            # Keep back anything that may turn out to be the start of a tag.
            keep = next(
                (n for n in range(len(OPEN) - 1, 0, -1) if self._buffer.endswith(OPEN[:n])), 0
            )
            ready = self._buffer[: len(self._buffer) - keep]
            # Whitespace may belong to a tool call that follows, so it waits too.
            if ready.strip():
                self._buffer = self._buffer[len(ready) :]
                yield ready

    def finish(self) -> Iterator[str]:
        if self._inside:
            raise BackendError(f"the LLM did not finish a tool call: {self._buffer[:200]!r}")
        if self._buffer.strip():
            yield self._buffer

    def _parse(self, body: str) -> ToolCall:
        match = _FUNCTION.fullmatch(body)
        if not match:
            raise BackendError(f"the LLM wrote a malformed tool call: {body[:200]!r}")
        name, parameters = match.groups()
        properties = self._schemas.get(name, {}).get("properties", {})
        arguments: dict[str, Any] = {}
        for key, value in _PARAMETER.findall(parameters):
            # The format has no types. Without the schema, "4711" is ambiguous.
            if properties.get(key, {}).get("type", "string") == "string":
                arguments[key] = value
                continue
            try:
                arguments[key] = json.loads(value)
            except json.JSONDecodeError as exc:
                raise BackendError(f"the LLM sent an invalid {key!r} for {name!r}") from exc
        return ToolCall(uuid.uuid4().hex, name, arguments)


def template_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI messages carry tool arguments as JSON text. The template wants objects."""
    out = []
    for message in messages:
        copy = dict(message)
        if calls := copy.get("tool_calls"):
            copy["tool_calls"] = [
                {
                    **call,
                    "function": {
                        **call["function"],
                        "arguments": json.loads(call["function"]["arguments"]),
                    },
                }
                for call in calls
            ]
        out.append(copy)
    return out


class VllmLlm:
    leg = Leg.LLM
    name = "vllm"

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.STREAMING, Feature.TOOLS})

    def load(self, cfg: ModelConfig) -> None:
        opts = EngineOptions.model_validate(cfg.options)
        # The model also reads images. Leaving that part out saves memory.
        self._engine = Engine(cfg, opts, language_model_only=True)

    def warmup(self) -> None:
        async def warm() -> None:
            request = LlmRequest(({"role": "user", "content": "Hallo"},), max_tokens=8)
            async for _ in self.infer(request):
                pass

        run_apart(warm())

    def unload(self) -> None:
        self._engine.shutdown()

    async def infer(self, req: LlmRequest) -> AsyncGenerator[LlmChunk]:
        prompt = {
            "prompt_token_ids": self._engine.tokenizer.apply_chat_template(
                template_messages(req.messages),
                tools=[tool["function"] for tool in req.tools] or None,
                add_generation_prompt=True,
                enable_thinking=False,  # seconds of silence otherwise
                tokenize=True,
                return_dict=False,
            )
        }
        parser = ToolCallParser(req.tools)
        reason, tokens = None, 0
        pieces = self._engine.generate(
            prompt, max_tokens=req.max_tokens, temperature=req.temperature
        )
        async with aclosing(pieces):
            async for piece in pieces:
                reason = piece.finish_reason
                tokens += piece.tokens
                for item in parser.push(piece.text):
                    if isinstance(item, ToolCall):
                        yield LlmChunk(tool_call=item)
                    else:
                        yield LlmChunk(text=item)
        if reason is None:
            raise BackendError("vLLM ended the reply early")
        for text in parser.finish():
            yield LlmChunk(text=text)
        yield LlmChunk(is_final=True, tokens=tokens)
