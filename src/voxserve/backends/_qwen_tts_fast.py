"""Faster inner loops for `qwen-tts`, with the same output.

For every 80 ms frame the package runs a complete Hugging Face `generate()` to
pick 15 codes with a small model, and one step of a large model. Most of that
time is Python, not GPU work. This runs the same steps on compiled code. It draws
random numbers in the same order, so in float32 the codes match the package's.
"""

import threading
from queue import SimpleQueue
from types import SimpleNamespace
from typing import Any


class CodePredictor:
    """Replaces `talker.code_predictor.generate` for one sentence at a time."""

    def __init__(self, predictor: Any) -> None:
        import torch
        from transformers import StaticCache

        self._model = predictor
        self._package = type(predictor).generate
        self._groups = n = predictor.config.num_code_groups
        self._cache = StaticCache(config=predictor.config, max_cache_len=n)
        # Every frame starts from an empty cache, so one is enough if frames take turns.
        self._lock = threading.Lock()
        device = predictor.device
        seen = torch.tril(torch.ones(n, n, dtype=torch.bool, device=device))
        steps = [torch.arange(2, device=device)]
        steps += [torch.tensor([i], device=device) for i in range(2, n)]
        # Each step sees only what this frame has written, not the previous one's.
        self._steps = [(at, seen[at][None, None]) for at in steps]
        self._step = torch.compile(self._forward, dynamic=False)

    def _forward(self, embeds: Any, at: Any, mask: Any) -> Any:
        return self._model.model(
            inputs_embeds=self._model.small_to_mtp_projection(embeds),
            attention_mask={"full_attention": mask},
            position_ids=at[None],
            past_key_values=self._cache,
            use_cache=True,
            output_hidden_states=False,
            output_attentions=False,
            cache_position=at,
        ).last_hidden_state[:, -1]

    def generate(self, *, inputs_embeds: Any, **options: Any) -> Any:
        if len(inputs_embeds) > 1:  # compiled for single sentences only
            return self._package(self._model, inputs_embeds=inputs_embeds, **options)
        if not options["do_sample"] or options["top_p"] != 1.0:
            raise NotImplementedError("the fast loop supports only the model's own sampling")
        with self._lock:
            return SimpleNamespace(
                sequences=self._codes(inputs_embeds, options["top_k"], options["temperature"])
            )

    def _codes(self, embeds: Any, top_k: int, temperature: float) -> Any:
        import torch

        codes: list[Any] = []
        for i, (at, mask) in enumerate(self._steps):
            if codes:
                embeds = self._model.model.codec_embedding[i - 1](codes[-1])
            scores = self._model.lm_head[i](self._step(embeds, at, mask)).float() / temperature
            lowest_kept = torch.topk(scores, top_k)[0][:, -1:]
            scores = scores.masked_fill(scores < lowest_kept, -float("inf"))
            codes.append(torch.multinomial(torch.softmax(scores, dim=-1), 1))
        return torch.cat(codes, dim=1)


class Talker:
    """Runs the large model's single-token steps compiled, on fixed-size caches."""

    CACHE_LEN = 1024

    def __init__(self, talker: Any, max_parallel: int) -> None:
        import torch
        from transformers import StaticCache

        class FixedCache(StaticCache):  # type: ignore[misc]
            # Otherwise `generate` prepares a 4D mask, which the package rejects.
            is_compileable = False

        self._cache_type = FixedCache
        self._package_generate = talker.generate
        self._package_forward = talker.model.forward
        self._step = torch.compile(self._package_forward, dynamic=False)
        self._free: SimpleQueue[Any] = SimpleQueue()
        for _ in range(max_parallel):
            self._free.put(FixedCache(config=talker.config, max_cache_len=self.CACHE_LEN))

    def generate(self, *, inputs_embeds: Any, max_new_tokens: int, **options: Any) -> Any:
        options |= {"inputs_embeds": inputs_embeds, "max_new_tokens": max_new_tokens}
        if len(inputs_embeds) > 1:  # padded batches need the package's masks
            return self._package_generate(**options)
        if inputs_embeds.shape[1] + max_new_tokens > self.CACHE_LEN:
            raise ValueError(f"text and speech together exceed {self.CACHE_LEN} steps")
        cache = self._free.get()
        try:
            cache.reset()
            return self._package_generate(past_key_values=cache, **options)
        finally:
            self._free.put(cache)

    def forward(self, *, past_key_values: Any = None, **inputs: Any) -> Any:
        inputs["past_key_values"] = past_key_values
        if not isinstance(past_key_values, self._cache_type):
            return self._package_forward(**inputs)
        # Without padding, the model derives the mask from the position alone.
        inputs |= {"attention_mask": None, "output_hidden_states": False}
        single = inputs["inputs_embeds"].shape[1] == 1
        output = (self._step if single else self._package_forward)(**inputs)
        output.hidden_states = (output.last_hidden_state,)  # the package reads the last one
        return output


def speed_up(talker: Any, max_parallel: int) -> None:
    talker.code_predictor.generate = CodePredictor(talker.code_predictor).generate
    fast = Talker(talker, max_parallel)
    talker.generate, talker.model.forward = fast.generate, fast.forward
