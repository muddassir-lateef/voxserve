"""The generation loop of `qwen-tts`, batched across sentences and compiled.

The package starts a Hugging Face `generate()` for every 80 ms frame, so it is
limited by Python, not by the GPU, and cannot add a sentence to a running batch.
This runs the same layers with the same weights in the same order. For a single
sentence in float32 it produces the package's codes exactly.
"""

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any


@dataclass(frozen=True, slots=True)
class Sampling:
    top_k: int
    temperature: float
    repetition_penalty: float
    predictor_top_k: int
    predictor_temperature: float

    @classmethod
    def of(cls, options: dict[str, Any]) -> "Sampling":
        """From the package's merged generation arguments."""
        if not (options["do_sample"] and options["subtalker_dosample"]):
            raise NotImplementedError("the compiled loop always samples")
        if options["top_p"] != 1.0 or options["subtalker_top_p"] != 1.0:
            raise NotImplementedError("the compiled loop has no top_p")
        return cls(
            options["top_k"],
            options["temperature"],
            options["repetition_penalty"],
            options["subtalker_top_k"],
            options["subtalker_temperature"],
        )


class PromptReady(Exception):
    """Carries the finished prompt out of the package before it starts generating."""

    def __init__(self, embeds: Any) -> None:
        self.embeds = embeds


def stop_at_the_prompt(talker: Any) -> None:
    def generate(*, inputs_embeds: Any, **_: Any) -> None:
        raise PromptReady(inputs_embeds)

    talker.generate = generate


class _Cache:
    """Keys and values per layer, one row per sentence. Layers only call `update`."""

    def __init__(self, layers: Any, rows: int, length: int, like: Any) -> None:
        import torch

        attention = [layer.self_attn for layer in layers]
        heads = attention[0].config.num_key_value_heads
        shape = (rows, heads, length, attention[0].head_dim)
        self.keys = [torch.zeros(shape, dtype=like.dtype, device=like.device) for _ in attention]
        self.values = [torch.zeros_like(k) for k in self.keys]


class _OneRow:
    """Writes a prompt into one row and attends within that prompt only."""

    def __init__(self, cache: _Cache, row: int) -> None:
        self._cache, self._row = cache, row

    def update(self, keys: Any, values: Any, layer: int, _: Any = None) -> tuple[Any, Any]:
        length = keys.shape[2]
        self._cache.keys[layer][self._row, :, :length] = keys[0]
        self._cache.values[layer][self._row, :, :length] = values[0]
        return keys, values


class _EachAtItsOwn:
    """Writes one token per row, each at its own position."""

    def __init__(self, cache: _Cache, rows: Any, at: Any) -> None:
        self._cache, self._rows, self._at = cache, rows, at

    def update(self, keys: Any, values: Any, layer: int, _: Any = None) -> tuple[Any, Any]:
        n = keys.shape[0]
        all_keys, all_values = self._cache.keys[layer], self._cache.values[layer]
        all_keys[self._rows, :, self._at] = keys[:, :, 0]
        all_values[self._rows, :, self._at] = values[:, :, 0]
        return all_keys[:n], all_values[:n]


class _SamePlace:
    """Writes the same positions in every row."""

    def __init__(self, cache: _Cache, at: Any) -> None:
        self._cache, self._at = cache, at

    def update(self, keys: Any, values: Any, layer: int, _: Any = None) -> tuple[Any, Any]:
        n = keys.shape[0]
        all_keys, all_values = self._cache.keys[layer], self._cache.values[layer]
        all_keys[:n].index_copy_(2, self._at, keys)
        all_values[:n].index_copy_(2, self._at, values)
        return all_keys[:n], all_values[:n]


def _run_layers(model: Any, embeds: Any, positions: Any, mask: Any, cache: Any) -> Any:
    rotary = model.rotary_emb(embeds, positions)
    hidden = embeds
    for layer in model.layers:
        hidden = layer(
            hidden,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            position_embeddings=rotary,
        )[0]
    return model.norm(hidden)


def _chances(scores: Any, top_k: int, temperature: float) -> Any:
    import torch

    scores = scores / temperature
    lowest_kept = torch.topk(scores, top_k)[0][:, -1:]
    return torch.softmax(scores.masked_fill(scores < lowest_kept, -float("inf")), dim=-1)


class Talker:
    """A `StepModel`: one step gives one 80 ms frame (16 codes) per active row."""

    LENGTH = 512
    """Prompt plus frames that fit in a row."""

    def __init__(self, model: Any, sampling: Sampling, rows: int, compiled: bool = True) -> None:
        import torch

        self._talker = talker = model.talker
        self._predictor = predictor = talker.code_predictor
        self._sampling = sampling
        cfg = talker.config
        self._eos = cfg.codec_eos_token_id
        self._groups = groups = cfg.num_code_groups
        self._device = device = talker.device
        # Few sizes, because each is compiled separately.
        self.sizes = sorted({n for n in (1, 4, 16, 64) if n < rows} | {rows})
        compile_: Any = partial(torch.compile, dynamic=False) if compiled else (lambda f: f)
        self._first_code = compile_(self._first_code_eager)
        self._next_code = compile_(self._next_code_eager)
        self._next_frame = compile_(self._next_frame_eager)

        with torch.inference_mode():
            like = talker.codec_head.weight
            self._cache = _Cache(talker.model.layers, rows, self.LENGTH, like)
            self._small_cache = _Cache(predictor.model.layers, rows, groups, like)
            embeddings = predictor.get_input_embeddings()
            self._embeddings = torch.stack([e.weight for e in embeddings])
            self._heads = torch.stack([h.weight for h in predictor.lm_head])
            pad = torch.tensor([[model.config.tts_pad_token_id]], device=device)
            self._pad = talker.text_projection(talker.get_text_embeddings()(pad))
            # The package bans these: the last 1024 entries are not codes, except the end.
            self._banned = torch.arange(cfg.vocab_size, device=device) >= cfg.vocab_size - 1024
            self._banned[self._eos] = False
            self._is_eos = torch.arange(cfg.vocab_size, device=device) == self._eos
            seen = torch.tril(torch.ones(groups, groups, dtype=torch.bool, device=device))
            self._small_steps = [
                (at, seen[at][None, None])
                for at in (
                    torch.arange(2, device=device),
                    *(torch.tensor([i], device=device) for i in range(2, groups)),
                )
            ]
            self._which = [torch.tensor(i, device=device) for i in range(groups)]
            self._columns = torch.arange(self.LENGTH, device=device)
            self._rows = torch.arange(rows, device=device)
            self._groups_index = torch.arange(groups - 1, device=device)
            # Per row: next cache position, last hidden state, chosen first code,
            # first codes used so far, and how many of them.
            self._at = torch.zeros(rows, dtype=torch.long, device=device)
            self._hidden = torch.zeros(rows, 1, cfg.hidden_size, dtype=like.dtype, device=device)
            self._code = torch.zeros(rows, 1, dtype=torch.long, device=device)
            self._used = torch.zeros(rows, cfg.vocab_size, dtype=torch.bool, device=device)
            self._chosen = torch.zeros(rows, dtype=torch.long, device=device)

    def warm_up(self, prompt: Any) -> None:
        """Compile every batch size."""
        for size in self.sizes:
            self.prefill(size - 1, prompt)
            for _ in range(3):
                self.step([size - 1])

    def prefill(self, row: int, prompt: Any) -> None:
        import torch

        length = prompt.shape[1]
        with torch.inference_mode():
            at = self._columns[:length]
            mask = (at[None] <= at[:, None])[None, None]
            hidden = _run_layers(
                self._talker.model,
                prompt,
                at.expand(3, 1, length),
                mask,
                _OneRow(self._cache, row),
            )[:, -1:]
            self._used[row] = False
            self._chosen[row] = 0
            chances = self._first_code_chances(
                hidden, self._used[row : row + 1], self._chosen[row : row + 1]
            )
            code = torch.multinomial(chances, 1)
            self._at[row] = length
            self._hidden[row] = hidden[0]
            self._code[row] = code[0]
            self._used[row, code[0]] = True
            self._chosen[row] = 1

    def step(self, active: Sequence[int]) -> tuple[Sequence[Any], Sequence[bool]]:
        import torch

        n = next(size for size in self.sizes if size > max(active))
        with torch.inference_mode():
            codes = [self._code[:n]]
            at, mask = self._small_steps[0]
            chances = self._first_code(self._hidden[:n], codes[0], at, mask)
            codes.append(torch.multinomial(chances, 1))
            for i in range(1, self._groups - 1):
                at, mask = self._small_steps[i]
                chances = self._next_code(codes[-1], self._which[i], at, mask)
                codes.append(torch.multinomial(chances, 1))
            frame = torch.cat(codes, dim=1)
            hidden, chances = self._next_frame(
                frame, self._at[:n], self._rows[:n], self._used[:n], self._chosen[:n]
            )
            code = torch.multinomial(chances, 1)
            # Idle rows compute nonsense that the next prefill replaces. Their
            # position must stay put, or it would run off the end of the cache.
            rows = torch.tensor(active, device=self._device)
            self._hidden[:n] = hidden
            self._code[:n] = code
            self._used[:n].scatter_(1, code, True)
            self._at[rows] += 1
            self._chosen[rows] += 1
            ended = (code[rows, 0] == self._eos).tolist()
            return list(frame[rows]), ended

    def _first_code_chances(self, hidden: Any, used: Any, chosen: Any) -> Any:
        import torch

        scores = self._talker.codec_head(hidden[:, -1]).float()
        penalty = self._sampling.repetition_penalty
        punished = torch.where(scores < 0, scores * penalty, scores / penalty)
        scores = torch.where(used, punished, scores)
        too_early = (chosen < 2)[:, None] & self._is_eos  # the package's min_new_tokens
        scores = scores.masked_fill(self._banned | too_early, -float("inf"))
        return _chances(scores, self._sampling.top_k, self._sampling.temperature)

    def _small_layers(self, embeds: Any, which: Any, at: Any, mask: Any) -> Any:
        predictor = self._predictor
        hidden = _run_layers(
            predictor.model,
            predictor.small_to_mtp_projection(embeds),
            at[None],
            mask,
            _SamePlace(self._small_cache, at),
        )[:, -1]
        scores = (hidden @ self._heads[which].T).float()
        s = self._sampling
        return _chances(scores, s.predictor_top_k, s.predictor_temperature)

    def _first_code_eager(self, hidden: Any, code: Any, at: Any, mask: Any) -> Any:
        import torch

        embeds = torch.cat((hidden, self._talker.get_input_embeddings()(code)), dim=1)
        return self._small_layers(embeds, self._which[0], at, mask)

    def _next_code_eager(self, code: Any, which: Any, at: Any, mask: Any) -> Any:
        return self._small_layers(self._embeddings[which - 1][code], which, at, mask)

    def _next_frame_eager(self, frame: Any, at: Any, rows: Any, used: Any, chosen: Any) -> Any:
        import torch

        first = self._talker.get_input_embeddings()(frame[:, :1])
        others = self._embeddings[self._groups_index, frame[:, 1:]]
        embeds = torch.cat((first, others), dim=1).sum(1, keepdim=True) + self._pad
        mask = (self._columns[None] <= at[:, None])[:, None, None]
        hidden = _run_layers(
            self._talker.model,
            embeds,
            at[None, :, None].expand(3, -1, 1),
            mask,
            _EachAtItsOwn(self._cache, rows, at),
        )
        return hidden, self._first_code_chances(hidden, used, chosen)


class Decoder:
    """Turns up to `size` frames into sound, compiled for exactly that many."""

    def __init__(self, speech_tokenizer: Any, size: int) -> None:
        import torch

        self.size = size
        self._decoder = speech_tokenizer.model.decoder
        self._run = torch.compile(self._decoder.forward, dynamic=False)
        self._turn = threading.Lock()
        """One at a time: decoding callers must not crowd out the generation loop."""

    def __call__(self, frames: Sequence[Any]) -> Any:
        import torch

        with self._turn, torch.inference_mode():
            codes = torch.stack(list(frames))
            # The decoder is causal, so padding on the right does not alter what is kept.
            codes = torch.nn.functional.pad(codes, (0, 0, 0, self.size - len(frames)))
            sound = self._run(codes.T[None])[0, 0]
            return sound[: len(sound) // self.size * len(frames)].float().cpu().numpy()
