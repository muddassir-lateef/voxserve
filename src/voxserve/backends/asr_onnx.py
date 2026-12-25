"""Qwen3-ASR on ONNX Runtime.

The export has three graphs: audio encoder, token embedding, and a decoder with
a KV cache. The windowing follows the `speech-llm` model in onnx-asr (MIT,
https://github.com/istupakov/onnx-asr, pull request TigreGotico/onnx-asr#3).
The prompt follows transformers instead, so both runtimes see the same input.
"""

import json
import threading
from collections.abc import AsyncGenerator, Generator
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict

from voxserve.backends._onnx import download, open_session
from voxserve.backends._thread import stream_in_thread
from voxserve.backends.base import Capabilities
from voxserve.backends.types import AsrChunk, AsrRequest, Leg, Pcm
from voxserve.config import ModelConfig

SAMPLE_RATE = 16_000
HOP = 160
N_FFT = 400
NEG_INF = np.float32(-3.4028235e38)

type Floats = NDArray[np.float32]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    precision: Literal["fp32", "int8"] = "int8"
    threads: int = 4
    providers: list[str] = ["CPUExecutionProvider"]
    max_new_tokens: int = 256


def mel_filters(n_mels: int) -> Floats:
    """Slaney-style mel filterbank, as Whisper uses."""

    def to_hz(mel: NDArray[np.float64]) -> NDArray[np.float64]:
        linear = mel * 200 / 3
        return np.where(mel < 15, linear, 1000 * np.exp((mel - 15) * np.log(6.4) / 27))

    top = 15 + np.log(SAMPLE_RATE / 2 / 1000) * 27 / np.log(6.4)
    edges = to_hz(np.linspace(0, top, n_mels + 2))
    freqs = np.fft.rfftfreq(N_FFT, 1 / SAMPLE_RATE)
    slopes = edges[:, None] - freqs[None]
    widths = np.diff(edges)[:, None]
    ramps = np.minimum(-slopes[:-2] / widths[:-1], slopes[2:] / widths[1:])
    scale = 2 / (edges[2:] - edges[:-2])
    return (np.maximum(0, ramps) * scale[:, None]).astype(np.float32)


def log_mel(audio: Pcm, filters: Floats, frames: int) -> Floats:
    """Whisper log-mel features, zero-padded to `frames`."""
    padded = np.zeros(frames * HOP + N_FFT, dtype=np.float32)
    padded[: len(audio)] = audio
    centred = np.pad(padded, N_FFT // 2, mode="reflect")
    windows = np.lib.stride_tricks.sliding_window_view(centred, N_FFT)[::HOP][:frames]
    hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)
    power = np.abs(np.fft.rfft(windows * hann, axis=-1)) ** 2
    mel = np.log10(np.maximum(filters @ power.T, 1e-10))
    return np.asarray((np.maximum(mel, mel.max() - 8) + 4) / 4, dtype=np.float32)


def byte_decoder() -> dict[str, int]:
    """Invert GPT-2's printable-character encoding of raw bytes."""
    keep = [*range(33, 127), *range(161, 173), *range(174, 256)]
    rest = [b for b in range(256) if b not in set(keep)]
    return {chr(b): b for b in keep} | {chr(256 + i): b for i, b in enumerate(rest)}


class OnnxAsr:
    leg = Leg.ASR
    name = "onnx"

    def capabilities(self) -> Capabilities:
        # The decoder graph has a fixed batch size of 1, and nothing here emits
        # text while audio is still arriving.
        return Capabilities.of(())

    def load(self, cfg: ModelConfig) -> None:
        self._opts = opts = Options.model_validate(cfg.options)
        suffix = "_int8" if opts.precision == "int8" else ""
        graphs = [f"{g}{suffix}.onnx" for g in ("encoder", "embed_tokens", "decoder")]
        path = download(cfg, ["config.json", "vocab.json", *graphs, *(f"{g}_data" for g in graphs)])
        self._encoder, self._embedder, self._decoder = (
            open_session(path / g, opts.providers, opts.threads) for g in graphs
        )
        self._cfg: dict[str, Any] = json.loads((path / "config.json").read_text("utf-8"))
        vocab = json.loads((path / "vocab.json").read_text("utf-8"))
        self._tokens = {i: t for t, i in vocab.items()}
        self._ids: dict[str, int] = vocab
        self._bytes = byte_decoder()
        self._filters = mel_filters(self._cfg["features_size"])
        self._past = [i.name for i in self._decoder.get_inputs() if i.name.startswith("past_")]

    def warmup(self) -> None:
        silence = np.zeros(SAMPLE_RATE, dtype=np.float32)
        list(self._transcribe(AsrRequest(silence, SAMPLE_RATE, "German"), threading.Event()))

    def unload(self) -> None:
        del self._encoder, self._embedder, self._decoder

    def infer(self, req: AsrRequest) -> AsyncGenerator[AsrChunk]:
        return stream_in_thread(lambda stop: self._transcribe(req, stop))

    def _transcribe(self, req: AsrRequest, stop: threading.Event) -> Generator[AsrChunk]:
        if req.sample_rate != SAMPLE_RATE:
            raise ValueError(f"expected {SAMPLE_RATE} Hz audio, got {req.sample_rate}")
        assert isinstance(req.audio, np.ndarray)
        audio = self._encode(req.audio)
        prefix, suffix = self._cfg["prompt_prefix_ids"], self._cfg["prompt_suffix_ids"]
        prefill = [*suffix, *self._language_ids(req.language), self._cfg["text_start_token_id"]]
        embeds = np.concatenate([self._embed(prefix), audio, self._embed(prefill)], axis=1)

        shape = (1, self._cfg["num_key_value_heads"], 0, self._cfg["head_dim"])
        state = dict.fromkeys(self._past, np.zeros(shape, dtype=np.float32))
        seen, out = 0, []
        for _ in range(self._opts.max_new_tokens):
            if stop.is_set():
                return
            token, state = self._step(embeds, state, seen)
            seen += embeds.shape[1]
            if token in self._cfg["eos_token_ids"]:
                break
            out.append(token)
            embeds = self._embed([token])
        yield AsrChunk(self._text(out), is_final=True)

    def _language_ids(self, language: str) -> list[int]:
        """Tokens for the `language German` prefill that transformers uses."""
        # Entries are the default prompt with the language name inserted after
        # `<|im_start|>system\n`, so the name's own tokens can be read back.
        prompts = self._cfg["language_prompt_ids"]
        if language not in prompts or not language:
            raise ValueError(f"unsupported language {language!r}")
        extra = len(prompts[language]) - len(prompts[""])
        # Mid-sentence the name carries a leading space, which is one token for
        # every language whose name is a single token.
        spaced = self._ids.get(f"\u0120{language}")
        if spaced is None:
            raise ValueError(f"{language!r} needs {extra} tokens; only single-token names work")
        return [self._ids["language"], spaced]

    def _encode(self, audio: Pcm) -> Floats:
        chunk = self._cfg["n_window"] * 2
        length = max(1, min(-(-len(audio) // HOP), 3000))
        frames = -(-length // chunk) * chunk

        def after_cnn(n: int) -> int:
            for _ in range(3):
                n = (n + 1) // 2
            return n

        sizes = [after_cnn(min(chunk, length - s)) for s in range(0, length, chunk)]
        stride = after_cnn(chunk)
        keep = np.concatenate([np.arange(n) + i * stride for i, n in enumerate(sizes)])
        window = max(sizes) * (self._cfg["n_window_infer"] // chunk)
        block = np.arange(sum(sizes)) // window
        bias = np.where(block[:, None] == block[None], np.float32(0), NEG_INF)
        features = log_mel(audio[: length * HOP], self._filters, frames)
        out: Floats = self._encoder.run(
            ["audio_embeds"],
            {
                "input_features": features[None],
                "valid_indices": keep.astype(np.int64),
                "attn_bias": bias[None, None].astype(np.float32),
            },
        )[0]
        return out

    def _embed(self, ids: list[int]) -> Floats:
        feed = {"input_ids": np.array([ids], dtype=np.int64)}
        out: Floats = self._embedder.run(["inputs_embeds"], feed)[0]
        return out

    def _step(
        self, embeds: Floats, state: dict[str, Floats], seen: int
    ) -> tuple[int, dict[str, Floats]]:
        total = seen + embeds.shape[1]
        rows = np.arange(seen, total)
        bias = np.where(np.arange(total)[None] > rows[:, None], NEG_INF, np.float32(0))
        present = [n.replace("past_key_values.", "present.") for n in self._past]
        logits, *new = self._decoder.run(
            ["logits", *present],
            {
                "inputs_embeds": embeds,
                "attn_bias": bias[None, None].astype(np.float32),
                "position_ids": rows[None].astype(np.int64),
                **state,
            },
        )
        return int(logits[0, -1].argmax()), dict(zip(self._past, new, strict=True))

    def _text(self, ids: list[int]) -> str:
        chars = "".join(t for i in ids if not (t := self._tokens.get(i, "")).startswith("<|"))
        return bytes(self._bytes[c] for c in chars).decode("utf-8", errors="replace").strip()
