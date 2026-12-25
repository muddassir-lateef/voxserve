"""Qwen3-TTS on ONNX Runtime, with audio streamed frame by frame.

Adapted from `run_onnx.py` in iNdioNicarao/Qwen3-TTS-12Hz-0.6B-CustomVoice-ONNX
(Apache-2.0). Changed here: restructured into a generator that decodes audio
while frames are still being generated, and that can be stopped between frames.

Each frame is 80 ms of audio. The talker picks the first code of a frame, then
the smaller code predictor fills in the rest one at a time.
"""

import json
import threading
from collections.abc import AsyncGenerator, Generator
from typing import Any

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from voxserve.backends._onnx import download, open_session
from voxserve.backends._thread import stream_in_thread
from voxserve.backends.base import Capabilities
from voxserve.backends.types import Feature, Leg, TtsChunk, TtsRequest
from voxserve.config import ModelConfig

SAMPLE_RATE = 24_000
SAMPLES_PER_FRAME = 1920
LEFT_CONTEXT = 25
"""Frames re-decoded before each chunk so that chunks join cleanly."""

type Floats = NDArray[np.float32]


class Options(BaseModel):
    model_config = ConfigDict(extra="forbid")

    threads: int = 4
    providers: list[str] = ["CPUExecutionProvider"]
    first_chunk_frames: int = Field(default=4, ge=1)
    chunk_frames: int = Field(default=12, ge=1)
    max_frames: int = 400
    seed: int = 42
    temperature: float = Field(default=0.8, gt=0)
    top_k: int = 50
    top_p: float = 0.9
    repetition_penalty: float = 1.05


def bf16_to_f32(raw: NDArray[Any]) -> Floats:
    return (np.asarray(raw, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)


def sample(logits: Floats, rng: np.random.Generator, opts: Options) -> int:
    """Top-k then nucleus sampling."""
    order = np.argsort(logits)[::-1][: opts.top_k]
    scores = logits[order].astype(np.float64) / opts.temperature
    probs = np.exp(scores - scores[0])
    probs /= probs.sum()
    probs[np.cumsum(probs) - probs >= opts.top_p] = 0
    return int(rng.choice(order, p=probs / probs.sum()))


class OnnxTts:
    leg = Leg.TTS
    name = "onnx"

    def capabilities(self) -> Capabilities:
        return Capabilities.of({Feature.STREAMING})

    def load(self, cfg: ModelConfig) -> None:
        from tokenizers import Tokenizer

        self._opts = opts = Options.model_validate(cfg.options)
        path = download(cfg, ["*.json", "*.onnx", "*.npy", "*.npz"])
        config = json.loads((path / "config.json").read_text("utf-8"))
        self._cfg: dict[str, Any] = config
        self._talker_cfg: dict[str, Any] = config["talker_config"]
        self._groups = int(self._talker_cfg["num_code_groups"])
        self._speakers = {k.lower(): v for k, v in self._talker_cfg["spk_id"].items()}
        self._tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self._text_embed = np.load(path / "text_embed_bf16.npy", mmap_mode="r")
        self._projection = dict(np.load(path / "text_projection.npz"))
        self._codec_embed = np.load(path / "talker_codec_embed.npy")
        self._predictor_embed = np.load(path / "cp_codec_embeds.npy", mmap_mode="r")

        self._talker = open_session(path / "talker_q8.onnx", opts.providers, opts.threads)
        self._predictor = open_session(path / "cp_backbone_q8.onnx", opts.providers, opts.threads)
        self._heads = [
            open_session(path / "cp_heads" / f"head_{k}_q8.onnx", opts.providers, 1, spin=False)
            for k in range(self._groups - 1)
        ]
        self._decoder = open_session(path / "decoder_12hz_fp32.onnx", opts.providers, opts.threads)

        vocab = int(self._talker_cfg["vocab_size"])
        self._eos = int(self._talker_cfg["codec_eos_token_id"])
        self._banned = np.zeros(vocab, dtype=bool)
        self._banned[vocab - 1024 :] = True
        self._banned[self._eos] = False

    def warmup(self) -> None:
        voice = next(iter(self._speakers))
        for _ in self._synthesise(TtsRequest("Hallo.", "German", voice), threading.Event()):
            pass

    def unload(self) -> None:
        del self._talker, self._predictor, self._heads, self._decoder

    def infer(self, req: TtsRequest) -> AsyncGenerator[TtsChunk]:
        return stream_in_thread(lambda stop: self._synthesise(req, stop))

    def _synthesise(self, req: TtsRequest, stop: threading.Event) -> Generator[TtsChunk]:
        frames: list[list[int]] = []
        sent = 0
        for frame in self._frames(req):
            if stop.is_set():
                return
            frames.append(frame)
            size = self._opts.chunk_frames if sent else self._opts.first_chunk_frames
            if req.stream and len(frames) - sent >= size:
                yield TtsChunk(self._decode(frames, sent), SAMPLE_RATE, is_final=False)
                sent = len(frames)
        yield TtsChunk(self._decode(frames, sent), SAMPLE_RATE, is_final=True)

    def _decode(self, frames: list[list[int]], start: int) -> Floats:
        """Turn frames from `start` onwards into audio."""
        if start == len(frames):
            return np.zeros(0, dtype=np.float32)
        context = min(start, LEFT_CONTEXT)
        codes = np.array(frames[start - context :], dtype=np.int64).T[None]
        wav: Floats = self._decoder.run(["wav"], {"audio_codes": codes})[0][0, 0]
        return wav[context * SAMPLES_PER_FRAME :].astype(np.float32)

    def _frames(self, req: TtsRequest) -> Generator[list[int]]:
        opts, rng = self._opts, np.random.default_rng(self._opts.seed)
        embeds, pad = self._prompt(req)
        state: list[Any] | None = None
        seen = 0
        history: list[int] = []
        for step in range(opts.max_frames):
            total = seen + embeds.shape[1]
            logits, hidden, *state = self._run(
                self._talker,
                [
                    embeds,
                    np.ones((1, total), dtype=np.int64),
                    np.arange(seen, total, dtype=np.int64)[None],
                ],
                state,
            )
            seen = total
            scores = logits.numpy()[0, -1].astype(np.float32, copy=True)
            used = list(set(history))
            penalty = opts.repetition_penalty
            scores[used] = np.where(
                scores[used] < 0, scores[used] * penalty, scores[used] / penalty
            )
            scores[self._banned] = -np.inf
            if step < 2:
                scores[self._eos] = -np.inf
            first = sample(scores, rng, opts)
            if first == self._eos:
                return
            history.append(first)
            frame, embed = self._fill_frame(first, hidden.numpy(), rng)
            yield frame
            embeds = embed + pad

    def _fill_frame(
        self, first: int, hidden: Floats, rng: np.random.Generator
    ) -> tuple[list[int], Floats]:
        """Predict the remaining codes of a frame, and its summed embedding."""
        codes = [first]
        total = embed = self._codec_embed[first].reshape(1, 1, -1).astype(np.float32)
        inputs = np.concatenate([hidden[:, -1:], embed], axis=1)
        positions = np.array([[0, 1]], dtype=np.int64)
        state: list[Any] | None = None
        for k in range(self._groups - 1):
            last, *state = self._run(self._predictor, [inputs, positions], state)
            logits = self._heads[k].run_with_ort_values(["logits"], {"last_hidden": last})[0]
            code = sample(logits.numpy()[0, 0], rng, self._opts)
            codes.append(code)
            raw = self._predictor_embed[k, code]
            values = bf16_to_f32(raw) if raw.dtype == np.uint16 else raw.astype(np.float32)
            inputs = values.reshape(1, 1, -1)
            total = total + inputs
            positions = np.array([[k + 2]], dtype=np.int64)
        return codes, total

    def _run(self, sess: Any, inputs: list[Any], state: list[Any] | None) -> list[Any]:
        """Run a graph whose inputs are `inputs` followed by its KV cache."""
        import onnxruntime as ort

        names = [i.name for i in sess.get_inputs()]
        if state is None:
            heads = int(self._talker_cfg.get("num_key_value_heads", 8))
            shape = (1, heads, 0, int(self._talker_cfg.get("head_dim", 128)))
            empty = ort.OrtValue.ortvalue_from_numpy(np.zeros(shape, dtype=np.float32))
            state = [empty] * (len(names) - len(inputs))
        values = [ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(x)) for x in inputs]
        out: list[Any] = sess.run_with_ort_values(
            None, dict(zip(names, values + state, strict=True))
        )
        return out

    def _project(self, ids: NDArray[np.int64]) -> Floats:
        """Embed text tokens in the talker's space."""
        p = self._projection
        x = bf16_to_f32(self._text_embed[ids]) @ p["fc1_w"].T + p["fc1_b"]
        x = x / (1 + np.exp(-np.clip(x, -80, 80)))
        return np.asarray(x @ p["fc2_w"].T + p["fc2_b"], dtype=np.float32)

    def _prompt(self, req: TtsRequest) -> tuple[Floats, Floats]:
        """Build the talker's prompt, and the padding added to every later step."""
        c = self._talker_cfg
        try:
            language = c["codec_language_id"][req.language.lower()]
            speaker = self._speakers[req.voice.lower()]
        except KeyError as exc:
            raise ValueError(f"unknown language or voice: {exc.args[0]!r}") from None

        text = f"<|im_start|>assistant\n{req.text}<|im_end|>\n<|im_start|>assistant\n"
        ids = np.array([self._tokenizer.encode(text, add_special_tokens=False).ids], dtype=np.int64)
        markers = [self._cfg[f"tts_{n}_token_id"] for n in ("bos", "eos", "pad")]
        bos, eos, pad = np.split(self._project(np.array([markers], dtype=np.int64)), 3, axis=1)

        head = [c["codec_think_id"], c["codec_think_bos_id"], language, c["codec_think_eos_id"]]
        codec = self._codec_embed[[*head, speaker, c["codec_pad_id"]]][None]
        codec_pad = self._codec_embed[c["codec_pad_id"]][None, None]
        codec_bos = self._codec_embed[c["codec_bos_id"]][None, None]
        marks = np.concatenate([np.repeat(pad, codec.shape[1] - 1, axis=1), bos], axis=1)
        body = np.concatenate([self._project(ids[:, 3:-5]), eos], axis=1)
        role = self._project(ids[:, :3])
        prompt = np.concatenate([role, marks + codec, body + codec_pad, pad + codec_bos], axis=1)
        return prompt.astype(np.float32), pad
