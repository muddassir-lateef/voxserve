"""The Ray Serve application: four model deployments and a WebSocket ingress.

Run it with `python -m voxserve.app --config configs/cpu.yaml`.
"""

import argparse
import asyncio
import json
import logging
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import aclosing
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, Response, WebSocket, WebSocketDisconnect
from ray import serve

from voxserve.backends.builtin import default_registry
from voxserve.backends.types import (
    AsrChunk,
    AsrRequest,
    Leg,
    LlmChunk,
    LlmRequest,
    Pcm,
    TtsChunk,
    TtsRequest,
)
from voxserve.config import AppConfig, DeploymentConfig, ModelConfig, VadConfig, load_config
from voxserve.demo import PARCEL_STATUS
from voxserve.session import CallSession
from voxserve.vad import SileroVad, VadState

log = logging.getLogger(__name__)
web = FastAPI()


@serve.deployment
class VadDeployment:
    def __init__(self, cfg: VadConfig) -> None:
        self._vad = SileroVad(cfg)

    async def detect(self, audio: Pcm, state: VadState) -> tuple[list[float], VadState]:
        # Well under a millisecond per window, so a thread would cost more.
        return self._vad.speech_probabilities(audio, state)


@serve.deployment
class ASRDeployment:
    def __init__(self, cfg: ModelConfig) -> None:
        self._backend = default_registry().create(Leg.ASR, cfg)
        self._backend.start()
        self._batching = cfg.batch is not None
        if cfg.batch:
            self._batched.set_max_batch_size(cfg.batch.max_batch_size)
            self._batched.set_batch_wait_timeout_s(cfg.batch.batch_wait_timeout_s)

    async def transcribe(self, req: AsrRequest) -> AsrChunk:
        if self._batching:
            result: AsrChunk = await self._batched(req)
            return result
        async with aclosing(self._backend.infer(req)) as chunks:
            async for chunk in chunks:
                if chunk.is_final:
                    final: AsrChunk = chunk
                    return final
        raise RuntimeError("ASR produced no final transcript")

    @serve.batch
    async def _batched(self, reqs: Sequence[AsrRequest]) -> list[AsrChunk]:
        return await self._backend.infer_batch(reqs)


@serve.deployment
class LLMDeployment:
    def __init__(self, cfg: ModelConfig) -> None:
        self._backend = default_registry().create(Leg.LLM, cfg)
        self._backend.start()

    async def generate(self, req: LlmRequest) -> AsyncGenerator[LlmChunk]:
        async with aclosing(self._backend.infer(req)) as chunks:
            async for chunk in chunks:
                yield chunk


@serve.deployment
class TTSDeployment:
    def __init__(self, cfg: ModelConfig) -> None:
        self._backend = default_registry().create(Leg.TTS, cfg)
        self._backend.start()

    async def synthesise(self, req: TtsRequest) -> AsyncGenerator[TtsChunk]:
        async with aclosing(self._backend.infer(req)) as chunks:
            async for chunk in chunks:
                yield chunk


class RayModels:
    """Calls the deployments, and passes cancellation on to them."""

    def __init__(self, vad: Any, asr: Any, llm: Any, tts: Any) -> None:
        self._vad, self._asr = vad, asr
        self._llm, self._tts = llm.options(stream=True), tts.options(stream=True)

    async def detect_speech(self, audio: Pcm, state: VadState) -> tuple[list[float], VadState]:
        return await self._unary(self._vad.detect.remote(audio, state))  # type: ignore[no-any-return]

    async def transcribe(self, req: AsrRequest) -> AsrChunk:
        return await self._unary(self._asr.transcribe.remote(req))  # type: ignore[no-any-return]

    def generate(self, req: LlmRequest) -> AsyncGenerator[LlmChunk]:
        return self._stream(self._llm.generate.remote(req))

    def synthesise(self, req: TtsRequest) -> AsyncGenerator[TtsChunk]:
        return self._stream(self._tts.synthesise.remote(req))

    @staticmethod
    async def _unary(response: Any) -> Any:
        try:
            return await response
        except asyncio.CancelledError:
            response.cancel()
            raise

    @staticmethod
    async def _stream(response: Any) -> AsyncGenerator[Any]:
        finished = False
        try:
            async for item in response:
                yield item
            finished = True
        finally:
            if not finished:
                response.cancel()


class WebSocketCaller:
    """Sends mono 16-bit PCM as binary messages and events as JSON text."""

    def __init__(self, socket: WebSocket) -> None:
        self._socket = socket

    async def send_audio(self, chunk: TtsChunk) -> None:
        pcm = (np.clip(chunk.audio, -1, 1) * 32767).astype("<i2")
        await self._socket.send_bytes(pcm.tobytes())

    async def send_event(self, event: Mapping[str, Any]) -> None:
        await self._socket.send_text(json.dumps(event, ensure_ascii=False))


@serve.deployment
@serve.ingress(web)
class Ingress:
    def __init__(self, cfg: AppConfig, vad: Any, asr: Any, llm: Any, tts: Any) -> None:
        self._cfg = cfg
        self._models = RayModels(vad, asr, llm, tts)

    @web.get("/healthz")
    async def healthz(self, response: Response) -> dict[str, str]:
        """Healthy only once every deployment has loaded its model."""
        status = await asyncio.to_thread(serve.status)
        states = {
            name: str(deployment.status.value)
            for app in status.applications.values()
            for name, deployment in app.deployments.items()
        }
        # UPSCALING and DOWNSCALING deployments already have a working replica
        # unless this is the first start, which reports UPDATING.
        if not states or any(
            s in ("UPDATING", "UNHEALTHY", "DEPLOY_FAILED") for s in states.values()
        ):
            response.status_code = 503
        return states

    @web.websocket("/call")
    async def call(self, socket: WebSocket) -> None:
        """Audio in is 16 kHz, audio out is 24 kHz; both are mono 16-bit PCM."""
        await socket.accept()
        session = CallSession(
            self._models,
            WebSocketCaller(socket),
            PARCEL_STATUS,
            self._cfg.session,
            self._cfg.vad,
        )
        try:
            while True:
                data = await socket.receive_bytes()
                pcm = np.frombuffer(data, dtype="<i2")
                await session.feed(np.divide(pcm, 32768, dtype=np.float32))
        except WebSocketDisconnect:
            pass
        finally:
            await session.close()


def _deployment(cls: Any, **options: Any) -> Any:
    """`@serve.deployment` replaces the class, which type checkers cannot see."""
    return cls.options(**options)


def _options(cfg: DeploymentConfig) -> dict[str, Any]:
    scaling = cfg.scaling
    actor: dict[str, Any] = {"num_cpus": scaling.num_cpus, "num_gpus": scaling.num_gpus}
    if cfg.python:
        actor["runtime_env"] = {"py_executable": cfg.python}
    return {
        "ray_actor_options": actor,
        "max_ongoing_requests": scaling.max_ongoing_requests,
        "autoscaling_config": {
            "min_replicas": scaling.min_replicas,
            "max_replicas": scaling.max_replicas,
            "target_ongoing_requests": scaling.target_ongoing_requests,
        },
    }


def build(cfg: AppConfig) -> Any:
    """Check every backend against the config, then compose the application."""
    registry = default_registry()
    for leg, part in ((Leg.ASR, cfg.asr), (Leg.LLM, cfg.llm), (Leg.TTS, cfg.tts)):
        registry.create(leg, part.model)
    light = {"num_cpus": 0.5}
    return _deployment(Ingress, ray_actor_options=light, max_ongoing_requests=200).bind(
        cfg,
        _deployment(VadDeployment, ray_actor_options=light, max_ongoing_requests=200).bind(cfg.vad),
        _deployment(ASRDeployment, **_options(cfg.asr)).bind(cfg.asr.model),
        _deployment(LLMDeployment, **_options(cfg.llm)).bind(cfg.llm.model),
        _deployment(TTSDeployment, **_options(cfg.tts)).bind(cfg.tts.model),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    serve.start(http_options={"host": args.host, "port": args.port})
    # Imported by name, so replicas in other environments can find the classes.
    from voxserve import app

    serve.run(app.build(cfg), blocking=True)


if __name__ == "__main__":
    main()
