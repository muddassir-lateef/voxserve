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
from fastapi.responses import FileResponse, HTMLResponse
from ray import serve

from voxserve import mps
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
from voxserve.demo import SCENARIOS
from voxserve.session import CallSession
from voxserve.telemetry import Carrier, ReplicaMeter, Served, ServedBy, TurnTrace, configure
from voxserve.vad import SileroVad, VadState

log = logging.getLogger(__name__)
web = FastAPI()
HUD = Path(__file__).with_name("hud.html").read_text(encoding="utf-8")
FONT = Path(__file__).parent / "fonts/archivo.woff2"


def _replica_id() -> str:
    return str(serve.get_replica_context().replica_id.unique_id)


def _meter(leg: Leg, cfg: ModelConfig, csv_dir: str | None) -> ReplicaMeter:
    return ReplicaMeter(configure(leg.value, csv_dir), cfg.backend, cfg.model_id, _replica_id())


@serve.deployment
class VadDeployment:
    def __init__(self, cfg: VadConfig) -> None:
        self._vad = SileroVad(cfg)
        self._by = ServedBy("onnx", cfg.model_id, _replica_id())

    async def detect(self, audio: Pcm, state: VadState) -> Served[tuple[list[float], VadState]]:
        # Well under a millisecond per window, so a thread would cost more. It
        # also means requests never overlap: concurrency here is always 1.
        return Served(self._vad.speech_probabilities(audio, state), self._by)


@serve.deployment
class ASRDeployment:
    def __init__(self, cfg: ModelConfig, csv_dir: str | None) -> None:
        self._meter = _meter(Leg.ASR, cfg, csv_dir)
        self._backend = default_registry().create(Leg.ASR, cfg)
        self._backend.start()
        self._batching = cfg.batch is not None
        if cfg.batch:
            self._batched.set_max_batch_size(cfg.batch.max_batch_size)
            self._batched.set_batch_wait_timeout_s(cfg.batch.batch_wait_timeout_s)

    async def transcribe(self, req: AsrRequest, trace: Carrier) -> Served[AsrChunk]:
        with self._meter.work("asr.infer", trace) as span:
            if self._batching:
                chunk, size = await self._batched(req)
                span.set_attribute("batch_size", size)
                return Served(chunk, self._meter.by(size))
            async with aclosing(self._backend.infer(req)) as chunks:
                async for chunk in chunks:
                    if chunk.is_final:
                        return Served(chunk, self._meter.by())
            raise RuntimeError("ASR produced no final transcript")

    @serve.batch
    async def _batched(self, reqs: Sequence[AsrRequest]) -> list[tuple[AsrChunk, int]]:
        return [(chunk, len(reqs)) for chunk in await self._backend.infer_batch(reqs)]


@serve.deployment
class LLMDeployment:
    def __init__(self, cfg: ModelConfig, csv_dir: str | None) -> None:
        self._meter = _meter(Leg.LLM, cfg, csv_dir)
        self._backend = default_registry().create(Leg.LLM, cfg)
        self._backend.start()

    async def generate(self, req: LlmRequest, trace: Carrier) -> AsyncGenerator[Served[LlmChunk]]:
        with self._meter.work("llm.infer", trace) as span:
            async with aclosing(self._backend.infer(req)) as chunks:
                async for chunk in chunks:
                    if chunk.tokens is not None:
                        span.set_attribute("tokens", chunk.tokens)
                    yield Served(chunk, self._meter.by())


@serve.deployment
class TTSDeployment:
    def __init__(self, cfg: ModelConfig, csv_dir: str | None) -> None:
        self._meter = _meter(Leg.TTS, cfg, csv_dir)
        self._backend = default_registry().create(Leg.TTS, cfg)
        self._backend.start()

    async def synthesise(self, req: TtsRequest, trace: Carrier) -> AsyncGenerator[Served[TtsChunk]]:
        with self._meter.work("tts.infer", trace):
            async with aclosing(self._backend.infer(req)) as chunks:
                async for chunk in chunks:
                    yield Served(chunk, self._meter.by())


class RayModels:
    """Calls the deployments, and passes cancellation on to them."""

    def __init__(self, vad: Any, asr: Any, llm: Any, tts: Any) -> None:
        self._vad, self._asr = vad, asr
        self._llm, self._tts = llm.options(stream=True), tts.options(stream=True)

    async def detect_speech(
        self, audio: Pcm, state: VadState
    ) -> Served[tuple[list[float], VadState]]:
        return await self._unary(self._vad.detect.remote(audio, state))  # type: ignore[no-any-return]

    async def transcribe(self, req: AsrRequest, trace: Carrier) -> Served[AsrChunk]:
        return await self._unary(self._asr.transcribe.remote(req, trace))  # type: ignore[no-any-return]

    def generate(self, req: LlmRequest, trace: Carrier) -> AsyncGenerator[Served[LlmChunk]]:
        return self._stream(self._llm.generate.remote(req, trace))

    def synthesise(self, req: TtsRequest, trace: Carrier) -> AsyncGenerator[Served[TtsChunk]]:
        return self._stream(self._tts.synthesise.remote(req, trace))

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
        self._tracer = configure("ingress", cfg.telemetry.csv_dir)
        self._replica_id = _replica_id()
        self._calls = 0

    def _new_trace(self, turn: int, silence_ms: float) -> TurnTrace:
        # Not a model, so no backend or model ID. Concurrency is open calls.
        local = ServedBy("ingress", "", self._replica_id, concurrency=self._calls)
        return TurnTrace(self._tracer, local, turn, silence_ms)

    @web.get("/", response_class=HTMLResponse)
    async def hud(self) -> str:
        return HUD

    @web.get("/archivo.woff2")
    async def font(self) -> FileResponse:
        return FileResponse(FONT, media_type="font/woff2")

    @web.get("/settings")
    async def settings(self) -> dict[str, Any]:
        """What is running, so that numbers can be explained. Holds no secrets:
        endpoints and keys come from the environment."""
        return {
            "min_silence_ms": self._cfg.vad.min_silence_ms,
            "languages": list(SCENARIOS),
            "config": self._cfg.model_dump(mode="json"),
        }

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

    @web.get("/replicas")
    async def replicas(self) -> dict[str, int]:
        """Running replicas per deployment, for load tests to record."""
        status = await asyncio.to_thread(serve.status)
        return {
            name: deployment.replica_states.get("RUNNING", 0)
            for app in status.applications.values()
            for name, deployment in app.deployments.items()
        }

    @web.websocket("/call")
    async def call(self, socket: WebSocket, language: str | None = None) -> None:
        """Audio in is 16 kHz, audio out is 24 kHz; both are mono 16-bit PCM.

        `?language=English` picks the language; the default is in the config.
        """
        await socket.accept()
        language = language or self._cfg.session.language
        if language not in SCENARIOS:
            await socket.close(1008, f"unknown language, use one of: {', '.join(SCENARIOS)}")
            return
        session = CallSession(
            self._models,
            WebSocketCaller(socket),
            SCENARIOS[language],
            self._cfg.session.model_copy(update={"language": language}),
            self._cfg.vad,
            self._new_trace,
        )
        self._calls += 1
        try:
            while True:
                data = await socket.receive_bytes()
                pcm = np.frombuffer(data, dtype="<i2")
                await session.feed(np.divide(pcm, 32768, dtype=np.float32))
        except WebSocketDisconnect:
            pass
        finally:
            self._calls -= 1
            await session.close()


def _deployment(cls: Any, **options: Any) -> Any:
    """`@serve.deployment` replaces the class, which type checkers cannot see."""
    return cls.options(**options)


def _options(cfg: DeploymentConfig) -> dict[str, Any]:
    scaling = cfg.scaling
    actor: dict[str, Any] = {"num_cpus": scaling.num_cpus, "num_gpus": scaling.num_gpus}
    runtime: dict[str, Any] = {"py_executable": cfg.python} if cfg.python else {}
    if cap := mps.environment(scaling.gpu_percent):
        runtime["env_vars"] = cap
    if runtime:
        actor["runtime_env"] = runtime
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
    if cfg.session.language not in SCENARIOS:
        raise ValueError(f"no demo scenario in {cfg.session.language!r}")
    registry = default_registry()
    for leg, part in ((Leg.ASR, cfg.asr), (Leg.LLM, cfg.llm), (Leg.TTS, cfg.tts)):
        registry.create(leg, part.model)
    light = {"num_cpus": 0.5}
    csv_dir = cfg.telemetry.csv_dir
    return _deployment(Ingress, ray_actor_options=light, max_ongoing_requests=200).bind(
        cfg,
        _deployment(VadDeployment, ray_actor_options=light, max_ongoing_requests=200).bind(cfg.vad),
        _deployment(ASRDeployment, **_options(cfg.asr)).bind(cfg.asr.model, csv_dir),
        _deployment(LLMDeployment, **_options(cfg.llm)).bind(cfg.llm.model, csv_dir),
        _deployment(TTSDeployment, **_options(cfg.tts)).bind(cfg.tts.model, csv_dir),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if any(leg.scaling.gpu_percent for leg in (cfg.asr, cfg.llm, cfg.tts)):
        mps.require_daemon()
    serve.start(http_options={"host": args.host, "port": args.port})
    # Imported by name, so replicas in other environments can find the classes.
    from voxserve import app

    serve.run(app.build(cfg), blocking=True)


if __name__ == "__main__":
    main()
