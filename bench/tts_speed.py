"""Is speech made faster than it plays? Runs the TTS backend alone, without Ray.

    python -m bench.tts_speed --config configs/gpu.yaml --hardware "..." --parallel 1,2,4

`speed` is seconds of speech made per second. Below 1, a caller hears gaps.
`gaps` counts sentences where the next chunk arrived after the last one ended.
Warm-up: the backend's own, then one discarded sentence per level.
"""

import argparse
import asyncio
import json
import time
from collections.abc import Sequence
from itertools import cycle, islice
from pathlib import Path
from typing import Any

from bench.load import percentile
from voxserve.backends.builtin import default_registry
from voxserve.backends.registry import BoundBackend
from voxserve.backends.types import Leg, TtsRequest
from voxserve.config import load_config

SENTENCES = (
    "Guten Tag, gern helfe ich Ihnen dabei.",
    "Können Sie mir bitte Ihre Sendungsnummer nennen?",
    "Ihre Sendung ist in Zustellung und wird heute zwischen 14 und 16 Uhr geliefert.",
    "Diese Sendung finde ich leider nicht, bitte prüfen Sie die Nummer.",
)


async def speak(backend: BoundBackend[Any, Any], text: str, voice: str) -> dict[str, float]:
    began = time.perf_counter()
    first = playing_until = speech = 0.0
    gaps = 0
    async for chunk in backend.infer(TtsRequest(text, "German", voice, stream=True)):
        now = time.perf_counter()
        first = first or now - began
        gaps += bool(playing_until) and now > playing_until
        seconds = len(chunk.audio) / chunk.sample_rate
        playing_until = max(playing_until, now) + seconds
        speech += seconds
    took = time.perf_counter() - began
    return {"first_ms": first * 1000, "speed": speech / took, "speech_s": speech, "gaps": gaps}


async def level(
    backend: BoundBackend[Any, Any], voice: str, parallel: int, rounds: int
) -> dict[str, Any]:
    await speak(backend, SENTENCES[0], voice)
    texts = islice(cycle(SENTENCES), parallel * rounds)
    limit = asyncio.Semaphore(parallel)

    async def one(text: str) -> dict[str, float]:
        async with limit:
            return await speak(backend, text, voice)

    began = time.perf_counter()
    results: Sequence[dict[str, float]] = await asyncio.gather(*(one(t) for t in texts))
    took = time.perf_counter() - began
    first, speed = [r["first_ms"] for r in results], [r["speed"] for r in results]
    return {
        "parallel": parallel,
        "sentences": len(results),
        "first_audio_ms": {f"p{p}": round(percentile(first, p)) for p in (50, 95)},
        # The slow end is what callers notice, so p5 rather than p95.
        "speed_per_sentence": {f"p{p}": round(percentile(speed, p), 2) for p in (5, 50)},
        "speed_total": round(sum(r["speech_s"] for r in results) / took, 2),
        "sentences_with_gaps": sum(r["gaps"] > 0 for r in results),
    }


async def run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    model = cfg.tts.model
    changes = {"max_parallel": args.max_parallel, "first_chunk_frames": args.first_chunk_frames}
    options = {**model.options, **{k: v for k, v in changes.items() if v}}
    model = model.model_copy(update={"options": options})
    if args.model:
        model_id, _, revision = args.model.partition("@")
        model = model.model_copy(update={"model_id": model_id, "revision": revision})
    backend = default_registry().create(Leg.TTS, model)
    backend.start()
    print(json.dumps({"hardware": args.hardware, "model": model.model_dump(mode="json")}))
    for parallel in args.parallel:
        result = await level(backend, cfg.session.voice, parallel, args.rounds)
        print(json.dumps(result), flush=True)
    backend.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--hardware", required=True, help="recorded with the results")
    parser.add_argument("--parallel", default="1,2,4")
    parser.add_argument("--rounds", type=int, default=8, help="sentences per parallel stream")
    parser.add_argument("--max-parallel", type=int, help="override the config's limit")
    parser.add_argument("--first-chunk-frames", type=int, help="override: 80 ms of sound each")
    parser.add_argument("--model", help="override: MODEL_ID@REVISION")
    args = parser.parse_args()
    args.parallel = [int(n) for n in args.parallel.split(",")]
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
