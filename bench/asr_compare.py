"""One ASR model on one runtime: latency, throughput, memory and word error rate.

    python -m bench.asr_compare vllm-gpu --corpus runs/corpus --hardware "..." --out runs/asr

Run it once per entry of `asr_backends.yaml`, each in the environment that has
the runtime. Without Ray, so it measures the runtime and not the application.

Latency: one clip at a time. Throughput: `parallel` clips at a time, as seconds of
speech transcribed per second. Warm-up: the backend's own, then five clips and one
full batch, all discarded. Every request gets its own inaudible noise, because vLLM
caches audio it has seen and would otherwise answer repeated clips from the cache.
"""

import argparse
import asyncio
import json
import os
import subprocess
import threading
import time
from collections.abc import Sequence
from itertools import batched, cycle, islice
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from bench.load import percentile
from bench.wer import error_rate, errors, words
from voxserve.backends.builtin import default_registry
from voxserve.backends.registry import BoundBackend
from voxserve.backends.types import AsrRequest, Feature, Leg, Pcm
from voxserve.client import RATE_IN, read_wav
from voxserve.config import ModelConfig

ENTRIES = Path(__file__).with_name("asr_backends.yaml")


def gpu_mib() -> int:
    """Memory in use on the whole card, or 0 without one."""
    query = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    try:
        return int(subprocess.check_output(query, text=True).splitlines()[0])
    except (FileNotFoundError, subprocess.CalledProcessError):
        return 0


def host_mib() -> float:
    """Private memory of this process and its children. Linux only.

    Private, because runtimes map the weights file, and mapped pages can be dropped.
    """
    parents: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                stat = (entry / "stat").read_text()
            except OSError:
                continue  # it ended meanwhile
            parents[int(entry.name)] = int(stat.rpartition(")")[2].split()[1])
    total = 0
    for pid in parents:
        ancestor = pid
        while ancestor not in (os.getpid(), 0):
            ancestor = parents.get(ancestor, 0)
        if ancestor:
            try:
                rollup = Path(f"/proc/{pid}/smaps_rollup").read_text()
            except OSError:
                continue
            total += sum(
                int(line.split()[1])
                for line in rollup.splitlines()
                if line.startswith(("Private_Clean", "Private_Dirty"))
            )
    return total / 1024


class PeakMemory:
    """Samples memory in the background, relative to when it was created."""

    def __init__(self) -> None:
        self._before = gpu_mib()
        self.gpu = self.host = 0.0
        self._done = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()

    def _watch(self) -> None:
        while not self._done.wait(0.5):
            self.gpu = max(self.gpu, gpu_mib() - self._before)
            self.host = max(self.host, host_mib())

    def stop(self) -> None:
        self._done.set()
        self._thread.join()


def load_corpus(path: Path) -> tuple[list[Pcm], list[str]]:
    clips = json.loads((path / "corpus.json").read_text("utf-8"))
    audio: list[Pcm] = [
        (np.frombuffer(read_wav(path / c["file"]), "<i2") / 32768).astype(np.float32) for c in clips
    ]
    return audio, [c["text"] for c in clips]


def join_clips(audio: Sequence[Pcm], seconds: float) -> list[Pcm]:
    """Longer recordings, made of consecutive clips."""
    joined, part = [], list[Pcm]()
    for clip in audio:
        if part and sum(map(len, part)) + len(clip) > seconds * RATE_IN:
            joined.append(np.concatenate(part))
            part = []
        part.append(clip)
    return [*joined, np.concatenate(part)]


def request(audio: Pcm) -> AsrRequest:
    noise = np.random.default_rng().integers(-1, 2, len(audio)) / 32768
    return AsrRequest((audio + noise).astype(np.float32), RATE_IN, "German")


async def transcribe(backend: BoundBackend[Any, Any], audio: Pcm) -> str:
    chunks = [c async for c in backend.infer(request(audio))]
    return str(chunks[-1].text)


async def throughput(
    backend: BoundBackend[Any, Any], audio: Sequence[Pcm], parallel: int, clips: int
) -> float:
    """Seconds of speech per second, keeping `parallel` clips in progress."""
    todo = list(islice(cycle(audio), clips))
    began = time.perf_counter()
    if parallel == 1:
        for clip in todo:
            await transcribe(backend, clip)
    elif backend.name == "vllm":  # takes new clips while others run
        limit = asyncio.Semaphore(parallel)

        async def one(clip: Pcm) -> None:
            async with limit:
                await transcribe(backend, clip)

        await asyncio.gather(*(one(clip) for clip in todo))
    else:
        for batch in batched(todo, parallel):
            await backend.infer_batch([request(a) for a in batch])
    return sum(map(len, todo)) / RATE_IN / (time.perf_counter() - began)


async def run(args: argparse.Namespace) -> dict[str, Any]:
    entry = yaml.safe_load(ENTRIES.read_text("utf-8"))[args.name]
    model, parallel = ModelConfig.model_validate(entry["model"]), int(entry["parallel"])
    audio, texts = load_corpus(args.corpus)
    memory = PeakMemory()
    backend = default_registry().create(Leg.ASR, model)
    began = time.perf_counter()
    backend.start()
    started_s = time.perf_counter() - began
    assert parallel == 1 or backend.capabilities.supports({Feature.BATCHING})

    for clip in audio[:5]:
        await transcribe(backend, clip)
    await throughput(backend, audio, parallel, parallel)

    heard, took = [], []
    for _ in range(args.passes):
        for clip in audio:
            began = time.perf_counter()
            text = await transcribe(backend, clip)
            took.append((time.perf_counter() - began) * 1000)
            heard.append(text)
    first = heard[: len(texts)]
    # At least a few full batches, or starting and draining would dominate.
    clips = max(len(audio) * args.passes, parallel * 8)
    speed = {"clips": round(await throughput(backend, audio, parallel, clips), 1)}
    if args.long:
        long = join_clips(audio, 30)
        speed["30_s_recordings"] = round(
            await throughput(backend, long, parallel, max(len(long), parallel * 8)), 1
        )
    memory.stop()
    backend.stop()
    return {
        "name": args.name,
        "hardware": args.hardware,
        "model": model.model_dump(mode="json"),
        "clips": len(audio),
        "speech_s": round(sum(map(len, audio)) / RATE_IN, 1),
        "start_s": round(started_s, 1),
        "latency_ms": {f"p{p}": round(percentile(took, p), 1) for p in (50, 95, 99)},
        "parallel": parallel,
        "speech_seconds_per_second": speed,
        "peak_gpu_mib": memory.gpu,
        "peak_host_mib": round(memory.host),
        "wer": round(error_rate(texts, first), 4),
        "mistakes": [
            {"said": said, "heard": got}
            for said, got in zip(texts, first, strict=True)
            if errors(words(said), words(got))
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--hardware", required=True, help="recorded with the results")
    parser.add_argument("--passes", type=int, default=2, help="times through the corpus")
    parser.add_argument("--long", action="store_true", help="also measure 30 s recordings")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = asyncio.run(run(args))
    args.out.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    (args.out / f"{args.name}.json").write_text(text, "utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("model", "mistakes")}))


if __name__ == "__main__":
    main()
