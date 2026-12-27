"""Hold many calls at once and measure how long callers wait.

    python -m bench.load --hardware "..." runs/caller/1_where.wav runs/caller/2_number.wav

Each caller speaks the recordings in order at normal speed, waiting for every
reply. One discarded call warms the system up first. The running app reports
its own config, which is saved with the results.

A turn that never got an answer counts as slower than every answered one.
Leaving it out would make an overloaded system look fast.
"""

import argparse
import asyncio
import csv
import json
import math
import platform
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from operator import itemgetter
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from voxserve.client import RATE_OUT, call, read_wav

TARGET_MS = 800
AUDIBLE_MS = 100
"""Shorter gaps than this are counted as natural."""
STAGES = ("asr_ms", "llm_ms", "tts_ms", "first_audio_ms")
"""Recognition; LLM to its first sentence; synthesis to first audio; their sum."""


@dataclass(frozen=True, slots=True)
class Turn:
    calls: int
    call: int
    turn: int
    outcome: str
    asr_ms: float = math.inf
    llm_ms: float = math.inf
    tts_ms: float = math.inf
    first_audio_ms: float = math.inf
    silence_ms: float = 0
    """Total silence inside the reply, because speech arrived late."""
    call_began_s: float = 0
    """Since the level started. Shows what changed when a replica was added."""


class Playback:
    """Plays a call's audio on paper, to find where the caller would hear nothing."""

    def __init__(self) -> None:
        self.silence_ms: dict[int, float] = {}
        self._turn = 0
        self._until: float | None = None

    def event(self, event: dict[str, Any]) -> None:
        if event["name"] == "vad.speech_end":
            self._turn, self._until = event["turn"], None

    def audio(self, pcm: bytes, now: float) -> None:
        if self._until is not None and now > self._until:
            late_ms = (now - self._until) * 1000
            self.silence_ms[self._turn] = self.silence_ms.get(self._turn, 0) + late_ms
        self._until = max(now, self._until or now) + len(pcm) / 2 / RATE_OUT


def percentile(values: Sequence[float], p: float) -> float:
    """Nearest rank, so the result is always a value that was measured."""
    return sorted(values)[max(0, math.ceil(p / 100 * len(values)) - 1)]


def turns_of(
    events: Sequence[dict[str, Any]],
    calls: int,
    call: int,
    expected: int,
    failure: str | None,
    silence_ms: Mapping[int, float] | None = None,
) -> list[Turn]:
    """One row per utterance, including those that were never answered."""
    marks: dict[int, dict[str, float]] = {}
    for event in events:
        # `reply` repeats per sentence. The first one is what synthesis waits for.
        marks.setdefault(event["turn"], {}).setdefault(event["name"], event["ms"])
    # A resumed turn is the same utterance, continued in the next turn.
    kept = [
        (turn, m) for turn, m in marks.items() if "vad.speech_end" in m and "turn.resumed" not in m
    ]
    rows = []
    for number in range(1, expected + 1):
        turn, seen = kept[number - 1] if number <= len(kept) else (0, {})
        if "playback.start" in seen:
            asr, sentence, audio = seen["asr.final"], seen["reply"], seen["playback.start"]
            outcome = "complete" if "turn.complete" in seen else failure or "incomplete"
            stages = (asr, sentence - asr, audio - sentence, audio)
            silence = (silence_ms or {}).get(turn, 0)
            rows.append(Turn(calls, call, number, outcome, *stages, silence))
        else:
            rows.append(Turn(calls, call, number, failure or "unanswered"))
    return rows


def summarise(turns: Sequence[Turn]) -> dict[str, Any]:
    """Percentiles per stage. `None` means that many turns went unanswered."""
    summary: dict[str, Any] = {
        "turns": len(turns),
        "answered": sum(math.isfinite(t.first_audio_ms) for t in turns),
        "outcomes": dict(Counter(t.outcome for t in turns)),
        "replies_with_silence": sum(t.silence_ms > AUDIBLE_MS for t in turns),
        "silence_ms_p95": round(percentile([t.silence_ms for t in turns], 95), 1),
    }
    for stage in STAGES:
        values = [getattr(t, stage) for t in turns]
        summary[stage] = {
            f"p{p}": round(v, 1) if math.isfinite(v := percentile(values, p)) else None
            for p in (50, 95, 99)
        }
    return summary


def first_over_target(levels: Sequence[dict[str, Any]]) -> int | None:
    """The lowest tested level whose p95 time to first audio misses the target."""
    for level in levels:
        p95 = level["first_audio_ms"]["p95"]
        if p95 is None or p95 > TARGET_MS:
            return int(level["calls"])
    return None


def fresh(pcm: bytes) -> bytes:
    """The same recording with inaudible noise, so no two are identical.

    vLLM caches audio it has seen. Real callers never repeat themselves exactly, so
    replaying a file would measure the cache.
    """
    samples = np.frombuffer(pcm, "<i2").astype(np.int32)
    noise = np.random.default_rng().integers(-1, 2, len(samples))
    return np.clip(samples + noise, -32768, 32767).astype("<i2").tobytes()


async def one_call(
    url: str,
    audio: Sequence[bytes],
    calls: int,
    number: int,
    delay_s: float,
    timeout_s: float,
    replying: set[int] | None = None,
) -> list[Turn]:
    """`replying` holds the calls that are owed a reply, for `watch_gpu`."""
    replying = set() if replying is None else replying
    await asyncio.sleep(delay_s)
    events: list[dict[str, Any]] = []
    failure = None
    playback = Playback()

    def on_event(event: dict[str, Any]) -> None:
        events.append(event)
        playback.event(event)
        if event["name"] == "vad.speech_end":
            replying.add(number)
        elif event["name"] in ("turn.complete", "turn.resumed"):
            replying.discard(number)

    try:
        await call(
            url,
            [fresh(pcm) for pcm in audio],
            interrupt_after_s=None,
            timeout_s=timeout_s,
            on_event=on_event,
            on_audio=lambda pcm: playback.audio(pcm, time.perf_counter()),
        )
    except Exception as exc:  # a failed call is a result, not a reason to stop
        failure = type(exc).__name__
    finally:
        replying.discard(number)
    return turns_of(events, calls, number, len(audio), failure, playback.silence_ms)


async def get(host: str, path: str) -> Any:
    # Generous, because an overloaded app also answers this slowly.
    async with httpx.AsyncClient(timeout=60) as http:
        response = await http.get(f"http://{host}/{path}")
        response.raise_for_status()
        return response.json()


async def watch_replicas(host: str, peak: dict[str, int], changes: list[dict[str, Any]]) -> None:
    """Keep the most running replicas seen per deployment, and when the number changed."""
    began, last = time.perf_counter(), dict[str, int]()
    while True:
        for name, running in (await get(host, "replicas")).items():
            peak[name] = max(peak.get(name, 0), running)
            if last.setdefault(name, running) != running:
                at = round(time.perf_counter() - began, 1)
                changes.append({"at_s": at, "deployment": name, "running": running})
                last[name] = running
        await asyncio.sleep(2)


type GpuSample = tuple[list[int], list[int], bool]


async def watch_gpu(samples: list[GpuSample], replying: set[int]) -> None:
    """Twice a second, per card: utilisation in percent and memory in MiB. Then whether a
    reply was due."""
    query = "--query-gpu=utilization.gpu,memory.used"
    while True:
        process = await asyncio.create_subprocess_exec(
            "nvidia-smi", query, "--format=csv,noheader,nounits", stdout=asyncio.subprocess.PIPE
        )
        out, _ = await process.communicate()
        cards = [[int(n) for n in line.split(",")] for line in out.decode().splitlines()]
        samples.append(([c[0] for c in cards], [c[1] for c in cards], bool(replying)))
        await asyncio.sleep(0.5)


def gpu_summary(samples: Sequence[GpuSample]) -> dict[str, Any]:
    """The busiest card at each moment. With several cards, also each one."""

    def of(pick: Callable[[list[int]], int]) -> dict[str, Any]:
        return {
            "utilisation_percent_p50": percentile([pick(use) for use, _, _ in samples], 50),
            "utilisation_percent_p50_while_replying": percentile(
                [pick(use) for use, _, due in samples if due] or [0], 50
            ),
            "peak_memory_mib": max(pick(memory) for _, memory, _ in samples),
        }

    count = len(samples[0][0])
    return of(max) | ({"cards": [of(itemgetter(i)) for i in range(count)]} if count > 1 else {})


async def sweep(args: argparse.Namespace, out: Path) -> None:
    audio = [read_wav(path) for path in args.files]
    config = (await get(args.host, "settings"))["config"]
    print("replicas:", await get(args.host, "replicas"), flush=True)
    # Recorded as it ran: the option overrides the default language in the config.
    language = args.language or config["session"]["language"]
    config["session"]["language"] = language
    url = f"ws://{args.host}/call?language={language}"

    warm = await one_call(url, audio, 0, 0, 0, args.timeout)
    if any(t.outcome != "complete" for t in warm):
        raise SystemExit(f"the warm-up call failed: {[t.outcome for t in warm]}")
    print(f"warmed up with one call; LLM: {config['llm']['model']['model_id']}", flush=True)

    results: dict[str, Any] = {
        "hardware": args.hardware,
        "machine": platform.platform(),
        "warm_up": "one full call, discarded",
        "target_ms": TARGET_MS,
        "turn_timeout_s": args.timeout,
        "ramp_s": args.ramp,
        "audio": "every call has its own inaudible noise, so vLLM cannot reuse cached audio",
        "recordings": [path.name for path in args.files],
        "config": config,
        "levels": [],
    }
    with (out / "turns.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, [field.name for field in fields(Turn)])
        writer.writeheader()
        for calls in args.levels:
            peak: dict[str, int] = {}
            gpu: list[GpuSample] = []
            replying: set[int] = set()
            began = time.perf_counter()
            changes: list[dict[str, Any]] = []
            watchers = [asyncio.create_task(watch_replicas(args.host, peak, changes))]
            if args.gpu:
                watchers.append(asyncio.create_task(watch_gpu(gpu, replying)))
            turns: list[Turn] = []
            rounds = max(args.rounds, math.ceil(args.min_turns / (calls * len(audio))))
            for _ in range(rounds):
                # Spread the starts out: real callers do not all speak in step.
                since = time.perf_counter() - began
                starts = [args.ramp * i / calls for i in range(calls)]
                rows = await asyncio.gather(
                    *(
                        one_call(url, audio, calls, i, start, args.timeout, replying)
                        for i, start in enumerate(starts)
                    )
                )
                turns.extend(
                    replace(turn, call_began_s=round(since + start, 1))
                    for start, row in zip(starts, rows, strict=True)
                    for turn in row
                )
            for watcher in watchers:
                if watcher.done():
                    watcher.result()  # raises: these numbers are part of the result
                watcher.cancel()
            level = {
                "calls": calls,
                "rounds": rounds,
                "seconds": round(time.perf_counter() - began, 1),
                "peak_replicas": peak,
                "replica_changes": changes,
                "gpu": gpu_summary(gpu) if gpu else None,
                **summarise(turns),
            }
            results["levels"].append(level)
            results["first_level_over_target"] = first_over_target(results["levels"])
            writer.writerows(asdict(turn) for turn in turns)
            f.flush()
            # Written after every level, so a later crash loses nothing.
            (out / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print(json.dumps(level), flush=True)
            await asyncio.sleep(2)
    print(f"wrote {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--levels", default="1,5,10,20,50,100", help="concurrent calls")
    parser.add_argument("--rounds", type=int, default=1, help="calls per caller at each level")
    parser.add_argument("--min-turns", type=int, default=0, help="add rounds to reach this many")
    parser.add_argument("--ramp", type=float, default=5, help="seconds to spread the starts over")
    parser.add_argument("--timeout", type=float, default=60, help="seconds per reply")
    parser.add_argument("--hardware", required=True, help="recorded with the results")
    parser.add_argument("--gpu", action="store_true", help="record nvidia-smi; run on the GPU box")
    parser.add_argument("--host", default="localhost:8000")
    parser.add_argument("--language", help="of the call; the default is in the app's config")
    parser.add_argument("--out", type=Path, default=Path("runs/load"))
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    args.levels = [int(level) for level in args.levels.split(",")]
    out = args.out / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    asyncio.run(sweep(args, out))


if __name__ == "__main__":
    main()
