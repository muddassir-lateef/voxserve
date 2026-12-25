"""Call the agent with recorded audio: `python -m voxserve.client --source file a.wav b.wav`.

Each file is one utterance, sent at the speed it would be spoken. Benchmarks use
this instead of a microphone because it is reproducible.
"""

import argparse
import asyncio
import json
import wave
from collections.abc import Sequence
from pathlib import Path
from typing import Any

RATE_IN, RATE_OUT = 16_000, 24_000
FRAME_S = 0.032
FRAME_BYTES = int(RATE_IN * FRAME_S) * 2


def read_wav(path: Path) -> bytes:
    with wave.open(str(path), "rb") as f:
        shape = (f.getframerate(), f.getnchannels(), f.getsampwidth())
        if shape != (RATE_IN, 1, 2):
            raise ValueError(f"{path}: expected 16 kHz mono 16-bit, got {shape}")
        return f.readframes(f.getnframes())


def write_wav(path: Path, pcm: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE_OUT)
        f.writeframes(pcm)


async def call(
    url: str, utterances: Sequence[bytes], *, interrupt_after_s: float | None, timeout_s: float
) -> tuple[list[dict[str, Any]], bytes]:
    """Speak each utterance after the previous reply. Returns events and reply audio.

    With `interrupt_after_s`, each later utterance starts that long after the
    reply to the previous one begins, which is a barge-in.
    """
    import websockets

    events: list[dict[str, Any]] = []
    audio = bytearray()
    reached: asyncio.Queue[str] = asyncio.Queue()

    async with websockets.connect(url, max_size=None) as socket:

        async def receive() -> None:
            async for message in socket:
                if isinstance(message, bytes):
                    audio.extend(message)
                    continue
                event = json.loads(message)
                if event["type"] == "event":
                    events.append(event)
                    print(json.dumps(event, ensure_ascii=False), flush=True)
                    reached.put_nowait(event["name"])

        async def wait_for(*names: str) -> None:
            async with asyncio.timeout(timeout_s):
                while (name := await reached.get()) not in names:
                    if name == "error":
                        raise RuntimeError(f"turn failed: {events[-1]['details']}")

        async def speak(pcm: bytes) -> None:
            # One second of silence lets the server find the end of the speech.
            pcm += bytes(RATE_IN * 2)
            clock = asyncio.get_running_loop()
            began = clock.time()
            for n, at in enumerate(range(0, len(pcm), FRAME_BYTES)):
                await asyncio.sleep(max(0.0, began + n * FRAME_S - clock.time()))
                await socket.send(pcm[at : at + FRAME_BYTES])

        receiver = asyncio.create_task(receive())
        try:
            for i, utterance in enumerate(utterances):
                last = i == len(utterances) - 1
                await speak(utterance)
                if interrupt_after_s is None or last:
                    await wait_for("turn.complete")
                else:
                    await wait_for("playback.start")
                    await asyncio.sleep(interrupt_after_s)
        finally:
            receiver.cancel()
    return events, bytes(audio)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["file"], default="file")
    parser.add_argument("--url", default="ws://localhost:8000/call")
    parser.add_argument("--interrupt-after", type=float, metavar="SECONDS")
    parser.add_argument("--timeout", type=float, default=300, help="seconds per reply")
    parser.add_argument("--out", type=Path, default=Path("runs/reply.wav"))
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    _, audio = asyncio.run(
        call(
            args.url,
            [read_wav(f) for f in args.files],
            interrupt_after_s=args.interrupt_after,
            timeout_s=args.timeout,
        )
    )
    write_wav(args.out, audio)
    print(f"wrote {args.out} ({len(audio) / 2 / RATE_OUT:.1f} s)")


if __name__ == "__main__":
    main()
