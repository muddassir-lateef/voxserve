"""Record a scripted call on the live latency page: the picture and both voices.

    python -m bench.record_call --clips runs/caller --out runs/video/german
    python -m bench.record_call --clips runs/caller-en --language English --out runs/video/english

Needs `pip install playwright imageio-ffmpeg`, a Chromium, and the running app.
The page runs unmodified, except that its microphone is a stream this script
plays the clips into. Every sound that starts is logged with its time, and the
sound track is mixed from that log, so gaps and delays stay as they happened.
"""

import argparse
import asyncio
import base64
import bisect
import json
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from voxserve.client import read_wav

RATE = 48_000
SIZE = {"width": 1920, "height": 980}  # leaves a 100-pixel strip for subtitles in 1080p


@dataclass(frozen=True, slots=True)
class Say:
    clip: str
    interrupt_after_s: float | None = None
    """Speak this long after the agent starts, instead of waiting for it to finish."""


SCRIPT = (
    Say("1_where"),
    Say("2_number"),
    Say("4_unknown"),
    Say("6_correction", interrupt_after_s=1.2),
    Say("5_off_topic"),
    Say("7_goodbye"),
)

# Logs every sound with wall-clock times, and replaces the microphone.
INJECTED = """
(() => {
  const log = (window.__sounds = []), wall = () => performance.timeOrigin + performance.now();
  const start = AudioBufferSourceNode.prototype.start, stop = AudioBufferSourceNode.prototype.stop;
  AudioBufferSourceNode.prototype.start = function (when = 0) {
    const c = this.context, at = Math.max(when, c.currentTime);
    // One clock reading per context: a new one per sound would jitter.
    c.__zero ??= wall() - c.currentTime * 1000;
    this.__entry = {
      who: this.__caller ? "caller" : "agent", rate: this.buffer.sampleRate, seen: wall(),
      start: c.__zero + at * 1000, stop: null, drift: wall() - c.currentTime * 1000 - c.__zero,
      data: Array.from(this.buffer.getChannelData(0), (x) => Math.round(x * 32767)),
    };
    log.push(this.__entry);
    return start.call(this, when);
  };
  AudioBufferSourceNode.prototype.stop = function (...a) {
    if (this.__entry) this.__entry.stop = wall();
    return stop.apply(this, a);
  };
  const own = new AudioContext({ sampleRate: 48000 });
  const line = own.createMediaStreamDestination();
  // A live microphone is never silent. Without this the stream may not flow.
  const hum = own.createConstantSource(); hum.offset.value = 1e-6; hum.connect(line); hum.start();
  navigator.mediaDevices.getUserMedia = async () => line.stream;
  window.__say = async (b64) => {
    const bytes = Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
    const pcm = new Int16Array(bytes.buffer);
    const buffer = own.createBuffer(1, pcm.length, 16000);
    buffer.copyToChannel(Float32Array.from(pcm, (x) => x / 32768), 0);
    const s = new AudioBufferSourceNode(own, { buffer });
    s.__caller = true;
    s.connect(line);
    await new Promise((done) => { s.onended = done; s.start(); });
  };
  window.__events = [];
  const parse = JSON.parse;
  JSON.parse = (...a) => {
    const e = parse(...a);
    if (e && e.type === "event") window.__events.push({ at: wall(), ...e });
    return e;
  };
  window.__speaking = () => {
    const last = log.findLast((e) => e.who === "agent");
    if (!last || last.stop !== null) return false;
    return last.start + (1000 * last.data.length) / last.rate > wall();
  };
})();
"""


def mix(sounds: list[dict[str, Any]], began_ms: float, seconds: float) -> np.ndarray:
    """Put every sound at the time it was heard. Returns mono 48 kHz audio."""
    track = np.zeros(round(seconds * RATE), np.float32)
    for sound in sounds:
        data = np.asarray(sound["data"], np.float32) / 32768
        if sound["stop"] is not None:
            data = data[: max(0, round((sound["stop"] - sound["start"]) / 1000 * sound["rate"]))]
        if not len(data):
            continue
        size = round(len(data) * RATE / sound["rate"])
        data = np.interp(np.arange(size) * sound["rate"] / RATE, np.arange(len(data)), data)
        at = round((sound["start"] - began_ms) / 1000 * RATE)
        data = data[max(0, -at) :]
        at = max(0, at)
        data = data[: max(0, len(track) - at)]
        track[at : at + len(data)] += data.astype(np.float32)
    return np.clip(track, -1, 1)


async def play(page: Any, clips: Path) -> None:
    async def wait(condition: str, *, polling: int | str = "raf") -> None:
        find = "(name, after) => window.__events.some((e) => e.name === name && e.turn > after)"
        check = f"() => {{ const saw = {find}; return saw('error', 0) || ({condition}); }}"
        await page.wait_for_function(check, timeout=60_000, polling=polling)
        if await page.evaluate("() => window.__events.some((e) => e.name === 'error')"):
            raise RuntimeError("a turn failed")

    for line, following in zip(SCRIPT, [*SCRIPT[1:], None], strict=True):
        audio = base64.b64encode(read_wav(clips / f"{line.clip}.wav")).decode()
        turn = await page.evaluate("() => Math.max(0, ...window.__events.map((e) => e.turn))")
        await page.evaluate("(a) => window.__say(a)", audio)
        if following and following.interrupt_after_s is not None:
            await wait(f"saw('playback.start', {turn})", polling=20)
            await asyncio.sleep(following.interrupt_after_s)
        else:
            await wait(f"saw('turn.complete', {turn}) && !window.__speaking()")
            await asyncio.sleep(0.9)  # a caller thinks before answering


async def record(
    url: str,
    clips: Path,
    out: Path,
    chrome: str | None,
    language: str,
    scheme: Literal["light", "dark"],
) -> None:
    from playwright.async_api import async_playwright

    frames = out / "frames"
    frames.mkdir(parents=True)
    times: list[float] = []
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            executable_path=chrome,
            args=["--autoplay-policy=no-user-gesture-required", "--mute-audio"],
        )
        page = await browser.new_page(viewport=SIZE, color_scheme=scheme)
        await page.add_init_script(INJECTED)
        await page.goto(url)
        await page.locator("#languages label", has_text=language).click()
        cdp = await page.context.new_cdp_session(page)

        def on_frame(frame: dict[str, Any]) -> None:
            (frames / f"{len(times):06d}.jpg").write_bytes(base64.b64decode(frame["data"]))
            times.append(frame["metadata"]["timestamp"])
            acks.append(
                asyncio.ensure_future(
                    cdp.send("Page.screencastFrameAck", {"sessionId": frame["sessionId"]})
                )
            )

        acks: list[asyncio.Future[Any]] = []
        cdp.on("Page.screencastFrame", on_frame)
        await cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 92})
        began = time.time()
        await asyncio.sleep(1.5)
        await page.click("#mic")
        await page.wait_for_function(
            '() => document.querySelector("#status").textContent === "Listening"'
        )
        await asyncio.sleep(1)
        try:
            await play(page, clips)
            await asyncio.sleep(1.5)
        finally:
            ended = time.time()
            sounds = await page.evaluate("() => window.__sounds")
            events = await page.evaluate("() => window.__events")
            await page.screenshot(path=out / "last.png")
            await cdp.send("Page.stopScreencast")
            await browser.close()
            await asyncio.gather(*acks, return_exceptions=True)  # the last ones came too late

    seconds = ended - began
    log = [
        {k: v for k, v in s.items() if k != "data"} | {"samples": len(s["data"])} for s in sounds
    ]
    report = {"began": began, "seconds": seconds, "frames": times, "events": events, "sounds": log}
    (out / "log.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")
    with wave.open(str(out / "call.wav"), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((mix(sounds, began * 1000, seconds) * 32767).astype("<i2").tobytes())
    encode(out, times, began, seconds)
    drift = max(abs(s["drift"]) for s in sounds)
    print(f"{seconds:.1f} s, {len(times)} frames, audio clock drift at most {drift:.0f} ms")


FPS = 30


def frame_at(times: list[float], count: int) -> list[int]:
    """Which frame is on screen at each tick of the video: the last one taken by then.

    Picking per tick cannot drift. Giving each frame a duration does, because
    video tools round every one of them.
    """
    return [max(0, bisect.bisect_right(times, tick / FPS) - 1) for tick in range(count)]


def encode(out: Path, times: list[float], began: float, seconds: float) -> None:
    import imageio_ffmpeg

    ffmpeg = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error"]
    inputs = ["-f", "image2pipe", "-c:v", "mjpeg", "-r", str(FPS), "-i", "-"]
    inputs += ["-i", str(out / "call.wav")]
    # JPEG uses other colour coefficients than HD video. Convert, and say so in the file.
    colour = "scale=in_range=full:in_color_matrix=bt601:out_range=tv:out_color_matrix=bt709"
    tags = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709"]
    picture = ["-vf", f"{colour},format=yuv420p", "-c:v", "libx264", "-crf", "16", *tags]
    sound = ["-c:a", "aac", "-b:a", "192k", str(out / "call.mp4")]
    process = subprocess.Popen([*ffmpeg, *inputs, *picture, *sound], stdin=subprocess.PIPE)
    assert process.stdin
    for index in frame_at([t - began for t in times], round(seconds * FPS)):
        process.stdin.write((out / f"frames/{index:06d}.jpg").read_bytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError("ffmpeg failed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--clips", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chrome", help="browser to use instead of Playwright's own")
    parser.add_argument("--language", default="German")
    parser.add_argument("--scheme", choices=["light", "dark"], default="light")
    args = parser.parse_args()
    asyncio.run(record(args.url, args.clips, args.out, args.chrome, args.language, args.scheme))
