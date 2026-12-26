"""Speak `corpus_de.txt` with the TTS leg, as test audio with known transcripts.

    python -m bench.make_corpus --config configs/gpu.yaml --out runs/corpus

Synthetic speech is clearer than a telephone call, so error rates measured on it
compare backends. They do not predict accuracy on real callers.
"""

import argparse
import asyncio
import json
from pathlib import Path

import numpy as np

from bench.make_audio import RATE, resample, save
from voxserve.backends.builtin import default_registry
from voxserve.backends.types import Leg, TtsRequest
from voxserve.config import load_config

VOICES = ("Ryan", "Vivian", "Serena", "Aiden")
TEXT = Path(__file__).with_name("corpus_de.txt")


async def generate(config: Path, out: Path) -> None:
    tts = default_registry().create(Leg.TTS, load_config(config).tts.model)
    tts.start()
    clips, seconds = [], 0.0
    for i, text in enumerate(TEXT.read_text("utf-8").splitlines()):
        voice = VOICES[i % len(VOICES)]
        chunks = [chunk async for chunk in tts.infer(TtsRequest(text, "German", voice))]
        audio = resample(np.concatenate([c.audio for c in chunks]), chunks[0].sample_rate)
        name = f"{i:03}.wav"
        save(out / name, audio)
        seconds += len(audio) / RATE
        clips.append({"file": name, "text": text, "voice": voice})
    (out / "corpus.json").write_text(json.dumps(clips, ensure_ascii=False, indent=1), "utf-8")
    print(f"{len(clips)} sentences, {seconds:.0f} s of speech")
    tts.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(generate(args.config, args.out))
