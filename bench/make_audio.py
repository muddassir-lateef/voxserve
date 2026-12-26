"""Generate the caller's side of the demo as 16 kHz WAV files, using the TTS leg.

    python -m bench.make_audio --config configs/cpu.yaml --out runs/caller
    python -m bench.make_audio --config configs/cpu.yaml --language English --out runs/caller-en

Synthetic speech keeps the inputs reproducible and free of anyone's real voice.
"""

import argparse
import asyncio
import wave
from pathlib import Path

import numpy as np

from voxserve.backends.builtin import default_registry
from voxserve.backends.types import Leg, Pcm, TtsRequest
from voxserve.config import load_config

RATE = 16_000
CALLER_VOICE = "Ryan"
GERMAN = {
    "1_where": "Guten Tag, ich möchte wissen, wo mein Paket ist.",
    "2_number": "Die Sendungsnummer lautet vier sieben eins eins.",
    "3_interrupt": "Moment, eine Frage noch. Kann es auch ein Nachbar annehmen?",
    "4_unknown": "Und wo ist die Sendung mit der Nummer acht sechs drei null?",
    "5_off_topic": "Können Sie mir sagen, wie das Wetter morgen wird?",
    "6_correction": "Entschuldigung, ich meinte vier sieben eins zwei.",
    "7_goodbye": "Vielen Dank für Ihre Hilfe. Auf Wiederhören!",
}
ENGLISH = {
    "1_where": "Hello, I would like to know where my parcel is.",
    "2_number": "The tracking number is four seven one one.",
    "3_interrupt": "Wait, one more question. Can a neighbour accept it?",
    "4_unknown": "And where is the parcel with the number eight six three zero?",
    "5_off_topic": "Can you tell me what the weather will be like tomorrow?",
    "6_correction": "Sorry, I meant four seven one two.",
    "7_goodbye": "Thank you for your help. Goodbye!",
}
UTTERANCES = {"German": GERMAN, "English": ENGLISH}


def resample(audio: Pcm, rate: int) -> Pcm:
    """Band-limited resampling to 16 kHz through the frequency domain."""
    size = round(len(audio) * RATE / rate)
    spectrum = np.fft.rfft(audio)[: size // 2 + 1]
    return (np.fft.irfft(spectrum, size) * size / len(audio)).astype(np.float32)


def save(path: Path, audio: Pcm) -> None:
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


async def generate(config: Path, out: Path, language: str) -> None:
    cfg = load_config(config)
    tts = default_registry().create(Leg.TTS, cfg.tts.model)
    tts.start()
    for name, text in UTTERANCES[language].items():
        request = TtsRequest(text, language, CALLER_VOICE)
        chunks = [chunk async for chunk in tts.infer(request)]
        audio = np.concatenate([c.audio for c in chunks])
        audio = resample(audio, chunks[0].sample_rate)
        save(out / f"{name}.wav", audio)
        print(f"{name}: {len(audio) / RATE:.1f} s", flush=True)
    tts.stop()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--language", choices=UTTERANCES, default="German")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    asyncio.run(generate(args.config, args.out, args.language))
