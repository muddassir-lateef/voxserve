from pathlib import Path

from voxserve.config import load_config

CPU = load_config(Path(__file__).parent.parent / "configs" / "cpu.yaml")
VAD = CPU.vad
