"""Helpers shared by the ONNX Runtime backends."""

from pathlib import Path
from typing import Any

from voxserve.config import ModelConfig


def download(cfg: ModelConfig, patterns: list[str]) -> Path:
    """Fetch the pinned revision into the shared HuggingFace cache."""
    from huggingface_hub import snapshot_download

    path = snapshot_download(cfg.model_id, revision=cfg.revision, allow_patterns=patterns)
    return Path(path)


def open_session(path: Path | str, providers: list[str], threads: int, spin: bool = True) -> Any:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    # Always explicit: the default pins threads to cores a container may not own.
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    if not spin:
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    created = ort.InferenceSession(str(path), opts, providers=providers)
    # ONNX Runtime silently drops providers it cannot load. We do not.
    if created.get_providers()[0] != providers[0]:
        raise RuntimeError(f"requested {providers[0]}, got {created.get_providers()[0]}")
    return created
