"""Keep models that share one GPU from getting in each other's way."""

import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def one_load_at_a_time(device: str = "cuda") -> Iterator[None]:
    """Let only one replica on this machine load a GPU model at once.

    vLLM sizes its cache by watching how much memory of the whole card is in
    use. If another model loads during that, the size comes out wrong.
    """
    if device == "cpu":
        yield
        return
    if sys.platform == "win32":
        raise RuntimeError("GPU backends need Linux")
    import fcntl

    with (Path(tempfile.gettempdir()) / "voxserve-gpu.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # released when the file closes, even in a crash
        yield
