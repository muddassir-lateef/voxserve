"""NVIDIA MPS: caps how much of a shared card each model may use at once.

Without it, programs on one card take turns and none can be given priority. With it,
they run at the same time, and each can be limited to a percentage of the card's compute.
"""

import subprocess

CONTROL = "nvidia-cuda-mps-control"


def environment(percent: int | None) -> dict[str, str]:
    """What a process needs in its environment before it first touches the card."""
    return {} if percent is None else {"CUDA_MPS_ACTIVE_THREAD_PERCENTAGE": str(percent)}


def require_daemon() -> None:
    """Without the daemon a cap is ignored without a word, so refuse to start."""
    try:
        subprocess.run(
            [CONTROL],
            input="get_default_active_thread_percentage\n",
            text=True,
            capture_output=True,
            check=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError) as error:
        raise SystemExit(
            f"gpu_percent needs NVIDIA MPS, and its daemon does not answer: {error}. "
            f"Start it with `{CONTROL} -d`."
        ) from error
