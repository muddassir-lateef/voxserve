"""Checks for the repository rules in CLAUDE.md that a machine can verify."""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
AUDIO_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg", ".opus", ".m4a"}
SYNTHETIC_AUDIO_DIR = "tests/fixtures/synthetic/"


def committable_files() -> list[str]:
    """Files that are tracked, or would be by `git add .`."""
    out = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return out.stdout.splitlines()


def test_private_files_are_not_committable() -> None:
    for name in committable_files():
        base = Path(name).name
        assert not base.endswith("PROJECT_BRIEF.md"), name
        assert base == ".env.example" or not base.startswith(".env"), name


def test_only_synthetic_audio_is_committable() -> None:
    audio = [f for f in committable_files() if Path(f).suffix.lower() in AUDIO_SUFFIXES]
    assert [f for f in audio if not f.startswith(SYNTHETIC_AUDIO_DIR)] == []


def test_license_is_unmodified_mit() -> None:
    # Extra text makes GitHub report the licence as "Other".
    text = (ROOT / "LICENSE").read_text(encoding="utf-8")
    assert text.startswith("MIT License\n\nCopyright (c) ")
    assert text.endswith("OTHER DEALINGS IN THE\nSOFTWARE.\n")
    assert len(text.splitlines()) == 21
