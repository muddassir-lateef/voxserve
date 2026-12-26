"""The scenario must work the same way in every language."""

import asyncio
import json

import pytest

from bench.llm_check import CASES
from bench.make_audio import UTTERANCES
from voxserve.demo import SCENARIOS
from voxserve.sentences import SentenceSplitter


@pytest.mark.parametrize("language", SCENARIOS)
def test_lookup(language: str) -> None:
    lookup = SCENARIOS[language].tools["lookup_parcel"]

    def ask(number: str) -> dict[str, str]:
        async def call() -> str:
            return await lookup({"tracking_number": number})

        result: dict[str, str] = json.loads(asyncio.run(call()))
        return result

    assert ask("4 711") == ask("4711")
    assert "status" in ask("4711")
    assert "status" not in ask("8630")
    assert "8630" in " ".join(ask("8630").values())


def test_every_language_is_complete() -> None:
    assert set(CASES) == set(UTTERANCES) == set(SCENARIOS)
    assert len({tuple(clips) for clips in UTTERANCES.values()}) == 1
    for language in SCENARIOS:
        SentenceSplitter(language)
