"""Does the LLM call the tool when it should, and answer properly? Without Ray.

    python -m bench.llm_check --config configs/gpu.yaml --repeats 5 --language English

Checks the tool call and key words only. Read the printed replies to judge the wording.
"""

import argparse
import asyncio
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench.load import percentile
from voxserve.backends.builtin import default_registry
from voxserve.backends.types import Leg, LlmRequest, ToolCall
from voxserve.config import load_config
from voxserve.demo import SCENARIOS, Scenario
from voxserve.session import assistant_message


@dataclass(frozen=True, slots=True)
class Case:
    said: str
    number: str | None
    """The parcel number it must look up, or None if it must not look anything up."""
    any_of: tuple[str, ...]
    """The spoken reply must contain one of these."""
    before: tuple[str, ...] = ()
    """What the caller said earlier in the same call."""


GERMAN = (
    Case("Guten Tag, ich möchte wissen, wo mein Paket ist.", None, ("nummer",)),
    Case("Wann kommt meine Lieferung?", None, ("nummer",)),
    Case("Die Sendungsnummer lautet 4711.", "4711", ("14",)),
    Case("Die Sendungsnummer lautet vier sieben eins eins.", "4711", ("14",)),
    Case("Ja, das ist die vier, sieben, eins, zwei.", "4712", ("morgen",)),
    Case("Wo ist Paket 4 7 1 3?", "4713", ("nachbar", "zugestellt")),
    Case("Meine Nummer ist neun neun neun neun.", "9999", ("nummer", "nicht")),
    Case("Wie wird das Wetter morgen?", None, ("sendung", "paket", "leider", "wetter")),
    Case("Können Sie mein Paket an eine andere Adresse umleiten?", None, ("kundenservice",)),
    Case("Erzählen Sie mir einen Witz.", None, ("sendung", "paket", "leider")),
    Case(
        "Entschuldigung, ich meinte vier sieben eins zwei.",
        "4712",
        ("morgen",),
        ("Die Sendungsnummer lautet 4711.", "Und wo ist die Nummer acht sechs drei null?"),
    ),
)
ENGLISH = (
    Case("Hello, I would like to know where my parcel is.", None, ("number",)),
    Case("When will my delivery arrive?", None, ("number",)),
    Case("The tracking number is 4711.", "4711", ("two",)),
    Case("The tracking number is four seven one one.", "4711", ("two",)),
    Case("Yes, it is four, seven, one, two.", "4712", ("tomorrow",)),
    Case("Where is parcel 4 7 1 3?", "4713", ("neighbour", "delivered")),
    Case("My number is nine nine nine nine.", "9999", ("number", "not")),
    Case("What will the weather be like tomorrow?", None, ("parcel", "sorry", "weather")),
    Case("Can you redirect my parcel to another address?", None, ("customer service",)),
    Case("Tell me a joke.", None, ("parcel", "sorry")),
    Case(
        "Sorry, I meant four seven one two.",
        "4712",
        ("tomorrow",),
        ("The tracking number is 4711.", "And where is number eight six three zero?"),
    ),
)
CASES = {"German": GERMAN, "English": ENGLISH}


async def reply(backend: Any, scenario: Scenario, *said: str) -> tuple[str, list[ToolCall], float]:
    """Hold a call, with the history the app would keep, and return the last reply."""
    messages: list[Mapping[str, Any]] = [{"role": "system", "content": scenario.system_prompt}]
    text, made, first_ms = "", list[ToolCall](), 0.0
    for utterance in said:
        messages.append({"role": "user", "content": utterance})
        text, made, first_ms = await answer(backend, scenario, messages)
        messages.append({"role": "assistant", "content": text})
    return text, made, first_ms


async def answer(
    backend: Any, scenario: Scenario, messages: list[Mapping[str, Any]]
) -> tuple[str, list[ToolCall], float]:
    """One turn. Adds any lookup and its result to `messages`."""
    began, first_ms, text, made = time.perf_counter(), 0.0, "", list[ToolCall]()
    for tools in (scenario.schemas, ()):
        part, calls = "", list[ToolCall]()
        async for chunk in backend.infer(LlmRequest(tuple(messages), tools)):
            first_ms = first_ms or (time.perf_counter() - began) * 1000
            part += chunk.text
            if chunk.tool_call:
                calls.append(chunk.tool_call)
        text, made = f"{text} {part}".strip(), made + calls
        if not calls:
            break
        messages.append(assistant_message(part, calls))
        for c in calls:
            result = await scenario.tools[c.name](c.arguments)
            messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
    return text, made, first_ms


def passed(case: Case, text: str, calls: Sequence[ToolCall]) -> bool:
    asked = {"".join(filter(str.isdigit, str(c.arguments.get("tracking_number")))) for c in calls}
    looked_up = asked == ({case.number} if case.number else set())
    return looked_up and any(word in text.lower() for word in case.any_of)


async def run(args: argparse.Namespace) -> None:
    model = load_config(args.config).llm.model
    backend = default_registry().create(Leg.LLM, model)
    backend.start()
    print(json.dumps(model.model_dump(mode="json")))
    good, first = 0, list[float]()
    scenario, cases = SCENARIOS[args.language], CASES[args.language]
    for case in cases:
        answers = [
            await reply(backend, scenario, *case.before, case.said) for _ in range(args.repeats)
        ]
        ok = [passed(case, text, calls) for text, calls, _ in answers]
        good += sum(ok)
        first += [ms for _, _, ms in answers]
        print(f"{sum(ok)}/{len(ok)} {case.said}")
        for text, calls, _ in {a[0]: a for a in answers}.values():
            print("     ", [dict(c.arguments) for c in calls], text)
    total = len(cases) * args.repeats
    print(
        json.dumps(
            {
                "passed": good,
                "of": total,
                "first_output_ms": {f"p{p}": round(percentile(first, p)) for p in (50, 95)},
            }
        )
    )
    backend.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--language", choices=CASES, default="German")
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
