"""The demo scenario, in each language: a caller asks a parcel service where their parcel is."""

import asyncio
import json
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

type Tool = Callable[[Mapping[str, Any]], Awaitable[str]]


@dataclass(frozen=True, slots=True)
class Scenario:
    system_prompt: str
    schemas: tuple[Mapping[str, Any], ...]
    tools: Mapping[str, Tool]


# Invented data. English times are written the way they should be spoken.
_PARCELS = {
    "German": {
        "4711": {"status": "in Zustellung", "lieferung": "heute zwischen 14 und 16 Uhr"},
        "4712": {"status": "im Paketzentrum", "lieferung": "morgen"},
        "4713": {"status": "zugestellt", "lieferung": "gestern, beim Nachbarn abgegeben"},
    },
    "English": {
        "4711": {"status": "out for delivery", "delivery": "today, between two and four o'clock"},
        "4712": {"status": "at the parcel centre", "delivery": "tomorrow"},
        "4713": {"status": "delivered", "delivery": "yesterday, left with a neighbour"},
    },
}
_NOT_FOUND = {
    "German": ("fehler", "Keine Sendung mit der Nummer {} gefunden"),
    "English": ("error", "No parcel found with the number {}"),
}


def _lookup(language: str) -> Tool:
    async def lookup_parcel(arguments: Mapping[str, Any]) -> str:
        await asyncio.sleep(0.05)  # stands in for a real lookup
        number = "".join(c for c in str(arguments.get("tracking_number", "")) if c.isdigit())
        key, message = _NOT_FOUND[language]
        result = _PARCELS[language].get(number) or {key: message.format(number or "(empty)")}
        return json.dumps(result, ensure_ascii=False)

    return lookup_parcel


def _scenario(language: str, system_prompt: str, description: str, number: str) -> Scenario:
    parameters = {
        "type": "object",
        "properties": {"tracking_number": {"type": "string", "description": number}},
        "required": ["tracking_number"],
    }
    function = {"name": "lookup_parcel", "description": description, "parameters": parameters}
    return Scenario(
        system_prompt=system_prompt,
        schemas=({"type": "function", "function": function},),
        tools={"lookup_parcel": _lookup(language)},
    )


SCENARIOS: Mapping[str, Scenario] = {
    "German": _scenario(
        "German",
        "Du bist die freundliche Telefonassistentin eines Paketdienstes und hilfst nur bei "
        "Fragen zu Sendungen. Deine Antworten werden vorgelesen: höchstens zwei kurze Sätze, "
        "keine Aufzählungen, keine Sonderzeichen. Fehlt die Sendungsnummer, frage danach. "
        "Nennt der Anrufer eine Nummer, auch in Worten, rufe sofort lookup_parcel auf, ohne vorher "
        "etwas zu sagen. Kündige den Abruf nie nur an. Nenne ausschließlich, was lookup_parcel "
        "geliefert hat, und erfinde nie einen Status. Du kannst nur den Status "
        "nennen, also biete nichts anderes an; bei weiteren Wünschen verweise an den "
        "Kundenservice. Wird die Sendung nicht "
        "gefunden, bitte darum, die Nummer zu prüfen. Passt ein Anliegen nicht zu Sendungen, "
        "sage das höflich.",
        "Ruft den Status einer Sendung ab.",
        "Sendungsnummer, nur Ziffern",
    ),
    "English": _scenario(
        "English",
        "You are the friendly telephone assistant of a parcel service and you only help with "
        "questions about parcels. Your answers are read aloud: at most two short sentences, "
        "no lists, no special characters. If the tracking number is missing, ask for it. "
        "When the caller gives a number, even in words, call lookup_parcel at once without "
        "saying anything first. Never just announce the lookup. Say only what lookup_parcel "
        "returned, and never invent a status. You can only give the status, so do not offer "
        "anything else; for any other wish, refer the caller to customer service. If the parcel "
        "is not found, ask the caller to check the number. If a request has nothing to do with "
        "parcels, say so politely.",
        "Looks up the status of a parcel.",
        "Tracking number, digits only",
    ),
}
"""By the language names that the ASR and TTS models use."""
