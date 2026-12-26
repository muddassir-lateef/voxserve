"""The demo scenario: a caller asks a parcel service where their parcel is."""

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


# Invented data.
_PARCELS = {
    "4711": {"status": "in Zustellung", "lieferung": "heute zwischen 14 und 16 Uhr"},
    "4712": {"status": "im Paketzentrum", "lieferung": "morgen"},
    "4713": {"status": "zugestellt", "lieferung": "gestern, beim Nachbarn abgegeben"},
}


async def lookup_parcel(arguments: Mapping[str, Any]) -> str:
    await asyncio.sleep(0.05)  # stands in for a real lookup
    number = "".join(c for c in str(arguments.get("tracking_number", "")) if c.isdigit())
    parcel = _PARCELS.get(number)
    result = parcel or {"fehler": f"Keine Sendung mit der Nummer {number or '(leer)'} gefunden"}
    return json.dumps(result, ensure_ascii=False)


PARCEL_STATUS = Scenario(
    system_prompt=(
        "Du bist die freundliche Telefonassistentin eines Paketdienstes und hilfst nur bei "
        "Fragen zu Sendungen. Deine Antworten werden vorgelesen: höchstens zwei kurze Sätze, "
        "keine Aufzählungen, keine Sonderzeichen. Fehlt die Sendungsnummer, frage danach. "
        "Nennt der Anrufer eine Nummer, auch in Worten, rufe sofort lookup_parcel auf, ohne vorher "
        "etwas zu sagen. Kündige den Abruf nie nur an. Nenne ausschließlich, was lookup_parcel "
        "geliefert hat, und erfinde nie einen Status. Du kannst nur den Status "
        "nennen, also biete nichts anderes an; bei weiteren Wünschen verweise an den "
        "Kundenservice. Wird die Sendung nicht "
        "gefunden, bitte darum, die Nummer zu prüfen. Passt ein Anliegen nicht zu Sendungen, "
        "sage das höflich."
    ),
    schemas=(
        {
            "type": "function",
            "function": {
                "name": "lookup_parcel",
                "description": "Ruft den Status einer Sendung ab.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "tracking_number": {
                            "type": "string",
                            "description": "Sendungsnummer, nur Ziffern",
                        }
                    },
                    "required": ["tracking_number"],
                },
            },
        },
    ),
    tools={"lookup_parcel": lookup_parcel},
)
