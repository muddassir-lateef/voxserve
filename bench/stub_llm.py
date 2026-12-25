"""A stand-in for the hosted LLM, with fixed delays and scripted German replies.

    python -m bench.stub_llm --port 9000

It speaks enough of the OpenAI streaming protocol for the `openai_compatible`
backend. Load tests and CI use it because a hosted endpoint adds rate limits,
cost and network noise. Numbers measured with it say nothing about a real LLM
and must be labelled as stubbed.
"""

import argparse
import json
import re
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

DIGITS = {
    word: str(value)
    for value, word in enumerate(
        ("null", "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun")
    )
}


def tracking_number(text: str) -> str:
    words = re.findall(r"\w+", text.lower())
    return "".join(w if w.isdigit() else DIGITS.get(w, "") for w in words)


def reply(messages: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
    """Ask for the number, look it up, then report. Yields message deltas."""
    last = messages[-1]
    number = tracking_number(last.get("content") or "") if last["role"] == "user" else ""
    if number:
        function = {"name": "lookup_parcel", "arguments": json.dumps({"tracking_number": number})}
        yield {"tool_calls": [{"index": 0, "id": "stub", "function": function}]}
        return
    if last["role"] == "tool":
        parcel = json.loads(last["content"])
        if "fehler" in parcel:
            text = "Diese Sendung finde ich leider nicht. Bitte prüfen Sie die Nummer."
        else:
            text = f"Ihre Sendung ist {parcel['status']}. Sie kommt {parcel['lieferung']}."
    else:
        text = "Gerne. Wie lautet Ihre Sendungsnummer?"
    for word in re.findall(r"\S+\s*", text):
        yield {"content": word}


class StubServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 256

    def __init__(self, address: tuple[str, int], first_token_s: float, token_s: float) -> None:
        super().__init__(address, _Handler)
        self.first_token_s = first_token_s
        self.token_s = token_s


class _Handler(BaseHTTPRequestHandler):
    server: StubServer

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            time.sleep(self.server.first_token_s)
            for delta in reply(body["messages"]):
                self._send({"delta": delta})
                time.sleep(self.server.token_s)
            self._send({"delta": {}, "finish_reason": "stop"})
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass  # the caller interrupted and closed the connection

    def _send(self, choice: dict[str, Any]) -> None:
        self.wfile.write(b"data: " + json.dumps({"choices": [choice]}).encode() + b"\n\n")
        self.wfile.flush()

    def log_message(self, format: str, *args: Any) -> None:
        """Stay quiet."""


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9000)
    parser.add_argument("--first-token-ms", type=float, default=300)
    parser.add_argument("--token-ms", type=float, default=20)
    args = parser.parse_args()
    StubServer(
        (args.host, args.port), args.first_token_ms / 1000, args.token_ms / 1000
    ).serve_forever()
