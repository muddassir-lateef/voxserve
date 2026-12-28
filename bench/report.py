"""Write the README's tables and charts from `bench/results`.

    python -m bench.report

Needs no GPU and no plotting library. Replaces what is between the
`<!-- results:NAME -->` and `<!-- /results -->` markers in the README.
"""

import argparse
import csv
import json
import math
import re
from collections.abc import Callable, Sequence
from html import escape
from pathlib import Path
from typing import Any

from bench.load import AUDIBLE_MS, TARGET_MS, percentile
from voxserve.backends._codec import Chunking

STAGES = (
    ("asr_ms", "Speech recognition", "#f04e16"),
    ("llm_ms", "LLM, first sentence", "#12151a"),
    ("tts_ms", "Speech synthesis", "#2440e6"),
)
QUESTIONS = {1: "Greeting and question", 2: "Parcel number, with lookup"}
RUNTIMES = {
    "vllm-gpu": "`vllm`, GPU",
    "transformers-gpu": "`transformers`, GPU",
    "transformers-cpu": "`transformers`, CPU",
    "onnx-cpu": "`onnx` fp32, CPU",
    "onnx-int8-cpu": "`onnx` int8, CPU",
}
INK, SOFT, GRID, SURFACE = "#191919", "#666666", "#e4e4e4", "#ffffff"
WIDTH = 760

type Turns = list[dict[str, float]]


def ms(value: float | None) -> str:
    return "no answer" if value is None or math.isinf(value) else f"{value:,.0f} ms"


def seconds(value_ms: float) -> str:
    return f"{value_ms / 1000:.2g} s" if value_ms < 10_000 else f"{value_ms / 1000:.0f} s"


def table(head: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def turn_at(turns: Turns, p: float) -> dict[str, float]:
    """The turn at this percentile of time to first audio, so its stages add up."""
    wait = percentile([t["first_audio_ms"] for t in turns], p)
    return next(t for t in turns if t["first_audio_ms"] == wait)


def text(x: float, y: float, content: str, *, anchor: str = "start", **style: str) -> str:
    look = {"fill": SOFT, "font-size": "13"} | {k.replace("_", "-"): v for k, v in style.items()}
    attributes = " ".join(f'{k}="{v}"' for k, v in look.items())
    place = f'x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"'
    return f"<text {place} {attributes}>{escape(content)}</text>"


def svg(height: int, title: str, subtitle: str, body: Sequence[str]) -> str:
    font = "font-family=\"system-ui, 'Segoe UI', Helvetica, Arial, sans-serif\""
    return "\n".join(
        [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" '
            f'role="img" aria-label="{escape(title)}" {font}>',
            f'<rect width="{WIDTH}" height="{height}" fill="{SURFACE}"/>',
            text(24, 32, title, fill=INK, font_size="17", font_weight="600"),
            text(24, 53, subtitle),
            *body,
            "</svg>\n",
        ]
    )


def budget_chart(turns: Turns) -> str:
    """Where the time goes for the typical and the slow turn of each question."""
    bars = [
        (question, f"p{p}", turn_at([t for t in turns if t["turn"] == number], p))
        for number, question in QUESTIONS.items()
        for p in (50, 95)
    ]
    left, right, top, row = 130, WIDTH - 80, 104, 44
    most = max([TARGET_MS, *(t["first_audio_ms"] for _, _, t in bars)])
    step = next(s for s in (200, 250, 500, 1000, 2000, 5000) if most / s <= 7)
    scale = (right - left) / most
    height = top + 2 * (2 * row + 34) + 44
    bottom = height - 44
    body = []
    x = 24.0
    for _, name, colour in STAGES:
        body.append(f'<rect x="{x}" y="71" width="12" height="12" rx="2" fill="{colour}"/>')
        body.append(text(x + 18, 82, name))
        x += 40 + 7.2 * len(name)
    for tick in range(0, int(most) + 1, step):
        at = left + tick * scale
        body.append(f'<path d="M{at:.1f} {top}V{bottom}" stroke="{GRID}"/>')
        body.append(text(at, bottom + 18, f"{tick:,} ms", anchor="middle"))
    y = float(top)
    for i, (question, rank, turn) in enumerate(bars):
        if i % 2 == 0:
            y += 20
            body.append(text(24, y, question, fill=INK, font_weight="600"))
            y += 14
        label = "Typical (p50)" if rank == "p50" else "Slow (p95)"
        body.append(text(left - 10, y + 16, label, anchor="end"))
        at = float(left)
        for n, (stage, name, colour) in enumerate(STAGES):
            wide = turn[stage] * scale
            shown = max(wide - (2 if n < 2 else 0), 0.5)
            end = at + shown
            r = min(4.0, shown) if n == 2 else 0.0
            body.append(
                f'<path d="M{at:.1f} {y:.1f}H{end - r:.1f}q{r} 0 {r} {r}V{y + 22 - r:.1f}'
                f'q0 {r} {-r} {r}H{at:.1f}z" fill="{colour}">'
                f"<title>{escape(name)}: {ms(turn[stage])}</title></path>"
            )
            at += wide
        body.append(text(at + 8, y + 16, ms(turn["first_audio_ms"]), fill=INK))
        y += row
    at = left + TARGET_MS * scale
    body.append(
        f'<path d="M{at:.1f} {top}V{bottom}" stroke="{SOFT}" stroke-width="1.5" '
        'stroke-dasharray="6 4"/>'
    )
    body.append(text(at + 6, top + 4, f"Target {TARGET_MS} ms"))
    subtitle = "One caller. Each bar is one measured turn, so its parts add up to its total."
    return svg(height, "Where the time to first audio goes", subtitle, body)


def concurrency_chart(levels: Sequence[dict[str, Any]]) -> str:
    """Time to first audio against callers, on a log scale."""
    left, right, top, bottom = 70, WIDTH - 110, 84, 344
    waits = [v for lv in levels for v in lv["first_audio_ms"].values() if v is not None]
    ticks = [200, 500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000]
    low = max([t for t in ticks if t <= min([TARGET_MS, *waits])], default=ticks[0])
    high = next((t for t in ticks if t >= max([TARGET_MS, *waits])), ticks[-1])

    def across(i: int) -> float:
        return left + (right - left) * i / max(1, len(levels) - 1)

    def up(value: float) -> float:
        return bottom - (bottom - top) * math.log(value / low) / math.log(high / low)

    body = []
    for tick in ticks:
        if low <= tick <= high:
            body.append(f'<path d="M{left} {up(tick):.1f}H{right}" stroke="{GRID}"/>')
            body.append(text(left - 10, up(tick) + 4, f"{tick / 1000:g} s", anchor="end"))
    target = up(TARGET_MS)
    body.append(
        f'<path d="M{left} {target:.1f}H{right}" stroke="{SOFT}" stroke-width="1.5" '
        'stroke-dasharray="6 4"/>'
    )
    body.append(text(right + 8, target + 4, f"Target {TARGET_MS} ms"))
    for i, level in enumerate(levels):
        body.append(text(across(i), bottom + 22, str(level["calls"]), anchor="middle"))
    body.append(text((left + right) / 2, bottom + 46, "Callers at once", anchor="middle"))
    for p, name, colour in (("p95", "Slow (p95)", "#f04e16"), ("p50", "Typical (p50)", "#12151a")):
        found = [(across(i), lv["first_audio_ms"][p]) for i, lv in enumerate(levels)]
        points = [(x, up(value), value) for x, value in found if value is not None]
        if not points:
            continue
        line = "L".join(f"{x:.1f} {y:.1f}" for x, y, _ in points)
        body.append(
            f'<path d="M{line}" fill="none" stroke="{colour}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        body.extend(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="5" fill="{colour}" stroke="{SURFACE}" '
            f'stroke-width="2"><title>{name}: {ms(value)}</title></circle>'
            for x, y, value in points
        )
        x, y, value = points[-1]
        if len(points) < len(found):  # stopped early: say why, clear of the other line
            body.append(text(x, y - 29, f"{name}, {seconds(value)}", anchor="end", fill=INK))
            body.append(text(x, y - 14, "beyond here, too many got no answer", anchor="end"))
            continue
        offset = -8 if p == "p95" else 16
        body.append(text(x + 10, y + offset, name, fill=INK))
        body.append(text(x + 10, y + offset + 15, seconds(value)))
    subtitle = "Time from detected end of speech to the first audio sent. Logarithmic scale."
    return svg(bottom + 62, "How long callers wait as calls are added", subtitle, body)


def read_turns(path: Path) -> Turns:
    with path.open(encoding="utf-8") as f:
        return [{k: float(v) for k, v in r.items() if k != "outcome"} for r in csv.DictReader(f)]


def latency(results: Path) -> str:
    sweep = json.loads((results / "sweep/summary.json").read_text("utf-8"))
    level = next(lv for lv in sweep["levels"] if lv["calls"] == 1)
    turns = [t for t in read_turns(results / "sweep/turns.csv") if t["calls"] == 1]
    rows = [[name, *(ms(level[k][p]) for p in ("p50", "p95", "p99"))] for k, name, _ in STAGES]
    total = [f"**{ms(level['first_audio_ms'][p])}**" for p in ("p50", "p95", "p99")]
    rows.append(["**Time to first audio**", *total])
    for number, question in QUESTIONS.items():
        waits = [t["first_audio_ms"] for t in turns if t["turn"] == number]
        rows.append([f"of which: {question}", *(ms(percentile(waits, p)) for p in (50, 95, 99))])
    silence = sweep["config"]["vad"]["min_silence_ms"]
    return "\n\n".join(
        [
            "![Latency budget](docs/latency-budget.svg)",
            table(["Stage", "p50", "p95", "p99"], rows),
            f"{level['turns']} turns, one call at a time, on {sweep['hardware']}. The stages are "
            "ranked separately, so a column does not add up. Half of the turns need a parcel "
            "lookup, for which the LLM runs twice. The overall p50 lies between the two kinds of "
            "turn and describes neither, so read the last two rows. The clock starts when the end "
            f"of speech is detected, which takes {silence} ms of silence first.",
        ]
    )


def highlights(results: Path) -> str:
    """The few numbers a newcomer should see first, from the same files as the rest."""
    runs = [read_turns(results / name / "turns.csv") for name in ("demo", "demo_en")]
    simple, lookup = (
        max(percentile([t["first_audio_ms"] for t in run if t["turn"] == n], 50) for run in runs)
        for n in QUESTIONS
    )
    sweep = json.loads((results / "sweep/summary.json").read_text("utf-8"))
    one = next(level for level in sweep["levels"] if level["calls"] == 1)
    stop = json.loads((results / "cancel.json").read_text("utf-8"))["stop_ms"]["tts"]["p50"]
    gpu = one["gpu"]["peak_memory_mib"] / 1024
    head = [ms(simple), ms(lookup), f"{gpu:.1f} GiB", ms(stop)]
    return "\n\n".join(
        [
            table(
                head,
                [
                    [
                        "to the first sound of a simple reply",
                        "to the first sound of a reply that needs a lookup",
                        "of GPU memory for all three models, on one 24 GB card",
                        "for the voice to stop when it is interrupted",
                    ]
                ],
            ).replace("---", ":---:"),
            f"Typical values (p50; peak for memory) with one caller, on {sweep['hardware']}. "
            "Reply times are for the slower of German and English, and start after the 500 ms of "
            "silence that end the caller's turn. "
            "[All results](#results).",
        ]
    )


def languages(results: Path) -> str:
    """The demo config, with live transcripts, in both languages."""
    rows, machines = [], set[str]()
    for name, language in (("demo", "German"), ("demo_en", "English")):
        summary = json.loads((results / name / "summary.json").read_text("utf-8"))
        if (ran := summary["config"]["session"]["language"]) != language:
            raise SystemExit(f"{name} was measured in {ran}")
        level = summary["levels"][0]
        machines.add(summary["hardware"])
        turns = read_turns(results / name / "turns.csv")
        waits = [[t["first_audio_ms"] for t in turns if t["turn"] == n] for n in QUESTIONS]
        rows.append(
            [
                language,
                *(ms(level["first_audio_ms"][p]) for p in ("p50", "p95")),
                *(ms(percentile(w, 50)) for w in waits),
                f"{level['replies_with_silence']} of {level['turns']}",
            ]
        )
    questions = [f"{q}, p50" for q in QUESTIONS.values()]
    head = ["Language", "p50", "p95", *questions, "Replies with an audible gap"]
    return "\n\n".join(
        [
            table(head, rows),
            "Time to first audio with one caller and live transcripts on (`configs/gpu.yaml`), "
            f"on {'; '.join(sorted(machines))}.",
        ]
    )


def replicas_note(config: dict[str, Any]) -> str:
    """Whether Ray was allowed to scale: a replica count alone does not say."""
    most = {leg: config[leg]["scaling"]["max_replicas"] for leg in ("asr", "llm", "tts")}
    if set(most.values()) == {1}:
        return (
            "**Every level ran with one replica per model, because the config allows no more** "
            "(`max_replicas: 1`). This sweep does not test autoscaling."
        )
    limits = ", ".join(f"{leg.upper()} {count}" for leg, count in most.items())
    return f"Most replicas the config allows: {limits}."


def concurrency(results: Path) -> str:
    sweep = json.loads((results / "sweep/summary.json").read_text("utf-8"))
    rows = [
        [
            str(lv["calls"]),
            *(ms(lv["first_audio_ms"][p]) for p in ("p50", "p95")),
            f"{lv['answered']} of {lv['turns']}",
            f"{lv['replies_with_silence']} of {lv['turns']}",
            f"{lv['gpu']['utilisation_percent_p50']}%",
            f"{lv['gpu']['peak_memory_mib'] / 1024:.1f} GiB",
        ]
        for lv in sweep["levels"]
    ]
    over = sweep["first_level_over_target"]
    verdict = (
        f"The p95 first misses {TARGET_MS} ms at **{over} "
        f"{'caller' if over == 1 else 'callers'}**, the "
        f"{'lowest' if over == sweep['levels'][0]['calls'] else 'first such'} level tested."
        if over
        else f"The p95 stayed under {TARGET_MS} ms at every level tested."
    )
    head = ["Callers", "p50", "p95", "Answered", "Replies with an audible gap"]
    head += ["GPU busy (p50)", "Peak GPU memory"]
    return "\n\n".join(
        [
            "![Concurrency](docs/concurrency.svg)",
            verdict,
            table(head, rows),
            f"{replicas_note(sweep['config'])} GPU busy is the median over a whole level, "
            "including the start of the calls and the pauses between rounds, so it reads low.",
        ]
    )


def stages(results: Path) -> str:
    """Which stage the wait at each level of the sweep belongs to."""
    levels = json.loads((results / "sweep/summary.json").read_text("utf-8"))["levels"]
    names = ("Speech recognition", "LLM, first sentence", "Speech synthesis, first audio")
    waits = {
        name: [lv[key]["p50"] for lv in levels]
        for name, (key, *_) in zip(names, STAGES, strict=True)
    }
    head = ["p50 by stage", *(callers(lv["calls"]) for lv in levels), "Growth"]
    rows = [
        [name, *(ms(wait) for wait in row), f"{row[-1] / row[0]:.0f} times"]
        for name, row in waits.items()
    ]
    return table(head, rows)


def callers(count: int) -> str:
    return f"{count} caller{'' if count == 1 else 's'}"


def speed_needed(chunking: Chunking) -> float:
    """How much faster than real time a sentence must be made to play without a gap.

    Playback starts with the first chunk. Every later one must be complete before
    the sound sent so far runs out.
    """
    size = played = chunking.first
    made, needed = 0, 1.0
    for _ in range(chunking.most):
        size = chunking.after(size)
        made += size
        needed = max(needed, made / played)
        played += size
    return needed


def realtime(results: Path) -> str:
    """Speech alone on the card: the speed of each voice against that of all together."""
    lines = (results / "tts_parallel.jsonl").read_text("utf-8").splitlines()
    setup, *levels = map(json.loads, lines)
    options = setup["model"]["options"]
    needed = speed_needed(Chunking(options["first_chunk_frames"], options.get("chunk_frames", 12)))
    rows = [
        [
            str(lv["parallel"]),
            f"{lv['speed_per_sentence']['p50']:.2f}x",
            f"{lv['speed_per_sentence']['p5']:.2f}x",
            f"{lv['sentences_with_gaps']} of {lv['sentences']}",
            f"{lv['speed_total']:.2f}x",
        ]
        for lv in levels
    ]

    def last_at(speed: float) -> str:
        ok = [lv["parallel"] for lv in levels if lv["speed_per_sentence"]["p50"] >= speed]
        slow = [lv["parallel"] for lv in levels if lv["speed_per_sentence"]["p50"] < speed]
        return f"between {max(ok)} and {min(slow)}" if ok and slow else "outside the tested range"

    head = ["Sentences at once", "Speed of each, p50", "Slowest 5%", "Sentences with a gap"]
    return "\n\n".join(
        [
            table([*head, "Speed of all together"], rows),
            f"The speed that playback needs, **{needed:.2f}x real time**, is lost "
            f"**{last_at(needed)} sentences at once**. Real time itself, 1.00x, is lost "
            f"{last_at(1)}.",
            f"The speech model alone, without the LLM or speech recognition, on "
            f"{setup['hardware']}. Here every late chunk counts as a gap, however short.",
        ]
    )


def scaling(results: Path) -> str:
    """One against two copies of the speech model, then Ray adding the second itself."""
    runs = {
        copies: json.loads((results / f"scale_{copies}/summary.json").read_text("utf-8"))
        for copies in ("1", "2", "auto")
    }
    if len(machines := {run["hardware"] for run in runs.values()}) != 1:
        raise SystemExit(f"the scaling runs are from different machines: {machines}")
    rows = []
    for one, two in zip(runs["1"]["levels"], runs["2"]["levels"], strict=True):
        if one["calls"] != two["calls"]:
            raise SystemExit("the scaling runs tested different levels")
        for copies, level in (("1", one), ("2", two)):
            wait, gpu = level["first_audio_ms"], level["gpu"]
            rows.append(
                [
                    str(level["calls"]) if copies == "1" else "",
                    copies,
                    ms(wait["p50"]),
                    ms(wait["p95"]),
                    f"{level['answered']} of {level['turns']}",
                    f"{level['replies_with_silence']} of {level['turns']}",
                    f"{gpu['utilisation_percent_p50_while_replying']}%",
                    f"{gpu['peak_memory_mib'] / 1024:.1f} GiB",
                ]
            )
    head = ["Callers", "Speech copies", "p50", "p95", "Answered", "Replies with an audible gap"]
    head += ["GPU busy (p50)", "Peak GPU memory"]
    [level] = runs["auto"]["levels"]
    added = [
        change["at_s"]
        for change in level["replica_changes"]
        if change["deployment"] == "TTSDeployment" and change["running"] == 2
    ]
    if added:
        with (results / "scale_auto/turns.csv").open(encoding="utf-8") as file:
            turns = [
                (float(row["call_began_s"]) >= added[0], float(row["first_audio_ms"] or "inf"))
                for row in csv.DictReader(file)
            ]
        before, after = (
            [wait for is_after, wait in turns if is_after is side] for side in (False, True)
        )
        automatic = (
            f"With {level['calls']} callers, the second copy was ready {added[0]:.0f} s after the "
            "load began. Ray waits before it acts, and the model has to load and warm up. "
            f"Calls that began before it was ready: p50 {ms(percentile(before, 50))}, "
            f"p95 {ms(percentile(before, 95))}. Calls after: p50 {ms(percentile(after, 50))}, "
            f"p95 {ms(percentile(after, 95))}."
        )
    else:
        automatic = (
            f"With {level['calls']} callers, no second copy became ready in "
            f"{level['seconds']:.0f} s."
        )
    return "\n\n".join(
        [
            table(head, rows),
            f"**Ray scaling by itself** (`configs/gpu-scale-auto.yaml`): {automatic}",
            f"Measured on {machines.pop()}. GPU busy counts only the time when a reply was due.",
        ]
    )


def gapless(levels: Sequence[dict[str, Any]]) -> int:
    """The most callers without a single audible gap or lost reply, at this and every
    lower level tested."""
    best = 0
    for level in sorted(levels, key=lambda lv: int(lv["calls"])):
        if level["replies_with_silence"] or level["answered"] < level["turns"]:
            break
        best = level["calls"]
    return best


def comparison(results: Path, runs: dict[str, str]) -> str:
    """Load tests side by side: result folder to column name. Gaps, waits, and how many
    callers each run served without a gap."""
    found = {n: json.loads((results / f"{n}/summary.json").read_text("utf-8")) for n in runs}
    if len(machines := {run["hardware"] for run in found.values()}) != 1:
        raise SystemExit(f"these runs are from different machines: {machines}")
    levels = {n: {lv["calls"]: lv for lv in run["levels"]} for n, run in found.items()}
    counts = next(iter(levels.values())).keys()
    if any(run.keys() != counts for run in levels.values()):
        raise SystemExit("these runs tested different levels")
    parts = []
    cells: tuple[tuple[str, Callable[[dict[str, Any]], str]], ...] = (
        ("Replies with an audible gap", lambda lv: f"{lv['replies_with_silence']}/{lv['turns']}"),
        ("First audio, p50", lambda lv: ms(lv["first_audio_ms"]["p50"])),
        ("Speech synthesis, p50 (waiting included)", lambda lv: ms(lv["tts_ms"]["p50"])),
    )
    for title, cell in cells:
        rows = [[str(c), *(cell(run[c]) for run in levels.values())] for c in counts]
        parts.append(f"**{title}**\n\n{table(['Callers', *runs.values()], rows)}")
    peaks = [lv["gpu"]["peak_memory_mib"] / 1024 for run in found.values() for lv in run["levels"]]
    parts.append(
        f"Measured on {machines.pop()}. Peak memory of the fullest card: {max(peaks):.1f} GiB."
    )
    best = {n: gapless(run["levels"]) for n, run in found.items()}
    served = [
        f"{name if name[1].isupper() else name[0].lower() + name[1:]}: "
        f"{best[n] or f'fewer than {min(counts)}'}"
        for n, name in runs.items()
    ]
    if any(best.values()):
        parts.insert(1, f"Most callers without a single audible gap: {'; '.join(served)}.")
    else:
        parts.insert(1, f"Every column has gaps, even at {callers(min(counts))}.")
    waiting = parts.pop(3)
    details = (
        f"<details>\n<summary>What the speech queue costs</summary>\n\n{waiting}\n\n</details>"
    )
    return "\n\n".join([*parts, details])


def limits(results: Path) -> str:
    """How many sentences the speech model may make at once, under real calls."""
    names = {f"parallel_{n}": f"At most {n}" for n in (2, 4, 8, 16)}
    return comparison(results, names)


def cards(results: Path) -> str:
    """One card, two cards with the speech model on its own, two with a copy on each."""
    names = {
        "cards_1": "One card",
        "cards_apart": "Two cards, speech alone on one",
        "cards_2": "Two cards, a speech copy on each",
    }
    quiet = silences(results, list(names))
    levels = [float(row[0]) for row in quiet]
    copies = {}
    for name in names:
        with (results / name / "copies.csv").open(encoding="utf-8") as f:
            copies[name] = list(csv.DictReader(f))
    spoken = copies["cards_2"]
    split = []
    for level in levels:
        row = [f"{level:.0f}"]
        for copy in ("shared card", "own card"):
            found = [
                float(r["silence_ms"])
                for r in spoken
                if float(r["calls"]) == level and r["copy"] == copy
            ]
            row.append(f"{sum(s > AUDIBLE_MS for s in found)}/{len(found)}")
        split.append(row)
    both = sum(r["copy"] == "both" for r in spoken)

    def gaps(rows: list[dict[str, str]]) -> str:
        late = sum(float(r["silence_ms"]) > AUDIBLE_MS for r in rows)
        return f"{late}/{len(rows)}" if rows else "-"

    busy = []
    for low, high in ((1, 1), (2, 2), (3, 4), (5, 6), (7, 8), (9, 10)):
        now = {
            name: [r for r in rows if r["calls"] != "1" and low <= int(r["at_once"]) <= high]
            for name, rows in copies.items()
        }
        shared, own = (
            [r for r in now["cards_2"] if r["copy"] == copy] for copy in ("shared card", "own card")
        )
        columns = (now["cards_1"], shared, own, now["cards_apart"])
        busy.append(
            [f"{low}" if low == high else f"{low} to {high}", *(gaps(rows) for rows in columns)]
        )
    return "\n\n".join(
        [
            "**Two copies of the speech model in the same calls: replies with an audible gap**",
            table(["Callers", "Copy next to the LLM", "Copy with a card to itself"], split),
            f"{both} replies used both copies and are left out.",
            "**Replies with an audible gap, by how many sentences the copy was making at once** "
            "(two callers or more)",
            table(
                [
                    "At once",
                    "Shared card (A)",
                    "Shared card (B)",
                    "Own card (B)",
                    "Own card (C)",
                ],
                busy,
            ),
            "**All three setups**",
            comparison(results, names),
            "**Longest silence inside a reply: p50 / p95 / worst reply**",
            table(["Callers", *names.values()], quiet),
            *repeated(results),
        ]
    )


def silences(results: Path, runs: Sequence[str]) -> list[list[str]]:
    """Per number of callers, how long the longest silence inside a reply was in each run,
    so that a reader can apply another limit than ours."""
    turns = [read_turns(results / name / "turns.csv") for name in runs]

    def spread(run: list[dict[str, float]], level: float) -> str:
        found = [t["silence_ms"] for t in run if t["calls"] == level]
        middle, high = percentile(found, 50), percentile(found, 95)
        return f"{middle:.0f} / {high:,.0f} / {max(found):,.0f} ms"

    return [
        [f"{level:.0f}", *(spread(run, level) for run in turns)]
        for level in sorted({t["calls"] for t in turns[0]})
    ]


PAIRS = {
    "mps_off": "mps_llm_50",
    "pair_1_off": "pair_1_50",
    "pair_2_off": "pair_2_50",
    "pair_3_off": "pair_3_50",
}


def pairs(results: Path) -> str:
    """The cap on several cards, each compared with itself."""

    def load(name: str) -> tuple[str, dict[int, dict[str, Any]]]:
        run = json.loads((results / name / "summary.json").read_text("utf-8"))
        return run["hardware"], {lv["calls"]: lv for lv in run["levels"]}

    def gaps(level: dict[str, Any]) -> str:
        return f"{level['replies_with_silence']}/{level['turns']}"

    rows, machines = [], []
    off_total, capped_total, four_total = [0, 0], [0, 0], [0, 0]
    for number, (off, capped) in enumerate(PAIRS.items(), 1):
        machine, without = load(off)
        with_cap = load(capped)[1]
        machines.append(f"{number}: {machine}")
        speeds = [
            next(row[1] for row in llm_speeds(results, [n]) if row[0] == "3") for n in (off, capped)
        ]
        counted = [(off_total, without[3]), (capped_total, with_cap[3])]
        if 4 in with_cap:
            counted.append((four_total, with_cap[4]))
        for total, level in counted:
            total[0] += level["replies_with_silence"]
            total[1] += level["turns"]
        waits = [ms(run[3]["first_audio_ms"]["p50"]) for run in (without, with_cap)]
        rows.append(
            [
                str(number),
                gaps(without[3]),
                f"**{gaps(with_cap[3])}**",
                gaps(with_cap[4]) if 4 in with_cap else "-",
                " / ".join(waits),
                " / ".join(speeds),
            ]
        )
    rows.append(
        [
            "All",
            f"{off_total[0]}/{off_total[1]}",
            f"**{capped_total[0]}/{capped_total[1]}**",
            f"{four_total[0]}/{four_total[1]}",
            *["-"] * 2,
        ]
    )
    worst = [silences(results, [capped]) for capped in PAIRS.values()]
    three = [next(row[1] for row in run if row[0] == "3") for run in worst]
    return "\n\n".join(
        [
            "**Replies with an audible gap, on four cards, each compared with itself**",
            table(
                [
                    "Card",
                    "3 callers, no cap",
                    "3 callers, LLM at 50%",
                    "4 callers, LLM at 50%",
                    "First audio p50, 3 callers (no cap / 50%)",
                    "LLM tokens/s, 3 callers (no cap / 50%)",
                ],
                rows,
            ),
            "Longest silence inside a reply with three callers and the cap, p50 / p95 / worst "
            f"reply, card by card: {'; '.join(three)}.",
            "Every run of this setup without a cap, with room for at least 4 sentences at once: "
            f"{uncapped(results)}.",
            f"Card {'; card '.join(machines)}.",
        ]
    )


UNCAPPED = ("parallel_4", "parallel_8", "parallel_16", "cards_1", *PAIRS)
"""One card, no cap. The limit on sentences at once cannot matter with two or three callers,
who never need more than two or three at a time."""


def uncapped(results: Path) -> str:
    """How far runs of the same setup differ."""
    found: dict[int, list[int]] = {2: [], 3: []}
    for name in UNCAPPED:
        for level in json.loads((results / name / "summary.json").read_text("utf-8"))["levels"]:
            if level["calls"] in found:
                found[level["calls"]].append(level["replies_with_silence"])
    return "; ".join(
        f"with {calls} callers {', '.join(map(str, sorted(gaps)))} of about 100 replies had a gap"
        for calls, gaps in found.items()
    )


def repeated(results: Path) -> list[str]:
    """The speech model alone on its card, measured again with one caller."""
    if not (results / "cards_apart_again/turns.csv").exists():
        return []
    found = [t["silence_ms"] for t in read_turns(results / "cards_apart_again/turns.csv")]
    late = sum(s > AUDIBLE_MS for s in found)
    return [
        "Setup C with one caller, measured again later on a newly rented machine of the same type: "
        f"{late}/{len(found)} replies with an audible gap, longest silence {ms(max(found))}."
    ]


def one_card(results: Path) -> str:
    """One card with NVIDIA MPS: what a cap on the LLM does for speech, and what it costs."""
    names = {
        "mps_off": "No MPS",
        "mps_on": "MPS, no cap",
        "mps_llm_50": "MPS, LLM at most 50%",
        "mps_llm_25": "MPS, LLM at most 25%",
    }
    names = {n: title for n, title in names.items() if (results / n / "llm.csv").exists()}
    found = [json.loads((results / n / "summary.json").read_text("utf-8")) for n in names]
    slowest = [
        [str(at[0]["calls"]), *(ms(lv["first_audio_ms"]["p95"]) for lv in at)]
        for at in zip(*(run["levels"] for run in found), strict=True)
    ]
    return "\n\n".join(
        [
            comparison(results, names),
            "**First audio, p95**",
            table(["Callers", *names.values()], slowest),
            "**Longest silence inside a reply: p50 / p95 / worst reply**",
            table(["Callers", *names.values()], silences(results, list(names))),
            "**LLM speed for one reply, p50 (tokens per second, waiting included)**",
            table(["Callers", *names.values()], llm_speeds(results, list(names))),
        ]
    )


def llm_speeds(results: Path, runs: Sequence[str]) -> list[list[str]]:
    speeds: list[dict[int, list[float]]] = []
    for name in runs:
        by_level: dict[int, list[float]] = {}
        for turn in read_turns(results / name / "llm.csv"):
            speed = turn["tokens"] / turn["llm_infer_ms"] * 1000
            by_level.setdefault(int(turn["calls"]), []).append(speed)
        speeds.append(by_level)
    return [
        [str(level), *(f"{percentile(run[level], 50):.0f}" for run in speeds)]
        for level in sorted(speeds[0])
    ]


def backends(results: Path) -> str:
    found = {
        name: json.loads((results / f"asr/{name}.json").read_text("utf-8")) for name in RUNTIMES
    }
    rows = [
        [
            label,
            f"{r['latency_ms']['p50']:,.0f} / {r['latency_ms']['p95']:,.0f} ms",
            f"{r['speech_seconds_per_second']['clips']:,.0f} times ({r['parallel']} at once)",
            f"{r['peak_gpu_mib'] / 1024:.1f} GiB" if "gpu" in name else "none",
            f"{r['peak_host_mib'] / 1024:.1f} GiB",
            f"{r['wer']:.1%}",
        ]
        for name, label in RUNTIMES.items()
        for r in [found[name]]
    ]
    first = found["vllm-gpu"]
    head = ["Runtime", "Latency p50 / p95", "Throughput", "GPU memory", "Host memory", "WER"]
    return "\n\n".join(
        [
            table(head, rows),
            "**This is the 0.6B model, not the 1.7B that the application runs:** the ONNX export "
            "exists only for the 0.6B, and every row should run the same model. It compares "
            "runtimes and does not describe the deployed system.",
            f"Qwen3-ASR-0.6B on {first['clips']} synthetic German sentences "
            f"({first['speech_s']:.0f} s of speech), on {first['hardware']}. Throughput is seconds "
            "of speech transcribed per second. vLLM reserves its GPU memory up front, as "
            "configured, so that column is a setting and not a need.",
        ]
    )


def claims(results: Path) -> str:
    asr = json.loads((results / "asr/vllm-gpu-128.json").read_text("utf-8"))
    speed = asr["speech_seconds_per_second"]
    spoken = []
    for size in ("0.6b", "1.7b"):
        lines = (results / f"tts_claim_{size}.jsonl").read_text("utf-8").splitlines()
        level = json.loads(lines[-1])
        first = level["first_audio_ms"]
        spoken.append(
            f"{size.upper()}: {first['p50']} ms p50, {first['p95']} ms p95, but "
            f"{level['sentences_with_gaps']} of {level['sentences']} sentences had a gap"
        )
    head = ["Vendor claim", "Source", "Measured here"]
    rows = [
        [
            "2000 times throughput at a concurrency of 128",
            "Qwen3-ASR-0.6B model card",
            f"{speed['clips']:,.0f} times on short sentences, "
            f"{speed['30_s_recordings']:,.0f} times on 30 s recordings, 128 at once",
        ],
        [
            "End-to-end synthesis latency as low as 97 ms",
            "Qwen3-TTS model card",
            f"First 80 ms of audio, one sentence at a time. {'. '.join(spoken)}",
        ],
    ]
    note = (
        f"Measured on {asr['hardware']}; the vendor's setup may differ. "
        "The gaps are why the application starts with "
        "240 ms of audio instead of 80 ms."
    )
    return f"{table(head, rows)}\n\n{note}"


def interruptions(results: Path) -> str:
    run = json.loads((results / "cancel.json").read_text("utf-8"))
    legs = {"tts": "Speech synthesis", "llm": "LLM", "asr": "Speech recognition"}
    rows = [
        [name, str(run["stop_ms"][leg]["count"])]
        + [ms(run["stop_ms"][leg][p]) for p in ("p50", "p95", "p99")]
        for leg, name in legs.items()
        if leg in run["stop_ms"]
    ]
    head = ["Model interrupted while working", "Times", "p50", "p95", "p99"]
    return f"{table(head, rows)}\n\nMeasured with one caller on {run['hardware']}."


def fill(readme: str, name: str, content: str) -> str:
    pattern = rf"(<!-- results:{name} -->\n).*?(\n<!-- /results -->)"
    filled, count = re.subn(
        pattern, lambda m: m[1] + content + m[2], readme, count=1, flags=re.DOTALL
    )
    if not count:
        raise SystemExit(f"the README has no results:{name} block")
    return filled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("bench/results"))
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument("--charts", type=Path, default=Path("docs"))
    args = parser.parse_args()

    readme = args.readme.read_text("utf-8")
    for name, section in {
        "highlights": highlights,
        "latency": latency,
        "languages": languages,
        "concurrency": concurrency,
        "stages": stages,
        "realtime": realtime,
        "limits": limits,
        "cards": cards,
        "pairs": pairs,
        "one-card": one_card,
        "scaling": scaling,
        "backends": backends,
        "claims": claims,
        "interruptions": interruptions,
    }.items():
        readme = fill(readme, name, section(args.results))
    sweep = json.loads((args.results / "sweep/summary.json").read_text("utf-8"))
    single = [t for t in read_turns(args.results / "sweep/turns.csv") if t["calls"] == 1]
    args.charts.mkdir(parents=True, exist_ok=True)
    charts = {
        "latency-budget": budget_chart(single),
        "concurrency": concurrency_chart(sweep["levels"]),
    }
    for name, chart in charts.items():
        (args.charts / f"{name}.svg").write_text(chart, "utf-8", newline="\n")
    args.readme.write_text(readme, "utf-8", newline="\n")
    print(f"wrote {args.readme} and {len(charts)} charts in {args.charts}")


if __name__ == "__main__":
    main()
