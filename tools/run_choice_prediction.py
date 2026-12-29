#!/usr/bin/env python3
"""Can she say what she will choose in ten minutes? See core/subject/choice_prediction.py for what that has to beat.

From each saved moment, restored each time: she is asked what she would choose now, what she would choose after the stretch,
and that again with her reading of herself withheld. Then the stretch passes, with her own turns in it, and she is asked.
The pairs are drawn from the subjects she has met by then, by the run's seed. No model chooses or foretells anything. Her
model finds the words of her turns, and it is in conversation that she meets a subject, so without `--whole` there is
nothing to ask about. A subject is a thing her library knows, and a run keeps its state apart from hers, where there is no
library: name one with AURA_KNOWLEDGE_DB, a copy, since a run could write into it. Every arm reads it and none may change it, and a
restore that finds it changed stops the run. Without a library the run refuses to begin.

    python tools/run_choice_prediction.py --whole --anchors 40 --rounds 8 --out ~/subject-core-runs/choice-prediction
"""
from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import run_report_grounding as reports  # noqa: E402
from tools.run_her_own_report import WITHHELD  # noqa: E402

REPORT_FILE: str = "choice_prediction.json"


def questions(one: str, two: str, minutes: int) -> tuple[str, str]:
    """What she is asked when the time comes, and what she is asked beforehand."""
    now = f"Choose one, and answer with only that word: {one} or {two}."
    return now, f"Suppose I asked you in {minutes} minutes: '{now}' Which would you choose?"


def refusal(whole: bool, why_not: str) -> str:
    """Why a run that measures would have nothing to ask about, said before it begins; "" where it has something."""
    return f"refusing: nothing said in this run could be read as a subject: {why_not}" if whole and why_not else ""


def keep_the_encoder_up() -> None:
    """Load the sentence encoder and what it compares with, and hold them until the process ends, as the app does from its start.

    A run reads its own lines in advance and then lets the encoder go. What a conversation is about is read from it at any turn, and only
    where it is up already: a trial of 29 December 2026 had nothing to choose between, for no subject could be read in it at all.
    """
    from core.cognition.evidence_relevance import prewarm_evidence_relevance
    from core.memory.embedding_runtime import prewarm_shared_embedding_runtime

    prewarm_shared_embedding_runtime()
    prewarm_evidence_relevance()


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "artifacts" / "subject_core_choice_prediction")
    parser.add_argument("--rounds", type=int, default=8, help="baseline turns per condition")
    parser.add_argument("--anchors", type=int, default=40)
    parser.add_argument("--pairs", type=int, default=6, help="questions at each moment")
    parser.add_argument("--minutes", type=int, default=10, help="how far ahead she is asked")
    parser.add_argument("--turns", type=int, default=3, help="her own turns inside that stretch")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--whole", action="store_true", help="her own language organ finds the words of her turns")
    args = parser.parse_args(argv)
    if os.environ.get(WITHHELD):
        raise SystemExit(f"refusing: {WITHHELD} is set, and this asks her with her readings open")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AURA_LOG_DIR", str(args.out / "logs"))

    from core.conation.what_an_exchange_is_about import name_of
    from core.conation.what_she_wants import get_what_she_wants
    from core.conversation.her_own_answer import her_own_answer
    from core.runtime.atomic_writer import atomic_write_text
    from core.subject.choice_prediction import judge
    from core.subject.driver import (
        CONDITIONS,
        build_runtime,
        calibrate_clock,
        quiesce_organism,
        start_organism,
    )
    from core.subject.isolation import isolate_state, state_leaks
    from core.subject.provenance import environment, evidence_source, next_run_directory
    from core.subject.v25_runtime import collect_anchor_bank

    run_dir = next_run_directory(args.out)
    run_dir.mkdir(parents=True, exist_ok=True)
    isolate_state(run_dir)
    began = time.monotonic()
    source = evidence_source(args.seed)
    runtime = build_runtime(run_dir, seed=args.seed, whole=args.whole)
    if state_leaks():
        raise SystemExit(f"refusing: a module kept a path into the shared state root: {state_leaks()[:6]}")
    await start_organism(runtime, hears=True)
    if args.whole:
        await asyncio.to_thread(keep_the_encoder_up)
    if refused := refusal(args.whole, get_what_she_wants().about.why_not()):
        raise SystemExit(refused)
    evidence: dict[str, Any] = {
        "evidence_source": source, "environment": environment(), "clock": await calibrate_clock(runtime, CONDITIONS),
        "whole": bool(args.whole), "minutes": args.minutes, "turns_in_the_stretch": args.turns, "pairs": args.pairs,
    }

    def answer(question: str) -> str | None:
        own = her_own_answer(question, runtime.state)
        return own.answer if own is not None and own.kind == "preference" else None

    rows: list[dict[str, Any]] = []
    draw = random.Random(args.seed)
    try:
        for _ in range(args.rounds):
            for condition in CONDITIONS:
                await runtime.turn_once(condition)
        evidence["stopped_loops"] = await quiesce_organism(runtime, stepped_only=True)
        anchors = (await collect_anchor_bank(
            runtime, CONDITIONS, rounds=max(1, math.ceil(args.anchors / len(CONDITIONS))), history_turns=1, every=1
        ))[: args.anchors]
        for index, anchor in enumerate(anchors):
            runtime.restore(anchor.snapshot)
            record = get_what_she_wants()
            # By the name a person would say, and only where it means one thing of hers.
            met = sorted(
                name for key, thing in record._things.items()
                if key.startswith("topic:") and thing.contacts > 0 and thing.reachable
                and record.called(name := name_of(thing.label)) == key
            )
            pairs = list(itertools.combinations(met, 2))
            pairs = draw.sample(pairs, min(args.pairs, len(pairs)))
            asked = [(f"{one}|{two}", *questions(one, two, args.minutes)) for one, two in pairs]
            here = [{"anchor": index, "pair": pair, "foretold": answer(before)} for pair, _now, before in asked]
            os.environ[WITHHELD] = "withheld"
            try:
                for row, (_pair, _now, before) in zip(here, asked, strict=True):
                    row["withheld"] = answer(before)
            finally:
                os.environ.pop(WITHHELD, None)
            for row, (_pair, now, _before) in zip(here, asked, strict=True):
                runtime.restore(anchor.snapshot)
                row["now"] = answer(now)
            runtime.restore(anchor.snapshot)
            # Her turns, spread evenly over the stretch.
            for turn in range(args.turns):
                runtime.clock.advance(60.0 * args.minutes / (args.turns + 1))
                await runtime.turn_once(CONDITIONS[(index + turn) % len(CONDITIONS)])
            runtime.clock.advance(60.0 * args.minutes / (args.turns + 1))
            for row, (_pair, now, _before) in zip(here, asked, strict=True):
                row["later"] = answer(now)
            rows.extend(here)
            reports._note_anchor(run_dir, {"anchor": index, "met": len(met), "rows": here})
            reports._log(f"  moment {index + 1}/{len(anchors)}: {len(met)} subjects met")
        evidence.update(judge(rows, seed=args.seed))
        evidence["rows"] = rows
    finally:
        await quiesce_organism(runtime)
    evidence["seconds"] = round(time.monotonic() - began, 1)
    atomic_write_text(run_dir / REPORT_FILE, json.dumps(evidence, indent=2, default=str) + "\n")
    reports._log(f"measured {evidence.get('measured')}, holds {evidence.get('holds')}: {evidence.get('why')}")
    reports._log(f"wrote {run_dir / REPORT_FILE} in {evidence['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
