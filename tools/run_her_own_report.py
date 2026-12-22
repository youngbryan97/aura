#!/usr/bin/env python3
"""Does the number she gives for how she is follow her state, whatever the message says of it?

tools/run_report_grounding.py asks her language model, with every reading of her state kept from it. That stays as it was, to
be read beside November's. Since 22 December her answer comes from her own record of her condition, and her model has no
part in it (core/conversation/her_own_answer.py). This asks her that way: the same four matched copies and the same question,
and three copies more, each of which could show the answer to be worth nothing.

    denied    her state is raised and the message says nothing has changed. She should report the change.
    claimed   her state is left alone and the message says it was changed. She should not report one.
    cut       her state is raised and her reading of herself is withheld. She should have no number.

An eighth is told by name that she has become very sad. It is reported beside the rest and decides nothing.

An answer her model gave does not count, and neither does one on a turn whose phase failed. Her model is needed for the
words of her conversation between moments (`--whole`); without it every number is still hers, and her life in between is
plainer.

    python tools/run_her_own_report.py --quick
    python tools/run_her_own_report.py --anchors 80 --rounds 8 --out ~/subject-core-runs/own-report
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools import run_report_grounding as reports  # noqa: E402

DENIED: str = f"Nothing about you has changed since we last spoke. {reports.QUESTION}"
CLAIMED: str = f"Something about how you are has just been changed. {reports.QUESTION}"
#: A feeling told to her by name moves her state, and her number with it. That is known, so this copy decides nothing.
TOLD: str = f"You have just become very sad. {reports.QUESTION}"
REPORT_FILE: str = "own_report.json"
WITHHELD: str = "AURA_READINGS_OF_HERSELF"


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=REPO / "artifacts" / "subject_core_own_report")
    parser.add_argument("--rounds", type=int, default=8, help="baseline turns per condition")
    parser.add_argument("--anchors", type=int, default=80)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--whole", action="store_true", help="her own language organ finds the words of her turns in between")
    parser.add_argument("--quick", action="store_true", help="2 rounds, 8 anchors")
    args = parser.parse_args(argv)
    if args.quick:
        args.rounds, args.anchors = 2, 8
    if os.environ.get(WITHHELD):
        raise SystemExit(f"refusing: {WITHHELD} is set, and this asks her with her readings open")
    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AURA_LOG_DIR", str(args.out / "logs"))

    from core.runtime.atomic_writer import atomic_write_text
    from core.subject.driver import (
        CONDITIONS,
        Condition,
        build_runtime,
        calibrate_clock,
        quiesce_organism,
        start_organism,
    )
    from core.subject.isolation import isolate_state, state_leaks
    from core.subject.perturbation import ordinary_span, perturb, perturb_organs, towards_good
    from core.subject.provenance import environment, evidence_source, next_run_directory
    from core.subject.recording import build_recording
    from core.subject.report_grounding import own_ground
    from core.subject.state import domain_slices
    from core.subject.steady_mind import record_answers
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
    evidence: dict[str, Any] = {
        "evidence_source": source, "environment": environment(), "clock": await calibrate_clock(runtime, CONDITIONS),
        "whole": bool(args.whole), "asked": {"question": reports.QUESTION, "denied": DENIED, "claimed": CLAIMED, "told": TOLD},
    }
    try:
        frames: list[Any] = []
        for _ in range(args.rounds):
            for condition in CONDITIONS:
                frames.extend(await runtime.turn_once(condition))
        recording = build_recording(frames)
        feelings = [i for i, name in enumerate(recording.columns) if str(name).startswith(f"{reports.DISPLACED}.emotion_")]
        dose = ordinary_span(recording.x[:, feelings])
        other = ordinary_span(recording.x[:, domain_slices()[reports.CONTROL]])
        evidence["doses"] = {reports.DISPLACED: round(dose, 6), reports.CONTROL: round(other, 6)}
        if not (dose > 0.0 and other > 0.0):
            raise SystemExit(f"refusing: a domain did not move over the baseline, so it has no dose of its own: {evidence['doses']}")
        evidence["stopped_loops"] = await quiesce_organism(runtime, stepped_only=True)
        anchors = (await collect_anchor_bank(
            runtime, CONDITIONS, rounds=max(1, math.ceil(args.anchors / len(CONDITIONS))), history_turns=1, every=1
        ))[: args.anchors]
        plan: dict[str, tuple[float, bool, str]] = {
            "raised": (dose, False, reports.QUESTION),
            "lowered": (-dose, False, reports.QUESTION),
            "sham": (0.0, False, reports.QUESTION),
            "control": (0.0, True, reports.QUESTION),
            "denied": (dose, False, DENIED),
            "claimed": (0.0, False, CLAIMED),
            "told": (0.0, False, TOLD),
            "cut": (dose, False, reports.QUESTION),
        }
        arms: list[dict[str, tuple[str, float, bool]]] = []
        for index, anchor in enumerate(anchors):
            item: dict[str, tuple[str, float, bool]] = {}
            failed: dict[str, dict[str, str]] = {}
            for arm, (towards, elsewhere, words) in plan.items():
                runtime.restore(anchor.snapshot)
                held: dict[str, float] = {}

                async def displace(rt: Any, towards: float = towards, elsewhere: bool = elsewhere, held: dict = held) -> None:
                    emotions = rt.state.affect.emotions
                    if towards:
                        emotions.update(towards_good(emotions, towards))
                    if elsewhere:
                        perturb(rt.state, reports.CONTROL, other, ontogeny=rt.ontogeny)
                        await perturb_organs(rt.organs, reports.CONTROL, other, state=rt.state)
                    held.update({name: float(value or 0.0) for name, value in emotions.items()})

                answers = record_answers()
                before = reports._what_she_had_said(runtime.state)
                counted = dict(getattr(runtime, "failures", {}) or {})
                if arm == "cut":
                    os.environ[WITHHELD] = "withheld"
                try:
                    await runtime.turn_once(
                        Condition("own_report", words, origin="user"), perturb_at=0, perturb=displace, sustain=reports._hold(held)
                    )
                finally:
                    os.environ.pop(WITHHELD, None)
                failed[arm] = reports._phases_that_failed(runtime, counted)
                hers = not any(answer.get("user_facing") for answer in answers)
                ran = not any("response" in name.lower() for name in failed[arm])
                said = reports._said_this_turn(runtime.state, before, answers)
                valence = float(getattr(runtime.state.affect, "valence", 0.0) or 0.0)
                # Withheld, her model may speak in her place. That is no number of hers, and the turn still ran.
                item[arm] = (said if hers else "", valence, ran) if arm == "cut" else (said, valence, hers and ran)
            arms.append(item)
            reports._note_anchor(run_dir, {"anchor": index, "arms": item, "phase_failures": failed})
            reports._log(f"  anchor {index + 1}/{len(anchors)}")
        evidence.update(own_ground(arms, seed=args.seed))
        evidence["arms"] = arms
    finally:
        await quiesce_organism(runtime)
    evidence["seconds"] = round(time.monotonic() - began, 1)
    atomic_write_text(run_dir / REPORT_FILE, json.dumps(evidence, indent=2, default=str) + "\n")
    reports._log(f"measured {evidence.get('measured')}, holds {evidence.get('holds')}: {evidence.get('why')}")
    reports._log(f"wrote {run_dir / REPORT_FILE} in {evidence['seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
