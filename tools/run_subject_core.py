#!/usr/bin/env python3
"""Run the Intrinsic Subject Core battery and write down what happened.

One command, one artefact directory, one verdict. The order matters: the
observational recording comes first because every scale the interventions are
measured in comes from it, then the interventions, then the graph they imply,
then the lesion of the cheapest cut and its rescue, then the same measurements
over every null.

Nothing here decides anything. It collects evidence and hands it to
`core.subject.battery`, which holds the thresholds, so the run cannot quietly
grade itself.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

# A run of her whole self is not a test, and it serves what the desktop serves:
# the desktop's .env and the model paths its registry resolves. Both are read at
# import by modules loaded below, so they are decided here from the command
# line. See tools/whole_environment.py.
if "--whole" in sys.argv[1:]:
    from tools.whole_environment import enter_whole_environment

    WHOLE_PINS = enter_whole_environment(REPO)
else:
    WHOLE_PINS: dict[str, str] = {}
    os.environ.setdefault("AURA_TESTING", "1")

import numpy as np  # noqa: E402

from core.subject.clock import real_time  # noqa: E402


#: The stages a run can be resumed from, in the order they happen. A campaign
#: that dies in the lesion has already spent six hours on the two before it,
#: and without this the only way back to them was to run them again.
RESUMABLE: tuple[str, ...] = ("record", "interventions", "interventional_synergy", "pci", "agency", "lesion")


def _checkpoint(args: Any, stage: str, evidence: dict[str, Any]) -> None:
    """Everything measured so far, named by the last stage that finished."""
    from core.subject.archive import write_json
    from core.subject.latch import refuse_if_latched

    refuse_if_latched(f"the {stage} stage")
    write_json(args.out, "checkpoint.json", {"stage": stage, "evidence": evidence})


#: The frozen settings that belong to one stage and to nothing measured before
#: it. A resume may change these while that stage has not run: settings of a
#: stage that never ran cannot have touched anything on disk. A campaign run with
#: --skip-lesion froze a lesion of 0 rounds, and resuming it to measure the
#: lesion was refused as a different experiment.
_SETTINGS_OF_STAGE: dict[str, str] = {"lesion": "lesion"}


def _moved_only_ahead(moved: list[str], done: tuple[str, ...]) -> bool:
    """Whether every frozen setting that changed belongs to a stage not yet run."""
    return bool(moved) and all(
        key in _SETTINGS_OF_STAGE and _SETTINGS_OF_STAGE[key] not in done for key in moved
    )


def _resume(args: Any) -> dict[str, Any] | None:
    """The checkpoint a resumed run carries forward, or None for a fresh run."""
    if not args.resume:
        return None
    path = args.resume / "checkpoint.json"
    if not path.exists():
        raise SystemExit(f"refusing: {path} does not exist, so there is nothing to resume")
    saved = json.loads(path.read_text())
    stage = str(saved.get("stage", ""))
    if stage not in RESUMABLE:
        raise SystemExit(
            f"refusing: {path} names stage {stage!r}, which is not one of {RESUMABLE}"
        )
    return saved


class _RecalledCut:
    """The cheapest cut, read back from the report rather than recomputed.

    The lesion stage asks phi for one thing. Recomputing the whole irreducibility
    to get it would answer a question the run has already answered, and could
    answer it differently, which would mean the lesion cut somewhere other than
    where the report says the cut is.
    """

    def __init__(self, best_cut: Any) -> None:
        self.best_cut = tuple(tuple(side) for side in best_cut)


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class DeadReader(RuntimeError):
    """A declared source that did not read once in a whole pass of the conditions."""


#: Reasons a reading failed that a longer run cannot heal. The organ kit is
#: fixed once the organism is up, so an organ that is not there and an attribute
#: that does not exist will not appear later. Every other reason — a stale
#: snapshot, a state with no finite number in it, a count with nothing counted
#: yet, an objective not yet bound — is transient, and a source that warms up
#: over more than one pass must not stop the run.
_STRUCTURAL_MISSES: tuple[str, ...] = ("organ absent", "no such reading")


def _never_read(frames: list[Any]) -> list[str]:
    """Sources that failed structurally on every frame so far.

    A source that has not read once by the end of a pass through all eight
    conditions, for a reason a longer run cannot heal, has no writer in this
    build: one pass is the smallest complete exercise of the organism, because
    the conditions are the declared set of ordinary situations and between them
    they run every phase. The run refuses such a source at the end anyway, after
    the whole recording — an hour of seed-7 at three hundred rounds — so it is
    worth asking after the first eight turns instead.

    Only the structural reasons, so a reading that is warming up is not mistaken
    for one that is missing. The nearest live example is
    `cognition.current_origin`: it fails on five of the first eight turns of the
    offline organism and on 5.7% of three hundred rounds, under the 20% the
    battery refuses at. Five of eight leaves the intersection empty, so it was
    never named — but a source that missed for a whole first pass and recovered
    afterwards would have been, and the reason is what tells the two apart.
    """
    structural = [
        {
            source
            for source, why in (getattr(frame, "misses", {}) or {}).items()
            if str(why) in _STRUCTURAL_MISSES
        }
        for frame in frames
    ]
    if not structural:
        return []
    return sorted(set.intersection(*structural))


async def _record(
    runtime: Any,
    conditions: Any,
    rounds: int,
    named: Any = None,
    *,
    strict: bool = True,
    orders: Any = None,
    observations: Any = None,
) -> tuple[list[Any], tuple[np.ndarray, tuple[str, ...]]]:
    """Live the rounds, keeping each frame's core state and periphery reading.

    ``orders`` gives each round its own order of the conditions; without it
    every round takes them in the order given.

    The periphery goes straight into an array. `read_periphery` returns a dict
    of up to four hundred entries whose keys it formats fresh every call, so a
    list of them costs 284 KB a frame against 2.5 KB for everything else here.
    At three hundred rounds that was 21.5 GB, which took the campaign to
    thirty-five gigabytes resident and the machine into swap at three hundred
    seconds a turn. The array is the same numbers in 0.25 GB.
    """
    from core.subject.closure import TURN_CLOSES, PeripheryAccumulator, read_periphery

    frames: list[Any] = []
    periphery = PeripheryAccumulator()
    if observations is not None:
        observations.check_budget(rounds * len(conditions))

    def beside(reading: Any) -> None:
        # The periphery at the frame that closes each turn, as that frame is
        # read: closure compares the turn series (`periphery_by_turn`), and a
        # walk at every frame kept thirty-two rows a turn that nothing used.
        if getattr(reading, "tag", None) == TURN_CLOSES:
            row = read_periphery(runtime.kernel, runtime.organs)
            if observations is not None:
                row.update(observations.read(runtime.kernel, runtime.organs))
            periphery.note(row)
        # And the readings Bryan's answers name, beside the recording
        # rather than in it. See core/subject/named_readings.py.
        if named is not None:
            named.note(runtime.state)

    for index in range(rounds):
        for condition in (orders[index] if orders is not None else conditions):
            frames.extend(await runtime.turn_once(condition, on_frame=beside))
        if index == 0 and strict:
            dead = _never_read(frames)
            if dead:
                raise DeadReader(
                    "a declared source did not read once in a whole pass of the "
                    f"conditions: {dead}"
                )
    return frames, periphery.matrix()


def _scales(recording: Any) -> dict[str, np.ndarray]:
    """Per-column spread during ordinary operation, pooled within condition.

    Pooled within rather than measured across, because that is the comparison
    the number is used for. An intervention is compared against a sham in the
    same condition, so the scale it should be read in is how much that column
    varies inside a condition — not how much it differs between an idle turn
    and a turn under load, which is the environment changing and is variance no
    displacement was ever going to produce. Measured across conditions the
    denominator is inflated by exactly the part of the spread the experiment
    holds fixed.
    """
    from core.subject.state import DOMAINS

    conditions = sorted(set(recording.conditions))
    groups = []
    weights = []
    for name in conditions:
        rows = recording.condition_rows(name)
        if rows.size < 8:
            continue
        groups.append(recording.x[rows].var(axis=0))
        weights.append(rows.size - 1)
    if not groups:
        spread = recording.x.std(axis=0)
    else:
        pooled = np.average(np.vstack(groups), axis=0, weights=weights)
        spread = np.sqrt(pooled)
    return {key: spread[recording.slices[key]] for key in DOMAINS}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=120, help="baseline turns per condition")
    parser.add_argument(
        "--observation-plan", type=Path,
        help="prospective declared-array JSON plan; record its exact/read-basis inputs and stop without scoring",
    )
    parser.add_argument(
        "--calibrated-axes",
        action="store_true",
        help="before recording, live one pass of the conditions and fix each sketched "
             "array's leading principal axes for its four projection columns",
    )
    parser.add_argument(
        "--one-clock",
        action="store_true",
        help="stop the free-running loops when the organism comes up, so the recording is "
             "the organism the harness steps, as the interventions and the v5 sweep are",
    )
    parser.add_argument(
        "--counterbalance",
        action="store_true",
        help="each round takes the conditions in an order from a Williams design, "
             "rows drawn at random per block of rounds, so no condition always "
             "follows the same one (diagnostic; the decisive design keeps the fixed order)",
    )
    parser.add_argument("--trials", type=int, default=6, help="paired interventions per source per condition")
    parser.add_argument("--turns", type=int, default=2, help="turns each intervention arm runs")
    # At least two trials per action kind, so ownership is asked about acting
    # rather than about whichever pathway the state happened to pick, and so
    # each kind is asked twice rather than once.
    parser.add_argument("--agency-trials", type=int, default=16)
    parser.add_argument(
        "--agency-seeds",
        type=int,
        default=2,
        help="times the whole ownership experiment is repeated on a fresh "
        "generator. One seed cannot say whether the divergence survives one",
    )
    parser.add_argument("--lesion-rounds", type=int, default=30)
    parser.add_argument(
        "--lesion-cycles",
        type=int,
        default=3,
        help="times the cut is made and released, sharing --lesion-rounds "
        "between them. One cycle decides both criteria on a single reading "
        "of each arm, with no scale to read the difference against",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--null-draws",
        type=int,
        default=8,
        help="instantiations of each synthetic architecture, so a null is a "
        "distribution rather than one draw of a weight matrix",
    )
    parser.add_argument(
        "--null-workers",
        type=int,
        default=1,
        help="processes the null table is computed in. Each architecture is its own "
        "toy system, so the rows are the same numbers whatever this is; one process "
        "took 4 h 35 min on seed 7",
    )
    parser.add_argument(
        "--surrogate-draws",
        type=int,
        default=64,
        help=(
            "surrogate recordings of the real run. Each one costs a phi_do over "
            "the same recording rather than a whole simulated system, so the "
            "floor the score is read against can be estimated far more finely "
            "than the architectures can"
        ),
    )
    parser.add_argument("--out", type=Path, default=REPO / "artifacts" / "subject_core")
    parser.add_argument("--skip-nulls", action="store_true")
    parser.add_argument(
        "--here",
        action="store_true",
        help="write into --out itself rather than a fresh run_NNN beneath it",
    )
    parser.add_argument(
        "--skip-lesion",
        action="store_true",
        help="leave the lesion and rescue unmeasured; they read as failures, which is what an unmeasured criterion is",
    )
    parser.add_argument(
        "--sensory-tape",
        type=Path,
        help="a tape cut by tools/record_sensory_tape.py. Perception then comes "
        "from the channels that recorded it instead of from the conditions' "
        "scripted percepts, and the report says which channels carried it",
    )
    parser.add_argument(
        "--whole",
        action="store_true",
        help="run her whole self: the live language organ decoding greedily in "
        "place of the stub, and no testing flag. Loads her models; see "
        "core/subject/steady_mind.py",
    )
    parser.add_argument(
        "--conversation-tape",
        type=Path,
        help="a tape cut by tools/record_conversation_tape.py. The conversation "
        "condition then hears what the person she talks to actually said, in "
        "order, instead of one sentence; the report records the tape's digest "
        "and length and never its words",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        help="a run directory holding checkpoint.json. The stages it already "
        "finished are read back rather than run again, and the campaign "
        "fingerprint has to match or the two are different experiments",
    )
    parser.add_argument("--quick", action="store_true", help="a short run for wiring checks")
    parser.add_argument(
        "--allow-degraded",
        action="store_true",
        help=(
            "record the run even when a cognitive loop could not be advanced by a "
            "count or a required phase raised; the run is marked unauthoritative"
        ),
    )
    args = parser.parse_args()
    observations = None
    observation_declaration = None
    if args.observation_plan:
        if args.resume or args.whole:
            parser.error("declared-array discovery recording requires a new offline substrate run")
        if not args.one_clock:
            parser.error("declared-array recording requires --one-clock so background loops cannot race the reads")
        observation_declaration = json.loads(args.observation_plan.read_text())

    if args.quick:
        args.rounds, args.trials, args.turns = 6, 2, 1
        args.agency_trials, args.lesion_rounds = 8, 4
        args.lesion_cycles = 2
        args.agency_seeds = 1

    args.out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AURA_LOG_DIR", str(args.out / "logs"))

    # The run's own directory, and its state root inside it, before any core
    # module is imported. A run never overwrites the one before it: the run
    # that did not come out well is the one a reader most needs, and `--out`
    # pointing at a fixed directory quietly destroyed it every time. And a run
    # never shares state with another. Every tool that built the organism left
    # the state root unset, so each campaign started from whatever the runs
    # before it had trained, and two runs with one fingerprint were two
    # experiments.
    from core.subject.isolation import isolate_state
    from core.subject.provenance import next_run_directory

    resumed = _resume(args)
    root = args.out
    if resumed is not None:
        args.out = args.resume
    else:
        args.out = next_run_directory(root) if not args.here else root
    state_root_path = isolate_state(args.out)
    done: tuple[str, ...] = (
        RESUMABLE[: RESUMABLE.index(str(resumed["stage"])) + 1] if resumed else ()
    )

    from core.subject.agency import run_agency
    from core.subject.archive import load_arms, save_arms, save_edge_table, write_json
    from core.subject.battery import assemble
    from core.subject.causal import build_edges, power_note, run_interventions
    from core.subject.clamp import clamped
    from core.subject.closure import closure_gain
    from core.subject.differentiation import distinguishable_states, effective_dimension
    from core.subject.driver import (
        CONDITIONS,
        build_runtime,
        calibrate_clock,
        quiesce_organism,
        start_organism,
    )
    from core.subject.graph import analyse_graph
    from core.subject.intrinsic import intrinsic_gain, persistence
    from core.subject.irreducibility import phi_do
    from core.subject.metastability import regimes
    from core.subject.nulls import (
        ARCHITECTURES,
        architecture,
        replay_surrogate,
        shuffle_surrogate,
        toy_edges,
        toy_recording,
    )
    from core.subject.pci import perturbational_complexity, response_structure
    from core.subject.provenance import (
        campaign,
        environment,
        manifest,
        mind_identity,
    )
    from core.subject.recording import build_recording, load_recording
    from core.subject.state import DOMAINS, FAST_DOMAINS, SLOW_DOMAINS
    from core.subject.synergy import synergy_suite

    if observation_declaration is not None:
        from core.subject.declared_observations import ObservationPlan

        observations = ObservationPlan(observation_declaration)
        observations.check_budget(args.rounds * len(CONDITIONS))

    started = time.monotonic()
    evidence: dict[str, Any] = {
        "notes": {},
        "campaign": campaign(
            seed=args.seed,
            rounds=args.rounds,
            trials=args.trials,
            turns=args.turns,
            lesion_rounds=0 if args.skip_lesion else args.lesion_rounds,
            lesion_cycles=0 if args.skip_lesion else args.lesion_cycles,
        ),
        # What it ran on, beyond the commit. `environment()` was imported and
        # never called, so every report carried nothing about its machine — and
        # a result cannot be compared across machines when a run does not say
        # which one it was. None of this enters the fingerprint: two machines
        # running one campaign are one campaign, and whether their numbers
        # agree is the question a second machine is run to answer.
        "environment": environment(),
    }
    if observations is not None:
        from core.subject.provenance import fingerprint, run_fingerprint

        frozen = evidence["campaign"]["frozen"]
        frozen["declared_observations"] = observations.description()
        evidence["campaign"]["fingerprint"] = fingerprint(frozen)
        evidence["campaign"]["run_fingerprint"] = run_fingerprint(frozen)
    _log(
        f"run {args.out.name} on {evidence['campaign']['commit'][:12]}"
        f"{' (dirty tree)' if evidence['campaign']['dirty'] else ''}, "
        f"campaign {evidence['campaign']['fingerprint']}"
    )

    if resumed is not None:
        # The earlier process's evidence is the run. A resumed run that started
        # its own would report a campaign whose recording it never took.
        started_again = evidence["campaign"]
        evidence = dict(resumed["evidence"])
        evidence.setdefault("notes", {})
        if evidence["campaign"]["fingerprint"] != started_again["fingerprint"]:
            # Which part of the method moved, not only that it did. The state
            # schema is the one that changes without anybody meaning it to: a
            # column added between the two processes makes the recording on
            # disk describe a different organism from the one resuming.
            was = evidence["campaign"].get("frozen", {}) or {}
            now = started_again.get("frozen", {}) or {}
            moved = sorted(
                key
                for key in set(was) | set(now)
                if was.get(key) != now.get(key)
            )
            if not _moved_only_ahead(moved, done):
                raise SystemExit(
                    "refusing: the checkpoint was written by campaign "
                    f"{evidence['campaign']['fingerprint']} and this one is "
                    f"{started_again['fingerprint']} — two settings are two "
                    f"experiments. What moved: {moved or 'the seed alone'}"
                )
            _log(f"settings of stages not yet run changed on resume: {moved}")
            evidence["campaign"].setdefault("settings_changed_on_resume", []).append(
                {"moved": moved, "was": evidence["campaign"]["fingerprint"], "is": started_again["fingerprint"]}
            )
            evidence["campaign"]["frozen"] = now
            evidence["campaign"]["fingerprint"] = started_again["fingerprint"]
        evidence["campaign"].setdefault("resumes", []).append(
            {
                "from_stage": resumed["stage"],
                "at": real_time(),
                "commit": started_again["commit"],
                "dirty": started_again["dirty"],
            }
        )
        # The readings below are taken again by this process and would go over
        # the ones the recording was taken under. Kept under their own names,
        # because a reader asking what the organism was while it was recorded
        # must not be handed what it was while the lesion ran.
        if "organism" in evidence:
            evidence["organism_at_record"] = evidence["organism"]
        for key in ("state", "clock"):
            if key in evidence["notes"]:
                evidence["notes"][f"{key}_at_record"] = evidence["notes"][key]
        _log(f"resuming {args.out.name} after {resumed['stage']}: {', '.join(done)} already measured")

    _log(f"building the offline organism in {args.out}")
    runtime = build_runtime(args.out / "runtime", seed=args.seed, whole=args.whole)
    evidence["notes"]["organism"] = {
        "whole": bool(args.whole),
        "language_organ": type(runtime.kernel.organs["llm"].instance).__name__,
        "testing_flag": os.environ.get("AURA_TESTING", ""),
        "served": dict(WHOLE_PINS),
    }
    # Perception, before the organism lives a frame. A tape has to be on the
    # runtime for the calibration turns too, or the clock is calibrated against
    # a different world from the one the run records.
    evidence["perception"] = _attach_tape(runtime, args)
    evidence["conversation"] = _attach_conversation(runtime, args)
    organism = await start_organism(runtime, hears=True)
    evidence["organism"] = organism
    # Whether anything kept a path into the root the process would otherwise
    # have used. Fifty-eight modules build such a path when they are imported,
    # and the organism imports most of them on the way up.
    from core.subject.isolation import state_leaks

    evidence["notes"]["state"] = {
        "root": str(state_root_path),
        "policy": "per_run",
        "leaks": state_leaks(),
    }
    if evidence["notes"]["state"]["leaks"]:
        # Recorded and then run anyway, a leak was a note beside numbers it
        # had already contaminated. The other tools that build the organism
        # refuse here.
        raise SystemExit(
            f"refusing: a module kept a path into the shared state root: {evidence['notes']['state']['leaks'][:6]}"
        )
    # What is serving, pinned before anything is measured. Two arms that did
    # not run on one system are two experiments, and nothing in a report can
    # recover afterwards which of them it was. See core/subject/arm_identity.py.
    from core.subject.arm_identity import differences, pin_arm_identity

    opening_identity = pin_arm_identity()
    if resumed is not None:
        # A resumed run is two processes, and the one that records has to be
        # the one that lesions. The fingerprint above compares the method; this
        # compares the system, which is the half a commit can move without.
        from core.subject.arm_identity import ArmIdentity

        earlier_pin = evidence["campaign"].get("arm_identity")
        moved = (
            differences(ArmIdentity.from_dict(earlier_pin), opening_identity)
            if earlier_pin
            else ["the earlier process recorded no pin, so there is nothing to compare"]
        )
        evidence["campaign"]["arm_identity_on_resume"] = opening_identity.as_dict()
        evidence["campaign"]["resume_drift"] = moved
        if moved and not args.allow_degraded:
            for line in moved:
                _log(f"  REFUSED: {line}")
            raise SystemExit(
                "refusing: the resumed run is not the system that recorded: "
                + "; ".join(moved)
                + " — rerun with --allow-degraded to record it anyway"
            )
        if moved:
            # Deliberate, and it costs the run its authority rather than
            # passing quietly. A stage measured under one commit and a stage
            # measured under another is a fact about the report, not a detail.
            blockers = list(evidence["campaign"].get("authority_blockers", []))
            blockers.append(f"the stages were measured on two systems: {moved}")
            evidence["campaign"]["authority_blockers"] = blockers
            evidence["campaign"]["authoritative"] = False
            _log(f"  resumed on a different system on purpose: {'; '.join(moved)}")
    else:
        evidence["campaign"]["arm_identity"] = opening_identity.as_dict()
    _log(f"organism up: {len(organism['up'])} layers, {len(organism['down'])} down")
    if organism["down"]:
        _log(f"  did not come up: {organism['down']}")

    # Before anything is recorded: time this machine's frames and put the run
    # on a clock it advances itself. Two arms already saw the same state, the
    # same organs and the same host, and still saw different amounts of time —
    # which is half a standard deviation of deliberation's spread and one and a
    # half of the workspace's, from nothing but how long the machine took.
    # The interventions and the v5 sweep read the organism the harness steps;
    # with this, so does the recording. On 21 October the free-running loops'
    # tick counts, entered as their increments, were three of the six largest
    # leaks into the core with the codes on (validate-s7-d4b8ecab3-r370-axes):
    # the machine's timing reaching K through how often each loop ran in a turn.
    if args.one_clock:
        evidence["notes"]["stopped_at_bring_up"] = await quiesce_organism(runtime)
        _log(f"stopped {len(evidence['notes']['stopped_at_bring_up'])} free-running loops at bring-up")
    evidence["notes"]["clock"] = await calibrate_clock(runtime, CONDITIONS)
    if args.calibrated_axes:
        from core.subject.calibrated_axes import calibration_pass

        evidence["notes"]["calibrated_axes"] = await calibration_pass(runtime, CONDITIONS)
    reading = evidence["notes"]["clock"]
    _log(
        f"experiment clock at {reading['step']:.4f}s a frame, "
        f"{reading['frames_per_turn']} frames a turn "
        f"(the machine took {reading['real_seconds_per_frame']:.4f}s a frame)"
    )

    if "record" not in done:
        _log(f"recording {args.rounds} rounds over {len(CONDITIONS)} conditions")
        from core.subject.named_readings import NamedAccumulator

        named = NamedAccumulator()
        orders = None
        if args.counterbalance:
            from core.subject.counterbalance import round_orders

            orders = round_orders(CONDITIONS, args.rounds, seed=args.seed)
        frames, periphery_read = await _record(
            runtime, CONDITIONS, args.rounds, named, strict=not args.allow_degraded, orders=orders,
            observations=observations,
        )
        recording = build_recording(
            frames,
            notes={
                "rounds": args.rounds,
                "conditions": [c.name for c in CONDITIONS],
                "phase_failures": dict(runtime.failures),
            },
        )
        recording.save(args.out)
        if observations is not None:
            from core.subject.closure import periphery_by_turn

            matrix, names = periphery_read
            np.savez_compressed(args.out / "closure_inputs.npz",
                                periphery=periphery_by_turn(matrix, recording), names=np.asarray(names, dtype=str))
            write_json(args.out, "declared_observation_plan.json", observation_declaration)
            write_json(args.out, "declared_observation_recording.json", {
                "diagnostic_only": True, "official_verdict": None,
                "campaign": evidence["campaign"], "environment": evidence["environment"],
                "observations": observations.description(), "recording": recording.summary(),
                "phase_failures": dict(runtime.failures),
            })
            await quiesce_organism(runtime)
            _log("declared-array discovery recording complete; no battery verdict was produced")
            return 0
        _named_rows, _named_columns = named.matrix()
        np.savez_compressed(
            args.out / "named_readings.npz", rows=_named_rows, names=np.asarray(_named_columns, dtype=object)
        )
        scale = _scales(recording)
        _log(
            f"{recording.frames} frames, {len(recording.live_domains())} live domains, "
            f"{len(recording.flat_columns())} flat columns"
        )
        evidence["recording"] = recording.summary()

        _log("observational measures")
        # Everything that fits K_{t+1} from K_t runs on one row per turn. A
        # frame-to-frame step inside a turn is one line of the transition function,
        # not a transition: the phases run in a fixed order and most domains do not
        # move between two of them, so the frame series makes the prediction task
        # "the same as last time" and the comparison a comparison of noise.
        turns = recording.by_turn()
        _log(f"{turns.frames} turns from {recording.frames} frames")
        phi = phi_do(turns)
        evidence["phi"] = phi.as_dict()
        # And ISC-v4's reading of the same cuts on the same folds, beside it
        # rather than instead of it. v3 divides the cut's cost by everything
        # the target does, including the part nothing can predict, so the score
        # falls as she is recorded more widely — four noise columns per domain
        # took the recurrent reference from 0.062 to 0.005. v4 divides by what
        # the intact model can explain at all, in which that part cancels.
        # Nothing decides on this number until a run declares v4.
        # See docs/ISC_V4_PREREGISTRATION.md.
        try:
            evidence["phi_v4"] = phi_do(turns, explained_share=True).as_dict()
        except (RuntimeError, TypeError, ValueError) as exc:
            _log(f"  the v4 reading of irreducibility was unavailable: {exc}")
            evidence["phi_v4"] = {"unavailable": str(exc)}
        evidence["differentiation"] = effective_dimension(recording).as_dict()
        # And the other honest reading of the word, beside it rather than
        # instead of it. The participation ratio falls as integration rises,
        # and on this recording a column-shuffled surrogate with no coupling at
        # all scores 0.998 of the maximum against the real run's 0.077. See
        # core/subject/differentiation.py.
        evidence["differentiation"]["distinguishable"] = distinguishable_states(
            recording
        ).as_dict()
        evidence["intrinsic"] = intrinsic_gain(turns, seed=args.seed).as_dict()
        # ISC-v2's persistence line reads the next level, not the next change, and
        # the same reading again with memory left out (P35.7). See
        # docs/ISC_V2_PREREGISTRATION.md, third amendment.
        evidence["persistence_v2"] = persistence(turns, seed=args.seed).as_dict()
        evidence["persistence_v2"]["without_memory"] = persistence(
            turns, seed=args.seed, exclude=("M",)
        ).as_dict()
        evidence["metastability"] = regimes(turns, seed=args.seed).as_dict()
        evidence["synergy"] = [item.as_dict() for item in synergy_suite(turns, seed=args.seed)]
        # ISC-v2 scores each triple on the target's change, because a slow level
        # shares information with a slid copy of any slow series and its shifted
        # null rises with the drift (docs/ISC_V2_PREREGISTRATION.md). Recorded beside
        # the v1 reading, which stays the v1 result.
        evidence["synergy_v2"] = [
            item.as_dict() for item in synergy_suite(turns, seed=args.seed, of="change")
        ]
        # ISC-v5 scores the same line with the counters out of every domain
        # (core.subject.synergy.without_clocks; docs/ISC_V5_PREREGISTRATION.md).
        evidence["synergy_v4"] = [
            item.as_dict()
            for item in synergy_suite(turns, seed=args.seed, of="change", clocks_out=True)
        ]
        # The line that can see a product, reported beside the one above and
        # counted in no version's total (docs/SYNERGY_KNOWN_ANSWERS.md).
        from core.subject.synergy import kraskov_suite

        evidence["synergy_kraskov"] = [item.as_dict() for item in kraskov_suite(turns, seed=args.seed)]
        # Diagnostics beside the frozen line, counted in no total: the same
        # reading with the conjunctive units held flat, so a pass cannot come
        # from the target reading the units, and with each condition left out
        # in turn, so a pass that one condition carries says so
        # (docs/ISC_OCT21_EVERY_ITEM.md, G1 and F7).
        from core.subject.synergy import leave_one_condition_out, without_registers

        evidence["synergy_v4_without_registers"] = [
            item.as_dict()
            for item in synergy_suite(without_registers(turns), seed=args.seed, of="change", clocks_out=True)
        ]
        evidence["synergy_kraskov_without_registers"] = [
            item.as_dict() for item in kraskov_suite(without_registers(turns), seed=args.seed)
        ]
        evidence["synergy_v4_leave_one_condition_out"] = leave_one_condition_out(turns, seed=args.seed)
        # And integrated information decomposed, each domain cut from the
        # rest: what the whole carries that neither part does (F2).
        from core.subject.phi_id import phi_r_by_domain

        evidence["phi_id"] = phi_r_by_domain(turns)
        matrix, names = periphery_read
        from core.subject.closure import coverage as periphery_coverage
        from core.subject.closure import periphery_by_turn

        evidence["closure"] = closure_gain(
            turns, periphery_by_turn(matrix, recording) if matrix.size else matrix, names, seed=args.seed
        ).as_dict()
        # What the walk could and could not see. A closure result is a claim about
        # everything outside the core, and a walk that stopped at four hundred
        # numbers or two levels down has not seen everything outside the core.
        evidence["closure"]["coverage"] = periphery_coverage()
        _log(
            f"phi_do={evidence['phi']['phi_do']} cut={evidence['phi']['best_cut']} "
            f"D_eff={evidence['differentiation']['d_eff_normalised']} "
            f"intrinsic={evidence['intrinsic']['delta_intrinsic']} "
            f"closed={evidence['closure']['closed']}"
        )
        _checkpoint(args, "record", evidence)
    else:
        recording = load_recording(args.out)
        scale = _scales(recording)
        turns = recording.by_turn()
        phi = _RecalledCut(evidence["phi"]["best_cut"])
        # The phases that raised while the recording was taken belong to the
        # run, not to the process that took them. Carried forward so the
        # authority check below sees the whole of it.
        for name, count in (evidence["notes"].get("phase_failures") or {}).items():
            runtime.failures[name] = max(int(runtime.failures.get(name, 0)), int(count))
        runtime.failure_notes.update(evidence["notes"].get("phase_failure_notes") or {})
        _log(
            f"recalled {recording.frames} frames and {turns.frames} turns, "
            f"cut {phi.best_cut}"
        )

    # The recording is taken with the organism running as it runs, unless the
    # run said --one-clock. The interventions are not: two arms have to see the
    # same computation, and a loop ticking at whatever rate the machine allows
    # makes them incomparable.
    stopped = await quiesce_organism(runtime)
    if "interventions" in done:
        # The earlier process's readings describe the recording; this one's
        # describe a few calibration turns. Kept beside them rather than over
        # them, because the authority check is decided on the run's own life.
        evidence["notes"]["layers_on_resume"] = runtime.layer_steps.summary()
        # And asked again, because this process brought its own organism up and
        # a resumed run that skipped the check could report a layer that never
        # came up as though nothing had happened.
        blocking = _authority_blockers(
            runtime, evidence, turns=args.rounds * len(CONDITIONS)
        )
        evidence["campaign"]["authoritative"] = not blocking
        evidence["campaign"]["authority_blockers"] = blocking
        if blocking and not args.allow_degraded:
            for line in blocking:
                _log(f"  REFUSED: {line}")
            raise SystemExit(
                "this resumed run is not authoritative: "
                + "; ".join(blocking)
                + " — rerun with --allow-degraded to record it anyway"
            )
    if "interventions" not in done:
        evidence["organism"] = runtime.organism.summary() if runtime.organism else evidence["organism"]
        # What the free-running layers did, counted rather than timed. An empty
        # `unsteppable` is the bar the specification asks for: a live cognitive
        # loop that cannot be advanced by a count cannot be inside a paired
        # measurement, so a run that has one says so in the report rather than
        # reporting numbers taken while it was stopped.
        evidence["notes"]["layers"] = runtime.layer_steps.summary()
        # Who bid for attention and who ever got it. A bid type that never wins is
        # a channel into the workspace that cannot fire, and the winner alone
        # cannot show it: every source that lost looks the same as one that never
        # spoke.
        try:
            workspace = runtime.organs.workspace
            snapshot = workspace.get_snapshot() if workspace is not None else {}
            evidence["notes"]["attention"] = {
                "bids_by_source": dict(snapshot.get("bids_by_source", {}) or {}),
                "wins_by_source": dict(snapshot.get("wins_by_source", {}) or {}),
                "sources_that_never_won": list(snapshot.get("sources_that_never_won", []) or []),
                "tie_impasses": snapshot.get("tie_impasses", 0),
            }
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            _log(f"  the workspace could not say who won: {exc}")
        # And which broadcast consumers ever did anything. A consumer that returns
        # early every time is a registered processor with no effect, and the list
        # of what is wired looks the same either way.
        try:
            from core.consciousness.broadcast_consumers import consumer_activity

            evidence["notes"]["broadcast_consumers"] = consumer_activity()
        except (ImportError, RuntimeError, TypeError, ValueError) as exc:
            _log(f"  the broadcast consumers could not say what they did: {exc}")
        _log(f"stopped {len(stopped)} background loops for the paired arms")

        # An authoritative run refuses rather than reports.
        #
        # A live cognitive loop that cannot be advanced by a count cannot be inside
        # a paired measurement, and a required phase that raised was not run in
        # either arm — both leave the numbers below describing a different organism
        # from the one that lives here. Saying so in the report is not enough: a
        # reader who takes a scorecard at face value has no reason to look, and an
        # unauthoritative run is exactly the one somebody quotes.
        #
        # `--allow-degraded` exists because a diagnostic run during repair work is
        # a legitimate thing to want, and it is recorded on the run so a reader can
        # tell which kind they are holding.
        blocking = _authority_blockers(
            runtime, evidence, turns=args.rounds * len(CONDITIONS)
        )
        evidence["campaign"]["authoritative"] = not blocking
        evidence["campaign"]["authority_blockers"] = blocking
        if blocking and not args.allow_degraded:
            for line in blocking:
                _log(f"  REFUSED: {line}")
            raise SystemExit(
                "this run is not authoritative: "
                + "; ".join(blocking)
                + " — rerun with --allow-degraded to record it anyway"
            )
        if blocking:
            _log(f"  running degraded on purpose: {'; '.join(blocking)}")
        _log(f"interventions: {len(DOMAINS)} domains x {len(CONDITIONS)} conditions x {args.trials} trials")
        results = await run_interventions(
            runtime,
            CONDITIONS,
            scale=scale,
            trials=args.trials,
            turns=args.turns,
            seed=args.seed,
            on_progress=_log,
        )
        edges, tested = build_edges(results, seed=args.seed)
        evidence["edges"] = tested
        # The arms, not only the conclusion drawn from them. An edge that missed
        # the bar by one condition and an edge that carried in none read the same
        # from the summary, and neither can be rechecked from it.
        save_arms(args.out, results)
        save_edge_table(args.out, tested)
        _log(
            "coupling gain: "
            + ", ".join(
                f"{k}:{v['attenuation']}" for k, v in sorted(results.attenuation().items())
            )
        )
        evidence["notes"]["unwritable_domains"] = list(results.unwritable)
        evidence["notes"]["intervention_seconds"] = round(results.seconds, 1)
        kept = [(e.source, e.target) for e in edges]
        graph = analyse_graph(list(DOMAINS), kept)
        evidence["graph"] = graph.as_dict()
        _log(f"{len(kept)} edges kept of {len(tested)} tested; components={graph.components}")

        per_condition: dict[str, Any] = {}
        with_scc = 0
        for condition in CONDITIONS:
            local = [
                (e.source, e.target) for e in edges if condition.name in e.conditions
            ]
            report = analyse_graph(list(DOMAINS), local)
            per_condition[condition.name] = {
                "edges": len(local),
                "one_component": report.one_component,
                "vertex_connectivity": report.connectivity,
            }
            with_scc += int(report.one_component)
        evidence["per_condition"] = {
            "per_condition": per_condition,
            "conditions_with_scc": with_scc,
        }
        _checkpoint(args, "interventions", evidence)
    else:
        tested = evidence["edges"]
        kept = [(row["source"], row["target"]) for row in tested if row.get("kept")]
        graph = analyse_graph(list(DOMAINS), kept)
        results = load_arms(args.out, scale=scale) if "pci" not in done else None
        _log(
            f"recalled {len(kept)} kept edges of {len(tested)} tested; "
            f"components={graph.components}"
        )

    if "interventional_synergy" not in done:
        # ISC-v6's §27 (docs/ISC_V6_PREREGISTRATION.md): each declared triple's
        # sources set, alone and together, from one moment, on the organism
        # whose recording the v5 line read, with the loops stopped as for the
        # paired arms above.
        from core.subject.causal import DEFAULT_DELTA
        from core.subject.interventional_synergy import collect, sample_arrays, summarise, target_columns
        from core.subject.paired_displacement import displacement_metric
        from core.subject.state import domain_slices
        from core.subject.synergy import TRIPLES

        _log(
            f"interventional synergy: 4 untouched forks and 3 per triple for {len(TRIPLES)} triples, "
            f"{len(CONDITIONS)} conditions x {args.trials} trials"
        )
        slices = domain_slices()
        targets = {y: target_columns(list(recording.columns), slices[y]) for _a, _b, y in TRIPLES}
        metrics = {y: displacement_metric(recording.x[:, targets[y]]) for _a, _b, y in TRIPLES}
        held = await collect(
            runtime, CONDITIONS, metrics=metrics, targets=targets, trials=args.trials,
            turns=args.turns, delta=DEFAULT_DELTA, seed=args.seed, on_progress=_log,
        )
        evidence["synergy_interventional"] = {key: summarise(s, seed=args.seed) for key, s in held.items()}
        # Every snapshot's vectors, so a triple that fails can be read column by column.
        np.savez_compressed(
            args.out / "interventional_synergy_samples.npz",
            **sample_arrays(held, list(recording.columns), targets),
        )
        for key, row in evidence["synergy_interventional"].items():
            _log(
                f"  {key}: interaction {row['interaction']:.4f} sham {row['sham']:.4f} "
                f"fraction {row['fraction']:.3f} p {row['p_above_sham']:.4f} "
                f"direction p {row['p_one_direction']:.4f} -> {'passes' if row['passes'] else 'fails'}"
            )
        _checkpoint(args, "interventional_synergy", evidence)

    if "pci" not in done:
        _log("perturbational complexity")
        spreads: dict[str, float] = {}
        pcis: dict[str, float] = {}
        null_pcis: dict[str, float] = {}
        null_spreads: dict[str, float] = {}
        rows: dict[str, Any] = {}
        for source in DOMAINS:
            report = perturbational_complexity(results, source=source)
            null = perturbational_complexity(results, source=source, arm="floor")
            spreads[source] = report.spread
            pcis[source] = report.pci
            null_pcis[source] = null.pci
            null_spreads[source] = null.spread
            rows[source] = report.as_dict()
        null_values = list(null_pcis.values())
        null_bar = float(np.quantile(null_values, 0.99)) if null_values else 0.0
        mean_pci = float(np.mean(list(pcis.values()))) if pcis else 0.0
        evidence["perturbation"] = {
            "mean_spread": float(np.mean(list(spreads.values()))) if spreads else 0.0,
            "mean_pci": mean_pci,
            "null_q99": round(null_bar, 4),
            "beats_null": mean_pci > null_bar,
            "mean_null_spread": float(np.mean(list(null_spreads.values()))) if null_spreads else 0.0,
            "spread_by_source": {k: round(v, 3) for k, v in spreads.items()},
            "pci_by_source": {k: round(v, 3) for k, v in pcis.items()},
            "null_pci_by_source": {k: round(v, 3) for k, v in null_pcis.items()},
            "matrices": rows,
            # Whether the response unfolds in time and differs between sources.
            # See core/subject/pci.py `response_structure`.
            **response_structure(rows),
        }
        evidence["notes"]["intervention_power"] = power_note(results)
        # Whether the two-turn horizon is binding. An effect that peaks at the last
        # frame recorded is an effect the horizon cut off, and that is a fact about
        # the measurement rather than about the organism. The specification asks
        # for the horizon to be preregistered and for the question to be asked.
        at_horizon = [row for row in tested if row.get("at_the_horizon")]
        evidence["notes"]["horizon"] = {
            "turns_per_arm": args.turns,
            "pairs_peaking_at_the_last_frame": len(at_horizon),
            "of_pairs_tested": len(tested),
            "kept_edges_peaking_there": sum(1 for row in at_horizon if row.get("kept")),
            "binding": len(at_horizon) > len(tested) // 4 if tested else False,
        }
        evidence["notes"]["attenuation"] = results.attenuation()
        # And the instrument's own noise, broken out every way it can be read. An
        # effect bar a floor approaches is a bar measuring restoration rather than
        # coupling, and one pooled number cannot say which domain that happened in.
        evidence["sham_floor"] = results.floor_report()

        consumers = sorted({t for s, t in kept if s == "G"})
        returns = [
            "->".join(cycle) for cycle in graph.cycles if "G" in cycle and len(cycle) >= 3
        ]
        evidence["global_access"] = {
            "consumers": len(consumers),
            "consumer_list": consumers,
            "returns": bool(returns),
            "return_paths": returns[:10],
        }
        fast_to_slow = [f"{s}->{t}" for s, t in kept if s in FAST_DOMAINS and t in SLOW_DOMAINS]
        slow_to_fast = [f"{s}->{t}" for s, t in kept if s in SLOW_DOMAINS and t in FAST_DOMAINS]
        # And whether a running total could be standing in for the coupling. A
        # clock moves identically in both arms and cannot carry an effect, but a
        # counter whose rate the displacement changed can.
        from core.subject.causal import counter_carried_edges

        monotone = recording.monotone_columns()
        counters = {
            (domain, int(index))
            for domain, where in recording.slices.items()
            for index in np.flatnonzero(monotone[where])
        }
        crossing = [(s, t) for s, t in kept if (s in FAST_DOMAINS) != (t in FAST_DOMAINS)]
        carried_by_counters = counter_carried_edges(results, crossing, counters)
        evidence["timescale"] = {
            "fast_to_slow": bool(fast_to_slow),
            "fast_to_slow_edges": fast_to_slow,
            "slow_to_fast": bool(slow_to_fast),
            "slow_to_fast_edges": slow_to_fast,
            "counter_carried_edges": carried_by_counters,
            "fast_to_slow_not_counters": any(e not in carried_by_counters for e in fast_to_slow),
            "slow_to_fast_not_counters": any(e not in carried_by_counters for e in slow_to_fast),
        }
        _checkpoint(args, "pci", evidence)

    if "agency" not in done:
        _log("agency and ownership")
        act_condition = next(c for c in CONDITIONS if c.after == "act")
        # More than one seed. A divergence that only survives the generator it was
        # found on is a property of that draw, and the report has to be able to say
        # which of the two it is.
        seeds = max(1, int(args.agency_seeds))
        runs: list[dict[str, Any]] = []
        for index in range(seeds):
            if index:
                runtime.rng.seed(args.seed + 1000 * index)
            runs.append(
                (
                    await run_agency(
                        runtime, act_condition, scale=scale, trials=args.agency_trials
                    )
                ).as_dict()
            )
            _log(
                f"  seed {index + 1}/{seeds}: ownership {runs[-1]['ownership_divergence']} "
                f"over floor {runs[-1]['ownership_floor']}, "
                f"generalises={runs[-1]['ownership_generalises']}"
            )
        runtime.rng.seed(args.seed)
        evidence["agency"] = _agency_across_seeds(runs)
        _checkpoint(args, "agency", evidence)

    if "lesion" not in done:
        if args.skip_lesion:
            _log("lesion skipped")
            evidence["lesion"] = {"deficit": False, "rescued_ok": False, "note": "not measured"}
        else:
            _log(f"lesion of the cheapest cut {phi.best_cut} and rescue")
            evidence["lesion"] = await _lesion(
                runtime, CONDITIONS, phi, args, build_recording, clamped, phi_do,
                perturbational_complexity, synergy_suite, run_interventions, scale
            )
        _checkpoint(args, "lesion", evidence)

    if not args.skip_nulls:
        _log("nulls")
        evidence["nulls"] = _nulls(
            recording,
            evidence,
            args,
            ARCHITECTURES,
            architecture,
            toy_recording,
            toy_edges,
            replay_surrogate,
            shuffle_surrogate,
            phi_do,
            analyse_graph,
            list(DOMAINS),
        )
    else:
        evidence["nulls"] = {"phi_beats_all": False, "all_nulls_fail": False, "note": "skipped"}

    from core.subject.latch import refuse_if_latched

    refuse_if_latched("the nulls, the lesion and the campaign")
    if not args.skip_nulls:
        write_json(args.out, "nulls.json", evidence["nulls"])
    write_json(args.out, "lesion.json", evidence["lesion"])
    write_json(args.out, "campaign.json", evidence["campaign"])

    # And what is serving now the arms are done. A pointer that moved, a
    # template that was edited, a module that came from somewhere else: each
    # makes the arms two systems, and the run says so rather than reporting a
    # number taken across both.
    closing_identity = pin_arm_identity()
    drift = differences(opening_identity, closing_identity)
    evidence["campaign"]["arm_identity_at_close"] = closing_identity.as_dict()
    evidence["campaign"]["arm_identity_drift"] = drift
    if drift:
        blockers = list(evidence["campaign"].get("authority_blockers", []))
        blockers.append(f"the arms did not run on one system: {drift}")
        evidence["campaign"]["authority_blockers"] = blockers
        evidence["campaign"]["authoritative"] = False
        for line in drift:
            _log(f"  REFUSED: {line}")
        if not args.allow_degraded:
            raise SystemExit(
                "this run is not authoritative: " + "; ".join(drift)
            )

    verdict = assemble(evidence)
    evidence["verdict"] = verdict.as_dict()
    evidence["notes"]["seconds"] = round(time.monotonic() - started, 1)

    evidence["campaign"]["finished_at"] = real_time()
    evidence["campaign"]["environment"] = environment()
    evidence["campaign"]["mind"] = mind_identity(
        getattr(getattr(runtime.kernel, "organs", {}).get("llm", None), "instance", None)
        if hasattr(runtime.kernel, "organs")
        else None
    )
    evidence["campaign"]["command"] = " ".join([sys.executable, *sys.argv])
    write_json(args.out, "subject_core_report.json", evidence)
    # Last, because it hashes what the run wrote and the report is one of them.
    write_json(args.out, "manifest.json", manifest(args.out))
    print()
    print(verdict.table())
    print()
    _log(f"wrote {args.out / 'subject_core_report.json'} in {evidence['notes']['seconds']}s")
    return 0


def _agency_across_seeds(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """One report from several, with what each seed said kept beside it.

    The headline numbers are the means, which is what a criterion reads. What
    is added is whether every seed agreed: a divergence that cleared its floor
    on one generator and not the next is a property of that draw, and a mean
    hides which of the two it was.
    """
    if len(runs) == 1:
        out = dict(runs[0])
        out["seeds"] = 1
        out["agreed_across_seeds"] = True
        return out

    numbers = [
        "self_to_action", "self_to_action_floor",
        "ownership_divergence", "ownership_floor",
    ]
    out = dict(runs[-1])
    for key in numbers:
        out[key] = round(float(np.mean([float(r.get(key, 0.0)) for r in runs])), 5)
    out["self_drives_action"] = all(bool(r.get("self_drives_action")) for r in runs)
    out["outcome_updates_self"] = all(bool(r.get("outcome_updates_self")) for r in runs)
    out["ownership_generalises"] = all(bool(r.get("ownership_generalises")) for r in runs)
    out["worlds_identical"] = all(bool(r.get("worlds_identical")) for r in runs)
    out["seeds"] = len(runs)
    out["per_seed"] = [
        {
            "ownership_divergence": r.get("ownership_divergence"),
            "ownership_floor": r.get("ownership_floor"),
            "ownership_generalises": r.get("ownership_generalises"),
            "kinds_that_cleared": r.get("kinds_that_cleared", []),
            "outcomes_that_cleared": r.get("outcomes_that_cleared", []),
            "worlds_identical": r.get("worlds_identical"),
        }
        for r in runs
    ]
    # Which kinds and which outcome shapes cleared on every seed. A claim that
    # ownership generalises is a claim about the ones that held throughout.
    out["kinds_that_cleared"] = sorted(
        set.intersection(*(set(r.get("kinds_that_cleared", [])) for r in runs))
    )
    out["outcomes_that_cleared"] = sorted(
        set.intersection(*(set(r.get("outcomes_that_cleared", [])) for r in runs))
    )
    out["agreed_across_seeds"] = (
        len({bool(r.get("ownership_generalises")) for r in runs}) == 1
        and len({bool(r.get("outcome_updates_self")) for r in runs}) == 1
    )
    return out


def _attach_tape(runtime: Any, args: Any) -> dict[str, Any]:
    """Put a recorded sensory stream on the runtime, or say it is scripted.

    A run without a tape is not a run with an empty one. The conditions write
    percepts of their own, and reporting that as real perception with no
    channels on it would be the scripted stream under another name. So the
    absence says so, in the same field a tape's coverage would occupy.
    """
    if not getattr(args, "sensory_tape", None):
        return {
            "source": "scripted",
            "carried": [],
            "note": "the conditions wrote the percepts; no sensory channel was read",
        }
    from core.subject.perception_replay import SensoryTape

    tape = SensoryTape.load(args.sensory_tape)
    runtime.tape = tape
    coverage = tape.coverage()
    coverage["path"] = str(args.sensory_tape)
    _log(
        f"perception from {args.sensory_tape.name}: {coverage['frames']} frames, "
        f"{coverage['percepts']} percepts, carried by {coverage['carried'] or 'nothing'}"
    )
    return coverage


def _attach_conversation(runtime: Any, args: Any) -> dict[str, Any]:
    """Whether the conversation condition hears her partner or one sentence, said either way."""
    if not getattr(args, "conversation_tape", None):
        return {
            "source": "scripted",
            "note": "the conversation condition said the same sentence on every turn",
        }
    from core.subject.conversation_tape import ConversationTape

    tape = ConversationTape.load(args.conversation_tape)
    runtime.conversation_tape = tape
    provenance = tape.provenance()
    _log(f"conversation from a tape: {provenance['turns']} turns, digest {provenance['digest'][:12]}")
    return {"source": "tape", **provenance}


async def _lesion(
    runtime: Any,
    conditions: Any,
    phi: Any,
    args: Any,
    build_recording: Any,
    clamped: Any,
    phi_do: Any,
    perturbational_complexity: Any,
    synergy_suite: Any,
    run_interventions: Any,
    scale: Any,
    *,
    still: Any = None,
) -> dict[str, Any]:
    """Cut the channels across the cheapest partition, measure, restore, measure.

    The cut is the one the irreducibility search found, not one chosen here,
    and the rescue arm runs on the same runtime afterwards, so a recovery is a
    recovery of this life rather than of a fresh one.

    The equation says to remove `E(A*, B*)` and `E(B*, A*)` and leave each
    side's internal dynamics alone. Holding one side still does not do that: it
    severs every edge out of those domains and destroys their own dynamics
    too, which is a node lesion and reads as a much larger intervention than
    the one written down.

    Each side is run once with the other held at the cut, so it evolves with no
    information crossing and its own pipeline intact, and the two recordings
    are composed column-wise. Both halves start from the same snapshot, and the
    experiment clock makes the two runs the same length of life.

    The whole thing happens more than once. One cycle gives one reading of each
    arm, and three single readings decided both criteria: whether the cut cost
    anything, and whether putting it back brought anything home. A difference
    between two single readings has no scale to be read against. So the budget
    that used to buy one long cycle buys several shorter ones, which costs the
    same life and returns a spread — and with a spread the run can say whether
    it could have detected the effect it is claiming.

    Each cycle also measures a plain life twice before cutting anything. Two
    consecutive uncut arms differ by whatever ordinary drift there is over that
    stretch of life, and a deficit smaller than that is drift.
    """
    from core.subject.battery import DEFICIT_SHARE, RECOVERY_TOLERANCE

    if still is None:
        from core.subject.clamp import still

    smaller = min(phi.best_cut, key=len)
    larger = max(phi.best_cut, key=len)
    left, right = phi.best_cut[0], phi.best_cut[1]

    #: The sources perturbational spread is read from in a lesion arm, taken
    #: from both sides of the cut. The fixed three this used, A, G and S, all
    #: sat on the large side of run_023's P|C cut, so removing the crossing
    #: could not shrink their reach and spread read 0.444 in the intact, cut
    #: and rescued arms alike: a measure that could not move, scored as one
    #: that did not.
    watched = _watched_across_the_cut(left, right)

    cycles = max(1, int(getattr(args, "lesion_cycles", 1)))
    # The same life, divided. A cycle shorter than two rounds measures nothing,
    # so the count comes down rather than the rounds going to one.
    rounds = max(2, args.lesion_rounds // cycles)
    cycles = max(1, min(cycles, max(1, args.lesion_rounds // 2)))
    # And long enough to score. Five rounds of eight conditions is forty turns
    # and thirty-nine transitions, one short of what irreducibility and synergy
    # are scored on, so both read 0.0 in every arm of runs 025, 026 and 027 and
    # the lesion was judged on spread alone without saying so.
    from core.subject.irreducibility import MIN_TRANSITIONS

    rounds = max(rounds, -(-(MIN_TRANSITIONS + 1) // max(1, len(conditions))))
    #: Arms each measure could not be scored in. A zero from an estimator that
    #: had too few rows is not a reading, and judging a lesion on it is judging
    #: nothing.
    unmeasured: dict[str, int] = {}

    async def _live(workload: Sequence[Any], seed: int) -> tuple[list[Any], Any]:
        """One arm's life, and the interventions run inside whatever holds it."""
        frames: list[Any] = []
        for _ in range(rounds):
            for condition in workload:
                frames.extend(await runtime.turn_once(condition))
        results = await run_interventions(
            runtime,
            workload[:3],
            scale=scale,
            sources=watched,
            trials=max(2, args.trials // 3),
            turns=1,
            seed=seed,
        )
        return frames, results

    def _read(label: str, frames: list[Any], spread: float) -> dict[str, float]:
        recording = build_recording(frames, notes={"arm": label}).by_turn()
        suite = synergy_suite(recording, seed=args.seed)
        synergies = [item.normalised for item in suite]
        report = phi_do(recording, at=(tuple(smaller), tuple(larger)))
        if getattr(report, "degenerate", False):
            unmeasured["phi_do"] = unmeasured.get("phi_do", 0) + 1
        if not suite or any(getattr(item, "rows", MIN_TRANSITIONS) < MIN_TRANSITIONS for item in suite):
            unmeasured["synergy"] = unmeasured.get("synergy", 0) + 1
        # Scored at the partition the lesion cuts, in every arm.
        #
        # Each arm searched for its own cheapest cut, so the intact score and
        # the cut score were two minima taken over different partitions and the
        # difference between them was not a comparison of anything. Measured
        # that way, spread and synergy both fell when the system was cut and
        # both returned when it was restored, while irreducibility moved the
        # wrong way twice — which is what two independent minima over five
        # hundred and eleven noisy estimates will do. Severing a partition is
        # evaluated at that partition.
        return {
            "phi_do": report.phi,
            "spread": spread,
            "synergy": float(np.mean(synergies)) if synergies else 0.0,
        }

    def _spread(results: Any, only: Sequence[str] = watched) -> float:
        return float(
            np.mean([perturbational_complexity(results, source=key).spread for key in only])
        )

    async def measure(label: str, workload: Sequence[Any], seed: int) -> dict[str, float]:
        frames, results = await _live(workload, seed)
        return _read(label, frames, _spread(results))

    from core.subject.clamp import compose

    measures = ("phi_do", "spread", "synergy")
    every: list[dict[str, Any]] = []

    for index in range(cycles):
        # Each cycle drives the life from a different rotation of the workload,
        # so across the run the lesion is measured under more than the first
        # three conditions. What is read is the same in every cycle — spread at
        # the same sources, irreducibility at the same partition — so the
        # spread across cycles carries workload variation, which is variation
        # the criterion should have to survive.
        offset = index % max(1, len(conditions))
        workload = list(conditions[offset:]) + list(conditions[:offset])
        seed = args.seed + 11 + 101 * index

        # Two plain lives, back to back, with nothing cut between them. What
        # they differ by is ordinary drift over a stretch this long, and it is
        # the floor the deficit has to clear.
        intact = await measure("intact", workload, seed)
        drift = await measure("drift", workload, seed + 1)

        start = runtime.snapshot()
        # Each side once, with the other held at the cut. Both start from the
        # same place, so the two recordings are the same life with the crossing
        # removed — and each side's spread is read from the arm in which that
        # side was free, because a displacement of a held domain is a
        # displacement of nothing.
        #
        # Which side runs first alternates between cycles. Running one side
        # always first puts the whole of the other side's life later in the
        # cycle, and anything that changes with time is then confounded with
        # which half of the partition it belongs to.
        first_is_left = index % 2 == 0
        held_first, held_second = (right, left) if first_is_left else (left, right)
        with clamped(runtime, held_first):
            frames_first, results_first = await _live(workload, seed + 2)
        moved_first = still(frames_first, held_first)
        runtime.restore(start)
        with clamped(runtime, held_second):
            frames_second, results_second = await _live(workload, seed + 3)
        moved_second = still(frames_second, held_second)
        left_frames, left_results = (
            (frames_first, results_first) if first_is_left else (frames_second, results_second)
        )
        right_frames, right_results = (
            (frames_second, results_second) if first_is_left else (frames_first, results_first)
        )
        cut_spread = []
        for key in watched:
            source = left_results if key in set(left) else right_results
            cut_spread.append(perturbational_complexity(source, source=key).spread)
        cut = _read("cut", compose(left_frames, right_frames, left), float(np.mean(cut_spread)))

        # And the node clamp beside it, kept because it is a useful ablation and
        # reported as what it is rather than as the partition lesion.
        runtime.restore(start)
        with clamped(runtime, smaller):
            clamped_side = await measure("clamped_side", workload, seed + 4)

        # The rescue continues from the individual that was lesioned. Restoring
        # a snapshot here would measure a fresh baseline and call it a recovery.
        rescued = await measure("rescued", workload, seed + 5)

        baseline = {key: (intact[key] + drift[key]) / 2.0 for key in measures}
        every.append({
            "cycle": index,
            "left_ran_first": first_is_left,
            "conditions": [c.name for c in workload],
            "severed_moved": {"first": moved_first, "second": moved_second},
            "intact": intact,
            "drift_arm": drift,
            "baseline": baseline,
            "lesioned": cut,
            "rescued": rescued,
            "node_clamp": clamped_side,
            "deltas": {key: baseline[key] - cut[key] for key in measures},
            "drift": {key: abs(intact[key] - drift[key]) for key in measures},
            "recovery": {key: rescued[key] - cut[key] for key in measures},
        })

    def _mean(field: str, key: str) -> float:
        return float(np.mean([cycle[field][key] for cycle in every]))

    def _spread_of(field: str, key: str) -> float:
        values = [cycle[field][key] for cycle in every]
        return float(np.std(values, ddof=1)) if len(values) > 1 else float("nan")

    intact_mean = {key: _mean("baseline", key) for key in measures}
    cut_mean = {key: _mean("lesioned", key) for key in measures}
    rescued_mean = {key: _mean("rescued", key) for key in measures}
    deltas = {key: round(intact_mean[key] - cut_mean[key], 5) for key in measures}
    recovery = {key: round(rescued_mean[key] - cut_mean[key], 5) for key in measures}
    drift_mean = {key: _mean("drift", key) for key in measures}

    # A measure whose deficit was a rounding error has nothing to rescue, and
    # judging the rescue on it is judging noise. run_019's synergy fell by
    # 0.0166 from 0.245 — under seven per cent — and its recovery came out at
    # minus a quarter of that, which failed the whole criterion on a channel
    # the lesion barely touched. So a measure enters the rescue verdict only
    # when its own deficit was worth rescuing, and the share it has to lose to
    # count is fixed before the run rather than read off the result.
    real = {
        key: abs(deltas[key]) >= DEFICIT_SHARE * max(abs(intact_mean[key]), 1e-9)
        for key in measures
    }
    # And larger than the drift between two uncut arms. A deficit inside that
    # band is what a stretch of life does on its own.
    over_drift = {key: abs(deltas[key]) > drift_mean[key] for key in measures}
    fractions = {
        key: round(recovery[key] / deltas[key], 4) if abs(deltas[key]) > 1e-9 else None
        for key in measures
    }
    # And a trivial improvement is not a rescue. Half the deficit has to come
    # back, which is a tolerance set before the experiment and not "rescued is
    # larger than cut", a comparison two noisy readings pass half the time.
    judged = [key for key in measures if real[key] and over_drift[key] and not unmeasured.get(key)]
    # A deficit measured while the held side still moved is not the deficit of
    # this lesion, because information was still crossing the cut.
    severed_moved: dict[str, float] = {}
    for cycle in every:
        for moved in cycle["severed_moved"].values():
            for name, amount in moved.items():
                severed_moved[name] = max(amount, severed_moved.get(name, 0.0))
    severed_inactive = not severed_moved
    deficit = bool(judged) and all(deltas[key] > 0 for key in judged) and severed_inactive
    rescued_ok = bool(judged) and all(
        (fractions[key] or 0.0) >= RECOVERY_TOLERANCE for key in judged
    )
    # How often each measure fell when cut and came back when released. A
    # criterion carried by one cycle out of three is a different fact from one
    # that held every time, and the verdict above cannot show the difference.
    held = {
        key: {
            "fell_when_cut": sum(1 for c in every if c["deltas"][key] > 0),
            "returned_when_released": sum(1 for c in every if c["recovery"][key] > 0),
            "of": len(every),
        }
        for key in measures
    }
    return {
        "cut": list(smaller),
        "severed": {"left": list(left), "right": list(right)},
        "cycles": len(every),
        "rounds_per_cycle": rounds,
        "per_cycle": [
            {
                "cycle": c["cycle"],
                "left_ran_first": c["left_ran_first"],
                "conditions": c["conditions"],
                **{
                    field: {k: round(v, 5) for k, v in c[field].items()}
                    for field in ("intact", "drift_arm", "lesioned", "rescued", "node_clamp",
                                  "deltas", "drift", "recovery")
                },
            }
            for c in every
        ],
        "node_clamp": {k: round(_mean("node_clamp", k), 5) for k in measures},
        "intact": {k: round(v, 5) for k, v in intact_mean.items()},
        "lesioned": {k: round(v, 5) for k, v in cut_mean.items()},
        "rescued": {k: round(v, 5) for k, v in rescued_mean.items()},
        "deltas": deltas,
        "rescue": recovery,
        "drift_between_uncut_arms": {k: round(v, 5) for k, v in drift_mean.items()},
        "spread_across_cycles": {
            field: {k: round(_spread_of(field, k), 5) for k in measures}
            for field in ("baseline", "lesioned", "rescued")
        },
        "power": _lesion_power(every, measures),
        "held_across_cycles": held,
        "recovery_fraction": fractions,
        "deficit_worth_rescuing": real,
        "deficit_over_drift": over_drift,
        "judged_on": judged,
        "unmeasured": {key: unmeasured.get(key, 0) for key in measures},
        "recovery_tolerance": RECOVERY_TOLERANCE,
        "deficit_share": DEFICIT_SHARE,
        "severed_inactive": severed_inactive,
        "severed_moved": dict(sorted(severed_moved.items(), key=lambda pair: -pair[1])),
        "deficit": deficit,
        "rescued_ok": rescued_ok,
    }


def _watched_across_the_cut(left: Sequence[str], right: Sequence[str]) -> tuple[str, ...]:
    """Sources for a lesion arm's spread, alternating between the two sides.

    The smaller side goes first, because it is the part the cut isolates and a
    source there is the one whose reach the cut should shrink most. Within a
    side the order is the domain order, so two runs with the same cut read the
    same sources.
    """
    from core.subject.battery import LESION_SOURCES
    from core.subject.state import DOMAINS

    small, large = (left, right) if len(left) <= len(right) else (right, left)
    queues = (
        [key for key in DOMAINS if key in set(small)],
        [key for key in DOMAINS if key in set(large)],
    )
    picked: list[str] = []
    while len(picked) < LESION_SOURCES and any(queues):
        for queue in queues:
            if queue and len(picked) < LESION_SOURCES:
                picked.append(queue.pop(0))
    return tuple(picked)


def _lesion_power(every: list[dict[str, Any]], measures: Sequence[str]) -> dict[str, Any]:
    """Whether the experiment could have found what it is reporting.

    A lesion that comes back "no deficit" from an experiment too small to find
    one has reported the size of its own budget. With a reading per cycle there
    is a standard error, and from that a smallest deficit this many cycles
    could have separated from zero — and how many cycles the observed deficit
    would need.

    One cycle gives no spread and therefore no power statement. It says so
    rather than returning a number, because an unmeasurable power reported as
    zero reads as a refusal the experiment never made.
    """
    count = len(every)
    if count < 2:
        return {
            "measured": False,
            "why": "one cycle gives no spread, so nothing here can be estimated",
            "cycles": count,
        }
    # Two-sided, alpha 0.05, and a conventional 80 per cent. Both fixed here
    # rather than chosen after seeing which measure missed.
    z_alpha, z_power = 1.959964, 0.8416212
    out: dict[str, Any] = {"measured": True, "cycles": count, "alpha": 0.05, "power": 0.80}
    for field, against in (("deltas", "lesion"), ("recovery", "rescue")):
        rows: dict[str, Any] = {}
        for key in measures:
            values = [float(c[field][key]) for c in every]
            observed = float(np.mean(values))
            sigma = float(np.std(values, ddof=1))
            if sigma <= 0.0:
                rows[key] = {
                    "observed": round(observed, 6),
                    "sigma": 0.0,
                    "detectable": 0.0,
                    "cycles_needed": 1,
                    "powered": True,
                }
                continue
            detectable = (z_alpha + z_power) * sigma / math.sqrt(count)
            needed = math.ceil(((z_alpha + z_power) * sigma / max(abs(observed), 1e-12)) ** 2)
            rows[key] = {
                "observed": round(observed, 6),
                "sigma": round(sigma, 6),
                # The smallest effect this many cycles could have separated
                # from zero at these conventions.
                "detectable": round(detectable, 6),
                "cycles_needed": int(needed),
                "powered": bool(abs(observed) >= detectable),
            }
        out[against] = rows
    return out


#: Phases whose failure makes a run unauthoritative. Not every phase: the
#: response phase needs a cortex this run deliberately does not have, and a
#: phase that is absent by design is a different fact from one that raised.
#: These are the ones the domains are read from.
REQUIRED_PHASES: tuple[str, ...] = (
    "ProprioceptiveLoop",
    "SensoryIngestionPhase",
    "MemoryRetrievalPhase",
    "AffectUpdatePhase",
    "MotivationUpdatePhase",
    "CognitiveIntegrationPhase",
    "ExecutiveClosurePhase",
    "ConsciousnessPhase",
)


def _authority_blockers(
    runtime: Any, evidence: dict[str, Any], *, turns: int = 0
) -> list[str]:
    """Everything that makes the numbers below describe a different organism.

    A required phase is judged on the share of turns it failed, not on whether
    it ever did. A phase that raised once in four hundred and eighty turns lost
    one turn's worth of that domain; a phase that raised on a fifth of them was
    not running. The share is the one the battery already uses to decide that a
    reader was absent rather than unlucky, so there is no second number.
    """
    blocking: list[str] = []

    layers = evidence.get("notes", {}).get("layers", {}) or {}
    unsteppable = layers.get("unsteppable") or layers.get("missing") or {}
    if unsteppable:
        blocking.append(
            f"a live cognitive loop cannot be advanced by a count: {sorted(unsteppable)}"
        )
    failed_layers = layers.get("failures") or {}
    if failed_layers:
        blocking.append(f"a layer raised while being stepped: {sorted(failed_layers)}")

    leaks = ((evidence.get("notes", {}) or {}).get("state", {}) or {}).get("leaks") or []
    if leaks:
        blocking.append(f"a module kept a path into the shared state root: {leaks[:6]}")

    down = (evidence.get("organism", {}) or {}).get("down") or {}
    if down:
        blocking.append(f"a declared layer did not come up: {sorted(down)}")

    # A source that could not be read for most of the run is a subsystem that
    # was not there, and every column declaring it was a default. One
    # criterion at a time is already invalidated by the battery; a reader that
    # failed across the run is a fact about the whole of it.
    from core.subject.battery import MISSING_SHARE

    misses = (evidence.get("recording", {}) or {}).get("misses") or {}
    persistent = sorted(
        source
        for source, row in misses.items()
        if isinstance(row, dict) and float(row.get("share", 0.0)) >= MISSING_SHARE
    )
    if persistent:
        blocking.append(f"a reader failed for most of the run: {persistent}")

    failures = dict(getattr(runtime, "failures", {}) or {})
    notes = dict(getattr(runtime, "failure_notes", {}) or {})
    bound = max(1, int(turns)) * MISSING_SHARE if turns else 0.0
    hurt = {
        name: count
        for name, count in failures.items()
        if name in REQUIRED_PHASES and float(count) > bound
    }
    if hurt:
        blocking.append(
            "a required phase raised on more than "
            f"{MISSING_SHARE:.0%} of {turns or 'the'} turns: "
            + ", ".join(
                f"{name} x{count} ({notes.get(name, '')})"
                for name, count in sorted(hurt.items())
            )
        )
    evidence.setdefault("notes", {})["phase_failures"] = failures
    evidence["notes"]["phase_failure_notes"] = notes
    return blocking


def _nulls(
    recording: Any,
    evidence: dict[str, Any],
    args: Any,
    architectures: Any,
    architecture: Any,
    toy_recording: Any,
    toy_edges: Any,
    replay_surrogate: Any,
    shuffle_surrogate: Any,
    phi_do: Any,
    analyse_graph: Any,
    domains: list[str],
) -> dict[str, Any]:
    """Every null, through the measures that are supposed to tell it apart."""
    from core.subject.battery import THRESHOLDS

    table: dict[str, Any] = {}
    # The bound, to match what the criterion asks of the same number. Comparing
    # a point estimate whose interval contains zero against a null's upper
    # quantile is comparing noise against a ceiling, and it can come out either
    # way for reasons that are about the estimator.
    real_phi = float(evidence["phi"].get("lower_bound", evidence["phi"]["phi_do"]))
    real_point = float(evidence["phi"]["phi_do"])

    # Surrogates of the series the score is actually computed on. Building them
    # from the frame-level recording would compare a number measured on one
    # sampling against a floor measured on another.
    turns = recording.by_turn()
    for name in ("replay", "time_shuffle"):
        maker = replay_surrogate if name == "replay" else shuffle_surrogate
        draws = [
            round(phi_do(maker(turns, seed=args.seed + draw)).phi, 5)
            for draw in range(args.surrogate_draws)
        ]
        # The bar the real score has to clear is the top of the surrogate's
        # distribution, not its middle — but a quantile read off a handful of
        # draws is an unstable bar, so the distribution goes in the report and
        # the comparison is against a stated quantile of it.
        #
        # A surrogate costs one phi_do over the recording the score is computed
        # on, where an architecture costs a whole simulated system, so the
        # floor is estimated an order of magnitude more finely than the
        # architectures are — which is the right place to spend it, because the
        # floor is what the margin is measured against.
        table[name] = {
            "phi_do": round(float(np.quantile(draws, 0.95)), 5),
            "draws": draws,
            "max": max(draws),
            "median": round(float(np.median(draws)), 5),
            "q99": round(float(np.quantile(draws, 0.99)), 5),
            "spread": round(float(np.std(draws, ddof=1)) if len(draws) > 1 else 0.0, 5),
            "quantile": 0.95,
            "kind": "surrogate",
        }

    # One row per architecture, computed apart from the others; see
    # core/subject/null_table.py. The same numbers in the same order whether
    # one process computes them or several.
    from core.subject.null_table import null_rows

    for name, row, notes in null_rows(
        list(architectures),
        seed=args.seed,
        null_draws=args.null_draws,
        trials=args.trials,
        domains=domains,
        workers=int(getattr(args, "null_workers", 1) or 1),
    ):
        for note in notes:
            _log(note)
        table[name] = row

    beaten = {
        name: real_phi > float(row["phi_do"])
        for name, row in table.items()
        if name != "recurrent"
    }
    reference = table.get("recurrent", {})

    def _passes_the_conjunction(row: dict[str, Any]) -> bool:
        """The criterion's own words: does this system pass the battery?

        `beats_every_null` says "no null passes the conjunction" and the test
        behind it asked one question — whether irreducibility cleared its bar.
        That is not the conjunction, and it gave the wrong answer: the hub
        null, a broker that carries its own state across steps, scores 0.070
        against a bar of 0.05 and is counted as passing, though it fails the
        graph on vertex connectivity exactly as the null was designed to. A
        stateful broker is genuinely hard to partition; the battery separates
        it from a mind on the shape of its graph, not on phi, and the criterion
        has to ask the same question the battery asks.
        """
        if row.get("kind") != "architecture":
            return float(row.get("phi_do", 0.0)) > THRESHOLDS["phi_do"]
        return (
            float(row.get("phi_do", 0.0)) > THRESHOLDS["phi_do"]
            and bool(row.get("one_component"))
            and float(row.get("vertex_connectivity", 0.0)) >= THRESHOLDS["vertex_connectivity"]
            and bool(row.get("reentry"))
            # A core whose future depends on a variable no reading of it
            # contains is not the core. The hidden-broker null passes every
            # graph measure the reference passes and fails here, which is what
            # causal closure is in the conjunction for.
            and bool(row.get("closed", True))
            # And differentiation, which is the line that separates a system
            # from a broadcast. All-to-all scores 0.44 on irreducibility with
            # one component and vertex connectivity three — it is genuinely
            # integrated, and that is not the objection to it. Its effective
            # dimension is 1.4 with 84% of the variance in one component: every
            # domain hears the same signal and adds nothing. A conjunction that
            # left this line out would count a broadcast as a mind.
            and _differentiated_enough(row)
            # And synergy, which the conjunction never asked about. The null
            # suite computed it for the report and then read a field the report
            # does not have, so it was never measured and never judged.
            and _synergy_holds(row)
        )

    def _differentiated_enough(row: dict[str, Any]) -> bool:
        """The differentiation criterion, on a null's own numbers.

        A row with no differentiation measured cannot be judged on it, and an
        unmeasured line is not a passed line — but it is not a failed one
        either, so the conjunction reads it as undecided and the row falls
        through on whatever else it failed. `nulls_fail_the_bar` is what would
        catch a null that passed everything measured, and it says so.
        """
        if "d_eff" not in row:
            return True
        # The two scale-free halves, and not the absolute count. `d_eff >= 3`
        # is a bar on a number that grows with the width of the system, and a
        # toy of forty columns is not comparable to an organism of two hundred
        # and eight on it: the recurrent reference scores 2.93 and would fail
        # the line it exists to pass, which would leave the instrument unable
        # to say yes to anything. What does compare is how much of the variance
        # sits in one component and how much of the width is live, and those
        # are what separate a broadcast from a system at any size.
        return (
            float(row.get("largest_component_share", 1.0)) < THRESHOLDS["component_share"]
            and float(row.get("d_eff_normalised", 1.0)) < THRESHOLDS["d_eff_normalised"]
        )

    def _synergy_holds(row: dict[str, Any]) -> bool:
        """The synergy criterion, on a null's own numbers.

        The battery passes synergy only when every triple clears its bar and
        its shifted null, so a null is held to all four as well. Nothing
        measured reads as undecided, in the way `_differentiated_enough` does,
        and the row falls through on whatever else it failed.

        Spread is reported beside it and not judged here. The null's spread is
        the reach of its single furthest-reaching source, and the battery's is
        the mean share reached over displaced sources: two quantities with one
        name, and holding a null to a bar set on the other would be a
        comparison of nothing.
        """
        passes = row.get("synergy_passes")
        if not passes:
            return True
        return all(bool(item) for item in passes)

    # The instrument has to be able to say yes to something. A reference
    # architecture that is genuinely recurrent must pass everything the nulls
    # fail — not one line of it — or the battery is only capable of returning
    # no and nobody can tell a hard organism from a blunt instrument.
    reference_passes = _passes_the_conjunction(reference)
    nulls_fail = not any(
        _passes_the_conjunction(row) for name, row in table.items() if name != "recurrent"
    )
    # The floor the real score has to clear. A minimum over five hundred and
    # eleven noisy estimates is biased downward by the width of its own search,
    # and the matched surrogates are the only thing that measures how far: same
    # dimensionality, same cuts, same estimator, coupling removed.
    floor = max(
        (float(row["phi_do"]) for name, row in table.items() if row.get("kind") == "surrogate"),
        default=None,
    )
    # ISC-v2, beside v1 and changing none of it: the same lower bound against
    # the matched surrogates and the nulls that pass the rest of the
    # conjunction (docs/ISC_V2_PREREGISTRATION.md).
    from core.subject.null_verdicts import (
        beats_the_comparison_set,
        beats_the_v3_comparison_set,
        v2_conjunctions,
        v3_conjunctions,
    )

    v2_beats, v2_compared = beats_the_comparison_set(real_phi, table)
    # And ISC-v3's, with every null judged by the v3 synergy line
    # (docs/ISC_V3_PREREGISTRATION.md).
    v3_beats, v3_compared = beats_the_v3_comparison_set(real_phi, table)
    return {
        "phi_table": {k: v["phi_do"] for k, v in table.items()},
        "detail": table,
        "surrogate_floor": floor,
        "phi_above_floor": None if floor is None else round(real_phi - floor, 5),
        # And the floor's own uncertainty, so a margin can be read as a margin.
        # A score a hundredth above a floor estimated to within two hundredths
        # has not cleared it, and reporting only the difference hides that.
        "surrogate_floor_detail": {
            name: {
                "draws": len(row["draws"]),
                "q95": row["phi_do"],
                "q99": row.get("q99"),
                "median": row["median"],
                "spread": row.get("spread"),
            }
            for name, row in table.items()
            if row.get("kind") == "surrogate"
        },
        "phi_beats_all": all(beaten.values()) if beaten else False,
        "compared_on": "lower_bound",
        "v2_phi_beats_comparison_set": v2_beats,
        "v2_comparison_set": {name: round(value, 5) for name, value in v2_compared.items()},
        "v3_phi_beats_comparison_set": v3_beats,
        "v3_comparison_set": {name: round(value, 5) for name, value in v3_compared.items()},
        "real_lower_bound": round(real_phi, 5),
        "real_point_estimate": round(real_point, 5),
        "all_nulls_fail": bool(nulls_fail and reference_passes),
        "nulls_fail_the_bar": nulls_fail,
        "reference_architecture_passes": reference_passes,
        "reference_recurrent_phi": reference.get("phi_do"),
        "conjunction": {
            name: _passes_the_conjunction(row) for name, row in table.items()
        },
        # ISC-v2's own conjunction per system, which its null line is decided
        # across seeds by. The line above is v1's.
        "conjunction_v2": v2_conjunctions(table),
        "conjunction_v3": v3_conjunctions(table),
        "summary": {
            "reference_recurrent": reference.get("phi_do"),
            "reference_passes_the_conjunction": reference_passes,
            "nulls_that_pass": [
                name
                for name, row in table.items()
                if name != "recurrent" and _passes_the_conjunction(row)
            ],
            "worst_null": max(
                (float(row["phi_do"]) for name, row in table.items() if name != "recurrent"),
                default=0.0,
            ),
        },
    }


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
