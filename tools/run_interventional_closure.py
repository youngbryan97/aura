#!/usr/bin/env python3
"""Whether anything outside K* moves K*, by swapping it in from another moment.

The second of closure's two tests (docs/ISC_V6_PREREGISTRATION.md, addenda of 25
October). On a seed's own anchors, every unit outside K* is swapped whole from
another anchor, and every attribute of a unit K* holds part of but does not hold
is swapped alone, each through a hybrid snapshot and `runtime.restore` and
nothing else. A donor's instants are taken from the receiving anchor first, so a
swap is of state and not of the time since something happened. After two turns,
K's recorded vector and every K* reading (`read_held`) are compared bit for bit
with an untouched roll made just before the swap. If that untouched roll has
drifted from the one made at the start, an earlier swap left something behind
that a restore did not undo: a fork defect, reported as residue.

Each swap comes from more than one donor, at distances that share no factor.
A unit that acts on a cycle, every sixth message or every twentieth tick, holds
a count; a donor whose count is in phase with the receiver's hands over the same
phase and nothing moves. The discourse tracker deepens its reading on every sixth
message, and seed 23's donors sat 48 turns away, six messages, in phase every
time: it never moved K there, and it moved K at half the anchors of seven fresh
seeds whose donors sat 64 turns away (26 October). Anchors 13 turns apart and
donors one anchor and half the bank away left a period of 13 hidden, and every
period 13 divides: the external audit of 27 October named it. Anchors now sit
13 and 14 turns apart in turn, so the one-anchor donors are 13 or 14 turns away
and the half-bank donors 54, and no period above one is in phase with all of
them (`periods_hidden`).

CLOSED: no swap moves K or any comparable K* reading at any anchor whose
untouched twins agree, with no residue. OPEN names what moves it and, for a
whole unit, which of its attributes. UNRESOLVED: residue, no anchor decided, or
a part that stood as before after every swap of it.

    python tools/run_interventional_closure.py --anchors 8 --spacing 13,14 --seed 61 --out runs/interventional
"""
from __future__ import annotations

import argparse
import asyncio
import copy
import dataclasses
import json
import math
import os
import random
import re
import sys
import time
import zlib
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

#: Two turns: the deciding horizon of the partition sweep and of the interchange that drew K*.
TURNS = 2
#: Rounds of every condition before the anchors, so the organism is past its first turns.
WARM_ROUNDS = 6


def aligned(donor: Any, receiver: Any, key: str = "") -> Any:
    """The donor's state with every instant taken from the receiver: state swapped, time since not."""
    from core.subject.closure import _named_clock
    from core.subject.monotonic_instants import MonotonicInstant
    from core.subject.snapshot import _EPOCH_FLOOR

    if isinstance(donor, dict) and isinstance(receiver, dict):
        # A copy keeps the donor's own kind: an ordered or a counting dict handed over as a plain one breaks its owner.
        kept = copy.copy(donor)
        for k, v in donor.items():
            if k in receiver:
                kept[k] = aligned(v, receiver[k], str(k))
        return kept
    if isinstance(donor, tuple) and isinstance(receiver, tuple) and len(donor) == len(receiver) == 2:
        pair = (donor[0], aligned(donor[1], receiver[1], key))
        make = getattr(type(donor), "_make", None)
        return make(pair) if callable(make) else pair
    is_instant = isinstance(donor, MonotonicInstant) or (
        isinstance(donor, (int, float)) and not isinstance(donor, bool) and donor > _EPOCH_FLOOR
    )
    if (is_instant or _named_clock(key) or "monotonic" in key.lower()) and receiver is not None:
        return receiver
    return donor


def donor_offsets(spec: str, anchors: int) -> list[int]:
    """Donor distances in anchors, from "1,half"-style text; zero and repeats dropped."""
    return sorted({
        (anchors // 2 if part.strip() == "half" else int(part)) % anchors
        for part in str(spec).split(",") if part.strip()
    } - {0})


def in_shard(swap: str, shard: str) -> bool:
    """Whether the swap of this name belongs to shard "k/n".

    It goes by the name and not by the swap's place in the list. Two processes on one seed do not always list the
    same swaps: some parts are made on first use, and one process may have made what the other has not. Every later
    place then stands for another swap. Split by place on seed 71, 28 December, five shards tried 64 swaps twice and
    left others to nobody.
    """
    k, _, n = str(shard).partition("/")
    return zlib.crc32(swap.encode()) % max(1, int(n or 1)) == int(k or 0)


def periods_in_phase(offsets: list[int], spacing: int, longest: int) -> list[int]:
    """The cycles, in turns, that every donor's distance is a whole number of: a swap cannot show them."""
    return [p for p in range(2, longest + 1) if all((o * spacing) % p == 0 for o in offsets)]


def spacing_pattern(text: str | int) -> list[int]:
    """Turns between anchors, repeating: "13,14" from text, or one spacing."""
    return [max(1, int(part)) for part in str(text).split(",") if part.strip()]


def anchor_turns(pattern: list[int], anchors: int) -> list[int]:
    """The turn each anchor is taken at under a repeating spacing pattern."""
    out, at = [], 0
    for index in range(anchors):
        at += pattern[index % len(pattern)]
        out.append(at)
    return out


def donor_distances(turns: list[int], offsets: list[int]) -> list[int]:
    """Every distance in turns between an anchor and its donors, as the swaps use them."""
    n = len(turns)
    return sorted({abs(turns[(i + o) % n] - turns[i]) for i in range(n) for o in offsets} - {0})


def periods_hidden(distances: list[int], longest: int) -> list[int]:
    """The cycles, in turns, that every donor distance is a whole number of."""
    return [p for p in range(2, longest + 1) if distances and all(d % p == 0 for d in distances)]


def anchor_schedule(spec: str, anchors: int, spacing: str | int) -> list[int]:
    """An explicit prospective bank, or the declared repeating spacing pattern."""
    positions = [int(part) for part in spec.split(",")] if spec else anchor_turns(spacing_pattern(spacing), anchors)
    if (len(positions) != anchors or anchors < 2 or min(positions) < 1
            or positions != sorted(set(positions))):
        raise ValueError("anchor turns must be distinct, positive, increasing, and match --anchors >= 2")
    return positions


def verdict_of(moved: list[str], residue: list[dict[str, Any]], decided: bool, dead: Iterable[str] = ()) -> str:
    """OPEN when something moved K*, UNRESOLVED on residue, on a part whose swap says nothing or with no anchor decided, CLOSED otherwise."""
    if moved:
        return "OPEN"
    if residue or not decided or list(dead):
        return "UNRESOLVED"
    return "CLOSED"


def never_took(results: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The parts that had something to swap and stood as before after every swap. Nothing was learned about them."""
    return sorted(name for name, row in results.items() if row["tested"] and row.get("took") == 0)


def wrote_into_core(results: Mapping[str, Mapping[str, Any]]) -> list[str]:
    """The parts whose swap was in the core before a turn was run. The restore put it there, and Aura did not."""
    return sorted(name for name, row in results.items() if row.get("spilled"))


def failed_since(before: Mapping[str, int], now: Mapping[str, int]) -> dict[str, int]:
    """The phases that raised or were cut off at their budget since a count was taken, and how often.

    A step cut off in one roll and not in its twin can make the two differ. `compare_swap` repeats every movement, so a
    cut that happens once is set aside as a one-off, and one that happens again the same way counts as a movement. Until
    29 December 2026 nothing in the report said that a step had been cut off. It decides nothing here.
    """
    return {name: count - before.get(name, 0) for name, count in sorted(now.items()) if count > before.get(name, 0)}


def spilled(untouched: list[Mapping[str, str]], swapped: list[Mapping[str, str]]) -> list[str]:
    """What the core held otherwise right after a swap than after each untouched restore of the same moment."""
    first = untouched[0]
    alike = [key for key in first if all(one.get(key) == first[key] for one in untouched)]
    return sorted(key for key in alike if all(one.get(key) != first[key] for one in swapped))


def hybrid_snapshot(receiver: Any, source: Any, name: str, key: str | None, kept: Iterable[tuple[str, ...]] = ()) -> Any:
    """Replace one declared outside unit while retaining the receiving snapshot's other state.

    `kept` is where this unit keeps units of another name. Those are the receiver's still (core/subject/interchange.py).
    """
    from core.subject.copies import identical
    from core.subject.interchange import (
        STORES,
        less_other_parts,
        standing_as,
        with_one_changed,
        with_shelf_from,
    )

    def own(donor: Any, mine: Any, field: str | None = None) -> Any:
        if field is None:
            return less_other_parts(aligned(donor, mine), mine, kept)
        return less_other_parts({field: aligned(donor, mine, field)}, {field: mine}, kept)[field]

    if name.startswith("module:"):
        held_key = name.split(":", 1)[1]
        mine = (receiver.module_state or {}).get(held_key)
        donor = (source.module_state or {}).get(held_key)
        if not (isinstance(mine, tuple) and isinstance(donor, tuple) and len(mine) == len(donor) == 2):
            return None
        if key is None:
            given = own(donor[1], mine[1])
        elif isinstance(mine[1], dict) and isinstance(donor[1], dict) and key in mine[1] and key in donor[1]:
            given = with_one_changed(mine[1], key, own(donor[1][key], mine[1][key], key))
        else:
            return None
        if identical(given, mine[1]):
            return None
        stands = standing_as(mine[0], donor[0], given) if key is None else mine[0]
        return dataclasses.replace(receiver, module_state={**receiver.module_state, held_key: (stands, given)})
    if name.startswith("organ:"):
        organ = name.split(":", 1)[1]
        mine, donor = receiver.organs.get(organ), source.organs.get(organ)
        if not isinstance(mine, dict) or not isinstance(donor, dict) or key not in mine or key not in donor:
            return None
        given = own(donor[key], mine[key], key)
        if identical(given, mine[key]):
            return None
        return dataclasses.replace(receiver, organs={**receiver.organs, organ: with_one_changed(mine, key, given)})
    if name == STORES:
        stores = with_shelf_from(getattr(receiver, "stores", None), getattr(source, "stores", None), str(key))
        return None if stores is None else dataclasses.replace(receiver, stores=stores)
    if name.startswith(("layer:", "singleton:")):
        kind, _, which = name.partition(":")
        mine, donor = (getattr(s, f"{kind}s") or {} for s in (receiver, source))
        if which not in mine or which not in donor:
            return None
        given = own(donor[which], mine[which])
        if identical(given, mine[which]):
            return None
        return dataclasses.replace(receiver, **{f"{kind}s": {**mine, which: given}})
    field = "services" if name in receiver.services else "phases"
    mine, donor = getattr(receiver, field).get(name), getattr(source, field).get(name)
    if mine is None or donor is None:
        return None
    if key is None:
        given = own(donor, mine)
        if identical(given, mine):
            return None
        return dataclasses.replace(receiver, **{field: {**getattr(receiver, field), name: given}})
    if not isinstance(mine, dict) or not isinstance(donor, dict) or key not in mine or key not in donor:
        return None
    given = own(donor[key], mine[key], key)
    if identical(given, mine[key]):
        return None
    return dataclasses.replace(receiver, **{field: {**getattr(receiver, field), name: with_one_changed(mine, key, given)}})

def joint_snapshot(
    receiver: Any, donor: Any, units: list[tuple[str, str | None]], kept: Mapping[str, Iterable[tuple[str, ...]]] | None = None
) -> Any:
    """Swap every declared outside unit together, keeping all held state at the receiver.

    Individual swaps miss interactions: from outside state (0, 0), neither
    single change moves an AND gate, but a donor (1, 1) does. This joint arm
    uses the same donor across units, preserving its correlations.
    """
    hybrid = receiver
    changed = False
    for name, key in units:
        updated = hybrid_snapshot(hybrid, donor, name, key, (kept or {}).get(name, ()))
        if updated is not None:
            hybrid = updated
            changed = True
    return hybrid if changed else None


def where_apart(one: Any, other: Any, names: Any = None) -> list[list[Any]]:
    """The first places two rolls part: the frame, the column, and how far apart they are there."""
    import numpy as np

    gap = np.abs(one - other)
    rows = np.flatnonzero(gap.max(axis=1) > 0)[:2]
    return [[int(r), names[c] if names else int(c), float(gap[r, c])] for r in rows for c in np.flatnonzero(gap[r] > 0)[:24]]


async def compare_swap(
    roll: Any, receiver: Any, swapped: Any, index: int, baseline: Any,
    comparable: set[str], *, label: str, one_offs: list[dict[str, Any]],
    observations: Any = None, names: Any = None,
) -> tuple[bool, float, list[str], float]:
    """Compare paired rolls and repeat a movement, with optional full-array custody.

    Every untouched array control must match the anchor's baseline, including
    controls after previous interventions. Initial twins alone do not rule out
    later restore residue hidden by the core's numeric sketch.
    """
    import numpy as np

    control_x, control_h = await roll(receiver, index)
    if observations is not None:
        observations.require_repeatable_digests(baseline[1], control_h)
    drift = float(np.max(np.abs(control_x - baseline[0])))
    x, h = await roll(swapped, index)
    apart = float(np.max(np.abs(x - control_x)))
    changed = sorted(k for k in comparable if h.get(k) != control_h.get(k))
    if apart > 0.0 or changed or drift > 0.0:
        again_x, again_h = await roll(receiver, index)
        if observations is not None:
            observations.require_repeatable_digests(baseline[1], again_h)
        redrift = float(np.max(np.abs(again_x - baseline[0])))
        y, g = await roll(swapped, index)
        reapart = float(np.max(np.abs(y - again_x)))
        rechanged = sorted(k for k in comparable if g.get(k) != again_h.get(k))
        # What an untouched roll does not repeat, and what the swap does not do twice, is not the swap's doing.
        came_back = [k for k in changed if k in set(rechanged) and control_h.get(k) == again_h.get(k)]
        if (apart > 0.0 or changed) and not (reapart > 0.0 or came_back):
            one_offs.append({"swap": label, "anchor": index, "apart": apart, "kind": "a swap that did not come back",
                             "where": where_apart(x, control_x, names), "readings": changed[:24]})
            apart, came_back = 0.0, []
        changed = came_back
        if drift > 0.0 and redrift == 0.0:
            one_offs.append({"swap": label, "anchor": index, "drift": drift, "kind": "an untouched roll that did not come back",
                             "where": where_apart(control_x, baseline[0], names)})
            drift = 0.0
    return apart > 0.0 or bool(changed), apart, changed, drift


async def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--anchors", type=int, default=8)
    parser.add_argument("--turns", type=int, default=TURNS,
                        help="prospectively declared turns per roll; the historical horizon is two")
    parser.add_argument("--coalition-swaps", type=int, default=0,
                        help="prospective additional subset swaps (0 to 1024); recorded separately from single and whole swaps")
    parser.add_argument(
        "--observation-plan", type=Path,
        help="prospective exact-array JSON plan; also compare complete held-array content digests",
    )
    parser.add_argument(
        "--spacing", default="13,14",
        help="turns between anchors, a repeating comma-separated pattern",
    )
    parser.add_argument("--anchor-turns", default="",
                        help="explicit increasing turn indices for a prospective nonuniform donor bank")
    parser.add_argument(
        "--shard", default="0/1",
        help="k/n: swap only the units whose names fall to the k-th of n, so one seed's test can run in n processes",
    )
    parser.add_argument(
        "--donors", default="1,half",
        help="donor distances in anchors, comma-separated; 'half' is half the bank",
    )
    parser.add_argument(
        "--joint-periphery", action="store_true",
        help="also swap every outside unit together; record this prospective diagnostic in the result",
    )
    parser.add_argument(
        "--units", default="",
        help="swap alone only the units whose name matches this pattern (validation runs); the joint row is whole",
    )
    parser.add_argument(
        "--follow-outside", action="store_true",
        help="after every roll read each part outside K* too, and record which of them the swap reached",
    )
    parser.add_argument(
        "--split", default="",
        help="swap one attribute at a time in the units whose whole name matches this pattern, which K* does not hold yet",
    )
    parser.add_argument(
        "--planted", default="",
        help="validation only: plant these known-answer units outside K* (cause,gate,record; core/subject/planted.py)",
    )
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.turns < 1:
        parser.error("turns must be positive")
    if not 0 <= args.coalition_swaps <= 1024:
        parser.error("coalition swaps must be between 0 and 1024")
    positions = anchor_schedule(args.anchor_turns, args.anchors, args.spacing)

    import numpy as np

    from core.subject.carrier_reads import (
        HELD,
        ORGANS_WHOLE,
        WHOLE,
        _units,
        held_attributes_of,
        held_whole,
        read_held,
    )
    from core.subject.closure import _core_attributes
    from core.subject.copies import identical
    from core.subject.driver import (
        CONDITIONS,
        build_runtime,
        calibrate_clock,
        quiesce_organism,
        start_organism,
    )
    from core.subject.influence import changed_parts, outside_parts, repeatable
    from core.subject.interchange import (
        STORES,
        Swapped,
        live_parts,
        made_late,
        one_name_each,
        part_now,
        parts_kept_by,
        shelves,
    )
    from core.subject.isolation import isolate_state
    from core.subject.recording import build_recording
    from core.subject.snapshot import MIXED
    from core.subject.v25_runtime import _run_turns, collect_anchor_bank
    from core.subject.whole_state import held_state, inside_held

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("AURA_LOG_DIR", str(out / "logs"))
    random.seed(args.seed)
    np.random.seed(args.seed % (2**32))
    isolate_state(out)
    from core.subject.provenance import evidence_source
    source = evidence_source(args.seed)
    observations = None
    observation_declaration = None
    if args.observation_plan:
        from core.subject.declared_observations import ObservationPlan

        observation_declaration = json.loads(args.observation_plan.read_text())
        observations = ObservationPlan(observation_declaration)
        observations.digest_budget()
    runtime = build_runtime(out, seed=args.seed)
    await start_organism(runtime, hears=True)
    if args.planted:
        from core.subject.planted import install

        install(tuple(kind.strip() for kind in args.planted.split(",") if kind.strip()))
        print(f"planted outside K*: {args.planted}", flush=True)
    await quiesce_organism(runtime)
    await calibrate_clock(runtime, CONDITIONS)
    for _ in range(WARM_ROUNDS):
        for condition in CONDITIONS:
            await runtime.turn_once(condition)
    await quiesce_organism(runtime)
    runtime.freeze_host()
    runtime.forked_services = None
    runtime.forked_phases = None
    runtime.forked_modules = None
    pattern = spacing_pattern(args.spacing)
    rounds = max(1, math.ceil(positions[-1] / len(CONDITIONS)))
    bank = await collect_anchor_bank(
        runtime, CONDITIONS, rounds=rounds, history_turns=8, take_at=frozenset(positions),
    )
    snaps = [anchor.snapshot for anchor in list(bank)[: args.anchors]]
    if len(snaps) != len(positions):
        raise RuntimeError("the requested donor bank could not be collected")
    offsets = donor_offsets(args.donors, len(snaps))
    distances = donor_distances(positions, offsets)
    hidden = periods_hidden(distances, max(distances, default=0))
    print(f"donors at {offsets} anchors, {distances} turns away; periods in phase with every donor: {hidden}", flush=True)
    held_units = {entry.unit for entry in HELD}
    live = live_parts(runtime, snaps)
    named = one_name_each(live, lambda name: name in held_units)
    # A part that K* holds as a field of another one is held under that name.
    owners = _units(runtime.kernel, runtime.organs)
    held_fields = {id(getattr(owners.get(entry.unit), entry.attribute, runtime)) for entry in HELD if entry.attribute != WHOLE}
    others = frozenset(map(id, live.values())) | inside_held(runtime.kernel, runtime.organs)
    kept = {name: parts_kept_by(part, others) for name, part in live.items()}

    #: What stood outside K* after each roll since this was last emptied.
    outside_read: list[dict[str, str]] = []
    outside_comparable: list[frozenset[str]] = []

    columns: list[str] = []
    #: The part a swap is of, and what it held after each restore since this was last emptied.
    watched: list[tuple[str, str | None]] = []
    stood: list[Any] = []
    #: All that the core held at the same points, before a turn was run.
    core_stood: list[dict[str, str]] = []

    async def roll(snapshot: Any, index: int) -> tuple[Any, dict[str, Any]]:
        if isinstance(snapshot, Swapped):
            # A swap mixes two moments on purpose, and what it reaches is read for itself.
            mixed = MIXED.copy()
            snapshot.restore(runtime)
            MIXED.clear()
            MIXED.update(mixed)
        else:
            runtime.restore(snapshot)
        for part, field in watched:
            stood.append(part_now(runtime, part, field, kept.get(part, ())))
            core_stood.append(held_state(runtime.kernel, runtime.organs))
        frames = await _run_turns(runtime, CONDITIONS[index % len(CONDITIONS)], args.turns)
        held_readings: dict[str, Any] = read_held(runtime.kernel, organs=runtime.organs)
        # The numbers say how a held part moved. That anything in it moved is read off all it holds.
        held_readings.update(held_state(runtime.kernel, runtime.organs))
        if args.follow_outside:
            outside_read.append(outside_parts(runtime.kernel, runtime.organs))
        if observations is not None:
            held_readings.update(observations.digests(runtime.kernel, runtime.organs))
        recording = build_recording(frames)
        columns[:] = recording.columns
        return recording.x, held_readings

    base: list[Any] = []
    comparable: list[set[str]] = []
    failed_before = dict(runtime.failures)
    for a, snap in enumerate(snaps):
        outside_read.clear()
        x1, h1 = await roll(snap, a)
        x2, h2 = await roll(snap, a)
        outside_comparable.append(repeatable(*outside_read) if args.follow_outside else frozenset())
        if observations is not None:
            observations.require_repeatable_digests(h1, h2)
        if float(np.max(np.abs(x1 - x2))) > 0.0:
            print(f"anchor {a}: untouched twins differ in K; it decides nothing", flush=True)
            base.append(None)
            comparable.append(set())
            continue
        base.append((x1, h1))
        comparable.append({k for k in h1 if h2.get(k) == h1[k]})
    print(f"{len(snaps)} anchors; K* readings comparable per anchor: {[len(c) for c in comparable]}", flush=True)

    read_by_k = _core_attributes()

    def taken_whole(name: str) -> bool:
        return name not in held_units and not (args.split and re.fullmatch(args.split, name))

    def swaps():
        if not ORGANS_WHOLE:
            for organ in sorted(snaps[0].organs):
                entry = snaps[0].organs.get(organ)
                for key in sorted(entry) if isinstance(entry, dict) else ():
                    if key in read_by_k.get(organ, set()) or key.lstrip("_") in read_by_k.get(organ, set()):
                        continue
                    if key not in held_attributes_of(f"organ:{organ}"):
                        yield f"organ:{organ}", key
        # What her modules keep is a unit too: the substate bus, the cognitive
        # event graph, the ontogeny core. A test that swapped only services and
        # phases could never find one of them moving K.
        for key in sorted(set().union(*((s.module_state or {}).keys() for s in snaps))):
            name = f"module:{key}"
            if named.get(name, name) != name:
                continue
            if taken_whole(name):
                yield name, None
                continue
            if held_whole(name):
                continue
            entry = (snaps[0].module_state or {}).get(key)
            captured = entry[1] if isinstance(entry, tuple) and len(entry) == 2 else None
            for attribute in sorted(captured) if isinstance(captured, dict) else ():
                if attribute not in held_attributes_of(name):
                    yield name, attribute
        # And what a saved moment carries that is none of these: the objects some layers of a frame keep to themselves, the
        # budget her noise is drawn from, and what she has written to disk.
        for name in sorted(n for n in named if n.startswith(("layer:", "singleton:"))):
            if named[name] == name:
                yield name, None
        for shelf in shelves(snaps):
            if shelf not in held_attributes_of(STORES):
                yield STORES, shelf
        names = sorted(set().union(*(s.services.keys() for s in snaps)) | set().union(*(s.phases.keys() for s in snaps)))
        for name in names:
            if named.get(name, name) != name:
                continue
            if taken_whole(name):
                yield name, None
                continue
            if held_whole(name):
                continue
            entry = snaps[0].services.get(name) if name in snaps[0].services else snaps[0].phases.get(name)
            for key in sorted(entry) if isinstance(entry, dict) else ():
                if key not in held_attributes_of(name):
                    yield name, key

    def hybrid(a: int, b: int, name: str, key: str | None) -> Any:
        if name == "joint-periphery" or name in coalition_units:
            together = units if name == "joint-periphery" else coalition_units[name]
            snapshot = joint_snapshot(snaps[a], snaps[b], together, kept)
        else:
            together = [(name, key)]
            snapshot = hybrid_snapshot(snaps[a], snaps[b], name, key, kept.get(name, ()))
        return None if snapshot is None else Swapped(snapshot, tuple(dict.fromkeys(n for n, _ in together)), kept, tuple(together))

    one_offs: list[dict[str, Any]] = []

    async def moves(swapped: Any, a: int, label: str = "") -> tuple[bool, float, list[str], float]:
        return await compare_swap(
            roll, snaps[a], swapped, a, base[a], comparable[a],
            label=label, one_offs=one_offs, observations=observations, names=columns,
        )

    async def write(payload: dict[str, Any]) -> None:
        from core.runtime.atomic_writer import async_atomic_write_text
        from core.subject.latch import refuse_if_latched

        refuse_if_latched("the interventional closure results")
        await async_atomic_write_text(out / "interventional_closure.json", json.dumps(
            {**payload, "evidence_source": source, "joint_periphery": args.joint_periphery,
             "failed_phases": failed_since(failed_before, runtime.failures),
             "turns_per_roll": args.turns,
             "reached_outside": reached if args.follow_outside else None,
             "enumerated_swaps": [n if k is None else f"{n}.{k}" for n, k in measured_units],
             "coalition_plan": coalition_plan.description(),
             "anchor_turns": positions, "donor_turn_distances": distances,
             "declared_array_plan": observation_declaration,
             "declared_array_observations": observations.description() if observations else None}, indent=1))

    results: dict[str, dict[str, Any]] = {}
    reached: dict[str, dict[str, int]] = {}
    moved: list[str] = []
    residue: list[dict[str, Any]] = []
    previous = None
    started = time.monotonic()
    whole: set[str] = set()
    units = [(name, key) for name, key in swaps() if name not in live or id(live[name]) not in held_fields]
    from core.subject.coalitions import plan_coalitions

    coalition_plan = plan_coalitions(units, budget=args.coalition_swaps, seed=args.seed)
    coalition_units = {f"coalition:{i:04d}": [units[j] for j in indices]
                       for i, indices in enumerate(coalition_plan.subsets)}
    measured_units = (units + ([("joint-periphery", None)] if args.joint_periphery else [])
                      + [(label, None) for label in coalition_units])
    for name, key in measured_units:
        label = name if key is None else f"{name}.{key}"
        swap = name if key is None else f"{name}|{key}"
        if not in_shard(swap, args.shard) and not made_late(runtime, name):
            continue
        if args.units and name != "joint-periphery" and name not in coalition_units and not re.search(args.units, label):
            continue
        if key is None and name != "joint-periphery" and name not in coalition_units:
            whole.add(label)
        watched[:] = [] if name == "joint-periphery" or name in coalition_units else [(name, key)]
        row: dict[str, Any] = {"tested": 0, "took": 0 if watched else None, "moved_k": 0, "moved_held": 0, "only_in_full": 0, "max_k": 0.0,
                               "held_keys": [], "spilled": []}
        failed_so_far = dict(runtime.failures)
        for a in range(len(snaps)):
            if base[a] is None:
                continue
            for offset in offsets:
                swapped = hybrid(a, (a + offset) % len(snaps), name, key)
                if swapped is None:
                    continue
                row["tested"] += 1
                outside_read.clear()
                stood.clear()
                core_stood.clear()
                _hit, apart, changed, drift = await moves(swapped, a, label)
                if watched:
                    row["took"] += not identical(stood[0], stood[1])
                    row["spilled"] = sorted({*row["spilled"], *spilled(core_stood[::2], core_stood[1::2])[:12]})
                if args.follow_outside:
                    # The untouched roll and the swapped one, and where that moved K*, the same two again.
                    pairs = zip(outside_read[::2], outside_read[1::2], strict=True)
                    seen = [set(changed_parts(one, two, outside_comparable[a], swap)) for one, two in pairs]
                    for part in sorted(set.intersection(*seen)):
                        reached.setdefault(swap, {}).setdefault(part, 0)
                        reached[swap][part] += 1
                if drift > 0.0:
                    residue.append({"after": previous, "anchor": a, "drift": drift})
                    print(f"  RESIDUE: an untouched roll at anchor {a} moved {drift:.3g} after {previous}", flush=True)
                if apart > 0.0:
                    row["moved_k"] += 1
                    row["max_k"] = max(row["max_k"], apart)
                if changed:
                    row["moved_held"] += 1
                    # Moved in what K* holds and in none of the numbers read off it.
                    row["only_in_full"] += apart == 0.0 and all(k.startswith("state.") for k in changed)
                    row["held_keys"] = sorted(set(row["held_keys"]) | set(changed[:5]))
        failed_here = failed_since(failed_so_far, runtime.failures)
        if failed_here:
            row["failed_phases"] = failed_here
            print(f"[{time.monotonic() - started:.0f}s] {label}: steps of a turn that failed or were cut off: {failed_here}", flush=True)
        results[label] = row
        previous = label
        if row["moved_k"] or row["moved_held"]:
            moved.append(label)
            print(f"[{time.monotonic() - started:.0f}s] {label} MOVES K* (K {row['moved_k']}/{row['tested']}, max "
                  f"{row['max_k']:.3g}; held {row['moved_held']}/{row['tested']}, {row['only_in_full']} seen only in full {row['held_keys'][:3]})", flush=True)
        if row["spilled"]:
            print(f"[{time.monotonic() - started:.0f}s] {label} WAS WRITTEN INTO THE CORE by the restore: {row['spilled'][:4]}", flush=True)
        await write({"seed": args.seed, "anchors": len(snaps), "results": results, "moves_k_star": moved, "residue": residue,
               "one_offs": one_offs})

    watched.clear()
    culprits: dict[str, list[str]] = {}
    for label in [m for m in moved if m in whole]:
        if label.startswith("module:"):
            held = (snaps[0].module_state or {}).get(label.split(":", 1)[1])
            entry = held[1] if isinstance(held, tuple) and len(held) == 2 else None
        else:
            field = "services" if label in snaps[0].services else "phases"
            entry = getattr(snaps[0], field).get(label)
        found = []
        for key in sorted(entry) if isinstance(entry, dict) else ():
            hits = 0
            for a in range(len(snaps)):
                if base[a] is None:
                    continue
                for offset in offsets:
                    swapped = hybrid(a, (a + offset) % len(snaps), label, key)
                    if swapped is not None and (await moves(swapped, a, f"{label}.{key}"))[0]:
                        hits += 1
            if hits:
                found.append(key)
        culprits[label] = found
        print(f"  {label}: the attributes that move K*: {found}", flush=True)

    dead = never_took(results)
    spills = wrote_into_core(results)
    verdict = verdict_of(moved, residue, any(b is not None for b in base), dead + spills)
    print(f"parts no swap changed, so nothing is known of them: {dead}", flush=True)
    print(f"parts whose swap the restore wrote into the core as well: {spills}", flush=True)
    print(f"objects that a restore wrote two contents into: {dict(MIXED)}", flush=True)
    print(f"steps of a turn that failed or were cut off while measuring: {failed_since(failed_before, runtime.failures)}", flush=True)
    print(f"\ninterventional closure of K*: {verdict}; {len(results)} swaps; moved by: {moved}", flush=True)
    # A unit that is the same in every anchor and its donors is never varied by
    # a swap, so the test says nothing about it (167 of 960 varied on seed 73).
    singles = {label: row for label, row in results.items()
               if label != "joint-periphery" and label not in coalition_units}
    coverage = {"enumerated": len(singles), "varied": sum(1 for row in singles.values() if row["tested"])}
    print(f"coverage: {coverage['varied']} of {coverage['enumerated']} units outside K* differed between an anchor "
          "and a donor", flush=True)
    await write({"seed": args.seed, "anchors": len(snaps), "spacing": pattern, "donor_offsets": offsets, "donor_distances": distances, "periods_hidden": hidden, "shard": args.shard,
           "verdict": verdict, "results": results, "moves_k_star": moved,
           "residue": residue, "one_offs": one_offs, "culprit_attributes": culprits, "coverage": coverage, "never_took": dead, "wrote_into_core": spills, "mixed_objects": dict(MIXED)})
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
