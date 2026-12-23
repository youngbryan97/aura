"""Who owns each durable field, and how it was worked out.

Generative Agents keeps its persona state small enough that one object owns
each fact. Aura's is 98 leaf fields across eight organs, which is right for
what it does and leaves a question the smaller system never has to ask: for
any one field, which thing decides its value?

Three answers count as owned, in this order:

1. A phase declares it in ``cognitive_contract``. The compiled plan already
   says which phases write which paths, so this needs no new declaration and
   cannot drift from what actually runs.
2. Exactly one module in ``core`` assigns it. That module is the owner in
   fact, whether or not anyone wrote it down.
3. It is in ``THE_DECLARED_OWNERS`` below, because several modules write it
   and one of them is the authority.

Anything else is unclassified: a field several things write with no stated
authority, or one nothing appears to write at all — which usually means it is
mutated in place, and a field mutated in place through a container reference
has no owner in any useful sense.

The measurement is deliberately limited to nested fields — ``cognition.mode``,
not ``version``. A bare attribute assignment to ``version`` or ``updated_at``
matches a dozen unrelated dataclasses, and a count built on that would be
confidently wrong. The eighteen top-level scalars are listed as out of reach
rather than guessed at.
"""
from __future__ import annotations

import ast
import dataclasses
import functools
import json
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

logger = logging.getLogger("Aura.WhoOwnsEachField")

__all__ = [
    "THE_DECLARED_OWNERS",
    "every_field",
    "how_ownership_stands",
    "the_owner_of",
    "what_it_stood_at_last_time",
    "what_nobody_owns",
]

#: Fields several modules write, and which one is the authority. Each says
#: what the others are doing, because "one owner" is only true if the rest are
#: something other than writers.
THE_DECLARED_OWNERS: dict[str, dict[str, str]] = {
    "cognition.memory_scores": {
        "owner": "core/phases/memory_retrieval.py",
        "others": "the retrieval phase scores the recall and clears it when a "
        "turn recalls nothing; workspace_feed and the subject driver keep the "
        "same list trimmed to what they can hold, and memory_consolidation "
        "clears it with the memories it consolidated",
    },
    "affect.markers": {
        "owner": "core/phases/affect_update.py",
        "others": "the affect update builds the marker dict each turn; "
        "affect_readings writes the song organs' readings into the same dict "
        "and hands it back; the emotional tick in upgrades_10x makes the dict "
        "only when it is missing, then adds the hardware stress marker",
    },
    "cognition.rolling_summary": {
        "owner": "core/state/aura_state.py",
        "others": "the state folds each new summary into the earlier one; "
        "continuity restores the subject thread on boot only when the summary "
        "is empty",
    },
    "identity.bonding_level": {
        "owner": "core/phases/bonding_phase.py",
        "others": "the bonding phase settles and raises it; canonical_self "
        "restores the saved value when the self is loaded",
    },
    "identity.personality_growth": {
        "owner": "core/phases/bonding_phase.py",
        "others": "the bonding phase writes what the bond grew; canonical_self "
        "restores the saved traits when the self is loaded",
    },
    "world.recent_percepts": {
        "owner": "core/state/percepts.py",
        "others": "whatever senses something adds one to the stream, several "
        "through emit_percept; each reader marks what it has taken; recall "
        "withdraws its own when the conversation changes; the response phase "
        "drops the oldest over the cap",
    },
    "motivation.forces": {
        "owner": "core/phases/motivation_update.py",
        "others": "written through a local alias the assignment scan cannot "
        "follow; the subject schema reads it into deliberation and nothing "
        "else writes it",
    },
    "cognition.last_action_source": {
        "owner": "core/kernel/turn_door.py",
        "others": "the tick stamps the turn's origin when its phases finish, "
        "through the door the subject driver also closes its turns with; the "
        "driver then names the actor when she acts; motivation_update reads it "
        "for which drive spent the fuel; subject/state and clamp hash it into "
        "the subject vector and never write it",
    },
    "soma.effort": {
        "owner": "core/phases/proprioceptive_loop.py",
        "others": "the loop copies what the effort ledger spent this cycle; "
        "note_effort adds to that ledger from wherever work happens, and "
        "subject/state reads the recall entry out of it",
    },
    "soma.exertion": {
        "owner": "core/phases/proprioceptive_loop.py",
        "others": "derived by the same loop from the ledger; the subject "
        "perturbation moves it deliberately, because an experiment holding the "
        "host still needs one body channel that is hers rather than the machine's",
    },
    "cognition.current_objective": {
        "owner": "core/phases/cognitive_routing.py",
        "others": "the kernel and mind_tick set it at the start of a turn and "
        "clear it at the end; executive_authority and executive_closure "
        "propose, response_policy reads it back",
    },
    "cognition.current_origin": {
        "owner": "core/phases/cognitive_routing.py",
        "others": "written beside current_objective by the same writers; it is "
        "one fact in two fields and they are never set apart",
    },
    "cognition.current_mode": {
        "owner": "core/phases/cognitive_routing.py",
        "others": "advisory_passes and phi_consciousness raise it for a turn; "
        "will_engine lowers it under refusal",
    },
    "cognition.attention_focus": {
        "owner": "core/consciousness/executive_closure.py",
        "others": "the assembler and advisory passes clear it when the thing "
        "attended to is gone",
    },
    "cognition.last_response": {
        "owner": "core/phases/response_generation.py",
        "others": "repair_phase replaces it with the repaired reply, "
        "response_policy blanks it on refusal",
    },
    "cognition.active_goals": {
        "owner": "core/consciousness/executive_closure.py",
        "others": "aura_state prunes them during trimming",
    },
    "identity.name": {
        "owner": "core/self/canonical_self.py",
        "others": "identity_reflection reads it back onto state after a "
        "reflection pass",
    },
    "identity.current_narrative": {
        "owner": "core/self/canonical_self.py",
        "others": "kernel tick projects the signed revision onto its derived state",
    },
    "identity.stability": {
        "owner": "core/self/canonical_self.py",
        "others": "memory_consolidation lowers it when consolidation finds "
        "contradiction",
    },
    "affect.dominant_emotion": {
        "owner": "core/self/canonical_self.py",
        "others": "stream_of_being names it for the moment being narrated",
    },
}

#: The organs whose fields this can attribute. A top-level scalar on AuraState
#: cannot be: `x.version = 1` appears in a dozen unrelated dataclasses and
#: nothing in the assignment says which one it is.
_NESTED_ONLY = True


def every_field() -> list[str]:
    """Every leaf field of AuraState, as a dotted path."""
    from core.state.aura_state import AuraState

    def leaves(obj: Any, prefix: str = "") -> list[str]:
        found: list[str] = []
        for one in dataclasses.fields(obj):
            value = getattr(obj, one.name, None)
            if dataclasses.is_dataclass(value) and not isinstance(value, type):
                found.extend(leaves(value, f"{prefix}{one.name}."))
            else:
                found.append(f"{prefix}{one.name}")
        return found

    return leaves(AuraState())


@functools.lru_cache(maxsize=1)
def _declared_by_a_phase() -> frozenset[str]:
    from core.runtime.the_shape_of_one_turn import THE_MODES, compile_the_cognition

    written: set[str] = set()
    for mode in THE_MODES:
        for phase in compile_the_cognition(mode).phases:
            written.update(phase.writes)
    return frozenset(written)


@functools.lru_cache(maxsize=4)
def _who_assigns(root: Path) -> dict[str, frozenset[str]]:
    """Modules that assign each nested field, by exact two-segment match.

    Cached: this walks every file under ``core`` and parses it, which takes
    about twenty seconds. Called once per question it was answering the same
    question fourteen times over.
    """
    nested = {one for one in every_field() if one.count(".") == 1}
    organs = {one.split(".", 1)[0] for one in nested}
    found: dict[str, set[str]] = defaultdict(set)
    for path in sorted((root / "core").rglob("*.py")):
        if "__pycache__" in str(path):
            continue
        try:
            tree = ast.parse(path.read_text("utf-8", errors="ignore"))
        except (SyntaxError, OSError, ValueError):
            continue
        rel = str(path.relative_to(root))
        # A local that holds an organ under another name: `cog = new_state.cognition` and then `cog.discourse_topic =
        # ...` is how the conversation phase writes five fields, and a chain read only by the local's own name counted
        # them as written by nothing (9 December 2026).
        holds = {
            target.id: node.value.attr
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Attribute) and node.value.attr in organs
            for target in node.targets
            if isinstance(target, ast.Name)
        }
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Assign, ast.AugAssign)):
                continue
            targets = (
                node.targets if isinstance(node, ast.Assign) else [node.target]
            )
            for target in targets:
                if not isinstance(target, ast.Attribute):
                    continue
                parts: list[str] = []
                cursor: Any = target
                while isinstance(cursor, ast.Attribute):
                    parts.append(cursor.attr)
                    cursor = cursor.value
                # The organ held in a local of its own name. `affect =
                # state.affect` and then `affect.borrowed_feeling = ...` is how
                # every reading in the affect phase is written, and a chain
                # that stopped at the attribute counted none of them: eighteen
                # fields that one module assigns read as assigned by nothing.
                if isinstance(cursor, ast.Name):
                    parts.append(holds.get(cursor.id, cursor.id) if len(parts) == 1 else cursor.id)
                parts.reverse()
                if len(parts) < 2:
                    continue
                dotted = ".".join(parts[-2:])
                if dotted in nested:
                    found[dotted].add(rel)
    return {path: frozenset(who) for path, who in found.items()}


@functools.lru_cache(maxsize=4)
def _stands(here: Path) -> dict[str, Any]:
    """Cached because the source does not change while the process runs.

    Without this the health report took eighteen seconds on its first call and
    two to four on every one after — a report that expensive stops being read,
    and the runtime calls it on a route.
    """
    return _work_out_how_ownership_stands(here)


def how_ownership_stands(root: Path | None = None) -> dict[str, Any]:
    """The whole picture, in the order the three answers are tried."""
    here = root or Path(__file__).resolve().parents[2]
    return dict(_stands(here))


def _work_out_how_ownership_stands(here: Path) -> dict[str, Any]:
    fields = every_field()
    nested = [one for one in fields if one.count(".") == 1]
    by_a_phase = _declared_by_a_phase()
    assigns = _who_assigns(here)

    phase_owned = [one for one in nested if one in by_a_phase]
    rest = [one for one in nested if one not in by_a_phase]
    single = [one for one in rest if len(assigns.get(one, ())) == 1]
    declared = [
        one
        for one in rest
        if one not in single and one in THE_DECLARED_OWNERS
    ]
    contested = [
        one
        for one in rest
        if one not in single
        and one not in THE_DECLARED_OWNERS
        and len(assigns.get(one, ())) > 1
    ]
    # After all three answers, not beside them. A field nothing appears to
    # assign is usually mutated in place through a container reference — which
    # is exactly when a declaration is the only way to say who owns it. Left
    # out of this exclusion, a declared field was counted both as owned and as
    # nobody's, and `soma.effort` appeared in both answers at once.
    silent = [
        one
        for one in rest
        if not assigns.get(one) and one not in THE_DECLARED_OWNERS
    ]

    return {
        "fields": len(fields),
        "nested": len(nested),
        "out_of_reach": len(fields) - len(nested),
        "owned_by_a_phase": sorted(phase_owned),
        "owned_by_one_module": sorted(single),
        "owned_by_declaration": sorted(declared),
        "written_by_several_with_no_authority": sorted(contested),
        "written_by_nothing_that_assigns": sorted(silent),
        "unclassified": len(contested) + len(silent),
    }


def the_owner_of(path: str, root: Path | None = None) -> dict[str, str] | None:
    """Who owns one field, and how that was worked out. None if nobody does."""
    here = root or Path(__file__).resolve().parents[2]
    if path in _declared_by_a_phase():
        from core.runtime.the_shape_of_one_turn import compile_the_cognition

        writers = [
            phase.phase
            for phase in compile_the_cognition("foreground").phases
            if path in phase.writes
        ]
        return {
            "owner": writers[-1] if writers else "a phase",
            "how": "declared in the phase contract",
        }
    assigns = _who_assigns(here).get(path, set())
    if len(assigns) == 1:
        return {"owner": next(iter(assigns)), "how": "the only module that assigns it"}
    declared = THE_DECLARED_OWNERS.get(path)
    if declared:
        return {
            "owner": declared["owner"],
            "how": "declared, because several write it",
            "others": declared["others"],
        }
    return None


def what_it_stood_at_last_time() -> dict[str, Any]:
    """The committed measurement, read from the baseline file.

    Cheap on purpose. Working it out means parsing every file under ``core``,
    which takes eleven seconds, and the health report is served on a route —
    a report that expensive stops being read. The baseline is the number this
    commit stands behind; ``how_ownership_stands`` is what the gate runs.
    """
    where = Path(__file__).resolve().parents[2] / "config" / "field_ownership_baseline.json"
    try:
        held = json.loads(where.read_text("utf-8"))
    except (OSError, ValueError) as exc:
        logger.debug("no field-ownership baseline: %s", exc)
        return {"unclassified": None, "note": "no baseline"}
    return {
        "unclassified": held.get("count"),
        "owned": held.get("owned"),
        "out_of_reach": held.get("out_of_reach"),
        "worked_out_this_process": _stands.cache_info().currsize > 0,
    }


def what_nobody_owns(root: Path | None = None) -> list[str]:
    """The gate. A field with no authority, and the baseline only shrinks."""
    stands = how_ownership_stands(root)
    return sorted(
        stands["written_by_several_with_no_authority"]
        + stands["written_by_nothing_that_assigns"]
    )
