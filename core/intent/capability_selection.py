"""Which capabilities a turn needs. One answer, for every caller that asks.

LIVE DEFECT, 2026-08-19. Two mechanisms decided this and disagreed. The
capability router matched a request to read a repository against skill
declarations and nominated ``uplink_local`` — whose description mentions a
state-repository — while omitting ``file_operation`` entirely. The tool
handoff, computing the same thing a different way, had the right five. So the
router sent the turn to a skill that could not do the job while the loop knew
which one could.

The selection has three parts, and each exists because the one before it is
not enough on its own:

* **Ranked declaration matches** — what the skills say they do, scored against
  the request. Precise when the request happens to use a word a skill
  declared.
* **Foundational capabilities** — reading, computing and looking things up,
  offered to any request-shaped turn. Nouns are an open class: "read
  README.md" names nothing any skill declares, so ranking alone hands a real
  task nothing at all.
* **Admissibility** — a skill is only offered if some action of it is within
  what the turn may do. Scope is a property of the CALL, so a skill that can
  delete is still offered for its reader.

Takes the skills mapping rather than resolving a service, so the router can
ask during its own construction and the contract can ask from anywhere.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from core.verify import invariant

__all__ = [
    "DEFAULT_CAPABILITY_SET",
    "foreground_instruction",
    "points_at_something_real",
    "select_capabilities",
]

#: How many capabilities one turn may be handed at once. Every capacity
#: offered is also context the model must hold, so this is a working set
#: rather than the catalogue.
DEFAULT_CAPABILITY_SET = 5


def foreground_instruction(text: str) -> str:
    """Read the instruction with quoted and fenced material removed."""
    from core.conversation.request_coverage import markdown_fences
    from core.language.typography import quotation_spans
    from core.runtime.structured_input import extract_supplied_material

    instruction = text
    for fence in reversed(markdown_fences(text)):
        instruction = instruction[:fence.start] + "\n" + instruction[fence.end:]
    supplied = extract_supplied_material(instruction)
    if supplied.has_material:
        instruction = supplied.instruction_text
    for start, end in reversed(quotation_spans(instruction)):
        instruction = instruction[:start] + " " + instruction[end:]
    return instruction


def _asks_for_a_thing(text: str) -> bool:
    """Whether the turn asks for something that exists when it is over."""
    try:
        from core.intent.artifact_request import asks_for_an_artifact

        return bool(asks_for_an_artifact(text))
    # not a failure: the reader could not be asked, so nothing here claims it holds.
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


def _wants_more_than_an_answer(text: str) -> bool:
    """Whether the turn needs something the reply alone cannot be.

    Two ways that happens, and each cost a live turn on 2026-08-22. The
    request points at something only looking can answer — a path on this disk,
    an address. Or it asks for a thing that exists afterwards: "Six slides, no
    fluff" was read as a request for prose, so not one capability was offered
    and the model invented a tool to call.
    """
    if points_at_something_real(text):
        return True
    try:
        from core.intent.artifact_request import asks_for_an_artifact
        from core.intent.asks_to_go_online import asks_into_her_mail

        # Her inbox is such a place: what is in it is known by looking (LIVE 2026-11-10, "tell me what's in your
        # inbox" was read as a request for prose and no capability was offered).
        if asks_into_her_mail(text):
            return True

        return bool(asks_for_an_artifact(text))
    # not a failure: the reader could not be asked, so nothing here claims it holds.
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


def points_at_something_real(text: str) -> bool:
    """Whether the request names an artifact the answer depends on.

    A path that resolves on this disk, or an address. Both are already read
    elsewhere for the same reason: the bytes are AT that place, so no amount
    of prose substitutes for looking.
    """
    try:
        from core.intent.opaque_spans import first_named_url

        if first_named_url(text):
            return True
    # not a failure: the reader could not be asked, so nothing here claims it holds.
    except (ImportError, AttributeError, TypeError, ValueError):
        pass
    try:
        from core.conversation.filesystem_check import requested_file_read

        named = requested_file_read(text)
        if named is not None and getattr(named, "exists", False):
            return True
    # not a failure: the reader could not be asked, so nothing here claims it holds.
    except (ImportError, AttributeError, TypeError, ValueError):
        pass
    # A directory named outright, which the file check does not claim.
    #
    # LIVE, 2026-08-25: the pattern here ended at `[\w.\-~/]+`, so a path at
    # the end of a sentence came back with the full stop attached and did not
    # resolve. Nothing pointed at anything real, no tool was selected, and a
    # request to diagnose a project was answered with a capability catalogue.
    # The reader lives in one place now.
    try:
        from core.language.named_paths import first_existing_path

        if first_existing_path(text) is not None:
            return True
    # not a failure: the reader could not be asked, so nothing here claims it holds.
    except (ImportError, OSError, ValueError):
        pass
    return False


#: How far the best declaration match must lead the next for it alone to be
#: the capability asked for, and how much of the request it must match.
DECISIVE_LEAD, DECISIVE_LEAST = 2.0, 4.0


def _decisive(ranked: list[tuple[str, float]]) -> str | None:
    """The capability that matches the request decisively better than every other, or None."""
    if not ranked or ranked[0][1] < DECISIVE_LEAST:
        return None
    runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
    return ranked[0][0] if ranked[0][1] >= DECISIVE_LEAD * runner_up else None


def artifact_capability_precedes_desktop(objective: str, skills: Mapping[str, Any]) -> bool:
    """Defer desktop shortcuts when the strongest declaration owns an artifact.

    This decides which lane must reason about the request, not which tool
    must run. Dispatch still resolves ambiguity and checks its authority.
    A generic desktop plan cannot replace a registered artifact operation.
    """
    from core.intent.declared_capability import (
        declared_vocabulary,
        distinctive_objects,
        rank_declaration_matches,
    )

    catalogue = {name: declared_vocabulary(name, str(getattr(meta, "description", "") or ""))
                 for name, meta in skills.items() if getattr(meta, "enabled", True)}
    ranked = rank_declaration_matches(objective, catalogue, distinctive_objects(catalogue))
    if not ranked or ranked[0][1] < DECISIVE_LEAST:
        return False
    name, score = ranked[0]
    if len(ranked) > 1 and ranked[1][1] == score:
        return False
    return getattr(skills.get(name), "effect_scope", "") == "read_write_artifacts"


def the_one_asked_for(objective: str, offered: Mapping[str, Any]) -> str | None:
    """The one capability offered that the request plainly asks for, or None.

    Plainly: two readings agree. What the request says matches this one
    capability's own declaration decisively (see _decisive), and its own
    trigger phrases match the request too. Then there is no choice to hand
    to anyone: the request named the act.
    """
    import re

    if len(offered) != 1:
        return None
    name = next(iter(offered))
    try:
        from core.container import ServiceContainer

        engine = ServiceContainer.get("capability_engine", default=None)
    except Exception:  # noqa: BLE001 - not a failure: no catalogue here means no plain answer
        return None
    skills = getattr(engine, "skills", None) or {}
    meta = skills.get(name)
    if meta is None:
        return None
    from core.intent.declared_capability import (
        declared_vocabulary,
        distinctive_objects,
        rank_declaration_matches,
    )

    catalogue = {
        other: declared_vocabulary(other, str(getattr(m, "description", "") or ""))
        for other, m in skills.items() if getattr(m, "enabled", True)
    }
    if _decisive(rank_declaration_matches(objective, catalogue, distinctive_objects(catalogue))) != name:
        return None
    patterns = list(getattr(meta, "trigger_patterns", None) or ())
    return name if any(re.search(pattern, objective, re.IGNORECASE) for pattern in patterns) else None


def select_capabilities(
    objective: str,
    skills: Mapping[str, Any],
    *,
    ceiling: str,
    admissible_scopes: frozenset[str] | set[str],
    limit: int = DEFAULT_CAPABILITY_SET,
) -> list[str]:
    """The capabilities this request needs, most specific first.

    ``ceiling`` is the most dangerous effect scope this turn may reach, and
    ``admissible_scopes`` are the scopes a skill may carry outright. A skill
    outside both is still offered when one of its ACTIONS is within the
    ceiling, because the dispatch refuses the actions that are not.
    """
    text = str(objective or "").strip()
    if not text or not skills:
        return []

    # The deliverable owner is shared with turn analysis. A request to explain,
    # compare, describe, or otherwise answer in this reply is not an external
    # effect merely because its grammar is imperative. Without this boundary,
    # "show the distance updates" in a Dijkstra explanation nominated five
    # unrelated tools after the resident model had already produced an answer.
    # ...unless the request points at something only looking can answer.
    #
    # LIVE, 2026-08-22: "there's a small python project at <path> — one of its
    # tests fails and I can't see why. can you look at it and tell me what's
    # actually wrong?" was read as a request for prose, so no capability was
    # offered at all, and the turn fell through to the desktop lane, where
    # os_automation spent thirty-seven seconds failing to compile AppleScript
    # for a Python question.
    #
    # The grammar was right: it does ask to be told something. What it asks to
    # be told is not knowable without running the project. A named address or
    # a path on this disk is the difference between answering and looking.
    from core.intent.declared_capability import settles_by_computation
    from core.runtime.skill_task_bridge import looks_like_inline_answer_request

    if (
        looks_like_inline_answer_request(text)
        and not _wants_more_than_an_answer(text)
        and not settles_by_computation(text)
    ):
        return []

    from core.intent.declared_capability import (
        asks_why_something_behaves,
        behaviour_capabilities,
        computation_capabilities,
        declared_vocabulary,
        distinctive_objects,
        foundational_capabilities,
        looks_like_a_request,
        producing_capabilities,
        rank_declaration_matches,
        requested_foundational_domains,
    )
    from core.skills.action_scope import resolve_skill_target, skill_has_action_within
    from core.skills.catalog_policy import NOT_OFFERED_TO_A_TURN

    catalogue = {
        name: declared_vocabulary(name, str(getattr(meta, "description", "") or ""))
        for name, meta in skills.items()
        if getattr(meta, "enabled", True) and name not in NOT_OFFERED_TO_A_TURN
    }
    if not catalogue:
        return []

    ranked = rank_declaration_matches(text, catalogue, distinctive_objects(catalogue))
    # A semantic neighbour is not automatically a plausible tool. "Run
    # Python" gave code_repl 1.75 but also admitted a program-DNA equivalence
    # battery at 0.75 because program and Python share a domain class. Keep the
    # strongest evidence class; materially different domains are added below
    # from the request's objects, so compound tasks retain their working set.
    strongest = ranked[0][1] if ranked else 0.0
    ordered = [name for name, score in ranked if score == strongest]
    # One capability that says what was asked far better than any other is
    # the one asked for, and is offered alone. A working set beside it is a
    # toolbox to look around in first: LIVE 2026-10-04, offered the repair
    # and file reading for "fix it, then play it", the model read the file
    # twice and spent three and a half minutes before calling the repair,
    # which reads the file itself.
    decisive = _decisive(ranked)
    if decisive is not None:
        meta = skills.get(decisive)
        scope = str(getattr(meta, "effect_scope", "") or "").strip().lower()
        if scope in admissible_scopes or skill_has_action_within(resolve_skill_target(meta), scope, ceiling):
            return [decisive]
    # A question that names something real is a request, whatever its mood.
    #
    # LIVE, 2026-08-22: "why is the test failing in <path>" is not imperative,
    # so nothing foundational was offered and the turn was left with no way to
    # look at the thing it was asked about.
    if looks_like_a_request(text) or _wants_more_than_an_answer(text):
        domains = requested_foundational_domains(text)
        for name in foundational_capabilities(catalogue, domains):
            if name not in ordered:
                ordered.append(name)
    if asks_why_something_behaves(text) and points_at_something_real(text):
        # A cause is not in the request and not in memory. It is in the thing,
        # and the only way to it is to run the thing and look.
        for name in behaviour_capabilities(catalogue):
            if name not in ordered:
                ordered.insert(0, name)
    if _asks_for_a_thing(text):
        # A thing asked for by name. Not an `elif`: a request can both look
        # like a request and ask for something to exist, and the first
        # arrangement of this made the foundational branch swallow it.
        #
        # LIVE, 2026-08-22: "Six slides, no fluff" ranked nothing, because
        # ranking reads a verb acting on an object and that is a noun with a
        # count in front of it. The reader that decides whether a thing was
        # asked for had already said yes and nothing turned that into an
        # offer, so the model invented a tool to call.
        for name in producing_capabilities(catalogue):
            if name not in ordered:
                ordered.append(name)
    from core.intent.asks_to_go_online import asks_into_her_mail

    if asks_into_her_mail(text):
        # Her inbox named is her mail asked for, as a site named is her browser. LIVE 2026-11-10 "Can you check your
        # email and tell me what's in your inbox?" ranked nothing: her mail declares "email" among its acts, so the
        # first clause held two acts and no object and the second an object and no act. The capability that declares
        # the inbox is the one asked for; of several (Reddit has one too), those that share most of the request's words.
        said = set(re.findall(r"[a-z]+", text.lower()))
        shared = {name: len(said & (acts | things)) for name, (acts, things) in catalogue.items() if "inbox" in acts | things}
        for name in sorted(name for name, count in shared.items() if count == max(shared.values())):
            if name not in ordered:
                ordered.insert(0, name)
    if not ordered and settles_by_computation(text):
        # A problem to work out asks for no capability by name, so the mood
        # gate above leaves it with nothing — and a finite constraint problem
        # is exactly the case where enumeration is not a heuristic but the
        # definition of the answer. Only the computing primitives: searching
        # the web for a seating puzzle is noise, and every capability offered
        # is context the model has to hold.
        for name in computation_capabilities(catalogue):
            if name not in ordered:
                ordered.append(name)

    chosen: list[str] = []
    for name in ordered:
        meta = skills.get(name)
        scope = str(getattr(meta, "effect_scope", "") or "").strip().lower()
        if scope in admissible_scopes or skill_has_action_within(
            resolve_skill_target(meta), scope, ceiling
        ):
            chosen.append(name)
        if len(chosen) >= max(1, int(limit)):
            break
    return chosen


def _artifact_lane_is_owned_by_the_declaration() -> bool:
    from types import SimpleNamespace

    metadata = SimpleNamespace(description="Fix a broken program, game, page or script in a file. "
                               "Run it, watch its behaviour, repair its bugs, and play the result.",
                               enabled=True, effect_scope="read_write_artifacts")
    request = "Fix the broken game at /tmp/example.html, then play it for three attempts to show the repair works."
    if not artifact_capability_precedes_desktop(request, {"an_external_operation": metadata}):
        return False
    metadata.effect_scope = "foreground_desktop_control"
    return not artifact_capability_precedes_desktop(request, {"an_external_operation": metadata})


@invariant("intent.artifact_lane_follows_declared_effect", scope="intent",
           owner="core/intent/capability_selection.py", observational=False)
def _artifact_lane_invariant() -> tuple:
    assert _artifact_lane_is_owned_by_the_declaration(), "desktop shortcut discarded the artifact owner"
    return ()
