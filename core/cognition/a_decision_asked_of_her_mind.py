"""A decision asked of her whole mind: each faculty that can speak to it answers, and what each has been worth on
decisions of that kind decides how much it counts.

Her faculties met in one place, the global workspace, and only one way: a decision made in a task was offered there,
and the faculties that heard it noted that she was attending to something. Nothing went back to the decision. Bryan,
29 November 2026: "This is all one mind and can talk to and work together"; "Everything is at her disposal".

A decision is asked here as what it is: its kind, its options, and what makes two situations the same one. Every
faculty registered for the kind answers at once, each within its own bound, with what it favours or holds against
each option and anything it rules out. What one faculty rules out is out however much the others want it
(core/interiority/arbitration.py's first rule). The rest is summed, each faculty's view weighed by its record on this
kind of decision: the share of its views the outcome bore out, by the rule of succession, so a faculty starts at
even and earns or loses weight by being right. A faculty whose answer costs much (her model) is asked only where the
others leave the decision open. The question and what was heard go into the workspace, the stream the rest of her
mind reads.

What came of the decision is told back (``came_of_it``). That keeps what each option came to in each situation, which
is her memory of her own decisions and one of the faculties here, and it scores every faculty that gave a view.

Nothing here knows a kind of decision. A kind, its options and its situations are the asker's.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import uuid
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.Cognition.ADecisionAsked")

__all__ = ["Answer", "Asked", "Heard", "answers", "ask_her_mind", "came_of_it", "declare_whole_mind_faculty",
           "faculties_for", "worth_of"]

#: Where what she has learned of her decisions is kept: per kind, each faculty's views and how many the outcome bore
#: out, and each situation's options with how many times each came out well of how many it was tried.
KEPT = "decisions-asked-of-her-mind"
#: The standing in the workspace of a question asked of her mind: that of a decision made in a task, which is what
#: it becomes (core/skills/screen_pursuit.py, _publish_decision).
IN_THE_STREAM = 0.9
#: The longest a faculty is waited on, as a share of what the asker gives the whole decision.
_ONE_FACULTY_S = 1.0


@dataclass(frozen=True)
class Asked:
    """A decision as it is put: its kind, the options, and what makes two situations of it the same one.

    ``one_right`` is that each situation has one right option: once one has come out well, the others are not it.
    ``given_up_after`` is how many times an option may come out badly in a situation, and never well, before it is
    not tried there again; none, where it is 0.
    """

    kind: str
    options: tuple[str, ...]
    key: str = ""
    situation: Mapping[str, Any] = field(default_factory=dict)
    one_right: bool = False
    given_up_after: int = 0
    within_s: float = 5.0
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    #: Whether, left open, it is read by her sources in the background (core/cognition/asking_her_sources.py): not
    #: where her model is a faculty of it already.
    asks_her_sources: bool = True


@dataclass(frozen=True)
class Answer:
    """What one faculty says of the options: support in [-1, 1] for those it has a view on, and those it rules out.

    ``rules_out`` is for what is known to be impossible or is not allowed. Nothing another faculty says brings back what
    is ruled out, so what is only expected is never put there, however sure: that is support below nothing, which is
    weighed. Each place that rules something out is named, with why it is known, in
    tests/test_what_is_only_expected_rules_nothing_out.py.
    """

    faculty: str
    favours: Mapping[str, float] = field(default_factory=dict)
    rules_out: frozenset[str] = frozenset()
    because: str = ""


@dataclass
class Heard:
    """Everything said of a decision, what it came to, and why."""

    asked: Asked
    answers: list[Answer]
    chosen: str | None
    why: str
    standing: dict[str, float] = field(default_factory=dict)


Answerer = Callable[[Asked], "Awaitable[Answer | None] | Answer | None"]
#: Each faculty's answerer for the kinds it answers, by its name and those kinds: one faculty may answer several kinds
#: of decision, each its own way.
_ANSWERERS: dict[tuple[str, frozenset[str] | None], tuple[Answerer, bool, float | None]] = {}
_LOCK = checked_lock("cognition.a_decision_asked_of_her_mind.answerers")


def answers(faculty: str, *, kinds: tuple[str, ...] | None = None, costly: bool = False,
            within_s: float | None = None) -> Callable[[Answerer], Answerer]:
    """Register ``faculty`` as one that answers decisions of ``kinds`` (all, where None). ``within_s`` is how long it
    takes to answer where that is its own, as her model's reading is, and not the asker's to set."""

    def register(answerer: Answerer) -> Answerer:
        with _LOCK:
            _ANSWERERS[(faculty, frozenset(kinds) if kinds is not None else None)] = (answerer, costly, within_s)
        return answerer

    return register


def faculties_for(kind: str) -> list[str]:
    """The faculties that answer decisions of ``kind``."""
    with _LOCK:
        return list(dict.fromkeys(name for (name, kinds) in _ANSWERERS if kinds is None or kind in kinds))


def _kept() -> dict[str, Any]:
    from core.runtime.what_she_learned import recall

    return dict(recall(KEPT) or {})


def worth_of(kind: str, faculty: str, kept: Mapping[str, Any] | None = None) -> float:
    """How far ``faculty``'s views on decisions of ``kind`` have been borne out: (right + 1) / (said + 2)."""
    held = (((kept if kept is not None else _kept()).get(kind) or {}).get("faculties") or {}).get(faculty) or [0, 0]
    right, said = int(held[0]), int(held[1])
    return (right + 1) / (said + 2)


async def _one(faculty: str, answerer: Answerer, asked: Asked, within_s: float) -> Answer | None:
    from core.runtime.errors import record_degradation

    try:
        said = answerer(asked)
        if inspect.isawaitable(said):
            said = await asyncio.wait_for(said, timeout=within_s)
    except TimeoutError:
        logger.info("%s gave no answer to %r within %.1f s", faculty, asked.kind, within_s)
        return None
    except Exception as exc:  # noqa: BLE001 - one faculty failing does not stop the others answering
        record_degradation("a_decision_asked_of_her_mind", exc, severity="info",
                           action=f"decided {asked.kind!r} without {faculty}")
        return None
    if not isinstance(said, Answer):
        return None
    options = set(asked.options)
    return Answer(faculty=faculty,
                  favours={o: max(-1.0, min(1.0, float(v))) for o, v in said.favours.items() if o in options},
                  rules_out=frozenset(o for o in said.rules_out if o in options), because=said.because)


def _weighed(asked: Asked, heard: list[Answer], kept: Mapping[str, Any]) -> tuple[str | None, str, dict[str, float]]:
    out = set().union(*(a.rules_out for a in heard)) if heard else set()
    standing = {o: 0.0 for o in asked.options if o not in out}
    viewed: set[str] = set()
    for answer in heard:
        weight = worth_of(asked.kind, answer.faculty, kept)
        for option, support in answer.favours.items():
            if option in standing:
                standing[option] += weight * support
                viewed.add(option)
    if not standing:
        return None, "every option was ruled out", standing
    if out and len(standing) == 1:
        # What is ruled out decides where it leaves one option, whatever is said of that one.
        return next(iter(standing)), "", standing
    ranked = sorted(standing.items(), key=lambda kv: -kv[1])
    best, score = ranked[0]
    if best not in viewed or score <= 0.0:
        return None, "no faculty spoke for any option", standing
    if len(ranked) > 1 and ranked[1][1] >= score:
        return None, f"{best!r} and {ranked[1][0]!r} stand level", standing
    return best, "", standing


def _publish(source: str, payload: dict[str, Any], reason: str) -> None:
    """Into the workspace, the stream the rest of her mind reads; nothing where none is running."""
    try:
        from core.consciousness.workspace_candidate import ContentType
        from core.container import ServiceContainer
        from core.runtime.task_ownership import create_owned_asyncio_task

        workspace = ServiceContainer.get("global_workspace", default=None)
        publish = getattr(workspace, "publish", None) if workspace is not None else None
        if publish is None:
            return
        asyncio.get_running_loop()
        task = create_owned_asyncio_task(publish(priority=IN_THE_STREAM, source=source, payload=payload,
                                                 reason=reason[:200], content_type=ContentType.INTENTIONAL),
                                         name=f"workspace.{source}")
        task.add_done_callback(lambda done: done.cancelled() or done.exception())
    # not a failure: outside a running loop, or with no workspace, there is no stream to put it in.
    except (ImportError, AttributeError, RuntimeError, TypeError, ValueError):
        return


async def ask_her_mind(asked: Asked) -> Heard:
    """``asked`` put to every faculty that answers its kind: the cheap ones at once, the costly only where they leave it
    open; what they said, weighed by what each has been worth on this kind, and the option it comes to."""
    with _LOCK:
        registered = [(name, fn, costly, own) for (name, kinds), (fn, costly, own) in _ANSWERERS.items()
                      if kinds is None or asked.kind in kinds]
    kept = _kept()
    bound = asked.within_s * _ONE_FACULTY_S
    _publish("a_decision_asked", {"schema": "aura.decision_asked.v1", "kind": asked.kind, "id": asked.id,
                                  "options": list(asked.options)[:20], "key": asked.key},
             f"asked: {asked.kind}")
    heard = [a for a in await asyncio.gather(*(_one(n, f, asked, own or bound) for n, f, costly, own in registered
                                               if not costly)) if a is not None]
    chosen, why, standing = _weighed(asked, heard, kept)
    # A costly faculty is asked where the others leave it open, and not where they have ruled every option out:
    # nothing it says brings back what is ruled out.
    if chosen is None and standing:
        more = [a for a in await asyncio.gather(*(_one(n, f, asked, own or bound) for n, f, costly, own in registered
                                                  if costly)) if a is not None]
        if more:
            heard += more
            chosen, why, standing = _weighed(asked, heard, kept)
    result = Heard(asked=asked, answers=heard, chosen=chosen, why=why, standing=standing)
    if chosen is None and standing and asked.asks_her_sources:
        # Left open by every faculty she has: she asks her sources, and goes on. How her model reads the choices from
        # what was found is one more view the next time it is asked, weighed with the rest
        # (core/cognition/asking_her_sources.py).
        from core.cognition.asking_her_sources import wonder_about_a_choice

        wonder_about_a_choice(asked)
    with _LOCK:
        _PARTICIPATION["asked"] += 1
        _PARTICIPATION["answered"] += len(heard)
        _PARTICIPATION["registered"] += len(registered)
    logger.info("%s: %s (%s)", asked.kind, chosen if chosen is not None else f"undecided, {why}",
                "; ".join(f"{a.faculty}: {', '.join(f'{o} {v:+.2f}' for o, v in a.favours.items()) or 'no view'}"
                          + (f", rules out {sorted(a.rules_out)}" if a.rules_out else "") for a in heard) or "nobody")
    _publish("a_decision_heard", {"schema": "aura.decision_heard.v1", "kind": asked.kind, "id": asked.id,
                                  "chosen": chosen, "why": why,
                                  "faculties": [a.faculty for a in heard]},
             f"{asked.kind}: {chosen}")
    return result


#: How many outcomes of each kind of decision are remembered as told, the latest last.
TOLD = 500


def came_of_it(heard: Heard, option: str, good: bool) -> None:
    """What came of taking ``option`` in ``heard``'s decision: kept for that situation, and each faculty that had a view
    on it scored by whether the outcome bore that view out. The grounding faculty's affordances are told too.

    It is counted once for each option of a decision. Told again, by a try made again or after a restart, nothing
    changes, whatever is said the second time. That it was told is kept in the same write as what was learned of it, so
    neither can be there without the other."""
    from core.runtime.what_she_learned import change

    asked = heard.asked
    this = f"{asked.id}|{option}"

    def counted(kept: dict[str, Any]) -> dict[str, Any] | None:
        kind = dict(kept.get(asked.kind) or {})
        told = list(kind.get("told") or [])
        if this in told:
            logger.info("what came of %r was told already, so it is not counted again", asked.kind)
            return None
        kind["told"] = [*told, this][-TOLD:]
        faculties = dict(kind.get("faculties") or {})
        for answer in heard.answers:
            support = answer.favours.get(option)
            ruled = option in answer.rules_out
            if support is None and not ruled:
                # Where one option is the right one and this was it, a faculty that spoke for another was wrong.
                if good and asked.one_right and any(v > 0 for o, v in answer.favours.items() if o != option):
                    right, said = (faculties.get(answer.faculty) or [0, 0])
                    faculties[answer.faculty] = [int(right), int(said) + 1]
                continue
            bore_out = (not good) if ruled else ((support > 0) == good if support else None)
            if bore_out is None:
                continue
            right, said = (faculties.get(answer.faculty) or [0, 0])
            faculties[answer.faculty] = [int(right) + int(bore_out), int(said) + 1]
        kind["faculties"] = faculties
        if asked.key:
            situations = dict(kind.get("situations") or {})
            here = dict(situations.get(asked.key) or {})
            came_good, tried = here.get(option) or [0, 0]
            here[option] = [int(came_good) + int(good), int(tried) + 1]
            situations[asked.key] = here
            kind["situations"] = situations
        kept[asked.kind] = kind
        return kept

    # Read and written as one, off her event loop where she is on it: what comes of a decision is told mid-game.
    change(KEPT, counted, then=lambda: _told_to_her_grounding(asked, option, good))
    _publish("a_decision_came_to", {"schema": "aura.decision_came_to.v1", "kind": asked.kind, "id": asked.id,
                                    "option": option, "good": good}, f"{asked.kind}: {option} {'held' if good else 'failed'}")


def _told_to_her_grounding(asked: Asked, option: str, good: bool) -> None:
    try:
        from core.container import ServiceContainer

        model = ServiceContainer.get("affordance_model", default=None)
        if model is not None and asked.key:
            model.update_affordance(asked.kind, f"{asked.key}|{option}", good, 0.0, 0.0 if good else 1.0)
    # not a failure: a grounding faculty that is not running learns nothing of it.
    except (AttributeError, TypeError, ValueError):
        return


@answers("her memory of her own decisions")
def _what_came_of_it_before(asked: Asked) -> Answer | None:
    """Each option tried in this same situation before, held for or against by how it came out; where the situation
    has one right option and one has come out well, the others ruled out."""
    if not asked.key:
        return None
    here = (((_kept().get(asked.kind) or {}).get("situations") or {}).get(asked.key) or {})
    if not here:
        return None
    favours = {o: 2 * (int(g) + 1) / (int(t) + 2) - 1 for o, (g, t) in here.items() if o in asked.options}
    good = [o for o, (g, _t) in here.items() if int(g) > 0]
    given_up = {o for o, (g, t) in here.items()
                if asked.given_up_after and int(g) == 0 and int(t) >= asked.given_up_after}
    rules_out = frozenset(o for o in asked.options
                          if (asked.one_right and good and o not in good) or o in given_up)
    if not favours and not rules_out:
        return None
    because = "what each option came to here before"
    if asked.one_right and good:
        because += f"; {good[0]!r} is the one"
    if given_up:
        because += f"; given up: {', '.join(sorted(given_up))}"
    return Answer("her memory of her own decisions", favours, rules_out, because)


@answers("her sense of what can be done")
def _what_can_be_done(asked: Asked) -> Answer | None:
    """Her grounding faculty's affordances, where it has tried an option in this situation and her memory of her
    decisions has not: each held for or against by how often it worked."""
    from core.container import ServiceContainer

    model = ServiceContainer.get("affordance_model", default=None)
    table = getattr(model, "affordances", None)
    if not isinstance(table, dict) or not asked.key:
        return None
    remembered = (((_kept().get(asked.kind) or {}).get("situations") or {}).get(asked.key) or {})
    favours = {}
    for option in asked.options:
        info = table.get((asked.kind, f"{asked.key}|{option}"))
        if info is not None and option not in remembered and getattr(info, "execution_count", 0):
            favours[option] = 2 * float(info.success_rate) - 1
    return Answer("her sense of what can be done", favours, because="what has worked here") if favours else None


#: Since she woke: decisions asked, and across them how many of the faculties registered for each kind answered.
_PARTICIPATION = {"asked": 0, "answered": 0, "registered": 0}


def _participation() -> float | None:
    """The share of the faculties registered for a decision's kind that answered it, over every decision since she
    woke; None before any was asked."""
    held = dict(_PARTICIPATION)
    return held["answered"] / held["registered"] if held["registered"] else None


def _views_borne_out() -> float | None:
    """The share of all her faculties' views on decisions, of every kind, that the outcome bore out; None before any
    was scored."""
    right = said = 0
    for kind in _kept().values():
        for counts in ((kind or {}).get("faculties") or {}).values():
            right, said = right + int(counts[0]), said + int(counts[1])
    return right / said if said else None


def declare_whole_mind_faculty(registry: Any = None) -> Any:
    """Declare deciding with her whole mind, so her model of her own faculties can see and score it."""
    from core.metacognition.faculty_model import Faculty, ImprovementMetric, get_faculty_registry

    target = registry if registry is not None else get_faculty_registry()
    return target.declare(Faculty(
        faculty_id="deciding_with_her_whole_mind",
        description="A decision put to every faculty that can speak to it, each weighed by what it has been worth.",
        owner="core.cognition.a_decision_asked_of_her_mind",
        gates=("memory", "attention_allocation"),
        metrics=(
            ImprovementMetric(metric_id="views_borne_out", unit="", direction="higher_is_better",
                              probe=_views_borne_out, floor=0.0, target=1.0, ceiling=1.0, weight=2.0,
                              description="Share of her faculties' views on decisions that the outcome bore out."),
            ImprovementMetric(metric_id="faculties_taking_part", unit="", direction="higher_is_better",
                              probe=_participation, floor=0.0, target=1.0, ceiling=1.0, weight=1.0,
                              description="Share of the faculties registered for a decision's kind that answered it."),
        ),
    ))


# The faculty that reads what her sources told her answers every kind of decision; it registers itself as it loads.
from core.cognition import asking_her_sources as _asking_her_sources  # noqa: E402,F401
