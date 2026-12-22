"""How often what an ability is to be given is worked out rightly, wrongly or not at all
(core/cognition/what_each_input_is.py), on requests that were made up (tests/fixtures/inputs_to_work_out.py).

    python tools/measure_what_each_input_is.py --settle     # the bars, by the half they are settled on and nothing else
    python tools/measure_what_each_input_is.py --held-out   # the other half, with the bars as the code has them
    python tools/measure_what_each_input_is.py --blind      # how many of the blind set came out each way, and no more
    python tools/measure_what_each_input_is.py --blind --which   # and which, once the code is no longer worked on
    python tools/measure_what_each_input_is.py --blind --which --without-assignment-scores

A request is exact where every input its words settle is given, and nothing else. It is wrong where anything is given
that they do not say, or in the wrong place. Otherwise it is short: something was left out, and nothing that was given
is wrong. What is wrong counts first, since an ability is run on it. What is short is asked about or found out.
"""
from __future__ import annotations

import argparse
import enum
import importlib
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.cognition import what_each_input_is as inputs  # noqa: E402
from core.cognition.procedure import _same_constant  # noqa: E402
from tests.fixtures.inputs_to_work_out import (  # noqa: E402
    BLIND,
    FORMS,
    HELD_OUT,
    NOT_JUDGED,
    SETTLED_ON,
    Case,
)

EXACT, SHORT, WRONG = "exact", "short", "wrong"

#: The skill each ability is, for what that skill says of itself that it does.
ITS_SKILL = {"file": "file_operation", "http": "http_request", "package": "install_package", "search": "web_search",
             "library": "local_reference_search", "notify": "notify_user", "speak": "speak", "email": "email_adapter",
             "image": "image_gen", "terminal": "sovereign_terminal"}


def finds_out(case: Case) -> bool:
    """Whether all an ability does is find things out, by the most it says it does."""
    from core.skills.action_scope import within_scope
    from core.skills.catalog_policy import effect_scope_of

    return within_scope(effect_scope_of(ITS_SKILL[case.ability]) or "unknown", "read_only")


def form_of(case: Case) -> Any:
    module, name, _own = FORMS[case.ability]
    return getattr(importlib.import_module(module), name)


def _same(given: Any, meant: Any) -> bool:
    def payload(value: Any) -> Any:
        return value.value if isinstance(value, enum.Enum) else value

    alternatives = meant if isinstance(meant, list) else [meant]
    return any(_same_constant(payload(given), payload(expected)) for expected in alternatives)


def judged(case: Case, given: Mapping[str, Any], *, include_all: bool = False) -> tuple[str, list[str]]:
    """How what was given came out, and why where it is not exact. What is as the form has it anyway is not judged."""
    form = form_of(case)
    fields = form.model_fields
    try:
        # A form may settle an input by the others: a mail search looks through all of it, and a check through what is unread.
        anyway = form(**{name: value[0] if isinstance(value, list) else value for name, value in case.given.items()}).model_dump()
    except (TypeError, ValueError):
        anyway = {}
    aside = frozenset() if include_all else NOT_JUDGED.get(case.ability, frozenset()) - (case.given.keys() | case.open)
    said = {name: value for name, value in given.items() if name not in aside and (
        name in case.given or name in case.open or name not in fields or fields[name].is_required()
        or not _same(value, [anyway.get(name, fields[name].get_default(call_default_factory=True))]))}
    wrong = [f"{name}={value!r}" for name, value in said.items() if name not in case.given or not _same(value, case.given[name])]
    if wrong:
        return WRONG, wrong
    left = [name for name in case.given if name not in said]
    return (SHORT, left) if left else (EXACT, [])


def binding_stages(case: Case, form: Any, candidates: Iterable[inputs.Held], result: inputs.Inputs,
                   *, read_only: bool) -> Counter[str]:
    """Locate losses before and after typed candidate admission without selecting any values."""
    report: Counter[str] = Counter(cases=1, unproved_assignments=int(not result.assignment_complete))
    own_words = FORMS[case.ability][2]
    held = [part for part in candidates if read_only or not part.outside]
    for name, expected in case.given.items():
        info = form.model_fields[name]
        if inputs._set_of(info.annotation):
            report["expected_enum_fields"] += 1
            if name in result.given and _same(result.given[name], expected):
                report["exact_enum_fields"] += 1
            continue

        report["expected_argument_fields"] += 1
        kind = inputs._semantic_type(info)
        for part in held:
            if (not read_only and part.asks) or (name in own_words and part.sort != "quoted words"):
                continue
            admitted, value = inputs._could_be(part, info, kind)
            if admitted and _same(value, expected):
                report["exact_typed_candidate_available"] += 1
                break
        if name in result.given and _same(result.given[name], expected):
            report["exact_argument_fields"] += 1

    report["open_fields_expected"] += len(case.open)
    report["open_fields_reported"] += len(case.open & result.open.keys())
    report["open_fields_filled"] += len(case.open & result.given.keys())
    if not result.open and not result.to_find_out and not result.hers_to_word:
        report["no_questions_or_missing_words"] += 1
        if judged(case, result.given)[0] != EXACT or case.open:
            report["inexact_without_reported_gap"] += 1
    return report


def worked_out(
    cases: Iterable[Case], near: Any = None, ordered: dict[tuple[Any, ...], Any] | None = None,
    *, observe: Callable[[Counter[str]], None] | None = None,
    references: inputs.ReferenceFrame | None = None, explain: bool = False, without_assignment_scores: bool = False,
) -> list[tuple[Case, str, list[str]]]:
    """How each case came out. ``ordered`` keeps which of two went where, by the case, the two and their inputs, so it is
    read once however often the bars are tried."""
    if without_assignment_scores:
        near = lambda *_: {}  # noqa: E731 - scorer with no preferences
    out = []
    for case in cases:
        if without_assignment_scores:
            def order(*_args: Any) -> None:
                return None
        elif ordered is not None:
            either = inputs._either_way(case.said)

            def order(one: Any, other: Any, one_is_for: str, other_is_for: str, said: str = case.said, either: Any = either) -> Any:
                key = (said, str(one.value), one.part, str(other.value), other.part, one_is_for, other_is_for)
                if key not in ordered:
                    ordered[key] = either(one, other, one_is_for, other_is_for)
                return ordered[key]
        else:
            order = None
        form, held, read_only = form_of(case), inputs.held_in(case.said), finds_out(case)
        got = inputs.what_each_input_is(form, held, hers=FORMS[case.ability][2], said=case.said,
                                        finds_out=read_only, near=near, order=order, references=references)
        if observe is not None:
            observe(binding_stages(case, form, held, got, read_only=read_only))
        verdict, details = judged(case, got.given)
        if explain and verdict == SHORT:
            details = [f"{name} ({got.open.get(name, 'no binding evidence')})" for name in details]
        out.append((case, verdict, details))
    return out


def counts(results: Iterable[tuple[Case, str, list[str]]]) -> dict[str, int]:
    out = dict.fromkeys((EXACT, SHORT, WRONG), 0)
    for _case, how, _why in results:
        out[how] += 1
    return out


def installed_distributions() -> inputs.ReferenceFrame:
    """Observe distribution identities from the interpreter running the replay."""
    from importlib.metadata import distributions

    from packaging.utils import InvalidName, canonicalize_name

    when = time.time()
    principal, session = "binder-replay", "this-interpreter"
    names = {}
    for distribution in distributions():
        name = distribution.metadata.get("Name")
        if not name:
            continue
        try:
            identity = canonicalize_name(name, validate=True)
        except InvalidName:
            continue
        # There can be equivalent spellings of one distribution. The current
        # replay observes its normalized identity, not a version to install.
        names[identity] = inputs.ReferenceObservation(
            identity, inputs.ArgumentType.PYTHON_DISTRIBUTION, identity, principal, session,
            when, frozenset({"python-distribution-metadata"}),
        )
    return inputs.ReferenceFrame(principal, session, when, tuple(names[key] for key in sorted(names)))


def main() -> int:
    ask = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    half = ask.add_mutually_exclusive_group(required=True)
    half.add_argument("--settle", action="store_true", help="the half the bars are settled on")
    half.add_argument("--held-out", action="store_true", help="the other half, only measured on")
    half.add_argument("--blind", action="store_true", help="the blind set: how many came out each way")
    ask.add_argument("--which", action="store_true", help="with --blind, which came out how")
    ask.add_argument("--stages", action="store_true", help="also count candidate coverage and unresolved fields")
    ask.add_argument("--installed-distributions", action="store_true", help="supply distribution identities observed in this interpreter")
    ask.add_argument("--without-assignment-scores", action="store_true",
                     help="measure the binder with both semantic slot scorers disabled")
    told = ask.parse_args()
    if told.settle and told.without_assignment_scores:
        ask.error("cannot settle assignment thresholds with the scorers disabled")

    from core.language.english_grammar import prewarm_english_grammar

    if not prewarm_english_grammar():
        print("her grammar is not available, so nothing was measured")
        return 2

    near: inputs.Near | None = None
    if not told.without_assignment_scores:
        from core.cognition.evidence_relevance import (
            prewarm_evidence_relevance,
            semantic_routing_ready,
        )
        from core.cognition.what_fits import how_each_fits

        prewarm_evidence_relevance()
        if not semantic_routing_ready():
            print("her encoder is not available, so nothing was measured")
            return 2

        kept: dict[tuple[str, tuple[tuple[str, str], ...]], Mapping[str, float]] = {}

        def near(part: str, these: Mapping[str, str]) -> Mapping[str, float]:
            key = (part, tuple(sorted(these.items())))
            if key not in kept:
                kept[key] = how_each_fits(part, these)
            return kept[key]

    cases = SETTLED_ON if told.settle else BLIND if told.blind else HELD_OUT
    ordered: dict[tuple[Any, ...], Any] = {}
    if told.settle:
        tried = []
        for fits in [x / 4 for x in range(0, 25)]:
            for ahead in [x / 4 for x in range(0, 13)]:
                for hers in [x / 2 for x in range(0, 13)]:
                    inputs.FITS, inputs.AHEAD, inputs.FITS_HER_WORDS = fits, ahead, hers
                    came = counts(worked_out(cases, near, ordered))
                    tried.append((came[WRONG], -came[EXACT], -fits, -ahead, -hers, came))
        best = min(tried, key=lambda one: one[:5])
        inputs.FITS, inputs.AHEAD, inputs.FITS_HER_WORDS = -best[2], -best[3], -best[4]
        print(f"fewest wrong, then most exact, then the highest bars: FITS {inputs.FITS}, AHEAD {inputs.AHEAD}, "
              f"FITS_HER_WORDS {inputs.FITS_HER_WORDS}")
    stages: Counter[str] = Counter()
    references = installed_distributions() if told.installed_distributions else None
    results = worked_out(cases, near, ordered, observe=stages.update if told.stages else None,
                         references=references, explain=told.which, without_assignment_scores=told.without_assignment_scores)
    for case, how, why in results if not told.blind or told.which else ():
        if how != EXACT:
            print(f"  {how}: {case.ability} | {case.said} | {', '.join(why)}")
    which = "settled on" if told.settle else "blind" if told.blind else "held out"
    scoring = ("assignment scores disabled" if told.without_assignment_scores
               else f"FITS {inputs.FITS}, AHEAD {inputs.AHEAD}, FITS_HER_WORDS {inputs.FITS_HER_WORDS}")
    print(f"{which}: {counts(results)} of {len(cases)} ({scoring})")
    if told.stages:
        print(f"binding stages: {dict(stages)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
