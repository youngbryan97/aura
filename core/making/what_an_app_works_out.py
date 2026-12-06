"""What an app asked for works out of what it keeps, read from what was asked by her own reader, as the engine's rules.

What an app keeps is read by core/making/what_an_app_keeps.py, and the pieces of a request that say what is worked out
("how this week compares with last week", "the fewest payments that settle everyone up") were set aside there, for
nothing took them. Bryan, 1 December 2026: her model does not fill in what something is given. So what is worked out is
read here, and the engine (core/making/pieces/engine.js) works it out.

Everything the engine can work out of things of the kinds read is written out first, each in the engine's own words and
with the rules it is worked by: how many there are; the total, the average and the most of a number; the total within a
span of days, and one span beside another; one number divided by another, or as a share of it; how long since a day;
when a thing is next due and how late it is; for each one a link points at, how many point at it and the total of what
points at it, whether one is pointed at or a list of them; who pays whom to settle up, where one pays and many share;
and for each thing, the things whose list shares something with its list. Each is then asked of the whole request by her
entailment reader ("The app tells them how many days it has been since the day taken, for each cutting.") and is worked
out where what was asked bears it out more than half way. Where none is, nothing is worked out, and the app keeps what
it keeps.

Measured 5 December 2026. Settled on her own five requests for apps that keep things (pace, settling up, a dinner's
clashes, plants due, a reading list). Given what each keeps as written in the key, on 15 requests written before the
reader and run once (BLIND v2) it found what was asked of 9; on 15 more written after them and run once (BLIND v3), 11,
with 3 more than asked (two the same working the other way round). Taking what is kept from her reader of it, it found
the right working for 8 of the 15, where until now nothing was worked out. Then how many point at each thing a link
points at, and the total over a link to many, were added, and a field's name keeps "I" large. On 15 requests written
before that and run once (BLIND v4), given the key's kinds, it found what was asked of 9 against 7 before, with 11 more
than asked either way; on 15 more (BLIND v5), 12 against 10, with 5 more. Taking the kinds from her reader, 5 of 15
either way on BLIND v4, and 11 against 10 on BLIND v5. Where it does no better: what a word means that names no field
("my pace worked out" is time over distance), things due in hours (the engine counts days), a few words that bear out
little ("and my average", "how many sightings I've logged", "how long since the last one"), a word for a field that is
not its name ("what we earned" of what we were paid), "works out who owes whom" read as a total for each person shared
with, and a request that says "tell me" more than "tells them".

Nothing here knows a subject. The words a field is said in are the closed words of English ("how much" as it is, "cannot
eat" as "what they cannot eat", "in it" as "what is in it"), and every working is of the kinds read, whatever they are.
Her model fills in none of it.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any

from core.making.what_an_app_keeps import in_a_sentence

logger = logging.getLogger("Making.WhatAnAppWorksOut")

__all__ = ["FRAME", "HELD_AT_LEAST", "SPANS", "Working", "as_read", "borne_by", "engine_app", "key", "nominal", "read", "with_working",
           "workings"]

#: The spans of days the engine reads a day within (core/making/pieces/engine.js ``within``).
SPANS = ("today", "this week", "last week", "this month", "last month")
#: How each working is asked of what was asked.
FRAME = "The app tells them {}."
#: How far what was asked must bear a working out, -1 to 1, for it to be worked out.
HELD_AT_LEAST = 0.5
_NUMBERS = ("number", "money", "stars")
_POINTS = re.compile(r"^(one|many) (\S.*)$")
#: The tags of the closed words a field's name may begin with: a question word, a modal or tensed verb, a preposition.
_WH, _VERBAL, _PREP = frozenset({"WP", "WRB", "WDT", "WP$"}), frozenset({"MD", "VBZ", "VBP", "VBD"}), frozenset({"IN"})


@dataclass
class Working:
    """One thing the engine can work out: its form, the engine's words for it, and the rules it is worked by."""

    form: str
    said: str
    worked: list[dict[str, Any]]
    #: Fields it needs that the kinds do not have: (kind name, field name, field kind).
    adds: list[tuple[str, str, str]] = field(default_factory=list)


def key(name: str) -> str:
    """A name as the engine keys it (core/making/pieces/engine.js ``key``)."""
    return re.sub(r"^_|_$", "", re.sub(r"[^a-z0-9]+", "_", name.strip().lower())) or "it"


def nominal(name: str) -> str:
    """A field's name said as what it holds: "how much" and "who paid" as they are, "cannot eat" as "what they cannot eat",
    "in it" as "what is in it", and anything else as a noun ("the distance"). Only a closed first word is read; an open one
    ("target") parses as either alone."""
    from core.language.english_grammar import LARGE, parse

    low = in_a_sentence(name.strip())
    doc = parse(low, LARGE)
    tag = doc[0].tag_ if doc is not None and len(doc) else ""
    if tag in _WH:
        return low
    if tag in _VERBAL:
        return f"what they {low}"
    if tag in _PREP:
        return f"what is {low}"
    return f"the {low}"


def _date_of(kind: dict[str, Any]) -> tuple[str, list[tuple[str, str, str]]]:
    dates = [f["name"] for f in kind["fields"] if f["kind"] == "date"]
    return (dates[0], []) if dates else ("Date", [(kind["name"], "Date", "date")])


def workings(kinds: list[dict[str, Any]]) -> list[Working]:
    """Everything the engine can work out of things of these kinds (each a name, a many and fields with kinds, as the
    records kit keeps them), each said in the engine's words."""
    out: list[Working] = []
    by_name = {k["name"]: k for k in kinds} | {k["many"]: k for k in kinds}
    for k in kinds:
        name, many, every = k["name"], k["many"], key(k["many"])
        one, all_ = name.lower(), many.lower()
        nums = [f for f in k["fields"] if f["kind"] in _NUMBERS]
        dates = [f for f in k["fields"] if f["kind"] == "date"]
        links = [(f, m.group(1), by_name.get(m.group(2))) for f in k["fields"] if (m := _POINTS.match(f["kind"])) and m.group(2) != "words"]
        out.append(Working(f"COUNT({name})", f"how many {all_} there are", [{"name": f"How many {all_}", "sum": f"count({every})", "kind": "number"}]))
        for f in nums:
            said, of = nominal(f["name"]), key(f["name"])
            shown = "money" if f["kind"] == "money" else "number"
            out.append(Working(f"TOTAL({name}, {f['name']})", f"the total of {said} over all the {all_}",
                               [{"name": f"Total {in_a_sentence(f['name'])}", "sum": f"sum({every}, {of})", "kind": shown}]))
            out.append(Working(f"AVG({name}, {f['name']})", f"the average of {said} over the {all_}",
                               [{"name": f"Average {in_a_sentence(f['name'])}", "sum": f"avg({every}, {of})", "kind": shown}]))
            out.append(Working(f"MOST({name}, {f['name']})", f"the {one} where {said} is greatest",
                               [{"name": f"Most {in_a_sentence(f['name'])}", "sum": f"first(names(sort({every}, {of}, 'most')))", "kind": "words"}]))
            day, adds = _date_of(k)
            on = key(day)
            for span in SPANS:
                out.append(Working(f"SPAN({name}, {f['name']}, {span})", f"the total of {said} over the {all_} {span}",
                                   [{"name": f"{f['name']} {span}", "sum": f"sum({every} where within({on}, '{span}'), {of})", "kind": shown}], adds))
            for a, b in (("this week", "last week"), ("this month", "last month")):
                out.append(Working(f"SPANS({name}, {f['name']}, {a}, {b})", f"the total of {said} over the {all_} {a}, set beside the same {b}",
                                   [{"name": f"{f['name']} {a}", "sum": f"sum({every} where within({on}, '{a}'), {of})", "kind": shown},
                                    {"name": f"{f['name']} {b}", "sum": f"sum({every} where within({on}, '{b}'), {of})", "kind": shown}], adds))
            for g in nums:
                if g is f:
                    continue
                by = key(g["name"])
                out.append(Working(f"RATIO({name}, {f['name']}, {g['name']})", f"{said} divided by {nominal(g['name'])}, for each {one}",
                                   [{"name": f"{f['name']} per {in_a_sentence(g['name'])}", "of": many, "sum": f"{of} / {by}", "kind": "number"}]))
                out.append(Working(f"RATIO({name}, {f['name']}, {g['name']})", f"{said} as a share of {nominal(g['name'])}, for each {one}",
                                   [{"name": f"{f['name']} of {in_a_sentence(g['name'])}", "of": many, "sum": f"round({of} / {by} * 100)", "kind": "percent"}]))
            for d in dates:
                out.append(Working(f"DUE({name}, {d['name']}, {f['name']})",
                                   f"for each {one}, whether it is due, {said} days after {nominal(d['name'])}, and how many days late it is",
                                   [{"name": "Days late", "of": many, "sum": f"max(0, days(add_days({key(d['name'])}, {of}), today()))", "kind": "number", "tone": "bad"}]))
        for d in dates:
            out.append(Working(f"AGE({name}, {d['name']})", f"for each {one}, how many days it has been since {nominal(d['name'])}",
                               [{"name": "Days since", "of": many, "sum": f"days({key(d['name'])}, today())", "kind": "number"}]))
        for f, one_or_many, target in links:
            if target is None:
                continue
            at, them, theirs = key(f["name"]), target["name"].lower(), target["many"].lower()
            # The things that point at one: where one is pointed at, those whose field is it; where many are, those whose
            # list holds it.
            where, points = (f"{at} = it", "is") if one_or_many == "one" else (f"has({at}, it)", "includes")
            out.append(Working(f"COUNTPER({name}, {f['name']})",
                               f"for each {them}, how many {all_} there are where {nominal(f['name'])} {points} that {them}",
                               [{"name": f"How many {all_}", "of": target["many"], "sum": f"count({every} where {where})", "kind": "number"}]))
            for m in nums:
                of = key(m["name"])
                out.append(Working(f"PER({name}, {m['name']}, {f['name']})",
                                   f"for each {them}, the total of {nominal(m['name'])} over the {all_} where {nominal(f['name'])} {points} that {them}",
                                   [{"name": f"Total {in_a_sentence(m['name'])}", "of": target["many"], "sum": f"sum({every} where {where}, {of})",
                                     "kind": "money" if m["kind"] == "money" else "number"}]))
                if one_or_many != "one":
                    continue
                for g, g_many, g_target in links:
                    if g_many == "many" and g_target is target:
                        shared = key(g["name"])
                        out.append(Working(f"SETTLE({name}, {f['name']}, {m['name']}, {g['name']})",
                                           f"who should pay whom, and how much, so that what the {theirs} owe one another for the {all_} is settled",
                                           [{"name": "Balance", "of": target["many"], "kind": "money",
                                             "sum": f"sum({every} where {at} = it, {of}) - sum({every} where has({shared}, it), {of} / count({shared}))"},
                                            {"name": "Settle up", "sum": f"join(each(settle({key(target['many'])}, {key(_called(target))}, balance), "
                                                                         f"from + ' pays ' + to + ' ' + money(amount)), '; ')"}]))
    for a in kinds:
        for b in kinds:
            if a is b:
                continue
            for fa in (f for f in a["fields"] if f["kind"] == "many words"):
                for fb in (f for f in b["fields"] if f["kind"] == "many words"):
                    out.append(Working(f"CLASH({a['name']}, {fa['name']}, {b['name']}, {fb['name']})",
                                       f"for each {b['name'].lower()}, the {a['many'].lower()} for whom something in {nominal(fb['name'])} of the "
                                       f"{b['name'].lower()} is among {nominal(fa['name'])}",
                                       [{"name": "Not for", "of": b["many"], "tone": "bad",
                                         "sum": f"names({key(a['many'])} where shares({key(fa['name'])}, {key(fb['name'])}))"}]))
    return out


def _called(kind: dict[str, Any]) -> str:
    """The field a thing is called by: its first that holds words, as the records kit takes it."""
    return next((f["name"] for f in kind["fields"] if f["kind"] == "words"), "Name")


def read(asked: str, kinds: list[dict[str, Any]]) -> list[Working] | None:
    """What an app asked for works out of things of these kinds, as her entailment reader bears it out of what was asked;
    an empty list where nothing is, and None where her reader cannot read now. Not on the event loop: it may load."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    candidates = workings(kinds)
    if not candidates:
        return []
    borne = how_far_each_follows(asked, [FRAME.format(w.said) for w in candidates])
    if borne is None:
        return None
    picked: list[Working] = []
    for w, b in sorted(zip(candidates, borne, strict=True), key=lambda pair: -float(pair[1])):
        if float(b) >= HELD_AT_LEAST and all(w.worked != p.worked for p in picked):
            picked.append(w)
    return picked


def borne_by(rules: dict[str, list[Working]]) -> dict[tuple[str, str], float] | None:
    """How far the words of each rule bear out each working, -1 to 1, by (rule, what the working is said as); None where
    her entailment reader cannot read now. A rule is a sentence of what the program does, as a request often is not. Not on
    the event loop: it may load."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    out: dict[tuple[str, str], float] = {}
    for rule, works in rules.items():
        said = list(dict.fromkeys(w.said for w in works))
        if not said:
            continue
        borne = how_far_each_follows(rule, [FRAME.format(s) for s in said])
        if borne is None:
            return None
        out.update({(rule, s): float(b) for s, b in zip(said, borne, strict=True)})
    return out


def with_working(data: dict[str, Any], working: Working | None) -> dict[str, Any] | None:
    """What an app on the records kit or the engine is made of (``data``, as its kit took it), on the engine, which keeps
    things as the records kit does, and working out ``working`` as well, each field it needs added to its kind. With no
    working, the same on the engine. None where it works that out already, or the engine cannot take it."""
    from core.making.kits import EngineApp, EngineWorked, RecordField, engine_taken

    try:
        app = EngineApp.model_validate(data)
    except ValueError:
        return None
    new: list[dict[str, Any]] = []
    if working is not None:
        had = {key(w.name) for w in app.worked}
        new = [one for one in working.worked if key(one["name"]) not in had]
        if not new:
            return None
        for kind_name, field_name, field_kind in working.adds:
            kind = next((k for k in app.kinds if k.name == kind_name), None)
            if kind is not None and field_name.lower() not in {f.name.lower() for f in kind.fields}:
                kind.fields.append(RecordField(name=field_name, kind=field_kind))
        app.worked += [EngineWorked(**one) for one in new]
    try:
        taken = engine_taken(EngineApp.model_validate(app.model_dump(by_alias=True)))
    except ValueError:
        return None
    # A rule the engine could not read is left out as it is taken, and what was to be worked out then is not.
    if not {key(one["name"]) for one in new} <= {key(w["name"]) for w in taken["worked"]}:
        return None
    return taken


def engine_app(kept: Any, works: list[Working]) -> Any:
    """An app on the engine (core/making/kits.py ``EngineApp``) that keeps what ``kept`` keeps (the records kit's
    ``Records``) and works out ``works``: each field a working needs is added to its kind, and a working whose name is
    already worked out of the same is left out."""
    from core.making.kits import EngineApp, EngineWorked, RecordField

    kinds = [k.model_copy(deep=True) for k in kept.kinds]
    for w in works:
        for kind_name, field_name, field_kind in w.adds:
            kind = next((k for k in kinds if k.name == kind_name), None)
            if kind is not None and field_name.lower() not in {f.name.lower() for f in kind.fields}:
                kind.fields.append(RecordField(name=field_name, kind=field_kind))
    worked: list[EngineWorked] = []
    for w in works:
        for one in w.worked:
            if (key(one["name"]), one.get("of", "")) not in {(key(x.name), x.of) for x in worked}:
                worked.append(EngineWorked(**one))
    return EngineApp(kinds=kinds, figures=list(getattr(kept, "figures", []) or []), worked=worked[:12])


def as_read(kept: Any) -> list[dict[str, Any]]:
    """The kinds the records kit keeps, as the workings are written of them."""
    return [{"name": k.name, "many": k.many, "fields": [{"name": f.name, "kind": f.kind} for f in k.fields]} for k in kept.kinds]
