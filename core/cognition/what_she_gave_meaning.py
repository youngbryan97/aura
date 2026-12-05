"""Keeping the meanings she induced across a restart.

She can induce the meaning of a kind of rule nobody wrote and have the
interpreter run it. It lived in process memory, so it died with the process,
and a node saved with that kind came back as a name with nothing behind it.

Kept here rather than in the runtime, beside the thing it keeps. A package that
holds what a rule means is where knowledge of what a rule means belongs;
core/agency keeps the properties she invented the same way, and neither has to
reach across for the other.

What is kept is the RECIPE, never a pickled object: which two places a value is
read from and what is done with the pair. It reconstructs exactly, a person can
read it, and it cannot execute anything that was not already in the space she
searches.

The words themselves are kept the same way. A meaning is written in a language,
and a meaning recalled into a language missing the word it was written in is a
name with nothing behind it — so the derived addressings, the derived
operations and the ways of building come back first, and the meanings are read
against them. A language that resets every morning has not grown.

A way of building is code, so what is kept is its name and the constructor is
looked up in the registry the code lives in. Nothing here can name a
constructor that does not already exist in the source.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation

__all__ = ["forget_everything", "keep", "recall"]

logger = logging.getLogger("Aura.WhatSheGaveMeaning")

#: Set to send it somewhere else. Left alone in the live runtime; a test that
#: wants its own file names one here.
_KEPT_AT: Path | None = None


def _kept_at() -> Path:
    """Where it goes.

    Read every time rather than fixed at import, because a test run has its own
    state root and a path resolved once would aim a test's writes at the live
    instance — which the ownership guard then refuses, so the write is lost and
    the persistence is never actually exercised.
    """
    if _KEPT_AT is not None:
        return _KEPT_AT
    from core.runtime.state_ownership import state_root

    return state_root() / "meanings_she_induced.json"

#: A bound on the file. What she has given meaning to is a handful of recipes.
_MOST_KEPT = 200_000


def _words_she_derived() -> dict[str, Any]:
    """The derived words and ways of building, as recipes."""
    from core.cognition.an_invented_kind import WAYS_TO_BUILD, WHAT_OF_IT, WHERE_FROM
    from core.cognition.widening_the_language import DerivedAddressing, DerivedOperation

    addressings: dict[str, Any] = {}
    for name, word in WHERE_FROM.items():
        if isinstance(word, DerivedAddressing):
            addressings[name] = {
                "name": word.name,
                "at": {str(size): list(found) for size, found in word.at.items()},
            }
    operations: dict[str, Any] = {}
    for name, word in WHAT_OF_IT.items():
        if isinstance(word, DerivedOperation):
            try:
                does = [[one, other, got] for (one, other), got in word.does.items()]
                json.dumps(does)
            except (TypeError, ValueError):
                continue
            row: dict[str, Any] = {"name": word.name, "does": does}
            if word.rule is not None:
                from core.cognition.an_operation_that_generalises import written_down

                row["rule"] = written_down(word.rule)
            operations[name] = row
    # A way she BUILT is saved as its recipe, because a name can only ever
    # resolve against constructors the source already has, and the point of
    # building one is that the source does not have it.
    from core.cognition.a_constructor_she_built import written_down as recipe_data
    from core.cognition.one_algebra import written_down as term_data

    built: dict[str, Any] = {}
    wrote: dict[str, Any] = {}
    named: list[str] = []
    makers = tuple(WAYS_TO_BUILD.items())
    for name, build in makers:
        recipe = getattr(build, "recipe", None)
        term = getattr(build, "term", None)
        if term is not None:
            # A way she WROTE is saved as its term. There is no registry it
            # could be looked up in, because the whole point of writing one is
            # that nothing had written it down.
            wrote[name] = term_data(term)
        elif recipe is not None:
            built[name] = recipe_data(recipe)
        else:
            named.append(name)
    # And the kinds of thing she named. A distinction she drew is a piece of
    # her language as much as a word is, and one that dies at process exit was
    # never a concept.
    from core.cognition.a_kind_of_thing_she_named import KINDS_OF_THING
    from core.cognition.a_kind_of_thing_she_named import written_down as kind_data

    # And the ways of COMPUTING she wrote. A head is a term on the floor and
    # there is no registry it could be looked up in, because the point of
    # writing one is that nothing had written it down. A language whose
    # grammar resets every morning has not grown either.
    from core.cognition.one_algebra import DERIVED_HEADS
    from core.cognition.the_floor_she_stands_on import written_down as floor_data

    heads = {
        name: {"takes": int(head.takes), "body": floor_data(head.body)}
        for name, head in DERIVED_HEADS.items()
    }
    # And the rules whose shape is their own.
    from core.cognition.a_rule_with_no_shape import (
        RULES_WITH_NO_SHAPE,
        the_rule_written_down,
    )

    shapeless = {
        name: the_rule_written_down(rule)
        for name, rule in RULES_WITH_NO_SHAPE.items()
    }
    # And the machinery she can replace: the rule for what to try first, and
    # the proposer that says what to try at all. Both are terms, and a term
    # that dies at process exit was never a change she made.
    from core.cognition.the_order_she_tries_them_in import (
        THE_ORDER,
        the_order_she_uses,
        written_order,
    )
    from core.cognition.the_proposer_she_can_replace import (
        THE_PROPOSER,
        the_proposer_in_use,
        the_proposer_written_down,
    )

    machinery: dict[str, Any] = {}
    if the_order_she_uses() != THE_ORDER:
        machinery["order"] = written_order()
    if the_proposer_in_use() != THE_PROPOSER:
        machinery["proposer"] = the_proposer_written_down()
    from core.cognition.an_operator_she_invents import the_kernel

    return {
        "invented_operators": the_kernel().written_operators(),
        "machinery": machinery,
        "shapeless": shapeless,
        "addressings": addressings,
        "operations": operations,
        "ways": named,
        "way_order": [name for name, _ in makers],
        "built": built,
        "wrote": wrote,
        "heads": heads,
        "kinds_of_thing": {
            name: kind_data(kind) for name, kind in KINDS_OF_THING.items()
        },
    }


def keep() -> bool:
    """Write down the language she worked out, and what she said in it."""
    from core.cognition.an_invented_kind import KINDS

    kinds = {
        kind: {
            "where_from": meaning.where_from,
            "and_from": meaning.and_from,
            "what_of_it": meaning.what_of_it,
            "held_back": float(meaning.held_back),
            "from_examples": int(meaning.from_examples),
        }
        for kind, meaning in KINDS.items()
    }
    try:
        words = _words_she_derived()
    except (TypeError, ValueError, RecursionError) as exc:
        record_degradation("what_she_gave_meaning", exc, severity="info",
                           action="serialize the learned language without losing operators")
        return False
    target = _kept_at()
    if not kinds and not any(words.values()) and not target.exists():
        return False
    body: dict[str, Any] = {"kinds": kinds, "language": words}
    try:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        written = json.dumps(body, sort_keys=True)
        if len(written) > _MOST_KEPT:
            logger.info("what she gave meaning to is too big to keep (%d)", len(written))
            return False
        try:
            with target.open(encoding="utf-8") as prior:
                if prior.read(_MOST_KEPT + 1) == written:
                    return True
        except (FileNotFoundError, UnicodeDecodeError):
            pass

        def _write() -> None:
            with local_internal_governed_scope(
                "what_she_gave_meaning.keep", domain="state_mutation"
            ):
                get_file_write_gateway().ensure_directory(
                    target.parent, source="what_she_gave_meaning"
                )
                get_file_write_gateway().write_text(
                    target, written, source="what_she_gave_meaning"
                )

        _write()
        logger.info(
            "Saved %d meanings, %d derived addressings and operations, %d constructors, and %d other definitions.",
            len(kinds),
            len(words.get("addressings", {})) + len(words.get("operations", {})),
            sum(len(words.get(field, ())) for field in ("ways", "built", "wrote")),
            sum(len(words.get(field, ())) for field in ("heads", "shapeless", "kinds_of_thing", "invented_operators")),
        )
        return True
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation(
            "what_she_gave_meaning", exc, severity="info",
            action="keep the meanings she induced",
        )
        return False


def _put_the_language_back(language: dict[str, Any]) -> int:
    """Put back the derived words and ways of building. Returns how many."""
    from core.cognition.an_invented_kind import WAYS_TO_BUILD, WHAT_OF_IT, WHERE_FROM
    from core.cognition.widening_the_language import (
        CONSTRUCTORS,
        DerivedAddressing,
        DerivedOperation,
    )

    back = 0
    if "invented_operators" in language:
        from core.cognition.an_operator_she_invents import the_kernel

        try:
            back += the_kernel().recall_operators(language["invented_operators"])
        except (TypeError, ValueError, RecursionError) as exc:
            record_degradation("what_she_gave_meaning", exc, severity="info",
                               action="restore retained operators without partial installation")
    from core.cognition.a_constructor_she_built import build as rebuild
    from core.cognition.a_constructor_she_built import read_back as read_recipe

    from core.cognition.one_algebra import as_a_maker
    from core.cognition.one_algebra import read_back as read_term

    from core.cognition.a_kind_of_thing_she_named import KINDS_OF_THING
    from core.cognition.a_kind_of_thing_she_named import read_back as read_kind

    # The heads first. A word she wrote over a head she wrote has nothing to
    # run if the head is not back, and it would be dropped as unreadable.
    from core.cognition.one_algebra import the_head_she_wrote
    from core.cognition.the_floor_she_stands_on import read_back as read_code

    for name, row in (language.get("heads") or {}).items():
        if not isinstance(row, dict):
            continue
        body = read_code(row.get("body"))
        if body is None:
            logger.info("a way of computing she wrote does not read back: %r", name)
            continue
        the_head_she_wrote(str(name), int(row.get("takes") or 2), body)
        back += 1
    from core.cognition.a_rule_with_no_shape import (
        RULES_WITH_NO_SHAPE,
        read_a_rule_back,
    )

    machinery = language.get("machinery") or {}
    if isinstance(machinery, dict):
        from core.cognition.the_order_she_tries_them_in import (
            order_read_back,
            the_order_she_wrote,
        )
        from core.cognition.the_proposer_she_can_replace import (
            the_proposer_read_back,
            the_proposer_she_wrote,
        )

        for what, read, put in (
            ("order", order_read_back, the_order_she_wrote),
            ("proposer", the_proposer_read_back, the_proposer_she_wrote),
        ):
            if what not in machinery:
                continue
            term = read(machinery[what])
            if term is None:
                logger.info("the %s she wrote does not read back", what)
                continue
            put(term)
            back += 1
    for name, row in (language.get("shapeless") or {}).items():
        rule = read_a_rule_back(row)
        if rule is None:
            logger.info("a rule with no shape does not read back: %r", name)
            continue
        RULES_WITH_NO_SHAPE[str(name)] = rule
        back += 1
    for name, row in (language.get("kinds_of_thing") or {}).items():
        kind = read_kind(row)
        if kind is None:
            logger.info("a kind of thing she named does not read back: %r", name)
            continue
        KINDS_OF_THING[str(name)] = kind
        back += 1
    ways: dict[str, Any] = {}
    for name, row in (language.get("wrote") or {}).items():
        term = read_term(row)
        if term is None:
            logger.info("a term she wrote does not read back: %r", name)
            continue
        ways[str(name)] = as_a_maker(term)
    for name, row in (language.get("built") or {}).items():
        recipe = read_recipe(row)
        if recipe is None:
            logger.info("a recipe she kept does not read back: %r", name)
            continue
        ways[str(name)] = rebuild(recipe)
    for name in language.get("ways") or ():
        build = CONSTRUCTORS.get(str(name))
        if build is None:
            # Named a way of building this source does not have. Silence is
            # wrong and guessing is worse, so it is recorded and skipped.
            logger.info("a way of building she kept is not in this source: %r", name)
            continue
        ways[str(name)] = build
    order = language.get("way_order")
    if isinstance(order, list):
        ordered = {name: ways[name] for name in order if isinstance(name, str) and name in ways}
        ordered.update((name, build) for name, build in ways.items() if name not in ordered)
        ways = ordered
    for name in ways:
        WAYS_TO_BUILD.pop(name, None)
    WAYS_TO_BUILD.update(ways)
    back += len(ways)
    for name, row in (language.get("addressings") or {}).items():
        try:
            at = {
                int(size): tuple(int(where) for where in found)
                for size, found in (row.get("at") or {}).items()
            }
        except (AttributeError, TypeError, ValueError):
            continue
        if not at:
            continue
        WHERE_FROM[str(name)] = DerivedAddressing(name=str(row.get("name") or name), at=at)
        back += 1
    for name, row in (language.get("operations") or {}).items():
        try:
            does = {
                (one, other): got for one, other, got in (row.get("does") or ())
            }
        except (AttributeError, TypeError, ValueError):
            continue
        if not does and not row.get("rule"):
            continue
        from core.cognition.an_operation_that_generalises import read_back

        WHAT_OF_IT[str(name)] = DerivedOperation(
            name=str(row.get("name") or name),
            does=does,
            rule=read_back(row.get("rule")),
        )
        back += 1
    return back


def recall() -> int:
    """Put back the language she worked out, then what she said in it.

    The words first. A meaning read back before the word it is written in has
    nothing to resolve against, and would be dropped as unreadable.
    """
    try:
        held = json.loads(_kept_at().read_text(encoding="utf-8"))
    except FileNotFoundError:
        # not a failure: nothing written down yet is nothing to put back.
        return 0
    except (OSError, ValueError) as exc:
        # Everything she gave meaning to, gone, and 0 looks like a first run.
        logger.warning(
            "the language she worked out did not read back (%s: %s)", type(exc).__name__, exc
        )
        return 0
    if not isinstance(held, dict):
        return 0
    from core.cognition.an_invented_kind import KINDS, WHAT_OF_IT, Induced, resolve_addressings

    if "kinds" in held or "language" in held:
        language = held.get("language") or {}
        kinds = held.get("kinds") or {}
    else:
        # Written before the language was kept alongside the meanings.
        language, kinds = {}, held
    words = _put_the_language_back(language) if isinstance(language, dict) else 0

    if not isinstance(kinds, dict):
        logger.warning("the saved meanings do not contain a registry")
        return 0
    definitions: dict[str, Induced] = {}
    for kind, row in kinds.items():
        if not isinstance(row, dict):
            continue
        try:
            meaning = Induced(
                where_from=str(row["where_from"]),
                and_from=str(row["and_from"]),
                what_of_it=str(row["what_of_it"]),
                held_back=float(row.get("held_back") or 0.0),
                from_examples=int(row.get("from_examples") or 0),
            )
        except (KeyError, TypeError, ValueError):
            continue
        definitions[kind] = meaning
    names = tuple({name for meaning in definitions.values() for name in (meaning.where_from, meaning.and_from)})
    available = resolve_addressings(*names) if names else {}
    back = 0
    for kind, meaning in definitions.items():
        if (meaning.where_from not in available or meaning.and_from not in available
                or meaning.what_of_it not in WHAT_OF_IT or meaning.from_examples <= 0
                or not 0.0 <= meaning.held_back <= 1.0):
            logger.warning("meaning %r cannot be restored with the retained definitions and evidence", kind)
            continue
        KINDS[str(kind)] = meaning
        back += 1
    if back or words:
        logger.info(
            "she remembered %d meaning(s), in a language %d word(s) wider than "
            "the one she was given",
            back,
            words,
        )
    return back


def forget_everything() -> bool:
    """Drop the lot. What was induced on evidence can be dropped."""
    try:
        from core.runtime.file_write_gateway import get_file_write_gateway

        get_file_write_gateway().delete_file(_kept_at(), source="what_she_gave_meaning")
        return True
    except (OSError, RuntimeError, AttributeError) as exc:
        # False says "there was nothing to forget", and a delete that failed
        # means she still has it.
        logger.warning("the induced language was not dropped (%s: %s)", type(exc).__name__, exc)
        return False
