"""What an app that works something out is given and finds, read from pages that say how it is worked out.

F17 and F25. Her model wrote the reckon kit's sums: asked for a tip calculator, it said what is put in and the formula of
each result, and the app worked out whatever it said. Here the formula is looked up, as a person who did not know it
would: on the web, the pages read whole, and each formula a page writes read with what its letters stand for and the
worked examples that bear it out (core/reasoning/formulas_on_a_page.py). A formula is taken only where it is borne out:
by a worked example on its page, or by another site that gives the same formula under its own names. Of those, the one
taken is the one whose saying (what it works out, from what) most likely follows from what was asked, by her entailment
reader, where that more likely follows than not. What is put in is named by the page's own words for it, and what kind
of number it is is read from those words. A formula may be turned round to work out any of its letters
(``V = I R`` gives ``I = V / R``), for that is the same relation.

Where nothing found is borne out, or nothing borne out is what was asked, that is said, and nothing is built from it.
"""
from __future__ import annotations

import itertools
import logging
import math
import random
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

logger = logging.getLogger("Aura.Making.SumsLookedUp")

__all__ = ["Reading", "WORKS_OUT_SAID", "read", "sums_of"]

#: What a formula says, for her entailment reader to read beside what was asked.
WORKS_OUT_SAID = "It works out the {} from the {}."
#: What kind of number each is, as the reckon kit has them, and how each is said of the page's words for it.
KINDS_SAID = {"money": "The {} is an amount of money.", "percent": "The {} is a percentage.",
              "whole number": "The {} is a count of whole things."}
#: The most inputs a formula may take and still be told apart from every naming of them (5! ways).
MOST_INPUTS = 5


@dataclass
class Candidate:
    """One relation a page gives, as working out one of its letters from the rest."""

    target: str
    expression: Any
    meanings: dict[str, str]
    sources: set[str]
    shown: bool
    written: str
    function: Any = field(default=None, repr=False, compare=False)

    @property
    def inputs(self) -> list[str]:
        return sorted(s.name for s in self.expression.free_symbols)

    @property
    def works_out(self) -> str:
        return WORKS_OUT_SAID.split(" from ")[0].format(self.meanings[self.target]) + "."

    @property
    def said(self) -> str:
        return WORKS_OUT_SAID.format(self.meanings[self.target], " and the ".join(self.meanings[n] for n in self.inputs))


@dataclass
class Reading:
    """What was read of an app that works something out, and what could not be."""

    sums: dict[str, Any] | None = None
    said: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    where: list[str] = field(default_factory=list)


def _site(source: str) -> str:
    host = urlsplit(source.split("<")[-1].rstrip(">")).netloc or source
    return host.removeprefix("www.")


def _meaning(page: Any, name: str, reading: str) -> str:
    import sympy as sp

    from core.reasoning.formulas_on_a_page import _worded

    return page.meanings.get(name) or _worded(sp.Symbol(name), reading)


def candidates(pages: Sequence[Any]) -> list[Candidate]:
    """Every relation the pages give whose letters all say what they stand for, each way round it can be turned, with
    the sites that give it and whether a worked example bears it out."""
    # A letter a page says nothing of is taken as the pages found for the one question most often say it is.
    from collections import Counter

    import sympy as sp

    told: dict[str, Counter[str]] = {}
    for page in pages:
        for name, words in page.meanings.items():
            told.setdefault(name, Counter())[words] += 1
    every: list[Candidate] = []
    for page in pages:
        for formula in page.formulas:
            if not 1 <= len(formula.inputs) <= MOST_INPUTS:
                continue
            meanings = {n: _meaning(page, n, formula.reading) or (told[n].most_common(1)[0][0] if n in told else "")
                        for n in [formula.target.name, *formula.inputs]}
            relation = sp.Eq(formula.target, formula.expression)
            every.append(Candidate(formula.target.name, formula.expression, meanings, {_site(page.source)}, bool(formula.shown),
                                   formula.written))
            for name in formula.inputs:
                # Turned round only where the letter stands once, so that it is worked out one way and at once.
                if relation.count(sp.Symbol(name)) != 1:
                    continue
                try:
                    solved = sp.solve(relation, sp.Symbol(name), dict=False)
                except (NotImplementedError, ValueError, TypeError, AttributeError):
                    continue
                real = [s for s in solved if not s.has(sp.I)]
                if len(real) == 1 and sp.Symbol(name) not in real[0].free_symbols:
                    every.append(Candidate(name, real[0], meanings, {_site(page.source)}, bool(formula.shown), formula.written))
    return [c for c in _agreed(every) if all(c.meanings.get(n) for n in [c.target, *c.inputs])]


def _signature(candidate: Candidate) -> tuple[int, tuple[float, ...]] | None:
    """What a relation comes to over every naming of its inputs, at one fixed set of numbers: two relations that are one
    relation under some naming have the same."""
    inputs = candidate.inputs
    rng = random.Random(len(inputs))
    point = [rng.uniform(1.5, 4.5) for _ in inputs]
    values = []
    for order in itertools.permutations(point):
        v = _at(candidate, order)
        if v is None:
            return None
        values.append(float(f"{v:.6g}"))
    return len(inputs), tuple(sorted(values))


def _at(candidate: Candidate, numbers: Sequence[float]) -> float | None:
    """What a relation comes to, its inputs given ``numbers`` in their order."""
    import sympy as sp

    try:
        if candidate.function is None:
            candidate.function = sp.lambdify([sp.Symbol(n) for n in candidate.inputs], candidate.expression, modules="math")
        v = complex(candidate.function(*numbers))
    except (ValueError, TypeError, ZeroDivisionError, OverflowError, NameError, KeyError, AttributeError):
        return None
    return v.real if abs(v.imag) <= 1e-9 and math.isfinite(v.real) else None


def _same(a: Candidate, b: Candidate, alike: Any) -> bool:
    """Whether two pages give one relation: under some pairing of their quantities, the one worked out too, they come to
    the same, and that pairing is the one that pairs their quantities best by meaning, taken all together. Each pair
    being the other's nearest, both ways, was too strict: of one site's "Fuel cost, distance, price, MPG" and another's
    "Gas Cost, Distance mi, Price per Gallon, MPG", "Fuel cost" is nearer "Price per Gallon" (0.83) than "price" is
    (0.72), and the two never agreed (10 December 2026). ``alike(a, u, b, v)`` is how alike two quantities are, or None
    where they cannot be paired."""
    ins, theirs = a.inputs, b.inputs
    if len(ins) != len(theirs):
        return False
    rng = random.Random(7)
    points = [[rng.uniform(1.5, 4.5) for _ in ins] for _ in range(2)]
    for order in itertools.permutations(range(len(ins))):
        pairs = [(a.target, b.target), *((ins[i], theirs[order[i]]) for i in range(len(ins)))]
        agree = True
        for point in points:
            mine, other = _at(a, point), _at(b, [point[order.index(j)] for j in range(len(ins))])
            if mine is None or other is None or abs(mine - other) > 1e-6 * max(1.0, abs(mine)):
                agree = False
                break
        if agree and _paired_best(a, b, pairs, alike):
            return True
    return False


def _paired_best(a: Candidate, b: Candidate, pairs: list[tuple[str, str]], alike: Any) -> bool:
    """Whether ``pairs`` is the best one-to-one pairing of ``a``'s quantities with ``b``'s by how alike they are, taken
    all together: what aligns two lists of names when each name alone could go more than one way. It is to be better
    than every other pairing, so a pairing that ties another, as names that share no word do without her encoder,
    pairs nothing."""
    def total(paired: Sequence[tuple[str, str]]) -> float | None:
        scores = [alike(a, u, b, v) for u, v in paired]
        return None if any(s is None for s in scores) else sum(scores)

    mine = total(pairs)
    if mine is None:
        return False
    left, right = [u for u, _ in pairs], [v for _, v in pairs]
    return all(s is None or mine > s + 1e-9
               for order in itertools.permutations(right) if list(order) != right
               for s in [total(list(zip(left, order, strict=True)))])


def _agreed(found: list[Candidate]) -> list[Candidate]:
    """Each candidate with every site that gives the same relation, under its own names (``_same``)."""
    from core.language.learned_matcher import embed_sentences

    signed = [(c, _signature(c)) for c in found]
    groups: dict[tuple[int, tuple[float, ...]], list[Candidate]] = {}
    for c, sign in signed:
        if sign is not None:
            groups.setdefault(sign, []).append(c)
    said = sorted({m for c in found for m in c.meanings.values() if m})
    vectors = dict(zip(said, embed_sentences(said), strict=False)) if said else {}

    def likeness(x: str, y: str) -> float:
        u, v = vectors.get(x), vectors.get(y)
        if u is None or v is None:
            # Without her encoder, by the words the two share ("distance" and "distance travelled" share one of two).
            mine, theirs = _words(x), _words(y)
            return len(mine & theirs) / len(mine | theirs) if mine | theirs else 0.0
        dot = sum(p * q for p, q in zip(u, v, strict=True))
        size = math.sqrt(sum(p * p for p in u) * sum(q * q for q in v)) or 1.0
        return dot / size

    def alike(a: Candidate, u: str, b: Candidate, v: str) -> float | None:
        mine, theirs = a.meanings.get(u), b.meanings.get(v)
        if not mine or not theirs:
            # A letter one page says nothing of is paired only with the same letter on the other.
            return 1.0 if u == v else None
        return likeness(mine, theirs)

    parent = list(range(len(found)))
    index = {id(c): i for i, c in enumerate(found)}

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for group in groups.values():
        for a, b in itertools.combinations(group, 2):
            if root(index[id(a)]) != root(index[id(b)]) and a.sources != b.sources and _same(a, b, alike):
                parent[root(index[id(a)])] = root(index[id(b)])
    sites: dict[int, set[str]] = {}
    for c in found:
        sites.setdefault(root(index[id(c)]), set()).update(c.sources)
    for c in found:
        c.sources = set(sites[root(index[id(c)])])
    return [c for c, sign in signed if sign is not None]


def _words(said: str) -> set[str]:
    """The words of a saying, each as one of a kind ("Gallons" is "gallon")."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
            for w in re.findall(r"[a-z0-9]+", said.lower()) if len(w) > 1}


def borne_out(found: Sequence[Candidate]) -> list[Candidate]:
    """Those a worked example bears out, or another site gives too."""
    return [c for c in found if c.shown or len(c.sources) >= 2]


def _labelled(words: str, most: int) -> str:
    words = " ".join(words.split())
    if len(words) <= most:
        return words[:1].upper() + words[1:]
    cut = words[:most].rsplit(" ", 1)[0]
    return cut[:1].upper() + cut[1:]


def _key(name: str) -> str:
    return re.sub(r"^_|_$", "", re.sub(r"[^a-z0-9]+", "_", name.strip().lower())) or "it"


def _sum(expression: Any, keys: dict[str, str]) -> str:
    """A SymPy expression as a sum the reckon kit's formula piece reads, by the keys of what is put in."""
    import sympy as sp

    named = expression.xreplace({sp.Symbol(n): sp.Symbol(k) for n, k in keys.items()})
    text = sp.sstr(named).replace("**", "^")
    for theirs, ours in (("log(", "ln("), ("Abs(", "abs("), ("ceiling(", "ceil("), ("Max(", "max("), ("Min(", "min(")):
        text = text.replace(theirs, ours)
    return re.sub(r"\bE\b", "exp(1)", text)


def _kinds(meanings: Sequence[str]) -> list[str]:
    """What kind of number each is, read from the page's words for it: the likeliest of money, a percentage and a count
    where it more likely follows than not, else a number."""
    from core.epistemics.what_her_record_refutes import how_likely_each_follows

    out: list[str] = []
    for words in meanings:
        got = how_likely_each_follows(f"The {words}.", [s.format(words) for s in KINDS_SAID.values()])
        if not got:
            out.append("number")
            continue
        best = max(range(len(got)), key=got.__getitem__)
        out.append(list(KINDS_SAID)[best] if got[best] > 0.5 else "number")
    return out


def sums_from(chosen: Candidate) -> dict[str, Any]:
    """The reckon kit's course for one relation: its inputs put in by the page's names for them, and what it works out."""
    import sympy as sp

    from core.making.kits import Found, Given, Sums, sums_taken

    inputs = chosen.inputs
    labels = {n: _labelled(chosen.meanings[n], 30) for n in inputs}
    keys = {n: _key(labels[n]) for n in inputs}
    kinds = dict(zip(inputs, _kinds([chosen.meanings[n] for n in inputs]), strict=True))
    expression = chosen.expression
    # A percentage is put in as one, and a formula that takes no part of a hundred anywhere is given it as one.
    hundredths = any(abs(float(a) - 0.01) < 1e-12 for a in expression.atoms(sp.Number))
    for name, kind in kinds.items():
        if kind == "percent" and not hundredths:
            expression = expression.xreplace({sp.Symbol(name): sp.Symbol(name) / 100})
    target_kind = _kinds([chosen.meanings[chosen.target]])[0]
    given = [Given(name=labels[n], kind=kinds[n], start=0 if kinds[n] != "whole number" else 1) for n in inputs]
    found = [Found(name=_labelled(chosen.meanings[chosen.target], 40), sum=_sum(expression, keys),
                   kind=target_kind if target_kind != "percent" else "number")]
    return sums_taken(Sums(given=given, found=found))


def read(asked: str, pages: Sequence[Any]) -> Reading:
    """What ``asked`` works out and from what, from the pages read (core/reasoning/formulas_on_a_page.Page)."""
    from core.epistemics.what_her_record_refutes import how_likely_each_follows

    reading = Reading(where=[p.source for p in pages])
    found = candidates(pages)
    if not found:
        reading.gaps.append("how it is worked out: no page found writes a formula whose letters it says the meaning of")
        return reading
    checked = borne_out(found)
    if not checked:
        reading.gaps.append(f"how it is worked out: {len(found)} formulas were found, and none is borne out by a worked "
                            "example or by another site")
        return reading
    # What it works out is to follow from what was asked; of those that do, the one whose inputs are said most nearly as
    # they were asked is taken. The two parallel sides asked for may be a page's top side and bottom side.
    works_out = list(dict.fromkeys(c.works_out for c in checked))
    chances = how_likely_each_follows(asked, works_out)
    if not chances:
        reading.gaps.append("whether any formula found is what was asked: her entailment reader could not be had")
        return reading
    by_works_out = dict(zip(works_out, chances, strict=True))
    asked_for = [c for c in checked if by_works_out[c.works_out] > 0.5]
    if not asked_for:
        nearest = max(works_out, key=by_works_out.__getitem__)
        reading.gaps.append(f"what was asked: of {len(checked)} formulas borne out, none more likely than not works it out "
                            f"(the nearest, {nearest!r}, {by_works_out[nearest]:.2f})")
        return reading
    said = list(dict.fromkeys(c.said for c in asked_for))
    by_said = dict(zip(said, how_likely_each_follows(asked, said) or [0.0] * len(said), strict=True))
    best = max(asked_for, key=lambda c: (by_said[c.said], len(c.sources), c.shown))
    reading.sums = sums_from(best)
    how = "a worked example" if best.shown else f"{len(best.sources)} sites"
    reading.said.append(f"{best.said} ({best.target} = {best.expression}, borne out by {how}; "
                        f"{by_works_out[best.works_out]:.2f} that it works out what was asked, "
                        f"{by_said[best.said]:.2f} that it does so from what was asked)")
    return reading


async def looked_up(asked: str, *, most: int = 5) -> list[tuple[str, str]]:
    """Pages that say how what was asked is worked out: the web's first, read whole. [(where, text)]."""
    from core.search.engines_in_her_browser import search_in_her_browser
    from core.search.pages_read_whole import pages_from_browser_results

    question = f"{asked.strip().rstrip('.?!')} formula"
    try:
        results = await search_in_her_browser([question], at_most=most + 1, principal="research_pipeline")
        pages = await pages_from_browser_results((results.get(question) or [])[:most])
    except Exception as exc:  # noqa: BLE001 - a page that cannot be had is one not read
        logger.info("how %r is worked out could not be looked up: %s", asked, exc)
        return []
    return [(f"{page.title} <{page.resolved_url or page.url}>", page.text[:60_000]) for page in pages if getattr(page, "text", "")]


async def sums_of(asked: str) -> Reading:
    """What an app asked for works out, and from what, looked up and read."""
    import asyncio

    from core.reasoning.formulas_on_a_page import read_page

    pages = await looked_up(asked)
    if not pages:
        return Reading(gaps=["how it is worked out: nothing was found on the web"])
    read_pages = await asyncio.to_thread(lambda: [read_page(text, where) for where, text in pages])
    return await asyncio.to_thread(read, asked, read_pages)
