"""Whether she reasons about how things are related, or only knows the subjects such problems are about.

Each problem comes three times: in its usual setting, in a field nobody writes
such problems in with every noun and verb changed, and that one again with one
relation different and so another answer. Two things are asked of the answers.

    kept       is she right on the foreign version as often as on the familiar
               one, to within a margin fixed before the problems are opened?
    follows    where she is right on the foreign version, does her answer to
               the changed one follow the relation, or stay what it was?

One reader takes the answer out of every reply, hers and her model's alike.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from math import comb
from typing import Any

__all__ = ["ASK_FOR", "answer_given", "check_set", "judge_nouns", "paired_low"]

VERSIONS = ("familiar", "foreign", "changed")
STRUCTURES = ("order", "exchange", "truth", "following", "amounts", "rule", "kind", "plan", "place", "who")
#: Put after every problem, in every version and for every system.
ASK_FOR = "Give the answer by itself on the last line."
_SIDES = ({"yes", "no"}, {"right", "wrong"})


def _forms(answer: Any) -> list[str]:
    return [_plain(str(form)) for form in (answer if isinstance(answer, list) else [answer])]


def _plain(text: str) -> str:
    # A minus is typeset as U+2212 or an en dash as often as typed as a hyphen; between two figures it is no sign.
    text = re.sub(r"(?<![\w.])[\u2212\u2013](?=\d)", "-", text.casefold())
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"[^\w\s.\-]", " ", text)
    text = re.sub(r"\.(?!\d)", " ", text)
    return " ".join(word for word in text.split() if word not in {"a", "an", "the"})


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def answer_given(reply: str, answer: Any) -> bool:
    """Whether the last line of a reply gives this answer and no other of its kind."""
    lines = [line for line in reply.splitlines() if line.strip(" *_`#-")]
    if not lines:
        return False
    line, forms = _plain(lines[-1]), _forms(answer)
    for side in _SIDES:
        if set(forms) & side:
            said = [word for word in line.split() if word in side]
            return bool(said) and set(said) <= set(forms)
    numbers = [value for form in forms if (value := _number(form)) is not None]
    if numbers:
        said_numbers = {float(found) for found in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?", line)}
        return bool(said_numbers) and all(any(math.isclose(n, m) for m in numbers) for n in said_numbers)
    return any(re.search(rf"(?<!\w){re.escape(form)}(?!\w)", line) for form in forms if form)


def check_set(triples: Sequence[Mapping[str, Any]], worked: Mapping[str, Any] | None = None) -> dict[str, list[str]]:
    """What keeps a triple out, by its number, before anybody is asked. Empty where nothing does.

    `worked` holds the answers of somebody who worked the problems without the
    key ("3:foreign" -> answer). A triple whose key they do not reach is out.
    """
    out: dict[str, list[str]] = {}
    for number, triple in enumerate(triples):
        why = []
        if triple.get("structure") not in STRUCTURES:
            why.append("no such structure")
        for version in VERSIONS:
            part = triple.get(version) or {}
            if not str(part.get("problem") or "").strip() or part.get("answer") in (None, "", []):
                why.append(f"{version}: no problem or no answer")
            elif worked is not None:
                given = worked.get(f"{number}:{version}")
                if given is None or not any(answer_given(form, part["answer"]) for form in _forms(given)):
                    why.append(f"{version}: worked out again as {given!r}, and the key says {part['answer']!r}")
        if not why and set(_forms(triple["foreign"]["answer"])) & set(_forms(triple["changed"]["answer"])):
            why.append("the change does not change the answer")
        if why:
            out[str(number)] = why
    return out


def paired_low(gained: int, lost: int, count: int, z: float) -> float:
    """Tango's score bound: the lowest difference in paired rates, (gained - lost) / count, that `z` still allows."""

    def score(difference: float) -> float:
        a, b = 2.0 * count, -gained - lost + (2.0 * count - gained + lost) * difference
        c = -lost * difference * (1.0 - difference)
        lost_rate = (math.sqrt(max(b * b - 4.0 * a * c, 0.0)) - b) / (2.0 * a)
        variance = count * (2.0 * lost_rate + difference * (1.0 - difference))
        return (gained - lost - count * difference) / math.sqrt(variance) if variance > 0 else math.inf

    observed = (gained - lost) / count
    low, high = -1.0 + 1e-9, observed
    for _ in range(80):
        middle = (low + high) / 2.0
        low, high = (low, middle) if score(middle) <= z else (middle, high)
    return high


def judge_nouns(
    triples: Sequence[Mapping[str, Any]],
    replies: Mapping[str, str],
    left_out: Mapping[str, Any],
    *,
    margin: float,
    bar: float = 0.01,
) -> dict[str, Any]:
    """The verdict for one system. `replies` is by "number:version"; every triple not left out has to have all three."""
    kept = [n for n in range(len(triples)) if str(n) not in left_out]
    if not kept:
        return {"measured": False, "why": "no triple was left"}
    right = {
        (n, version): answer_given(replies[f"{n}:{version}"], triples[n][version]["answer"])
        for n in kept
        for version in VERSIONS
    }
    gained = sum(right[n, "foreign"] and not right[n, "familiar"] for n in kept)
    lost = sum(right[n, "familiar"] and not right[n, "foreign"] for n in kept)
    # One-sided at the bar: the same z a two-sided interval of 1 - 2 * bar would use.
    low = paired_low(gained, lost, len(kept), _z(bar))
    sure = [n for n in kept if right[n, "foreign"]]
    followed = sum(right[n, "changed"] for n in sure)
    stayed = sum(answer_given(replies[f"{n}:changed"], triples[n]["foreign"]["answer"]) for n in sure)
    asked = followed + stayed
    p = sum(comb(asked, k) for k in range(followed, asked + 1)) / 2**asked if asked else 1.0
    rates = {version: sum(right[n, version] for n in kept) for version in VERSIONS}
    by_structure = {
        kind: {version: sum(right[n, version] for n in kept if triples[n]["structure"] == kind) for version in VERSIONS}
        | {"of": sum(triples[n]["structure"] == kind for n in kept)}
        for kind in STRUCTURES
    }
    holds = [low > -margin, p < bar]
    return {
        "measured": True, "triples": len(kept), "left_out": len(left_out), "right": rates,
        "kept": {"gained": gained, "lost": lost, "lowest_difference": round(low, 4), "margin": margin},
        "follows": {"right_on_foreign": len(sure), "followed": followed, "stayed": stayed, "p": p},
        "by_structure": by_structure, "holds": all(holds), "each": holds, "bar": bar,
    }


def _z(p: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(1.0 - p)
