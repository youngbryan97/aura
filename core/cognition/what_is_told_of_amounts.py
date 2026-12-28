"""What a clause of a story does to the amounts in it: somebody gets, gives, pays, or has so many times as many as another."""
from __future__ import annotations

import itertools
import re
from collections.abc import Sequence
from fractions import Fraction
from typing import Any

import sympy as sp

from core.cognition.amounts_as_said import (
    _MANY,
    _WAYS_OUT,
    _amount,
    _by_the_verb,
    _comes_or_goes,
    _deed,
    _gets_or_removes,
    _is_having,
    _puts,
    _verbed,
    _what_is_told,
)
from core.cognition.sentences_about_amounts import (
    _TIMES,
    _WHOLE,
    _at_another_time,
    _Clause,
    _factor,
    _figure,
    _group,
    _in_place,
    _name,
    _NotReadError,
    _part,
    _pieces,
    _places,
    _price_for_each,
    _so_many_in_each,
    _Story,
    _times_in,
    _what_they_are,
    _whose,
)
from core.cognition.so_much_for_each import (
    bought_for,
    in_each_of_them,
    is_a_stretch,
    rate_told,
    stretches,
)


def _tell(clause: _Clause, story: _Story) -> None:  # noqa: PLR0911, PLR0912
    """Take what a clause tells of amounts into the story."""
    words = [*clause.subject, clause.verb, *clause.after]
    lows = {one.lower_ for one in words}
    if not any(any(sign.isdigit() for sign in one.text) or _figure(one) is not None or one.lower_ in _TIMES or _part(one.lower_) or one.lower_ in ("as", "than", "rest", "some", "all")
               or one.lower_ in _MANY for one in words):
        return  # it tells of no amount
    if any(one.dep_ == "neg" for one in words):
        raise _NotReadError("not told as so")
    if any(child.tag_ == "MD" for child in clause.verb.children):
        _tell_of_another_time(clause, story)
        return
    if (within := in_each_of_them(clause.after, _figure)) is not None:
        # "4 rows of tomatoes with 9 plants in each row"
        rest, (holds, held_in, so_many) = within
        story.each[holds, held_in] = sp.Rational(so_many)
        story.counted |= {holds, held_in}
        clause = _Clause(clause.verb, clause.subject, list(rest), False, clause.where)
    story.verb = verb = clause.verb.lemma_.lower()
    subject, after = clause.subject, clause.after
    story.times |= _times_in(words)
    before = set(story.where)
    story.where |= clause.where
    if [one.lower_ for one in subject] == ["there"]:
        after, where = _places(after)
        story.where |= _in_place(where)
        for piece in _pieces(after):
            said = _amount(piece, "", story, "")
            if not said.what:
                raise _NotReadError(lows)
            story.counted.add(said.what)
            story.say(story.of("", said.what), said.comes_to)
            story.whole = ("", said.what)
        return
    head = [one.lower_ for one in subject]
    if "rest" in head or "others" in head:
        if story.whole is None or not story.parts:
            raise _NotReadError("the rest of what")
        mine = _what_they_are(clause, story.whole[1])
        story.say(story.of("", mine), story.of(*story.whole) - sum(story.of(*one) for one in story.parts))
        return
    if head and "ratio" in head:
        _tell_a_ratio(subject, after, story)
        return
    if (found := _factor(subject)) is not None and subject[found[1]:found[1] + 1] and (subject[found[1]].lower_ == "of" or subject[1].lower_ in ("in", "out")):
        of = subject[found[1] + (subject[found[1]].lower_ == "of"):]
        if (number := next((figure for one in of if (figure := _figure(one)) is not None), None)) is not None:
            what = _name([one for one in of if _figure(one) is None])
            story.counted.add(what)
            story.whole = ("", what)
            story.say(story.of("", what), sp.Rational(number))
        elif [one.lower_ for one in of] not in (["them"], ["these"], ["those"]):
            story.whole = ("", _name(of))
        if story.whole is None:
            raise _NotReadError("part of what")
        part = ("", _what_they_are(clause, story.whole[1]))
        story.parts.append(part)
        story.say(story.of(*part), sp.Rational(found[0]) * story.of(*story.whole))
        return
    many = next((figure for one in subject if (figure := _figure(one)) is not None), None)
    if many is not None and (goes := _comes_or_goes(clause.verb)):
        # "12 got off and 8 got on": so many fewer, and so many more, of those who were there.
        who = _name([one for one in subject if _figure(one) is None and one.lower_ not in ("more", "of", "them", "others", "other")])
        if story.whole is None or story.whole[0] or who and who != story.whole[1]:
            raise _NotReadError(lows)
        story.comes(*story.whole, goes * sp.Rational(many))
        story.where = before  # "at the first stop" is where they got off, not where the others are
        return
    together = [one for one in words if one.lower_ in _WHOLE]
    together += [each for one, other in itertools.pairwise(after) if one.lower_ in ("between", "among") and other.lower_ == "them" for each in (one, other)]
    group = _group([one for one in subject if one.lower_ not in _WHOLE], story)
    if group is not None:
        poss = any(one.lower_ == "their" for one in subject)
        rest = [one for one in after if one not in together and one.lower_ not in ("in", "to", "up", "a", "of")]
        what = _name([one for one in subject if one.lower_ != "their"]) if poss else ""
        said = _amount(rest, what, story, "")
        if together or verb in ("add", "total") or poss and clause.verb.lemma_ in ("add", "total"):
            of = said.what or what or _what_is_told(story)
            if said.unit:
                story.units[of] = said.unit
            story.say(sum(story.of(one, _verbed(verb, of, story)) for one in group), said.comes_to)
            return
        if clause.verb.lemma_ in ("have", "cost", "weigh") and head[:2] == ["the", "two"] or not together and poss:
            story.say(sum(story.of(one, _verbed(verb, said.what or what, story)) for one in group), said.comes_to)
            return
        raise _NotReadError(lows)
    if _by_the_verb(verb) == "cost" and (prices := _price_for_each(after)):
        story.units["cost"] = "$"
        story.each.update({(kind, "cost"): price for kind, price in prices})
        return
    if (held := _so_many_in_each([*subject, *after] if clause.verb.tag_ == "VBN" else after)) is not None:
        story.each[held[0], held[1]] = held[2]
        story.counted |= set(held[:2])
        return
    if subject and subject[0].lower_ == "each" or any(one.lower_ in ("each", "apiece") for one in after):
        _tell_of_each(clause, story)
        return
    if any(one.lower_ in ("equally", "evenly") for one in after):
        many = next((number for one in subject if (number := _figure(one)) is not None), None)
        said = _amount([one for one in after if one.lower_ not in ("equally", "evenly")], "", story, "")
        if not many or not said.what:
            raise _NotReadError(lows)
        story.say(sp.Rational(many) * story.of("each " + _name([one for one in subject if _figure(one) is None]), said.what), said.comes_to)
        return
    whose = _whose(subject, story)
    if not whose:
        raise _NotReadError(lows)
    story.subjects.append(whose)
    if after and after[0].lower_ == "some" and not any(_figure(one) is not None or one.lower_ in ("as", "than") for one in after):
        what = _name(_places(after)[0])
        story.counted.add(what)
        story.of(whose, what)
        return
    if not any(one.idx in story.formal_amounts or _figure(one) is not None or one.lower_ in _TIMES
               or _part(one.lower_) or one.lower_ in ("as", "than") for one in after):
        raise _NotReadError(lows)
    if _goes_by_time(after, whose, story):
        return
    aside = next((one.lower_ for one in after if one.lower_ in _WAYS_OUT and one.head == clause.verb), "")
    deed = _deed(f"{verb} {aside}") if aside and _deed(f"{verb} {aside}") else _deed(verb)  # taking away is not taking
    here = "left" in lows or "now" in lows
    if deed > 0 and (got := bought_for(after, _figure)) is not None:
        _pays(whose, got, verb, story)
        return
    after, went = _places([one for one in after if one.lower_ not in ("left", "now")])
    to, from_ = went.get("to", ""), went.get("from", "")
    story.where |= _in_place(went)
    if deed < 0 and not to and after and (first := next((at for at, one in enumerate(after) if _figure(one) is not None), 0)) and all(one.pos_ in ("PROPN", "NOUN", "DET", "PRON", "ADJ") for one in after[:first]):
        to, after = _name(after[:first]), after[first:]  # "gives Sam 3 pens"
    # "Dad took 6", with nothing said of what: six of what the story is about.
    bare = [one for one in after if one.lower_ not in ("another", "more", "just", "only") and not one.is_punct]
    either = not deed and not aside and _gets_or_removes(verb)
    of_them = any(one.lower_ == "them" for one in after) or len(bare) == 1 and _figure(bare[0]) is not None and story.counted and story.whole is not None
    if either and len(bare) > 1 and _figure(bare[0]) is not None and story.whole == ("", _name(bare[1:])) and story._known(whose, story.whole[1]) is None:
        of_them = True  # "took 4 apples", where there were some
    if (deed or either) and of_them and (held := story.holder(whose, _what_is_told(story))) != whose:
        # What the children ate of them is gone from the ones there were, and so is what Ana took of them.
        whose, from_ = (held, from_) if deed < 0 else (whose, held or "there")
        deed = deed or 1  # whichever is meant by taking them, they are gone from where they were
    pieces = _pieces(after)
    told: dict[str, sp.Expr] = {}
    unnamed: set[str] = set()
    for piece in pieces:
        said = _amount(piece, _by_the_verb(verb), story, whose)
        story.last = said
        what = _verbed(verb, said.what, story)
        if said.unit:
            story.units[what] = said.unit
        told[what] = told.get(what, sp.Integer(0)) + said.comes_to
        if not said.what:
            unnamed.add(what)
    if set(told) == {"cost"} and subject and subject[0].lower_ in ("a", "an"):
        story.each[_name(subject), "cost"] = told["cost"]  # what a pizza costs, each costs
    for what, comes_to in told.items():
        plain = what.split("|")[0]
        if not deed and story.where > before and _puts(verb) and not any(key[1].split("|")[0] == plain for key in story.amounts):
            # The first that is heard of them is that somebody put them there, so there they are.
            story.whole = ("", plain)
            story.say(story.of("", plain), comes_to)
            story.say(story.of(whose, what), comes_to)
            continue
        if not deed and (_puts(verb) or not _is_having(verb)) and story.whole is not None and story.whole[0] == "" and (what in unnamed or plain == story.whole[1]):
            # Something was done with so many of what there was. Adding them makes it more, and what else it does to it is not known.
            if _puts(verb) and _in_place(went) <= before:
                story.comes(*story.whole, comes_to)
                continue
            story.unsettled.add(story.whole)
        if not deed and not _is_having(verb) and plain != what:
            story.unsettled.add((whose, plain))
        if _is_having(verb) and (whose, what) in story.now and not here and clause.verb.tag_ == "VBD":
            raise _NotReadError("whether they had it before or after")
        if not deed or plain not in story.counted and plain != "money":
            story.say(story.has(whose, what) if here or (whose, what) in story.now else story.of(whose, what), comes_to)
            continue
        if what == plain:
            what = f"{plain}|{verb}"
        story.say(story.of(whose, what), comes_to)
        story.comes(whose, plain, deed * comes_to)
        if to and deed < 0 or from_ and deed > 0:
            participant = to if deed < 0 else "" if from_ == "there" else from_
            heads = [word for word in clause.after if word.lemma_.lower() == participant]
            if len(heads) == 1 and heads[0].pos_ == "NOUN" and any(w.dep_ == "poss" for w in heads[0].children):
                story.described_participants.add(participant)
            else:
                story.described_participants.discard(participant)
            story.comes(participant, plain, -deed * comes_to)


def _goes_by_time(after: Sequence[Any], whose: str, story: _Story) -> bool:
    """Take "reads 15 pages every day" as so much with each day, and "worked 7 hours" as how long, where an hour has something with it."""
    if (rate := rate_told(after, _figure)) is not None:
        many, what, unit = rate
        story.each[unit, what] = sp.Rational(many)
        if what == "money":
            story.units["money"] = "$"
        else:
            story.counted.add(what)
        return True
    for unit in {unit for unit, _ in story.each if is_a_stretch(unit)}:
        if (long := stretches(after, _figure, unit)) is not None:
            story.say(story.of(whose, unit), sp.Rational(long))
            return True
    return False


def _pays(whose: str, got: Sequence[tuple[Fraction, str, Fraction]], verb: str, story: _Story) -> None:
    """What was got for money is had, and the money is gone."""
    story.units["money"] = "$"
    for many, what, price in got:
        story.counted.add(what)
        story.say(story.of(whose, f"{what}|{verb}"), sp.Rational(many))
        story.comes(whose, "money", -sp.Rational(price))
    spent = story.of(whose, "money|spend") if not any(key == (whose, "money|spend") for key in story.amounts) else None
    if spent is None:
        raise _NotReadError("what was spent in all")
    story.say(spent, sum(sp.Rational(price) for _, _, price in got))


def _tell_of_another_time(clause: _Clause, story: _Story) -> None:
    """"In 3 years Mia will be 13": how old she is now follows from it."""
    words, years = _at_another_time(sorted((*clause.subject, clause.verb, *clause.after), key=lambda one: one.i))
    figures = [many for one in words if (many := _figure(one)) is not None]
    subject = [one for one in words if one.i < clause.verb.i and one.pos_ in ("NOUN", "PROPN", "PRON")]
    rest = [one for one in words if one not in subject and one != clause.verb and _figure(one) is None and one.lemma_.lower() not in ("will", "year", "old", "be")]
    if not years or clause.verb.lemma_ != "be" or len(figures) != 1 or not subject or rest:
        raise _NotReadError("not told as so")
    whose = _whose(subject, story)
    story.subjects.append(whose)
    story.say(story.of(whose, "old") + years, sp.Rational(figures[0]))


def _tell_a_ratio(subject: Sequence[Any], after: Sequence[Any], story: _Story) -> None:
    """"The ratio of cats to dogs is 2:3": each of them is so many of the same shares."""
    lows = [one.lower_ for one in subject]
    if "of" not in lows:
        raise _NotReadError(lows)
    names: list[list[Any]] = [[]]
    for one in _places(subject[lows.index("of") + 1:], ("to",))[0]:
        if one.lower_ in ("to", "and"):
            names.append([])
        else:
            names[-1].append(one)
    shares = [Fraction(one) for one in re.findall(r"\d+(?:\.\d+)?", " ".join(one.text for one in after if one.lower_ != "to"))]
    if len(shares) != len(names) or len(names) < 2 or any(not share for share in shares) or any(not _name(name) for name in names):
        raise _NotReadError(lows)
    share = sp.Symbol(f"s{len(story.rules)}")
    story.amounts["", f"share {len(story.rules)}"] = share
    for name, many in zip(names, shares, strict=True):
        story.counted.add(_name(name))
        story.say(story.of("", _name(name)), sp.Rational(many) * share)


def _tell_of_each(clause: _Clause, story: _Story) -> None:
    """"Each box holds 6 pens", "Sam bought 4 tickets for $3 each": so much of one thing with each of another."""
    verb, subject = clause.verb.lemma_.lower(), clause.subject
    if subject and subject[0].lower_ == "each":
        of = _name([one for one in subject[1:] if one.lower_ != "of"])
        said = _amount(_places(clause.after)[0], _by_the_verb(verb), story, "")
        what = _verbed("have", said.what, story) if said.what else _by_the_verb(verb)
        if not of or not what:
            raise _NotReadError(of)
        if said.unit:
            story.units[what] = said.unit
        story.each[of, what] = said.comes_to
        return
    if _by_the_verb(verb) == "cost" and subject and subject[-1].tag_ in ("NNS", "NNPS"):
        # "Pens cost $2 each"
        story.units["cost"] = "$"
        story.each[_name(subject), "cost"] = _amount([one for one in clause.after if one.lower_ not in ("each", "apiece")], "cost", story, "").comes_to
        return
    at = next((at for at, one in enumerate(clause.after) if one.lower_ in ("for", "at")), None)
    price = [one for one in clause.after[at + 1:] if one.lower_ not in ("each", "apiece")] if at is not None else []
    if at is None or not any(one.text == "$" for one in price):
        raise _NotReadError("each")
    cost = _amount(price, "cost", story, "")
    _tell(_Clause(clause.verb, subject, clause.after[:at], False), story)
    bought = _name([one for one in clause.after[:at] if _figure(one) is None])
    story.units["cost"] = "$"
    story.each[bought, "cost"] = cost.comes_to
