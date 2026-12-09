"""What she asks her sources as she makes something, worked out from what is in front of her at that moment, each with what it
is for: none of it written by her model.

Bryan, 30 November 2026, of a search for a fox game that was the whole request pasted in: "this is just a copy pasta of the
inquiry. not breaking the request down into parts. asking for bits of code. reasking at moments where she gets stuck"; and then
"aura seeing a line break would be a good time to ask the internet what a function is, or ask her model what the break is, or
ask her wikipedia corpus about certain programming languages ... for examples, how things should look, best practices, polish,
advice ... intelligently. organized. and with intent ... this needs to be actually system engineered ... and they absolutely
shouldnt be authorities".

So the moments are the system's, and so are the questions:

- a rule to build: read by its grammar (who does what, to what, how), it becomes how to make that in what it is written in, and
  what it is like where it is done well;
- a break: what broke is read from the engine's own words ("x is not a function", "reading 'y'"), and asked as what that is and
  how it is used, with an example;
- where a mend has gained nothing: the calls of the function the fault is likeliest in, read from its code, each asked as how it
  is used, with an example;
- a picture: how that thing is drawn for a game of its kind;
- finishing: what makes one of its kind feel finished.

Each question says what it is for (its intent), and each source is asked what it answers best: the web for how-tos, references
and examples, her library for what a thing is, her own model for advice. What comes back is advice, weighed by the system and
kept with whether it helped (core/making/what_has_worked.py), and never what decides.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from spacy.tokens import Token

__all__ = ["INTENTS", "Question", "of_a_break", "of_a_picture", "of_a_rule", "of_its_calls", "of_its_kind", "searched_as"]

#: What a question can be for, in the order a step is told them.
INTENTS = ("what broke", "how to build it", "how a call is used", "examples", "how it is drawn", "best practice", "what it is")

#: The most words a search is made of: a search engine reads the first words of what it is given most.
SEARCH_WORDS = 12


@dataclass(frozen=True)
class Question:
    """One question for her sources: what it is for, what is asked, the words it is searched by, and which sources answer it."""

    intent: str
    asked: str
    search: str
    sources: tuple[str, ...] = ("web", "library", "her model")


def searched_as(text: str, written_in: str = "") -> str:
    """The words a question is searched by: its own first words, and what it is written in."""
    words = re.sub(r"[^\w\s.#+'-]", " ", text).split()[:SEARCH_WORDS]
    return " ".join([*words, *([written_in] if written_in and written_in.lower() not in (w.lower() for w in words) else [])])


@dataclass(frozen=True)
class _Read:
    """What a rule says is done, as its grammar has it."""

    doer: str
    verb: str
    as_said: str
    reaches: str
    when: str
    #: Whether the doer is what is done to: "the list is sorted by name" is sorting a list.
    passive: bool = False


def _phrase(rule: str) -> _Read | None:
    """What a rule says is done, read by its grammar: who does it, the doing (as its verb's root and as said), what it reaches,
    and where a doing is its subject, when. "The fox jumps over fallen logs when Space is pressed" -> a fox / jump / jumps /
    over fallen logs; "Collecting an acorn adds 10 points" -> add / adds / 10 points, when collecting an acorn. None where it
    cannot be parsed."""
    from core.language.english_grammar import parse

    doc = parse(rule)
    if doc is None:
        return None
    root = next((t for t in doc if t.dep_ == "ROOT"), None)
    if root is None or root.pos_ not in {"VERB", "AUX"}:
        return None
    def said(t: Token) -> str:
        return " ".join(w.text for w in t.subtree)

    subject = next((t for t in root.children if t.dep_ in {"nsubj", "nsubjpass"}), None)
    clause = next((t for t in root.children if t.dep_ == "csubj"), None)
    doer = " ".join(w.text for w in subject.subtree if "Art" not in w.morph.get("PronType")).lower() if subject is not None else ""
    # What the doing reaches: its objects, particles and the phrases that say where or to what, but not when or why.
    kept = [t for t in root.children if t.dep_ in {"dobj", "prt", "prep", "agent", "attr", "acomp", "xcomp", "ccomp", "dative", "oprd"}]
    also = [t for t in root.children if t.dep_ == "conj" and t.pos_ == "VERB"]
    def root_form(t: Token) -> str:
        return " ".join([t.lemma_, *(said(c) for c in t.children if c.dep_ in {"dobj", "prt", "prep", "attr", "acomp", "xcomp", "ccomp", "dative", "oprd"})])

    reaches = " ".join([*(said(t) for t in sorted(kept, key=lambda t: t.i)), *(f"and {root_form(t)}" for t in also)])
    plural = subject is not None and subject.tag_ in {"NNS", "NNPS"}
    passive = subject is not None and subject.dep_ == "nsubjpass"
    helpers = " ".join(t.text.lower() for t in root.children if t.dep_ in {"auxpass", "aux", "neg"} and t.i < root.i)
    return _Read(doer=(doer if plural else f"a {doer}") if doer else "", verb=root.lemma_, as_said=f"{helpers} {root.text.lower()}".strip(), reaches=reaches,
                 when=said(clause).lower() if clause is not None else "", passive=passive)


def of_a_rule(rule: str, *, kind: str, genre: str = "", written_in: str = "JavaScript") -> list[Question]:
    """How a rule is built, and what it is like where it is done well: read from what the rule says is done."""
    read = _phrase(rule)
    what = genre or kind
    if read is None:
        # Where its grammar cannot be read, it is asked as it is said: the parse has misread a sentence, and a guess at it would
        # ask about something else.
        said = rule.strip().rstrip(".")
        return [Question("how to build it", f"how to build this in a {written_in} {what}: {said}", searched_as(f"{said} {written_in}"))]
    doing = f"{read.verb} {read.reaches}".strip()
    if read.passive:
        how = f"how to {read.verb} {read.doer} {read.reaches}".replace("  ", " ").strip() + f" in a {written_in} {what}"
    else:
        how = (f"how to make {read.doer} {doing}" if read.doer else f"how to {doing}" + (f" when {read.when}" if read.when else "")) + f" in a {written_in} {what}"
    like = f"{read.doer or read.when} {read.as_said} {read.reaches}".strip()
    return [Question("how to build it", how, searched_as(how)),
            Question("examples", f"examples where {like}, in a {written_in} {what}", searched_as(f"{doing} {what} examples"), ("web",))]


#: The engine's own words for what broke, and what in them is the thing that broke. JavaScript engines say these the same way.
_BROKE = (
    (re.compile(r"([\w$.]+) is not a function"), "the call {0}"),
    (re.compile(r"([\w$]+) is not defined"), "the name {0}"),
    (re.compile(r"Cannot read propert(?:y|ies) of (?:undefined|null) \(reading '([\w$]+)'\)"), "reading {0} of nothing"),
    (re.compile(r"Cannot set propert(?:y|ies) of (?:undefined|null) \(setting '([\w$]+)'\)"), "setting {0} of nothing"),
    (re.compile(r"([\w$.]+) is not iterable"), "going through {0}"),
    (re.compile(r"Maximum call stack size exceeded"), "a call that calls itself without end"),
    (re.compile(r"Unexpected token ['\"]?([^'\"\s]+)"), "the token {0}"),
)


def of_a_break(message: str, *, function: str = "", written_in: str = "JavaScript") -> list[Question]:
    """What broke, read from the engine's own words, asked as what it is and how it is put right; nothing where the words are
    none it says."""
    for pattern, said in _BROKE:
        found = pattern.search(message)
        if not found:
            continue
        name = found.group(1) if found.groups() else ""
        about = said.format(name)
        exact = message.split(";", 1)[0][:120]
        return [Question("what broke", f"what \"{exact}\" means in {written_in}, and how it is put right", searched_as(f"{exact}", written_in)),
                Question("what broke", f"what is wrong where {about} breaks{' in ' + function if function else ''}, written as it is", exact,
                         ("her model",)),
                *([Question("how a call is used", f"how {name} is used in {written_in}, with an example", searched_as(f"{name} example", written_in),
                            ("web", "library"))] if name and "." in name else [])]
    return []


#: The calls of a program that are its own, or the frame's, and so nothing to look up.
_OURS = re.compile(r"^(?:this|s|e|g|ui|t|P|PROGRAM|Frame)\.")


def of_its_calls(code: str, *, ours: Iterable[str] = (), written_in: str = "JavaScript", most: int = 3) -> list[Question]:
    """The calls a function makes that are its language's or its host's, each asked as how it is used, with an example: the
    small bits of code a mend stands on. Read from the function's own tree."""
    try:
        from core.making.many_ways import _parser

        tree = _parser().parse(code.encode())
    except ImportError:
        return []
    own, found = set(ours), []
    stack = [tree.root_node]
    while stack:
        node = stack.pop()
        if node.type == "call_expression" and (callee := node.child_by_field_name("function")) is not None and callee.type == "member_expression":
            name = code.encode()[callee.start_byte:callee.end_byte].decode("utf-8", "replace")
            last = name.rsplit(".", 1)[-1]
            if not _OURS.match(name) and last not in own and name not in found:
                found.append(name)
        stack.extend(reversed(node.children))
    return [Question("how a call is used", f"how {name} is used in {written_in}, with an example", searched_as(f"{name} example", written_in),
                     ("web", "library")) for name in found[:most]]


def of_a_picture(thing: str, *, genre: str = "") -> list[Question]:
    """How a thing is drawn for a game of its kind."""
    what = f"{thing} for a {genre or 'game'}"
    return [Question("how it is drawn", f"how to draw {what}, so it reads at a glance", searched_as(f"how to draw {what} sprite")),
            Question("examples", f"examples of {what}", searched_as(f"{thing} {genre} sprite examples"), ("web",))]


def of_its_kind(kind: str, genre: str = "", *, written_in: str = "JavaScript") -> list[Question]:
    """What makes one of its kind feel finished, and what it is, where it has a name of its own."""
    what = genre or kind
    return [Question("best practice", f"what makes a {what} feel finished and well made", searched_as(f"{what} best practices polish game feel")),
            *([Question("what it is", f"what a {genre} is", genre, ("library",))] if genre else [])]


def by_intent(questions: Sequence[Question]) -> list[Question]:
    """Questions in the order a step is told them, the same asked once."""
    seen, out = set(), []
    for q in sorted(questions, key=lambda q: INTENTS.index(q.intent) if q.intent in INTENTS else len(INTENTS)):
        if q.asked not in seen:
            seen.add(q.asked)
            out.append(q)
    return out


#: The ways a verb hangs under the one a request is asked by, where what is wanted is said: "a game where a fox runs", "an app
#: that keeps", "collecting acorns and jumping".
_PARTS = {"relcl", "ccomp", "xcomp", "advcl", "conj", "acl", "pcomp"}


def of_a_request(asked: str, *, written_in: str = "JavaScript", most: int = 4) -> list[Question]:
    """A request broken into its parts by its grammar: each doing said of the thing asked for ("a game where a fox runs, collecting
    acorns", "an app that reminds me"), as how to build it in one of those. What a person says of themselves around it ("I keep
    losing track of which plants I have watered") is why they ask, and is not built. Where nothing is said of the thing asked
    for, what the request is about is asked as its noun phrases, and never the request pasted whole.
    "Could you make me a game where a fox runs through a forest, collecting acorns and jumping over logs?" -> how to make a fox
    run through a forest, collect acorns, and jump over logs, in a JavaScript game."""
    from core.language.english_grammar import parse

    doc = parse(asked)
    if doc is None:
        return []
    out: list[Question] = []
    what = "program"
    for sent in doc.sents:
        root = sent.root
        # The sentence that asks: said to her ("could you make") or bidding ("make me"), and not one a person says of themselves.
        said_by = next((t for t in root.children if t.dep_ in {"nsubj", "nsubjpass"}), None)
        if said_by is not None and "2" not in said_by.morph.get("Person"):
            continue
        # The thing asked for, as its object, or as the parse reads "make me a game", a clause of its own.
        thing = next((t for t in root.children if t.dep_ in {"dobj", "ccomp", "oprd"} and t.pos_ == "NOUN"), None)
        if thing is None:
            continue
        what = thing.lemma_
        for verb in (t for t in thing.subtree if t.pos_ == "VERB" and t.dep_ in _PARTS):
            subject = next((c for c in verb.children if c.dep_ in {"nsubj", "nsubjpass"} and c.pos_ != "PRON"), None)
            # A doing with no subject of its own is done by the one the doing it hangs on has: "a fox runs, collecting acorns".
            # Tokens are compared by where they stand: the parse gives a new object for the same word each time it is asked.
            head, climbed = verb.head, 0
            while subject is None and head.i != thing.i and climbed < len(sent):
                subject = next((c for c in head.children if c.dep_ in {"nsubj", "nsubjpass"} and c.pos_ != "PRON"), None)
                head, climbed = head.head, climbed + 1
            doer = " ".join(w.text for w in subject.subtree if "Art" not in w.morph.get("PronType")).lower() if subject is not None else ""
            reaches = " ".join(" ".join(w.text for w in c.subtree) for c in verb.children
                               if c.dep_ in {"dobj", "prt", "prep", "attr", "acomp", "dative", "oprd"} and c.pos_ != "PRON")
            doing = f"{verb.lemma_} {reaches}".strip()
            plural = subject is not None and subject.tag_ in {"NNS", "NNPS"}
            how = (f"how to make {'' if plural else 'a '}{doer} {doing}" if doer else f"how to {doing}") + f" in a {written_in} {what}"
            if how not in {q.asked for q in out}:
                out.append(Question("how to build it", how, searched_as(how)))
    if not out:
        about = [c.text for c in doc.noun_chunks if c.root.pos_ not in {"PRON"} and c.root.ent_type_ not in {"DATE", "TIME"} and c.root.lemma_ != what]
        if about:
            how = f"how to make a {written_in} {what} for {', '.join(about[:3])}"
            out.append(Question("how to build it", how, searched_as(how)))
    return out[:most]
