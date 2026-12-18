"""What kind of program is asked for (a game, an app, a site or a tool), as a decision asked of her whole mind
(core/cognition/a_decision_asked_of_her_mind.py), before it is designed.

Her model chose it: the kind was one field of the design it wrote. LIVE 28 November 2026 "a little app for keeping track of
the books I am reading" was designed as a command-line tool, twice. Bryan, 5 December 2026: "F25 on any model decision. I
prefer real systems engineering". So the kind is asked of her whole mind, and what answers is her own:

- her entailment reader, reading whether what was asked follows to each of a few sentences of what the person wants. A kind
  follows where the reader's likeliest reading of one of its sentences is that it follows. It speaks for each kind that
  follows, and against none: that a kind does not follow from what was asked says nothing against it.
- her records reader (core/making/what_an_app_keeps.py), which reads what an app asked for keeps. Where it reads things
  kept, it speaks for an app.
- her memory of this situation and of situations like it, which every decision has.

Where one kind is spoken for more than any other, she says it is that kind; where none is, or two stand level, she says
nothing.

The designer receives the chosen kind. An unresolved kind leaves the design open.

Measured 6 December 2026, before anything was wired:
- her own 26 requests, whose kinds are those her model gave them but for the books app it made a tool: it chose a kind for 14,
  each right, the books app among them, and chose none for 12. Her model's kind was right for 25, and with her mind's kind
  where it chose one, 26.
- 32 requests written for it, run once with another reading and then with this one: it chose 21, and 20 were right. It
  read an app for keeping track of books lent as a site.
- 32 more written before this reading was tried on anything, and run once: it chose 15, and 14 were right. It read
  flashcards for learning Spanish as a game. Of the 8 that name no kind it chose 1, a site for a book club.
Her model's kind is not measured on either set written for it: that needs her model, and it cannot be loaded beside her.
Of the 6 apps of the last set it chose a kind for one, and that was wrong.

Her records reader was added the same morning, and measured on the same sets: her own 26, 19 chosen and each right; the
first 32, 23 chosen and 22 right; the second, 15 and 14 as before. On 24 more written before either reader was tried on
them and run once, the entailment reader alone chose 9 and the two together 10, all right. It made no choice wrong that
was right. What it costs is games and tools where it reads something kept ("picking up apples", "a list of URLs from a
file"): 6 choices of the first three sets became none. Those designs now remain open. Where it does no better: most
apps are still not read as apps. Her records reader read 1 of the last 8 ("keep track of the board games I own and who I
lent them to" is read as nothing kept), and none of the 6 of the set before. What came of a kind is not told back to her
mind: nothing yet says whether the person wanted the kind that was made.
"""
from __future__ import annotations

import logging
from typing import Any, Literal, get_args

from pydantic import Field, create_model

from core.cognition.a_decision_asked_of_her_mind import Answer, Asked, Heard, answers, ask_her_mind
from core.making.design import Design

logger = logging.getLogger("Making.WhichKind")

__all__ = ["KINDS", "WHICH_KIND", "designed_as", "follows", "keeps_things", "which_kind"]

#: The kind of decision, as her mind keeps what came of it.
WHICH_KIND = "what kind of program is asked for"
KINDS: tuple[str, ...] = get_args(Design.model_fields["kind"].annotation)
#: What the person may want, each as sentences that follow from what they asked where it is so.
WANTS: dict[str, tuple[str, ...]] = {
    "game": ("The person wants a game.", "The person wants something to play."),
    "app": ("The person wants an app.", "The person wants something to use on a screen to keep track of things or work things out."),
    "site": ("The person wants a website.", "The person wants pages for other people to read."),
    "tool": ("The person wants a program to run from the command line.", "The person wants a script that works on files."),
}
_READER = "her entailment reader"
_RECORDS = "her records reader"
_NAMED_KIND = {"application": "app", "app": "app", "game": "game", "website": "site", "site": "site",
               "script": "tool", "tool": "tool"}
_CREATION = frozenset({"make", "build", "create", "write", "design", "develop", "implement", "produce"})
PROGRAM_TYPE = "program_type"


def program_type_question(*, preview: bool) -> str:
    choices = "an app, a game, or a site" if preview else "an app, a game, a site, or a command-line tool"
    return f"Which should I make here: {choices}?"


def program_type_answer(words: str, *, preview: bool) -> str | None:
    answer = " ".join(words.casefold().rstrip(".!? ").split()).removeprefix("an ").removeprefix("a ")
    kind = "tool" if answer == "command-line tool" else _NAMED_KIND.get(answer)
    return kind if kind != "tool" or not preview else None


def requested_program_types(said: str, *, whole_request: bool = False) -> frozenset[str]:
    """Read the program types named as objects of directed creation."""
    from core.language.what_she_is_asked_to_do import named_direct_results

    results = named_direct_results(said, _CREATION, only_one_act=whole_request)
    return frozenset(_NAMED_KIND[name] for name in results & _NAMED_KIND.keys())


def follows(asked: str) -> dict[str, bool] | None:
    """For each kind, whether it follows from what was asked: whether her entailment reader's likeliest reading of one of its
    sentences is that it follows. None where the reader cannot be had. Not on the event loop: it may load."""
    from core.epistemics.what_her_record_refutes import entailment_logit_margins

    sentences = [(kind, sentence) for kind, said in WANTS.items() for sentence in said]
    margins = entailment_logit_margins(asked, [sentence for _kind, sentence in sentences]) if str(asked or "").strip() else None
    if margins is None:
        return None
    out = dict.fromkeys(WANTS, False)
    for (kind, _sentence), margin in zip(sentences, margins, strict=True):
        out[kind] = out[kind] or float(margin) > 0.0
    return out


def keeps_things(asked: str) -> bool | None:
    """Whether her records reader reads things kept in what was asked; None where it cannot read now. Not on the event loop:
    it parses and may load."""
    from core.making.what_an_app_keeps import read

    if not str(asked or "").strip():
        return None
    return read(asked) is not None


def _register() -> None:
    @answers("a program type named in the request", kinds=(WHICH_KIND,), rests_on=("directed creation and its named result",))
    def _as_named(asked: Asked) -> Answer | None:
        kinds = requested_program_types(str(asked.situation.get("asked") or ""))
        if not kinds:
            return None
        if len(kinds) != 1 or not kinds <= set(asked.options):
            return Answer("a program type named in the request", {}, rules_out=frozenset(asked.options),
                          because="the request does not name one available program type")
        kind, = kinds
        return Answer("a program type named in the request", {kind: 1.0},
                      rules_out=frozenset(asked.options) - {kind},
                      because="the named program type is the object of a directed creation")

    @answers("what was asked for, as her entailment reader reads it", kinds=(WHICH_KIND,), rests_on=(_READER,))
    def _as_her_reader_reads_it(asked: Asked) -> Answer | None:
        read = follows(str(asked.situation.get("asked") or ""))
        if read is None:
            return None
        return Answer("what was asked for, as her entailment reader reads it",
                      {kind: 1.0 if read.get(kind) else 0.0 for kind in asked.options},
                      because="whether what was asked bears out that the person wants each kind")

    @answers("what was asked for, as her records reader reads it", kinds=(WHICH_KIND,), rests_on=(_RECORDS,))
    def _as_her_records_reader_reads_it(asked: Asked) -> Answer | None:
        if "app" not in asked.options or not keeps_things(str(asked.situation.get("asked") or "")):
            return None
        return Answer("what was asked for, as her records reader reads it", {"app": 1.0},
                      because="her records reader reads things the program is to keep")


_register()


async def which_kind(asked_for: str, *, options: tuple[str, ...] = KINDS) -> Heard:
    """What kind of program ``asked_for`` is, as her whole mind decides it among ``options``; ``chosen`` is None where it
    chose none."""
    heard = await ask_her_mind(Asked(
        kind=WHICH_KIND, options=options, key=asked_for, one_right=True, within_s=60.0, asks_her_sources=False,
        situation={"asked": asked_for}))
    logger.info("What kind of program %r is: %s", asked_for[:80],
                heard.chosen or f"kind remains open ({heard.why})")
    return heard


def designed_as(kind: str) -> type[Design]:
    """The shape of a design whose kind is already established."""
    if kind not in KINDS:
        raise ValueError("a design requires a known program kind")
    return _SHAPES.setdefault(kind, create_model(  # type: ignore[call-overload]
        "Design", __base__=Design, kind=(Literal[kind], Field(description=f'"{kind}", as was decided before it was designed'))))


_SHAPES: dict[str, Any] = {}
