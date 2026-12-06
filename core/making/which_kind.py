"""What kind of program is asked for (a game, an app, a site or a tool), as a decision asked of her whole mind
(core/cognition/a_decision_asked_of_her_mind.py), before it is designed.

Her model chose it: the kind was one field of the design it wrote. LIVE 28 November 2026 "a little app for keeping track of
the books I am reading" was designed as a command-line tool, twice. Bryan, 5 December 2026: "F25 on any model decision. I
prefer real systems engineering". So the kind is asked of her whole mind, and what answers is her own:

- her entailment reader, reading whether what was asked follows to each of a few sentences of what the person wants. A kind
  follows where the reader's likeliest reading of one of its sentences is that it follows. Where one kind follows, she
  says it is that kind; where none does, or more than one, she says nothing.
- her memory of this situation and of situations like it, which every decision has.

Where her mind chooses a kind, her model is asked for a design of that kind and of no other. Where it chooses none, the kind
her model writes stands. That is the gap still open, and it is said in her log each time.

Measured 6 December 2026, before anything was wired:
- her own 26 requests, whose kinds are those her model gave them but for the books app it made a tool: it chose a kind for 14,
  each right, the books app among them, and chose none for 12. Her model's kind was right for 25, and with her mind's kind
  where it chose one, 26.
- 32 requests written for it, run once with another reading and then with this one: it chose 21, and 20 were right. It
  read an app for keeping track of books lent as a site.
- 32 more written before this reading was tried on anything, and run once: it chose 15, and 14 were right. It read
  flashcards for learning Spanish as a game. Of the 8 that name no kind it chose 1, a site for a book club.
Her model's kind is not measured on either set written for it: that needs her model, and it cannot be loaded beside her.
Where it does no better: apps. Of the 6 apps of the last set it chose a kind for one, and that was wrong; a request to
keep a list of things is not read as wanting an app. What came of a kind is not told back to her mind: nothing
yet says whether the person wanted the kind that was made.
"""
from __future__ import annotations

import logging
from typing import Any, Literal, get_args

from pydantic import Field, create_model

from core.cognition.a_decision_asked_of_her_mind import Answer, Asked, Heard, answers, ask_her_mind
from core.making.design import Design

logger = logging.getLogger("Making.WhichKind")

__all__ = ["KINDS", "WHICH_KIND", "designed_as", "follows", "which_kind"]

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


def _register() -> None:
    @answers("what was asked for, as her entailment reader reads it", kinds=(WHICH_KIND,), rests_on=(_READER,))
    def _as_her_reader_reads_it(asked: Asked) -> Answer | None:
        read = follows(str(asked.situation.get("asked") or ""))
        if read is None:
            return None
        return Answer("what was asked for, as her entailment reader reads it",
                      {kind: 1.0 if read.get(kind) else -1.0 for kind in asked.options},
                      because="whether what was asked bears out that the person wants each kind")


_register()


async def which_kind(asked_for: str, *, options: tuple[str, ...] = KINDS) -> Heard:
    """What kind of program ``asked_for`` is, as her whole mind decides it among ``options``; ``chosen`` is None where it
    chose none."""
    heard = await ask_her_mind(Asked(
        kind=WHICH_KIND, options=options, key=asked_for, one_right=True, within_s=60.0, asks_her_sources=False,
        situation={"asked": asked_for}))
    logger.info("What kind of program %r is: %s", asked_for[:80],
                heard.chosen or f"none chosen ({heard.why}), so the kind her model writes stands")
    return heard


def designed_as(kind: str | None) -> type[Design]:
    """The shape her model writes a design in: of ``kind`` alone where her mind chose one, and of any kind where it chose none."""
    if kind is None:
        return Design
    return _SHAPES.setdefault(kind, create_model(  # type: ignore[call-overload]
        "Design", __base__=Design, kind=(Literal[kind], Field(description=f'"{kind}", as was decided before it was designed'))))


_SHAPES: dict[str, Any] = {}
