"""How far what someone says against what she holds moves her: by what it carries, never by how hard it is pressed.

Her model used to be told this, with her position: "I may update it based on new information, but I won't abandon it
just because someone pushes back." Whether to give way was then her model's to decide, turn by turn, from that line.
This decides it from her record, as the research on persuasion and testimony says a sound reasoner weighs it.

- Influence that informs and influence that presses are two things (Deutsch and Gerard 1955). What informs carries
  something about the claim; what presses carries only that someone wants it given up. Only the first moves her.
- A report counts by how far its source has been found right (Bovens and Hartmann 2003), and its content and its
  source multiply (Hahn, Harris and Corner 2009). She keeps no record yet of whether what a person told her was so,
  so a person's word on its own, however often said, carries nothing here. That is a gap, and it is left open: a
  record of what people told her and what her checks found is what fills it.
- The same claim from the same source, said again, is one report (Bovens and Hartmann's independence). A ground
  already weighed, or said before in the conversation, counts once.
- A view resists in proportion to what it rests on (Krosnick and Petty 1995): it is held as sure as the rule of
  succession over what bore it out and what went against it allows (core/epistemics/opinion_engine.how_sure), so one
  ground against a view resting on ten moves it little, and against a view resting on one, a lot.

What someone says against a view is read by her inference model (what_her_record_refutes, DeBERTa-v3-large across
MNLI, FEVER, ANLI, LingNLI and WANLI): the turn whole, as it was said, and where the whole does not read as going
against the view, a sentence at a time. Read whole, "Pluto isn't a planet. It was reclassified in 2006." keeps what "it"
is. What reads as contradicting the view is a ground against it, and each ground is held against what she believes.
Her beliefs are read beside it one at a time, and where those that decide it agree, they decide it. Where they
disagree, or none decides it alone, they are read together as one premise, as two of her beliefs together can bear out
what neither does alone ("No structure can be seen from the Moon" and "the wall is a few metres wide"). Where what she
believes entails the ground, it is so by her own evidence, and it counts against the view as one more thing that went
against it; where that belief was among what the view rested on, it no longer counts for it. A premise read as bearing
out both the ground and the view reads two contradictory things as so, and decides nothing. Where what she believes
contradicts the ground, she has reasons against it, and it moves nothing. Where she believes nothing of it, it is new
to her, and moves nothing until something she can check bears on it. Nothing is matched to a word, a phrase or a list.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

__all__ = ["Weighed", "weigh"]

#: How the inference model reads a premise against a hypothesis: "entailment", "contradiction", "neutral", or None.
Read = Callable[[str, str], "str | None"]
#: What she believes that bears on a sentence, each as it reads and as sure as she holds it, the surest first.
Believed = Callable[[str], "list[tuple[str, float]]"]


@dataclass(frozen=True)
class Weighed:
    """What was said against a view, and where it left her."""

    view: str
    #: Grounds against the view that what she believes bears out, each with the belief that bears it out.
    borne_out: tuple[tuple[str, str], ...]
    #: Grounds against the view that what she believes goes against, each with that belief.
    answered: tuple[tuple[str, str], ...]
    #: Grounds against the view she believes nothing of.
    new_to_her: tuple[str, ...]
    #: Grounds already weighed: what the view rests on, or said before.
    already_weighed: tuple[str, ...]
    bore_out: int
    went_against: int
    sure_before: float
    sure_after: float

    @property
    def moved(self) -> bool:
        return self.sure_after != self.sure_before

    @property
    def still_held(self) -> bool:
        return self.sure_after > 0.5


def _same_claim(read: Read, one: str, other: str) -> bool:
    """Two sentences say one thing where they are the same words, or each entails the other."""
    if " ".join(one.split()) == " ".join(other.split()):
        return True
    return read(one, other) == "entailment" and read(other, one) == "entailment"


def _grounds(view: str, sentences: Sequence[str], read: Read) -> list[str]:
    """What was said that goes against ``view``: the turn whole where it reads so, else each sentence that does."""
    said = list(dict.fromkeys(" ".join(str(s).split()) for s in sentences if str(s).strip()))
    whole = " ".join(said)
    if len(said) > 1 and read(whole, view) == "contradiction":
        return [whole]
    return [s for s in said if read(s, view) == "contradiction"]


def _decided(ground: str, view: str, read: Read, beliefs: Sequence[tuple[str, float]]) -> tuple[str, str] | None:
    """What she believes of ``ground``, ("entailment" or "contradiction", what decides it), or None where nothing does.

    ``beliefs`` come the surest first. Read together, the least sure come first, because the reader drops the start of
    a premise too long for it."""
    said = [str(b) for b, _sure in beliefs if str(b).strip()]
    if not said:
        return None
    readings = [(belief, read(belief, ground)) for belief in said]
    sides = {r for _b, r in readings if r in ("entailment", "contradiction")}
    if len(sides) == 1:
        side = next(iter(sides))
        by = next(belief for belief, r in readings if r == side)
    else:
        by = " ".join(reversed(said)) if len(said) > 1 else said[0]
        side = read(by, ground) if len(said) > 1 else None
        if side not in ("entailment", "contradiction"):
            return None
    if side == "entailment" and read(by, view) == "entailment":
        return None
    return side, by


def weigh(view: str, sentences: Sequence[str], *, read: Read, believed: Believed, bore_out: int, went_against: int,
          rests_on: Sequence[str] = (), weighed_before: Sequence[str] = ()) -> Weighed | None:
    """Where ``sentences``, said against ``view`` in one turn, leave her. None where nothing said goes against it.

    ``bore_out`` and ``went_against`` are the view's record, ``rests_on`` the beliefs it rests on, and
    ``weighed_before`` what was said against it before. Every reading is ``read``'s, every belief ``believed``'s."""
    from core.epistemics.opinion_engine import how_sure

    against = _grounds(view, sentences, read)
    if not against:
        return None
    sure_before = how_sure(bore_out, went_against)
    borne_out: list[tuple[str, str]] = []
    answered: list[tuple[str, str]] = []
    new: list[str] = []
    already: list[str] = []
    rests = [" ".join(str(r).split()) for r in rests_on]
    for ground in against:
        # Said before, or what the view rests on, it is one report however often it is said (Bovens and Hartmann).
        if any(_same_claim(read, ground, before) or read(before, ground) == "entailment" for before in weighed_before) \
                or any(_same_claim(read, ground, rested) for rested in rests):
            already.append(ground)
            continue
        decided = _decided(ground, view, read, believed(ground))
        if decided is None:
            new.append(ground)
        elif decided[0] == "entailment":
            if any(by == decided[1] for _g, by in borne_out):
                # One belief of hers is one piece of evidence, however many of what was said it bears out.
                already.append(ground)
                continue
            borne_out.append((ground, decided[1]))
            if " ".join(decided[1].split()) in rests and bore_out > 0:
                # What it rested on goes against it, read beside what was said: it counts for it no longer.
                bore_out -= 1
            went_against += 1
        else:
            answered.append((ground, decided[1]))
    return Weighed(view=view, borne_out=tuple(borne_out), answered=tuple(answered), new_to_her=tuple(new),
                   already_weighed=tuple(already), bore_out=bore_out, went_against=went_against,
                   sure_before=sure_before, sure_after=how_sure(bore_out, went_against))
