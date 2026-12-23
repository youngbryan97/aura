"""core/interiority/what_a_turn_did.py — what a person's turn did, written where the appraisal reads it.

Measured on 17 October: six messages ("Thank you, that was genuinely brilliant
work.", "You got it wrong again. This is useless.", "My dog died this
morning.", "I just got the job!!", "What time is it?", "No, it's 1049.") went
through the interior layer and came out with the same valence, +0.112, and
relevance 0.0. Over 9,334 recorded turns her valence stayed between 0.00 and
0.10. The appraisal is computed from the relational ledger (what the event
advances or blocks, who caused it, whether a standard was broken), and for a
person's turn nothing wrote those notes: the event's object was the message's
own first 64 characters, a new string every turn, and ``note_attribution`` and
``note_norm_judgement`` had no writer outside the tests.

This module is that writer. It reads a turn three ways, none of them a word
list and none of them a prompt:

* what the person expressed, from a classifier over her own embedding model
  trained on GoEmotions (Demszky et al. 2020: 58k Reddit comments, 27 emotions
  and neutral, labelled by people), with a held-out score in its report;
* whether it was addressed to her, from the second-person rate the text
  features already measure;
* whether it corrected her, from the learning-in-use path that already notices
  "No, it's 1049."

and writes, for the event:

* a correction: the object is her last answer, it is blocked (goal delta -1),
  and she caused it;
* praise or blame addressed to her, where that is more of the message than
  what the person feels about their own life: the object is her last answer, its
  goal delta is how good or bad the praise or blame is, and the cause is split between
  her (judgement of her work: disapproval, disappointment) and them (hostility:
  anger, annoyance, disgust), with hostility also a breach of how she is to be
  treated;
* anything else: the object is the person's wellbeing, its goal delta is the
  valence of what they expressed, the cause is circumstance, and their distress
  goes on the ``context`` channel the other-minds reader takes it from. What is
  good or bad for someone she is attached to is congruent or not with her care
  for them (Ortony, Clore and Collins 1988: happy-for, sorry-for); with no bond
  the relevance check finds no stake and nothing moves, which is correct.

The valence of an emotion follows the paper's own grouping into positive,
negative and ambiguous.
"""

from __future__ import annotations

import hashlib
import logging
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.interiority.event import InteriorEvent
from core.interiority.evidence import measured
from core.interiority.text_features import statistics
from core.language.what_is_said_of_you import said_of_you
from core.runtime.service_access import optional_service

logger = logging.getLogger("Aura.Interiority.TurnReading")

#: GoEmotions' labels in the dataset's own order (simplified configuration).
LABELS: tuple[str, ...] = (
    "admiration", "amusement", "anger", "annoyance", "approval", "caring", "confusion", "curiosity",
    "desire", "disappointment", "disapproval", "disgust", "embarrassment", "excitement", "fear",
    "gratitude", "grief", "joy", "love", "nervousness", "optimism", "pride", "realization", "relief",
    "remorse", "sadness", "surprise", "neutral",
)

#: Demszky et al. 2020, section 4 (sentiment grouping of the taxonomy).
POSITIVE = frozenset({"admiration", "amusement", "approval", "caring", "desire", "excitement", "gratitude",
                      "joy", "love", "optimism", "pride", "relief"})
NEGATIVE = frozenset({"anger", "annoyance", "disappointment", "disapproval", "disgust", "embarrassment",
                      "fear", "grief", "nervousness", "remorse", "sadness"})

#: Of the negative feelings, those that are hostility toward the one addressed, and those that are a
#: judgement of what that one did. The split decides whether blame lands on her or on them.
HOSTILE = frozenset({"anger", "annoyance", "disgust"})
JUDGING = frozenset({"disapproval", "disappointment"})
#: What is distress in the one speaking: what happened to them, not what they think of her.
DISTRESS = frozenset({"sadness", "grief", "fear", "nervousness", "remorse", "embarrassment", "disappointment"})

#: What is warmth toward somebody, of the feelings a person can express to them.
WARM = frozenset({"admiration", "caring", "gratitude", "love"})

#: Feelings about somebody and what they did, good and bad. The rest are about what has happened in the speaker's own life
#: (Ortony, Clore and Collins 1988 part reactions to agents from reactions to events).
AIMED_WELL = WARM | {"approval"}
AIMED_ILL = HOSTILE | JUDGING

#: Where a reader trained on this machine lives, under her data directory.
HEAD_RELATIVE = "interiority/turn_reader_head.npz"
#: The reader that comes with her, trained 18 October 2026 by tools/train_turn_reader.py. It used to be only in
#: the state folder of the machine it was trained on, so a copy of her with its own state read nothing anybody
#: said: every campaign and every practice copy ran without it.
SHIPPED_HEAD = Path(__file__).parent / "assets" / "turn_reader_v1" / "turn_reader_head.npz"
SHIPPED_SHA256 = "05d180dee6fe1d820e70b4e0e4a76a8ee1875021d7eb44ccca7448cd3d040cb6"
#: The embedding instruction the reader was trained under (core/memory/embedding_model.py).
TASK = "feeling_in_a_message"
#: What a message to her is about, in the ledger: the answer she last gave.
HER_LAST_ANSWER = "her_last_answer"


@dataclass(frozen=True)
class TurnReading:
    """What a turn expressed and whom it was for, with how sure the reading is."""

    feelings: Mapping[str, float] = field(default_factory=dict)
    corrected_her: bool = False
    addressed_to_her: bool = False
    confidence: float = 0.0
    #: The feelings it says she has, read as she would say them: for "you seem tired", those of "I seem tired".
    claimed_of_her: Mapping[str, float] = field(default_factory=dict)

    @property
    def read(self) -> bool:
        return bool(self.feelings)

    def _mass(self, labels: frozenset[str]) -> float:
        return sum(p for name, p in self.feelings.items() if name in labels)

    def _own_mass(self, labels: frozenset[str]) -> float:
        """How much of these feelings is the speaker's own: what the message expresses, less what it says she feels.

        Until 22 December 2026 "you have just become very sad" was news that the
        speaker was sad. Of 55 held-out comments about the writer's own state,
        turned round to be about the reader, 46 were taken for the speaker's by
        more than a quarter. What is felt about her is left whole, since
        "you're useless" is a feeling of the speaker's.
        """
        return sum(max(0.0, p - self.claimed_of_her.get(name, 0.0)) for name, p in self.feelings.items() if name in labels)

    @property
    def valence(self) -> float | None:
        """How good or bad what was expressed is, from -1 to 1; None when nothing was read.

        The difference of the two masses, so a message that expresses little
        counts for little. Until 22 December 2026 it was their share, which
        divides by how little there was: "What time is it?" read +0.49. On the
        dataset's held-out messages that people called neutral, 59% counted for
        more than a half as a share and 16% do as a difference, and which way
        a message leans is told as well either way (0.957 against 0.963).
        """
        if not self.feelings:
            return None
        about_her = self._mass(AIMED_WELL) - self._mass(AIMED_ILL)
        of_theirs = self._own_mass(POSITIVE - AIMED_WELL) - self._own_mass(NEGATIVE - AIMED_ILL)
        return max(-1.0, min(1.0, about_her + of_theirs))

    @property
    def warmth(self) -> float:
        """How much warmth toward somebody was expressed, from 0 to 1."""
        return min(1.0, self._mass(WARM))

    @property
    def hostility(self) -> float:
        """How much hostility was expressed, from 0 to 1."""
        return min(1.0, self._mass(HOSTILE))

    @property
    def hostile_share(self) -> float:
        hostile, judging = self._mass(HOSTILE), self._mass(JUDGING)
        return 0.0 if hostile + judging <= 0.0 else hostile / (hostile + judging)

    @property
    def aimed(self) -> float:
        """How good or bad what was felt about the one spoken to is, from -1 to 1."""
        return max(-1.0, min(1.0, self._mass(AIMED_WELL) - self._mass(AIMED_ILL)))

    @property
    def their_own(self) -> float:
        """How good or bad what was felt about the speaker's own life is, from -1 to 1."""
        return max(-1.0, min(1.0, self._own_mass(POSITIVE - AIMED_WELL) - self._own_mass(NEGATIVE - AIMED_ILL)))

    @property
    def is_about_her(self) -> bool:
        """Whether it was said to her and is more about her than about the one saying it.

        "You" in a message was enough until 22 December 2026, so "I'm so scared
        about tomorrow. What would you do?" was 0.8 of blame for her last answer.
        On held-out comments that speak to somebody, labelled by people: of 168
        that held only the speaker's own feeling, all went to the one spoken to
        and 55 do now; of 300 that held only a feeling about that one, 260 still do.
        """
        return self.addressed_to_her and self.aimed != 0.0 and abs(self.aimed) >= abs(self.their_own)

    @property
    def distress(self) -> float:
        return min(1.0, self._own_mass(DISTRESS))


def claims_about_her(text: str) -> tuple[str, ...]:
    """What a message says she is like, each as she would say it herself; empty when it says nothing about her.

    "You sounded upset" is read as "I sounded upset", the form her reader of
    feelings was taught on. Until 22 December 2026 this was a pattern of eight
    verbs. It took "if you are tired we can stop" for a claim, and "you have
    just become very sad" for none.
    """
    return tuple(one.as_theirs for one in said_of_you(str(text or "")))


def claim_about_her(text: str, valence_of: Callable[[str], float | None]) -> float | None:
    """The valence of what somebody just said she is feeling, or None.

    None covers three different things and they are all the same answer here:
    nobody said anything about her, the claim could not be read, or nothing
    read it. ``valence_of`` reads the claim on its own, so the tone of the
    rest of the message does not become the claim.
    """
    for said in claims_about_her(text):
        value = valence_of(said)
        if value is not None:
            return max(-1.0, min(1.0, float(value)))
    return None


class TurnReader:
    """A linear multi-label head over her embedding of a message, as trained by tools/train_turn_reader.py."""

    def __init__(self, weights: Any, bias: Any, labels: tuple[str, ...], *, embedding_model: str,
                 report: Mapping[str, Any] | None = None) -> None:
        import numpy as np

        self.weights = np.asarray(weights, dtype=np.float32)
        self.bias = np.asarray(bias, dtype=np.float32)
        self.labels = tuple(labels)
        self.embedding_model = embedding_model
        self.report = dict(report or {})
        if self.weights.ndim != 2 or self.weights.shape[0] != len(self.labels) \
                or self.bias.shape != (len(self.labels),):
            raise ValueError("turn reader head does not match its labels")

    def feelings(self, vector: Any) -> dict[str, float]:
        import numpy as np

        v = np.asarray(vector, dtype=np.float32).ravel()
        norm = float(np.linalg.norm(v))
        if norm == 0.0 or v.shape[0] != self.weights.shape[1]:
            return {}
        logits = self.weights @ (v / norm) + self.bias
        return {name: 1.0 / (1.0 + math.exp(-float(z))) for name, z in zip(self.labels, logits, strict=True)}

    def save(self, path: Path) -> Path:
        import io
        import json

        import numpy as np

        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        with io.BytesIO() as buffer:
            np.savez(buffer, weights=self.weights, bias=self.bias, labels=np.array(self.labels),
                     embedding_model=np.array(self.embedding_model), report=np.array(json.dumps(self.report)))
            payload = buffer.getvalue()
        target = path if str(path).endswith(".npz") else Path(str(path) + ".npz")
        with local_internal_governed_scope("turn_reader.save"):
            get_file_write_gateway().write_bytes(target, payload, source="turn_reader.save")
        return path

    @classmethod
    def load(cls, path: Path) -> TurnReader | None:
        import json

        import numpy as np

        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as data:
            return cls(data["weights"], data["bias"], tuple(str(x) for x in data["labels"]),
                       embedding_model=str(data["embedding_model"]),
                       report=json.loads(str(data["report"])))


def head_path() -> Path:
    """Where her reader lives: beside the interior ledger, under her state root."""
    from core.runtime.state_ownership import state_root

    return state_root() / "data" / HEAD_RELATIVE


def her_turn_reader() -> TurnReader | None:
    """The reader trained on this machine, else the one that comes with her; None when neither opens."""
    own = head_path()
    path = own if own.exists() else SHIPPED_HEAD
    try:
        return _reader_at(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError, KeyError) as exc:
        logger.debug("no turn reader: %s", exc)
        return None


@lru_cache(maxsize=2)
def _reader_at(path: str, _written: int) -> TurnReader | None:
    """The reader in this file, read once for as long as the file is the same one."""
    if Path(path) == SHIPPED_HEAD and hashlib.sha256(SHIPPED_HEAD.read_bytes()).hexdigest() != SHIPPED_SHA256:
        raise ValueError("the turn reader that came with her is not the one that was measured")
    return TurnReader.load(Path(path))


def read_turn(message: str, *, reader: TurnReader | None, embed: Callable[[str], Any] | None,
              corrected_her: bool = False) -> TurnReading:
    """What ``message`` expressed and whether it was addressed to her or corrected her."""
    # Addressed to her when it speaks to someone: in a conversation with her, that someone is her.
    addressed = statistics(message).second_person_rate > 0.0
    feelings: dict[str, float] = {}
    claimed: dict[str, float] = {}
    if reader is not None and embed is not None and message.strip():
        vector = embed(message)
        if vector is not None:
            feelings = reader.feelings(vector)
        for said in said_of_you(message) if addressed and feelings else ():
            vector = embed(said.as_theirs)
            for name, how_much in (reader.feelings(vector) if vector is not None else {}).items():
                claimed[name] = max(claimed.get(name, 0.0), how_much)
    # How sure the reading is: the classifier's own strongest probability; a correction is a fact.
    confidence = max(feelings.values()) if feelings else (1.0 if corrected_her else 0.0)
    return TurnReading(feelings=feelings, corrected_her=corrected_her, addressed_to_her=addressed,
                       confidence=confidence, claimed_of_her=claimed)


def note_what_it_did(ledger: Any, event: InteriorEvent, reading: TurnReading, *, person: str) -> InteriorEvent:
    """Write what the turn did into the ledger's notes and return the event pointed at it.

    ``ledger`` is the relational ledger (``get_interiority().ledger``); the notes go
    on ``ledger.notes``. Nothing is written when nothing was read.
    """
    notes = ledger.notes
    observations = dict(event.observations)
    if reading.corrected_her:
        pointed = replace(event, object=HER_LAST_ANSWER)
        notes.note_goal_delta(HER_LAST_ANSWER, -1.0)
        notes.note_attribution(pointed.event_id, own=1.0, other=0.0, circumstance=0.0)
        return pointed
    valence = reading.valence
    if valence is None:
        return event
    if reading.is_about_her:
        valence = reading.aimed
        pointed = replace(event, object=HER_LAST_ANSWER)
        notes.note_goal_delta(HER_LAST_ANSWER, valence)
        if valence < 0.0:
            other = reading.hostile_share
            notes.note_attribution(pointed.event_id, own=1.0 - other, other=other, circumstance=0.0)
            if other > 0.0:
                notes.note_norm_judgement(pointed.event_id, fit=-other, endorsement=reading.confidence)
        else:
            notes.note_attribution(pointed.event_id, own=1.0, other=0.0, circumstance=0.0)
        return pointed
    if reading.addressed_to_her:
        valence = reading.their_own
    wellbeing = f"{person or 'them'}:wellbeing"
    notes.note_goal_delta(wellbeing, valence)
    if reading.distress > 0.0:
        observations["context"] = measured(reading.distress, source="turn_reader:distress",
                                           confidence=reading.confidence)
    pointed = replace(event, object=wellbeing, observations=observations)
    notes.note_attribution(pointed.event_id, own=0.0, other=0.0, circumstance=1.0)
    return pointed


def note_who_they_are_to_her(ledger: Any, event: InteriorEvent, reading: TurnReading, *, person: str) -> None:
    """Write a message into the record of what its sender is to her, by the warmth and hostility it showed her.

    Her stakes read that record as a bond (core/interiority/stakes.py), so this
    is how news about somebody comes to matter more than news about anybody.
    """
    attachments = getattr(optional_service("phenomenal_engine", default=None), "attachments", None)
    if attachments is None or not person or not reading.read:
        return
    to_her = float(reading.addressed_to_her)
    attachments.heard(
        person, evidence_id=event.event_id, warmth=to_her * reading.warmth, hostility=to_her * reading.hostility,
        care=ledger.notes.care(person),
    )


__all__ = ["DISTRESS", "HEAD_RELATIVE", "HER_LAST_ANSWER", "head_path", "HOSTILE", "JUDGING", "LABELS", "NEGATIVE", "POSITIVE", "SHIPPED_HEAD",
           "TASK", "TurnReader", "TurnReading", "WARM", "claim_about_her", "claims_about_her", "her_turn_reader", "note_what_it_did",
           "note_who_they_are_to_her", "read_turn"]
