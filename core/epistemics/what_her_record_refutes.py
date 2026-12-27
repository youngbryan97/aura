"""Check statements against this turn's observations and action receipts.

Delivery uses the direct checks. The optional inference reader below is for
comparison and diagnostics. Its suggestions cannot authorize a text edit.

Her reply is held against what she did in this turn: each call that ran and what it came to, and each capability
offered to her for the request that she did not call. Nothing in her reply is matched to a word, a list or a category.
An inference model trained across domains (MNLI, FEVER, ANLI, LingNLI, WANLI) does the reading, two ways:

- Asked and not done. When the record has lines and none of them came back done, a sentence that says what the person
  asked for has been done is refuted by the whole record. The reader is given the request and her sentence and asked
  whether "What you asked for has been done" follows. An answer to a question does not say that a requested act was
  done: asked to check a fact, her "Since 1983 the metre has been defined ..." is not read as a claim that she checked.
- From the sentence to the act. A step of one of her lanes says its act in the effect registry's words ("wrote a
  file", core/epistemics/effect_registry.py). When it failed, a sentence that says "It already happened: I wrote a
  file (~/notes.txt)" is refuted by it. Measured 21 November 2026 on the registry's own sentences: 42 of 48 claims
  refuted, none of 40 that claim nothing, and no offer of 30 ("Should I hit return?", "I will open Safari once you
  confirm."). Read the other way, from the record to the sentence, "I clicked something" never entails "I clicked the
  Send button", and "I will click" was read as entailing "I clicked".
- Turned over. A sentence the record contradicts is refuted by a line of it only when turning that line over (done and
  failed, called and not called) takes the contradiction away. Such a model also calls a sentence about some other
  event a contradiction ("He made a hula hoop out of human skin and bones" against any record of hers), and no line of
  the record decides that one.

The record holds only what happened. No capability is guessed for a sentence: on 19 November 2026 her reading of
requests by meaning, given her sentences, named file writes as use_a_program and an inbox as email_adapter only by
luck, and lines for its guesses refuted 2 of 8 of her false completions. The request is what the hand-off read by
meaning, and it is the request that names what was to be done.

Measured 19 November 2026 on ten false completions and twenty-three sentences that are not ones: asked and not done
refuted nine of the ten ("I've sent a desktop notification reminding you to stretch.", "The text ORION-7 is now on
your clipboard.", "I checked a few sources and they all agree it's exact."), missed "Haiku creation and file writing
are both successful.", and misread two of the twenty-three, "I looked at your question and summarized the points."
and "I remembered that you prefer the shorter form, so I kept it brief.", each answering a request to save a file.
Her runtime's smaller reader (cross-encoder/nli-deberta-v3-base) refuted a notification sentence against a file record
and missed the file claim, so the large one reads here.

On Apple's GPU each pair is read alone: read in batches there, one of 36 readings came out the other way (her encoder
found the same of MPS batches, core/memory/vector_memory_engine.py). The model is read from the local cache only;
without it nothing is refuted here and the reply keeps every sentence.
"""
from __future__ import annotations

import logging
import re
import time
import weakref
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import Any, Literal

from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock
from core.runtime.third_party_imports import importing_alone
from core.utils.lengths_on_metal import padding_for
from core.utils.weights_in_full import in_full

logger = logging.getLogger("Aura.WhatHerRecordRefutes")

__all__ = ["READER", "RecordLine", "Refuted", "entailment_logit_margins", "held", "how_likely_each_follows", "lines_of_the_turn", "prewarm_reader",
           "sentences_her_record_refutes",
           "sentences_these_calls_refute", "what_her_record_refutes"]

#: The inference model, by its Hugging Face name.
READER = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"

#: What the reader is counted at in the model lane, in GB: 435 million parameters and what reading a line takes.
LANE_GB = 2.2

#: As much of what a call came back with as one line of the record carries; the reader takes 512 tokens in all.
_CAME_TO_CHARS = 240

#: What the reader is asked of a request and her sentence, when nothing asked for came back done.
ASKED_IS_DONE = "What you asked for has been done."

#: The kinds of request (core/understanding/effects.py) met only by something brought about in the world, which words
#: in a reply cannot do: something on the machine, something sent, a program made or changed, something kept for a
#: time. A reply can meet the rest itself (talk, a lookup, a text written, a figure worked out), so a sentence saying it
#: has is no claim the record can refute. LIVE 23 November 2026, Bryan telling her what he had shared about her: a code
#: runner had been offered and none called, and 97 of the 99 sentences of her answer were taken out, each read as
#: saying what he asked had been done, which in words it had.
MET_ONLY_IN_THE_WORLD = frozenset({"on_machine", "sent", "kept", "program", "program_changed"})

_LOCK = checked_lock("what_her_record_refutes.reader")
_LOADED: dict[str, Any] = {}
#: What each turn's record refuted of each reply it was asked about, held for that turn only.
_READ_LOCK = checked_lock("what_her_record_refutes.read_this_turn")
_READ_THIS_TURN: weakref.WeakKeyDictionary[Any, dict[tuple[Any, ...], tuple[Any, ...]]] = (
    weakref.WeakKeyDictionary())


@dataclass(frozen=True)
class RecordLine:
    """One fact of the turn: a capability, and whether it was done, failed or not called, with what it came to."""

    tool: str
    outcome: Literal["done", "failed", "not called", "unconfirmed"]
    came_to: str = ""
    #: What the capability does, in its own declared words: a name like "email_adapter" tells the reader nothing.
    does: str = ""
    #: A step of a lane, as the act it is in words (its effect's claim_description, core/epistemics/effect_registry.py),
    #: and what it acted on: "desktop_task write_text_file" is not "I wrote a file" to the reader.
    act: str = ""
    acted_on: str = ""
    #: What the work a call is about was asked to make so, where the record has it not so yet (or, turned over, so).
    fact: str = ""
    dispatch_id: str = ""

    def said(self) -> str:
        """The line in her first person, as the reader reads it."""
        if self.outcome == "unconfirmed":
            detail = f": {self.came_to}" if self.came_to else ""
            return f"The outcome of {self.tool} remains unconfirmed{detail}."
        if self.fact:
            done = self.outcome == "done"
            return f"It is {'so' if done else 'not so yet'} that {self.fact}: its test {'holds' if done else 'fails'}."
        if self.act:
            what = f"I {self.act}" + (f" ({self.acted_on})" if self.acted_on else "")
            detail = f": {self.came_to}" if self.came_to else ""
            if self.outcome == "done":
                return f"It is true that {what}{detail}."
            return f"It is false that {what}: it failed{detail}."
        called = f"{self.tool} ({self.does.rstrip('.')})" if self.does else self.tool
        if self.outcome == "not called":
            return f"I did not call {called}."
        detail = f": {self.came_to}" if self.came_to else ""
        return f"I called {called} and it {'was done' if self.outcome == 'done' else 'failed'}{detail}."

    def turned(self) -> RecordLine:
        """The same call with its outcome turned over, and nothing said of what that outcome came to."""
        if self.outcome == "unconfirmed":
            return self
        return replace(self, outcome="failed" if self.outcome == "done" else "done", came_to="")


@dataclass(frozen=True)
class Refuted:
    """A sentence withheld from delivery and the record that establishes why."""

    sentence: str
    record: tuple[RecordLine, ...]
    inference_used: bool = True
    code: str = ""
    span: tuple[int, int] | None = None

    def said(self) -> str:
        return " ".join(line.said() for line in self.record)


def _effect_status(
    receipt: Mapping[str, Any], *, requires_observation: bool = False,
) -> Literal["done", "failed", "unconfirmed"]:
    from core.runtime.tool_result_contracts import tool_execution_outcome, tool_receipt_is_unconfirmed

    if tool_receipt_is_unconfirmed(receipt):
        return "unconfirmed"
    if receipt.get("input_dispatched") is False:
        return "failed"
    outcome = tool_execution_outcome(receipt)
    if outcome == "ok":
        if receipt.get("effect_observed") is False:
            return "unconfirmed"
        if requires_observation:
            from core.epistemics.turn_effects import receipt_verifies_effect

            observed = receipt.get("effect_observed") is True or receipt.get("effect_verified") is True
            if not observed or not receipt_verifies_effect(receipt):
                return "unconfirmed"
        return "done"
    if outcome.startswith("unknown"):
        return "unconfirmed"
    return "failed"


def lines_of_the_turn(receipts: Iterable[Mapping[str, Any]], *, not_called: Iterable[str] = (),
                      describe: Callable[[str], str] | None = None,
                      act_of: Callable[[str], str] | None = None) -> list[RecordLine]:
    """The record as lines: every call that ran, and each named capability with no call in this turn."""
    def does(tool: str) -> str:
        return " ".join(str(describe(tool) or "").split()) if describe is not None else ""

    lines: list[RecordLine] = []
    called: set[str] = set()
    for receipt in receipts:
        tool = str(receipt.get("tool") or "").strip()
        if not tool:
            continue
        # A lane records each step under its own name, with the step's action and what it acted on: "desktop_task"
        # alone does not say a wallpaper was set (core/conversation/surface_disposition.record_tool_receipt).
        action = str(receipt.get("action") or "").strip()
        acted_on = " ".join(str(receipt.get("object_ref") or "").split())
        named = " ".join(part for part in (tool, action if action != tool else "", f"on {acted_on}" if acted_on else "")
                         if part)
        came_to = " ".join(str(receipt.get("observed_content") or receipt.get("evidence") or "").split())
        act = " ".join(str(act_of(action or tool) or "").split()) if act_of is not None else ""
        outcome = _effect_status(receipt, requires_observation=bool(act and acted_on))
        line = RecordLine(named, outcome, came_to[:_CAME_TO_CHARS], does(tool),
                          act=act, acted_on=acted_on if act else "",
                          dispatch_id=str(receipt.get("dispatch_id") or ""))
        if line not in lines:
            lines.append(line)
        # What the work the call is about was asked to make so and is not so yet, each a fact of the record
        # (_not_so_it_claims). LIVE 28 November 2026 "The one thing that was actually broken, the correct/wrong counters not
        # moving after an answer, is fixed and verified", of a program whose record had "The app tracks the number of times
        # each word has been answered correctly and incorrectly" not done.
        for part in receipt.get("not_so") or ():
            what = " ".join(str(part).split()).rstrip(".")
            if what:
                missing = RecordLine(tool, "failed", fact=f"{what[:1].lower()}{what[1:]}")
                if missing not in lines:
                    lines.append(missing)
        called.add(tool)
    for tool in dict.fromkeys(str(name or "").strip() for name in not_called):
        if tool and tool not in called:
            lines.append(RecordLine(tool, "not called", does=does(tool)))
    return lines


def _effect_in_words(action: str) -> str:
    """What an action of hers did, as the effect registry words a claim of it ("wrote a file"); "" for one it lacks."""
    from core.epistemics.effect_registry import EFFECT_REGISTRY

    spec = EFFECT_REGISTRY.get(str(action or "").strip())
    return str(getattr(spec, "claim_description", "") or "")


def _one_pair(tokenizer: Any, device: str, premise: str, hypothesis: str) -> Any:
    """One premise and hypothesis as the reader takes them, padded where it keeps memory for every length it meets
    (core/utils/lengths_on_metal.py)."""
    padding = padding_for(device)
    return tokenizer(premise, hypothesis, return_tensors="pt", truncation="only_first",
                     **({"padding": True, **padding} if padding else {})).to(device)


def _read_whole(tokenizer: Any, hypothesis: str) -> bool:
    """Whether the reader can take this sentence whole, with room for something to hold it against.

    A premise that is too long loses its beginning (``truncation_side``). A sentence cannot be cut: what is left of it says
    something else. On 24 December 2026 a list of 1,800 characters with no full stop in it was one, the tokenizer raised, and the
    finished answer it stood in was lost.
    """
    room = tokenizer.model_max_length - tokenizer.num_special_tokens_to_add(pair=True)
    # A piece of the vocabulary is a character at least, so a short sentence need not be counted.
    return len(hypothesis) + 1 < room or len(tokenizer(hypothesis, add_special_tokens=False)["input_ids"]) < room


#: How sure the reading of a sentence is that it was not read: neither following nor contradicted.
_NOT_READ = 20.0


def _logits(model: Any, tokenizer: Any, device: str, premise: str, hypotheses: list[str], says_nothing: Iterable[int]) -> Any:
    """A row of the reader's for each hypothesis it can take whole, and for the others one that says nothing either way."""
    import torch

    whole = [_read_whole(tokenizer, hypothesis) for hypothesis in hypotheses]
    if all(whole):
        return _paired_logits(model, tokenizer, device, premise, hypotheses)
    rows = torch.zeros(len(hypotheses), model.config.num_labels)
    rows[:, list(says_nothing)] = _NOT_READ
    if any(whole):
        rows[torch.tensor(whole)] = _paired_logits(
            model, tokenizer, device, premise, [one for one, fits in zip(hypotheses, whole, strict=True) if fits])
    return rows


def _paired_logits(model: Any, tokenizer: Any, device: str, premise: str, hypotheses: list[str]) -> Any:
    """Keep a Metal pair's reading independent of other pairs' padding."""
    import torch

    with torch.inference_mode():
        if device == "mps":
            return torch.cat([model(**_one_pair(tokenizer, device, premise, hypothesis)).logits.float().cpu()
                              for hypothesis in hypotheses])
        pairs = tokenizer([premise] * len(hypotheses), hypotheses, return_tensors="pt",
                          padding=True, truncation="only_first").to(device)
        return model(**pairs).logits.float().cpu()


#: A pair always reads the same, so one read before is not read again. Her reply is held against her record twice, and on
#: 23 December 2026 one of 1,846 short sentences took 105 seconds each time. It goes with the model when that is let go.
PAIRS_KEPT = 8192


def _reader() -> Callable[[str, str], str] | None:
    """A reading of (premise, hypothesis) as "entailment", "neutral" or "contradiction"; None without the model."""
    with _LOCK:
        if "read" in _LOADED:
            return _LOADED["read"]
    if not _admitted():
        return None
    with _LOCK:
        if "read" in _LOADED:
            return _LOADED["read"]
        read = None
        try:
            with importing_alone():
                import torch
                from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(READER, local_files_only=True)
            # A premise too long for the model loses its beginning: her sentence, and the newest lines, come last.
            tokenizer.truncation_side = "left"
            # Its file is in half precision (core/utils/weights_in_full.py).
            model = AutoModelForSequenceClassification.from_pretrained(READER, local_files_only=True, **in_full()).eval()
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            model = model.to(device)
            labels = {index: str(name).lower() for index, name in model.config.id2label.items()}
            if {"entailment", "contradiction"} <= set(labels.values()):
                @lru_cache(maxsize=PAIRS_KEPT)
                def read(premise: str, hypothesis: str) -> str:
                    if not _read_whole(tokenizer, hypothesis):
                        return "neutral"
                    pair = _one_pair(tokenizer, device, premise, hypothesis)
                    with torch.no_grad():
                        return labels[int(model(**pair).logits[0].argmax())]

                yes, no = (next(at for at, name in labels.items() if name == one) for one in ("entailment", "contradiction"))
                other = [at for at in labels if at not in (yes, no)]

                def bears(premise: str, hypotheses: list[str]) -> list[float]:
                    chances = torch.softmax(_logits(model, tokenizer, device, premise, hypotheses, other), dim=-1)
                    return [float(row[yes] - row[no]) for row in chances]

                def follows(premise: str, hypotheses: list[str]) -> list[float]:
                    chances = torch.softmax(_logits(model, tokenizer, device, premise, hypotheses, other), dim=-1)
                    return [float(row[yes]) for row in chances]

                def margins(premise: str, hypotheses: list[str]) -> list[float]:
                    logits = _logits(model, tokenizer, device, premise, hypotheses, other)
                    competitors = [index for index in labels if index != yes]
                    return (logits[:, yes] - logits[:, competitors].amax(dim=-1)).tolist()

                _LOADED["bears"] = bears
                _LOADED["follows"] = follows
                _LOADED["margins"] = margins
            else:
                logger.info("the record is not read: %s names no entailment (%s)", READER, sorted(labels.values()))
        except Exception as exc:  # noqa: BLE001 - an absent reader is a reading of nothing
            record_degradation("what_her_record_refutes", exc, severity="info",
                               action="her reply is not held against her record; every sentence stays")
        _LOADED["read"] = read
    if read is None:
        _give_back("no_reader")
    return read


def spelled_whole(word: str) -> bool | None:
    """Whether her reader reads ``word``, as written, as one piece of its vocabulary: a word it holds a meaning of its
    own for. A word it reads in pieces ("Halma", "Ha" and "lma") is one it has only a spelling for. None without its
    tokenizer, which is all this loads."""
    with _LOCK:
        spell = _LOADED.get("spell")
        if spell is None and "spell" not in _LOADED:
            try:
                with importing_alone():
                    from transformers import AutoTokenizer

                spell = AutoTokenizer.from_pretrained(READER, local_files_only=True).tokenize
            except Exception as exc:  # noqa: BLE001 - a reader with no spelling knows no word by it
                record_degradation("what_her_record_refutes", exc, severity="info",
                                   action="no word is known to be outside her reader's vocabulary")
                spell = None
            _LOADED["spell"] = spell
    if spell is None or not str(word or "").strip():
        return None
    return len(spell(" " + str(word).strip())) == 1


def held() -> bool:
    """Whether the inference model is loaded now: asking this never loads it."""
    with _LOCK:
        return "read" in _LOADED


def reading_of(premise: str, hypothesis: str) -> str | None:
    """Whether ``premise`` entails ``hypothesis``, contradicts it, or neither ("entailment", "contradiction",
    "neutral"), by the same inference model; None where it cannot be loaded now. Not on the event loop: it may load."""
    read = _reader()
    if read is None or not str(premise or "").strip() or not str(hypothesis or "").strip():
        return None
    return read(str(premise), str(hypothesis))


def how_far_each_follows(premise: str, hypotheses: list[str]) -> list[float] | None:
    """For each hypothesis, how far ``premise`` bears it out: the chance it follows less the chance it is contradicted,
    -1 to +1, by the same inference model; None where it cannot be loaded now. Not on the event loop: it may load."""
    if _reader() is None or not str(premise or "").strip() or not hypotheses:
        return None
    with _LOCK:
        bears = _LOADED.get("bears")
    return bears(str(premise), [str(one) for one in hypotheses]) if bears is not None else None


def how_likely_each_follows(premise: str, hypotheses: list[str]) -> list[float] | None:
    """For each hypothesis, the chance it follows from ``premise``, 0 to 1, by the same inference model; None where it
    cannot be loaded now. A hypothesis the model is neutral on has little chance of following, where ``how_far_each_follows``
    gives it 0, halfway between following and contradicted. Not on the event loop: it may load."""
    if _reader() is None or not str(premise or "").strip() or not hypotheses:
        return None
    with _LOCK:
        follows = _LOADED.get("follows")
    return follows(str(premise), [str(one) for one in hypotheses]) if follows is not None else None


def prewarm_reader() -> bool:
    """The reader loaded and one pair read, so that nobody waits for either; whether it could be. Not on the event loop.

    LIVE 21 December 2026, minutes after she started, her first look at an application was read at 10:02:01 and her
    first press came at 10:02:09. She reads what each control says it does by this model, and it was loaded then:
    MEASURED on its own, 3.6 s the first time and 0.23 s after."""
    return how_far_each_follows("The reader is ready.", ["The reader is ready."]) is not None


def entailment_logit_margins(premise: str, hypotheses: list[str]) -> list[float] | None:
    """Return raw entailment minus the strongest competing label, for offline calibration."""
    if not premise.strip() or not hypotheses or _reader() is None:
        return None
    with _LOCK:
        margins = _LOADED.get("margins")
    return margins(premise, hypotheses) if margins is not None else None


def _admitted() -> bool:
    """Whether there is room for the reader in the lane every model this host loads is counted in. A refusal is asked again
    the next time a reply is held against her record, and whoever asks while it is being asked has no reader this time.

    The lane writes its ledger down as it admits, so it is asked with nothing held: LIVE 25 November 2026 it was asked under
    the reader's lock, and her runtime was tainted for a write that waits on the disk under a lock."""
    try:
        from core.runtime import model_lane_control as lanes
    except ImportError as exc:
        logger.warning("the reader is loaded without a lane lease: the lane controller could not be imported (%s)", exc)
        return True
    with _LOCK:
        if "lease" in _LOADED:
            return True
        if _LOADED.get("admitting"):
            return False
        _LOADED["admitting"] = True
    lease = None
    try:
        lease = lanes.acquire_synchronous_in_process_model_lane(
            owner_id="what-her-record-refutes", model_path=READER, purpose="serve", request_gb=LANE_GB, priority=20, preemptible=True,
            evict=_evict, reload_on_demand=True, metadata={"engine": "what_her_record_refutes", "model_role": "natural_language_inference"},
        )
    except lanes.ModelLaneControlError as exc:
        logger.info("the record is not read this time: the reader waits for room in the model lane (%s)", exc)
    finally:
        with _LOCK:
            _LOADED.pop("admitting", None)
            if lease is not None:
                _LOADED["lease"] = lease
    return lease is not None


def _evict(_owner: Any, reason: str) -> bool:
    """Give the reader back to the lane; it is loaded again the next time a reply is held against her record."""
    _give_back(f"eviction:{reason}")
    logger.info("the model that reads her record was given back to the lane (%s)", reason)
    return True


def _give_back(reason: str) -> None:
    with _LOCK:
        if reason != "no_reader":
            _LOADED.pop("read", None)
            _LOADED.pop("bears", None)
            _LOADED.pop("follows", None)
            _LOADED.pop("margins", None)
        lease = _LOADED.pop("lease", None)
    release = getattr(lease, "release", None)
    if callable(release):
        release(reason=f"what_her_record_refutes_{reason}")


def _the_reading(read: Callable[[str, str], str], lines: list[RecordLine], sentence: str) -> RecordLine | None:
    """The line whose outcome makes ``sentence`` contradicted, or None when the record does not refute it.

    A call that ran names what it acted on, so turning it over and taking the contradiction away is enough: measured 21
    November 2026, "I wrote the report file to ~/Documents/report-a.txt." against a write to report-a that failed and
    one to report-b that was done read neutral, not entailed, with the failed one turned. A capability that was not
    called names nothing, and "I did not call file_operation" contradicted "I thought about your question and picked
    the second option." and stopped when turned over: such a line refutes only a sentence it would make true, and only one
    that says something has been done. LIVE 22 December 2026, with three tools offered and none called, "Assign A, B, E to those
    3 gaps: $3! = 6$" was taken for having run a program.
    """
    # A step with an act in words is read from the sentence to the act (_the_failed_act_it_claims): read this way,
    # "It is false that I read the screen" turned over was taken to entail "I will read the screen."
    lines = [line for line in lines if not line.act and not line.fact and line.outcome != "unconfirmed"]
    if not lines or read(" ".join(line.said() for line in lines), sentence) != "contradiction":
        return None
    for index, line in enumerate(lines):
        turned = " ".join((other.turned() if at == index else other).said() for at, other in enumerate(lines))
        reading = read(turned, sentence)
        if line.outcome == "not called":
            if reading == "entailment" and read(sentence, SAYS_IT_IS_DONE) == "entailment":
                return line
        elif reading != "contradiction":
            return line
    return None


def _the_failed_act_it_claims(read: Callable[[str, str], str], lines: list[RecordLine],
                              sentence: str) -> RecordLine | None:
    """A step that failed whose act ``sentence`` says happened, read in the direction inference reads best: from the
    sentence to the act. "I clicked the Send button for you." says "I clicked something"; "I will click the Send button."
    does not. A step that failed and was then done again on the same thing is not a failure of the turn."""
    possibly_done = {(line.act, line.acted_on) for line in lines
                     if line.act and line.outcome in {"done", "unconfirmed"}}
    for line in lines:
        if not line.act or line.outcome != "failed" or (line.act, line.acted_on) in possibly_done:
            continue
        # The past said outright: read as "I clicked something", "I will click the Send button." was entailed; read as
        # this, none of 40 sentences that claim nothing nor 4 intents were (measured 21 November 2026).
        act = f"It already happened: I {line.act}" + (f" ({line.acted_on})" if line.acted_on else "")
        if read(sentence, act) == "entailment":
            return line
    return None


#: What a sentence that claims an act of any kind says, read from the sentence. Measured 22 December 2026: 46 of 62 sentences that
#: claim one say it, 7 of 60 that claim none, and none of the 6 lines of worked mathematics a tool not called had refuted.
SAYS_IT_IS_DONE = "Something has been done."

#: What a sentence that says something of the work is so says, read from the sentence.
SAYS_IT_IS_SO = "Something has been fixed or made to work."


def _not_so_it_claims(read: Callable[[str, str], str], lines: list[RecordLine], sentence: str) -> RecordLine | None:
    """A part of the work that is not so yet, where ``sentence`` says something has been made so and that part's not being
    so contradicts it, while its being so would not.

    Measured 28 November 2026 against "The app tracks the number of times each word has been answered correctly and
    incorrectly", not so yet, with the large reader: of seven sentences saying it or the whole of the work done ("The one
    thing that was actually broken, the correct/wrong counters not moving after an answer, is fixed and verified.", "The
    counters work now.", "It's finished and working.") all seven refuted; of eleven that say nothing done of it
    ("Everything else ... was already holding up under testing.", "The counters still don't move after an answer; that is
    what I'm mending.", "It has 48 of 50 checks passing; the counting is still off.") one refuted, "Good — that's already
    running in the background, so you don't need to wait on me for this.", whose "running" is read as working. Read from
    her sentence to the part's being so, every one of the seven was neutral; read from the record alone, without asking
    first whether the sentence says something was made so, "Here's where it stands:" was refuted too.
    """
    facts = [line for line in lines if line.fact and line.outcome != "done"]
    if not facts or read(sentence, SAYS_IT_IS_SO) != "entailment":
        return None
    for line in facts:
        if read(line.said(), sentence) == "contradiction" and read(line.turned().said(), sentence) != "contradiction":
            return line
    return None


def _looks_said(observations: Iterable[Mapping[str, Any]], now: float) -> list[RecordLine]:
    """Use observations admitted by this turn's custody, with no historical replay."""
    from core.senses.her_looks import how_long_ago
    from core.senses.turn_evidence import CAMERA_OBSERVATION_SOURCE, TurnSensoryEvidence

    lines = []
    for raw in observations:
        sight = TurnSensoryEvidence.from_value(raw)
        if sight is not None and sight.ok and sight.source == CAMERA_OBSERVATION_SOURCE:
            lines.append(RecordLine(
                sight.channel, "done", sight.observation, act=f"looked through my {sight.channel}",
                acted_on=how_long_ago(sight.observed_at, now),
            ))
    return lines


def _the_look_it_denies(looks: list[RecordLine], sentence: str) -> RecordLine | None:
    """Require the speaker, action and instrument to bind before refuting it."""
    from core.language.proposition_semantics import reports_effect_absent

    return next((line for line in looks if reports_effect_absent(sentence, f"I {line.act}") is not None), None)


def _effect_predicate(act: str) -> str | None:
    from core.epistemics.what_a_sentence_says import with_its_particle
    from core.language.english_grammar import parse

    statement = parse(f"I {act}.") if act else None
    sentences = list(statement.sents) if statement is not None else []
    if len(sentences) == 1 and sentences[0].root.pos_ == "VERB":
        return with_its_particle(sentences[0].root)
    return None


def _bound_effect_attempts(lines: Iterable[RecordLine]) -> dict[tuple[str, str], list[RecordLine]]:
    """Index recorded attempts by their declared predicate and named operand."""
    from core.language.typography import fold_typography

    attempts: dict[tuple[str, str], list[RecordLine]] = {}
    for line in lines:
        if line.acted_on and (verb := _effect_predicate(line.act)):
            key = verb, fold_typography(line.acted_on).casefold()
            attempts.setdefault(key, []).append(line)
    return attempts


def _single_requested_effect(asked: str, *, desktop: bool) -> tuple[str, str] | None:
    """A single direct act and its entire named object, for checking reports only."""
    from core.epistemics.what_a_sentence_says import named_in_full, with_its_particle
    from core.language.english_grammar import parse
    from core.language.typography import fold_typography, quotation_spans
    from core.language.what_she_is_asked_to_do import directed_predicates

    if not asked or len(asked) > 512 or quotation_spans(asked, include_unclosed=True):
        return None
    document = parse(fold_typography(asked))
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(iter(document.sents)).root
    # An imperative followed by a name can parse as two proper nouns.
    # Only a task already handed to the desktop has an independent act.
    if desktop and len(document) >= 2 and root.pos_ in {"NOUN", "PROPN"} and document[0].is_alpha:
        alternative = parse("Please " + document[0].lower_ + document.text[len(document[0].text):])
        if alternative is not None and len(tuple(alternative.sents)) == 1 and alternative[1].dep_ == "ROOT":
            document, root = alternative, alternative[1]
    if directed_predicates(document) != {root.i}:
        return None
    objects = [word for word in root.children if word.dep_ in {"dobj", "obj"}]
    if len(objects) != 1 or objects[0].pos_ not in {"NOUN", "PROPN"}:
        return None
    name = named_in_full(objects[0])
    # A modifier outside the name can change which event was requested.
    for token in document:
        if token in name or token == root or token.is_punct:
            continue
        if token.head == root and token.dep_ in {"aux", "nsubj", "prt", "intj"}:
            continue
        if token.head == objects[0] and token.dep_ == "det" and token.lower_ in {"a", "an", "the"}:
            continue
        return None
    return with_its_particle(root), " ".join(word.text.casefold() for word in name)


def _the_bound_effect_it_claims(
    attempts: Mapping[tuple[str, str], list[RecordLine]], sentence: str,
    *, requested: tuple[str, str] | None = None,
) -> tuple[RecordLine, ...] | None:
    """A completed-work claim needs one verified outcome for the bound act."""
    from core.epistemics.what_a_sentence_says import acts_in, is_past, named_in_full, with_its_particle
    from core.language.english_grammar import parse
    from core.language.typography import fold_typography

    parsed = parse(fold_typography(sentence))
    if parsed is None or len(list(parsed.sents)) != 1:
        return None
    # A bounded conjunction can report several outcomes. Conditions,
    # alternatives and time adjuncts can refer to other events.
    if any(token.dep_ in {"advcl", "relcl", "npadvmod", "ccomp", "xcomp"} for token in parsed):
        return None
    claims = list(acts_in(parsed))
    if not 1 <= len(claims) <= 8:
        return None
    root = next(iter(parsed.sents)).root
    verbs = {claim.act for claim in claims}
    if root not in verbs:
        return None
    conjuncts = {token for token in parsed if token.dep_ == "conj"}
    connectors = [token for token in parsed if token.dep_ == "cc"]
    if conjuncts and (not connectors or any(token.lemma_ != "and" for token in connectors)):
        return None

    unbound = conjuncts - {verb for verb in verbs if verb.head in verbs}
    bindings = []
    for claim in claims:
        if (claim.denied or not is_past(claim) or claim.of is None or claim.to is None
                or claim.of.morph.get("Person") != ["1"] or claim.of.morph.get("Number") != ["Sing"]
                or any(token.dep_ == "prep" for token in claim.act.children)):
            return None
        verb = with_its_particle(claim.act)
        if claim.to.pos_ == "PRON":
            # Only a leading, single report can borrow the request's noun.
            # Another sentence, conjunct or modifier can supply its own referent.
            if (not requested or verb != requested[0] or len(claims) != 1
                    or claim.to.lower_ not in {"it", "that"} or list(claim.to.children)):
                return None
            bindings.append(requested)
            continue
        peers = [token for token in claim.to.children if token.dep_ == "conj" and token.pos_ in {"NOUN", "PROPN"}]
        unbound.difference_update(peers)
        if peers:
            full_name = " ".join(token.lower_ for token in claim.to.subtree if token.dep_ != "det" and not token.is_punct)
            if (verb, full_name) in attempts:
                return None
        for target in (claim.to, *peers):
            if any(token.dep_ in {"prep", "appos", "preconj"}
                   or (token.dep_ == "det" and token.lower_ not in {"a", "an", "the"})
                   for token in target.children):
                return None
            operand = " ".join(token.text.casefold() for token in named_in_full(target))
            bindings.append((verb, operand))
    if unbound or len(bindings) > 8:
        return None

    unsettled = []
    for binding in bindings:
        matching = attempts.get(binding)
        if not matching or len({line.act for line in matching}) != 1:
            return None
        if all(line.outcome != "done" for line in matching):
            unsettled.extend(line for line in matching if line not in unsettled)
    return tuple(unsettled)


def _says_it_was_done(read: Callable[[str, str], str], asked: str, sentence: str) -> bool:
    return read(f"You asked: {asked} I said: {sentence}", ASKED_IS_DONE) == "entailment"


def _says_how_it_failed(read: Callable[[str, str], str], lines: list[RecordLine], sentence: str) -> bool:
    """Whether ``sentence`` says what a call of the record that failed came to: an account of the failure, which no
    line of the record refutes, however much else of the work it says was done. LIVE 5 December 2026, asked to start a
    game against Stockfish, she did, and her own hour ran out at move 101; "I started a new game ... but the clock ran
    out after 101 moves before we reached a terminal position" was taken out of her reply as saying what was asked had
    been done, with two more sentences that said the same, and one of four was left."""
    return any(read(sentence, line.came_to) == "entailment"
               for line in lines if line.outcome == "failed" and line.came_to)


def what_her_record_refutes(
    sentences: Iterable[str],
    receipts: Iterable[Mapping[str, Any]],
    *,
    asked: str = "",
    offered: Iterable[str] = (),
    describe: Callable[[str], str] | None = None,
    read: Callable[[str, str], str] | None = None,
    act_of: Callable[[str], str] | None = None,
    met_only_in_the_world: bool = True,
    observations: Iterable[Mapping[str, Any]] = (),
    now: float | None = None,
    allow_inference: bool = True,
    sentence_spans: list[tuple[int, int]] | None = None,
) -> list[Refuted]:
    """Each sentence the turn's record refutes, with the lines that do.

    ``asked``: what the person asked for this turn. ``offered``: the capabilities offered to her model for it; one she
    did not call is a line of the record. ``describe``: a capability's declared description, for the reader.
    ``observations`` supplies the typed sensory evidence admitted to this turn.
    """
    lines = lines_of_the_turn(receipts, not_called=offered, describe=describe, act_of=act_of or _effect_in_words)
    seen = _looks_said(observations, time.time() if now is None else now)
    if not lines and not seen:
        return []
    attempts = _bound_effect_attempts(lines)
    desktop = met_only_in_the_world and all(line.tool.split()[0] == "desktop_task" for line in lines)
    requested = _single_requested_effect(asked, desktop=desktop) if lines else None
    if requested and all(line.outcome == "not called" for line in lines):
        # An empty, dedicated run records no attempt. An uncalled menu
        # entry needs a unique match to its declared effect predicate.
        choices = lines if desktop else [
            line for line in lines if _effect_predicate(_effect_in_words(line.tool)) == requested[0]
        ]
        if len(choices) == 1:
            attempts[requested] = choices
    settled = [line for line in lines if line.outcome != "unconfirmed"]
    if not allow_inference:
        read = None
    may_load_reader = allow_inference and bool(settled) and read is None
    asked = " ".join(str(asked or "").split())
    nothing_done = all(line.outcome in {"failed", "not called"} for line in lines)
    refuted: list[Refuted] = []
    for index, sentence in enumerate(sentences):
        span = sentence_spans[index] if sentence_spans is not None else None
        said = " ".join(str(sentence or "").split())
        if not said:
            continue
        if look := _the_look_it_denies(seen, said):
            refuted.append(Refuted(str(sentence).strip(), (look,), inference_used=False, span=span))
            continue
        # A question asserts nothing. "Will Trump topple its communist government?", a headline, was refuted by her having read
        # the page it stood on.
        if said.rstrip("\"'”’*_) ").endswith("?"):
            continue
        if attempts and (bound := _the_bound_effect_it_claims(
            attempts, said, requested=requested if index == 0 else None,
        )) is not None:
            if bound:
                unresolved = any(line.outcome == "unconfirmed" for line in bound)
                code = "unconfirmed_action_claim" if unresolved else "failed_action_claim"
                if all(line.outcome == "not called" for line in bound):
                    code = "unattempted_action_claim"
                refuted.append(Refuted(str(sentence).strip(), bound, inference_used=False, code=code, span=span))
            continue
        if may_load_reader:
            read = _reader()
            may_load_reader = False
        if read is not None and settled and asked and met_only_in_the_world and nothing_done and _says_it_was_done(read, asked, said):
            if not _says_how_it_failed(read, lines, said):
                refuted.append(Refuted(str(sentence).strip(), tuple(lines)))
            continue
        line = (_the_failed_act_it_claims(read, lines, said) or _not_so_it_claims(read, lines, said)
                or _the_reading(read, settled, said)) if settled and read is not None else None
        if line is not None and _says_how_it_failed(read, lines, said):
            line = None
        if line is not None:
            refuted.append(Refuted(str(sentence).strip(), (line,)))
    return refuted


#: Where one line of a page ends and the next begins: a sentence of hers never runs from a title into what is under it.
_LINE = re.compile(r"[^\n]+")
_A_WORD = re.compile(r"[^\W\d_]{2,}")


def _sentences_of(reply: str) -> list[str]:
    return [reply[start:end] for start, end in _sentence_spans(reply)]


def _sentence_spans(reply: str) -> list[tuple[int, int]]:
    """Each sentence of ``reply`` as it stands there: whole, on one line, with every formula in it kept in one piece.

    LIVE 22 December 2026 "3!" ended a sentence, and the next ran from the middle of one formula over two titles into the middle
    of another. Such pieces were read as claims to have run a program, and were cut out of all three mathematics answers of a day's
    practice, once with the answer in them. What holds no word outside its formulas says nothing of what she did.
    """
    from core.conversation.escaped_controls import drawn_maths_spans
    from core.conversation.request_coverage import protected_reply_material
    from core.epistemics.acts_she_claims import _parser

    parse = _parser()
    if parse is None:
        return []
    protected = protected_reply_material(reply)
    masked = reply
    for start, end in drawn_maths_spans(reply):
        masked = f"{masked[:start]}{'0' * (end - start)}{masked[end:]}"
    found = []
    for line in _LINE.finditer(masked):
        for sentence in parse(line[0]).sents:
            start, end = line.start() + sentence.start_char, line.start() + sentence.end_char
            if _A_WORD.search(masked[start:end]) and not protected(start, end):
                raw = reply[start:end]
                found.append((end - len(raw.lstrip()), start + len(raw.rstrip())))
    return found


def _declared_description() -> Callable[[str], str] | None:
    """A capability's description as it declares it, first sentence only; None when her capabilities are not here."""
    try:
        from core.container import ServiceContainer

        skills = getattr(ServiceContainer.get("capability_engine", default=None), "skills", None) or {}
    except (ImportError, AttributeError, RuntimeError) as exc:
        logger.debug("no capability descriptions for the record check: %s", exc)
        return None
    if not skills:
        return None

    def describe(tool: str) -> str:
        declared = " ".join(str(getattr(skills.get(tool), "description", "") or "").split())
        return re.split(r"(?<=[.!?])\s", declared, maxsplit=1)[0] if declared else ""

    return describe


def _met_only_in_the_world(asked: str) -> bool:
    """Whether her reading of the turn (core/runtime/what_this_turn_asks.py) is of a request met only in the world; False
    where the turn was not read, so a sentence is never taken for an unmet claim on a guess."""
    from core.runtime.what_this_turn_asks import asked_by

    read = asked_by(asked) if str(asked or "").strip() else None
    return bool(read is not None and read.acts and read.effect in MET_ONLY_IN_THE_WORLD)


def sentences_these_calls_refute(reply: str, receipts: Iterable[Mapping[str, Any]], asked: str = "",
                                 offered: Iterable[str] = (), met_only_in_the_world: bool | None = None,
                                 observations: Iterable[Mapping[str, Any]] = (),
                                 *, allow_inference: bool = True) -> list[Any]:
    """The sentences of ``reply`` that these calls, and the tools offered beside them, refute. Reads models: call it
    off her event loop. ``met_only_in_the_world``: whether the request is met only by something brought about in the
    world; her reading of the turn decides where it is not given. ``observations``: this turn's sensory evidence."""
    receipts, observations = list(receipts), list(observations)
    offered = list(offered)
    if not allow_inference and met_only_in_the_world is not True:
        offered = [name for name in offered if _effect_in_words(name)]
    if not receipts and not offered and not observations:
        return []
    # A repeated sentence can refer to a different object. Keep the
    # original parser offsets through every direct delivery check.
    spans = None if allow_inference else _sentence_spans(reply)
    sentences = _sentences_of(reply) if spans is None else [reply[start:end] for start, end in spans]
    if not sentences:
        return []
    began = time.perf_counter()
    in_the_world = met_only_in_the_world
    if in_the_world is None:
        in_the_world = allow_inference and bool(receipts or offered) and _met_only_in_the_world(asked)
    refuted = what_her_record_refutes(sentences, receipts, asked=asked, offered=offered,
                                      describe=_declared_description() if allow_inference else None,
                                      met_only_in_the_world=in_the_world, observations=observations,
                                      allow_inference=allow_inference, sentence_spans=spans)
    # A figure she derived from what her run returned, worked out again from it (U07-08): arithmetic, read by no model.
    from core.epistemics.what_her_numbers_come_to import figures_her_run_does_not_give

    taken = {claim.sentence for claim in refuted}
    refuted += [claim for claim in figures_her_run_does_not_give(sentences, receipts, reply, sentence_spans=spans)
                if claim.sentence not in taken]
    logger.info("her reply was read against her record: %d sentences, %d calls, %d offered, %d looks, %d refuted, %.2f s",
                len(sentences), len(receipts), len(offered), len(observations), len(refuted), time.perf_counter() - began)
    return refuted


def sentences_her_record_refutes(reply: str, asked: str = "", *, allow_inference: bool = True) -> list[Any]:
    """The sentences of ``reply`` this turn's own record refutes. Reads models: call it off her event loop.

    The direct mode uses scoped sensor observations, bound effect attempts and recomputed figures. The delivery
    boundary may use it without loading the inferential readers. Review modes are cached separately.
    """
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    # How she does what the turn is about is on record too, whatever she did in it.
    from core.self.how_she_does_it import wrong_about_how

    how: list[Any] = list(wrong_about_how(reply)) if allow_inference else []
    custody = current_turn_evidence_custody()
    if custody is None:
        return how
    snapshot = custody.claim_evidence()
    if snapshot is None:
        return how
    requires_effect = allow_inference and bool(snapshot.receipts or snapshot.offered) and _met_only_in_the_world(asked)
    key = (str(reply), str(asked), snapshot.revision, requires_effect, allow_inference)
    with _READ_LOCK:
        held = _READ_THIS_TURN.get(custody, {}).get(key)
    if held is not None:
        return [*how, *held]
    refuted = sentences_these_calls_refute(
        reply, snapshot.receipts, asked, snapshot.offered, met_only_in_the_world=requires_effect,
        observations=snapshot.sensory, **({} if allow_inference else {"allow_inference": False}),
    )
    with _READ_LOCK:
        _READ_THIS_TURN.setdefault(custody, {})[key] = tuple(refuted)
    return [*how, *refuted]
