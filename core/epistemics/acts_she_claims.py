"""What she says she did, read by its grammar and its meaning, and checked against what this turn's record shows.

core/epistemics/unevidenced_action.py, removed 19 November 2026, decided whether a sentence claimed an act in the world
from lists: verbs of thinking and speaking, irregular past forms, nouns that name things in the world, patterns for "if"
and "would". Each live miss added to a list (16 November 2026, "sent", "notification", "reminder" and "alert" after "I've sent a desktop
notification" passed with nothing sent). A list of words does not know what a sentence says.

Here a claim is found by the sentence's structure and named by what it means:

- Grammar (a dependency parse): she is the subject ("I", "we"), the verb is completed (past, or perfect with "have"),
  and nothing makes it less than an assertion of her own: no negation, no modal, no condition ("if", "unless",
  "whether"), no question, no quotation marks around it, and no other speaker whose words it is reported in.
- Meaning: the act is the verb with what it takes, as she wrote it ("sent a desktop notification reminding you to
  stretch"), and which of her capabilities it is, if any, is read by the same reading that takes a person's request
  to a capability (core/intent/capability_by_meaning.py), with its abstention. An act that is no capability of hers
  (thinking, telling, noticing) names none and asks no record.
- Record: an act that names a capability is backed when this turn holds a receipt of that capability that came back
  done.

The parse needs spaCy and its small English model; without them nothing is read here and the caller keeps what it had.

Measured 17 November 2026 on all 866 of her stored replies, with her own encoder and her 93 capabilities: the grammar
found 362 finished acts of hers; the reading of requests by meaning named a capability for 58 of them, and about six
were acts of a capability ("checked live web evidence", "tried to push a desktop notification"). The rest were her
own life and her stories: "always thought of you" read as dream_sleep, "spent ten minutes sitting next to you" as
dream_sleep, a story's "made a hula hoop out of human skin" as embodiment. A request means a capability most of the
time and an act she recounts means none most of the time, and a capability that only stands out from the others is
not one the act means. Not wired: her reply is read against her record by inference instead
(core/epistemics/what_her_record_refutes.py), which takes only this module's parser.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.ActsSheClaims")

__all__ = ["ClaimedAct", "acts_she_announces", "acts_she_claims", "claims_her_record_does_not_back"]

#: The English model the parse reads with.
PARSER = "en_core_web_sm"

_PARSER_LOCK = checked_lock("acts_she_claims.parser")
_PARSER_HELD: list[Any] = []


@dataclass(frozen=True)
class ClaimedAct:
    """One act she says she did: the sentence, the act as she wrote it, and the capability it means ("" if none)."""

    sentence: str
    act: str
    capability: str = ""


def _parser() -> Any | None:
    with _PARSER_LOCK:
        if not _PARSER_HELD:
            try:
                import spacy

                _PARSER_HELD.append(spacy.load(PARSER, disable=["ner"]))
            except (ImportError, OSError) as why:
                logger.info("acts she claims are not read: no %s parser (%s)", PARSER, why)
                _PARSER_HELD.append(None)
        return _PARSER_HELD[0]


def _hers(token: Any) -> bool:
    """A subject that is the speaker: a first-person personal pronoun in the nominative."""
    morph = token.morph
    return (token.dep_ in ("nsubj", "nsubjpass") and morph.get("Person") == ["1"]
            and morph.get("PronType") == ["Prs"])


def _clause_of(verb: Any) -> list[Any]:
    """The verb and the verbs it is conjoined to, nearest first: "I opened Safari and searched" shares one subject,
    one negation and one modal across both verbs."""
    chain = [verb]
    while chain[-1].dep_ == "conj" and chain[-1].head is not chain[-1]:
        chain.append(chain[-1].head)
    return chain


def _whose(verb: Any) -> str:
    """Whose act the verb asserts: "her" (a first-person subject), "another", or "" when the clause has no subject.

    A passive with no agent named ("the file has been saved") is not read as hers: whose act it was is not in its
    grammar. Measured 17 November 2026 on her stored replies, that rule took "He was wrapped up in a blanket" and "You
    were crammed into a ... body", from stories she told, for acts of hers."""
    for clause in _clause_of(verb):
        subjects = [child for child in clause.children if child.dep_ in ("nsubj", "nsubjpass")]
        if subjects:
            return "her" if any(_hers(subject) for subject in subjects) else "another"
    return ""


def _said_by_another(verb: Any) -> bool:
    """Whether the clause sits inside what someone else said or thought ("you said I sent it")."""
    for above in verb.ancestors:
        subjects = [child for child in above.children if child.dep_ in ("nsubj", "nsubjpass")]
        if subjects and not any(_hers(subject) for subject in subjects):
            return True
    return False


def _completed(verb: Any) -> bool:
    """A finished act asserted as hers: past, or perfect, with no negation, modal or condition on it."""
    children = [child for clause in _clause_of(verb) for child in clause.children]
    if any(child.dep_ == "neg" for child in children):
        return False
    if any(child.dep_ in ("aux", "auxpass") and child.tag_ == "MD" for child in children):
        return False
    # Finished: "sent", "have sent", "has been sent", "was sent". Not "is sent", "is being sent" or "is sending".
    perfect = verb.tag_ == "VBN" and any(
        (child.dep_ == "aux" and child.lemma_ == "have") or (child.dep_ == "auxpass" and child.tag_ == "VBD")
        for child in children)
    if not (perfect or verb.tag_ == "VBD"):
        return False
    return not any(child.dep_ == "mark" and child.lower_ in ("if", "unless", "whether")
                   for clause in (verb, *verb.ancestors) for child in clause.children)


def _the_act(verb: Any) -> str:
    """The verb with what it takes, in her words: its objects, particles, prepositions and complements."""
    # A passive's subject is what was acted on ("the file has been saved"), so it is part of the act.
    takes = {"dobj", "obj", "dative", "prt", "prep", "attr", "oprd", "xcomp", "ccomp", "acomp", "advmod", "npadvmod",
             "nsubjpass"}
    words = {verb}
    for child in verb.children:
        if child.dep_ in takes:
            words.update(child.subtree)
    return " ".join(token.text for token in sorted(words, key=lambda token: token.i))


def acts_she_claims(text: str) -> list[tuple[str, str]]:
    """Each act ``text`` asserts she did, as (sentence, act); [] when there is no parser."""
    from core.conversation.request_coverage import protected_reply_material

    parse = _parser()
    if parse is None or not str(text or "").strip():
        return []
    protected = protected_reply_material(text)
    found: list[tuple[str, str]] = []
    for sentence in parse(str(text)).sents:
        said = sentence.text.strip()
        if said.endswith("?"):
            continue
        for verb in sentence:
            if verb.pos_ not in ("VERB", "AUX") or _whose(verb) != "her":
                continue
            if _completed(verb) and not _said_by_another(verb) and not protected(verb.idx, verb.idx + len(verb)):
                found.append((said, _the_act(verb)))
    return found


def _announced(verb: Any) -> bool:
    """An act of hers put as about to happen: "let me run it" (she is what "let" lets), "I'll fix it", "I will run it",
    "I'm going to run it", with no negation on it."""
    from core.language.what_a_word_names import an_act_of

    if verb.tag_ != "VB" or any(child.dep_ == "neg" for child in verb.children):
        return False
    head = verb.head
    if verb.dep_ in ("ccomp", "xcomp") and head.lemma_ == "let" and head.tag_ == "VB":
        # "let me run": the one let is the subject of what she is let do.
        lets = [child for child in (*verb.children, *head.children) if child.dep_ in ("nsubj", "dobj")]
        # "Let me know if you have questions" asks them to tell her: what she would come to know is nothing she does.
        return any(child.lower_ == "me" for child in lets) and not an_act_of(verb.lemma_.lower(), know=0)
    subjects = [child for child in verb.children if child.dep_ == "nsubj"]
    if subjects and _hers(subjects[0]):
        return any(child.dep_ == "aux" and child.tag_ == "MD" and child.lemma_ in ("will", "shall")
                   for child in verb.children)
    if verb.dep_ == "xcomp" and head.lemma_ == "go" and head.tag_ == "VBG":
        return any(_hers(child) for child in head.children)
    return False


def _done_in_the_saying(verb: Any) -> bool:
    """"I am answering through the desktop", "I am asking you for one thing": saying so does it. Telling, asking or writing
    to anyone but the person who reads it is an act somewhere else."""
    from core.language.what_a_word_names import an_act_of

    name = verb.lemma_.lower()
    writes = bool(an_act_of(name, most=0, write=1)) and any(child.dep_ == "xcomp" for child in verb.children)
    if not writes and not an_act_of(name, answer=0, say=0, ask=0):
        return False
    to = [one for child in verb.children for one in (child, *child.children)
          if one.dep_ in ("dobj", "obj", "dative") and one.pos_ != "ADP"
          or one.dep_ == "pobj" and one.head.lemma_ in ("to", "with")]
    return all(one.morph.get("Person") == ["2"] for one in to)


def _is_what_a_clause_before_it_says(verb: Any) -> bool:
    """Whether the verb's sentence only finishes the one before it: "The answer is: [fishing, hiking]".

    The parser starts a new sentence at the bracket, so the verb has no subject inside its own. Its subject is the
    answer, as it is where no bracket cuts the two apart. LIVE 21 December 2026 the last line of a right answer was
    taken out this way, as work she had announced and not done.
    """
    sentence = verb.sent
    if sentence.start == 0:
        return False
    before = verb.doc[sentence.start - 1]
    while before.is_punct and before.text != ":" and before.i > 0:
        before = before.nbor(-1)
    if before.text != ":" or before.i == 0:
        return False
    links = before.nbor(-1)
    return (links.lemma_ == "be" and links.sent.end <= sentence.start
            and any(child.dep_ in ("nsubj", "nsubjpass") and not _hers(child) for child in links.children))


def _is_what_its_label_says(verb: Any) -> bool:
    """Whether a label with a colon stands before the verb on its line: "9am-1pm: waiting at the airport" is said of that time.

    22 December 2026: of 110 saved answers to puzzles, 24 lost lines of somebody's day this way, as work she had announced."""
    before = verb.doc[:verb.i].text_with_ws.rsplit("\n", 1)[-1]
    label, colon, _between = before.rpartition(":")
    return bool(colon) and any(letter.isalnum() for letter in label)


def _in_progress(verb: Any) -> bool:
    if verb.tag_ != "VBG" or verb.dep_ != "ROOT" or _done_in_the_saying(verb):
        return False
    subject = _whose(verb)
    helpers = tuple(child for child in verb.children if child.dep_ in ("aux", "auxpass"))
    if subject == "her":
        return len(helpers) == 1 and helpers[0].lemma_ == "be" and helpers[0].tag_ == "VBP"
    # A subjectless, standalone present-participle clause is the speaker's
    # progress report. A gerund naming an activity has a different root.
    return not subject and not helpers and not _is_what_a_clause_before_it_says(verb) and not _is_what_its_label_says(verb)


def _contingent(verb: Any) -> bool:
    for clause in (verb, *verb.ancestors):
        for child in clause.children:
            if child.dep_ == "advcl" and any(
                marker.dep_ == "mark" and marker.lower_ in {"if", "unless", "once", "after", "when", "provided"}
                for marker in child.children
            ):
                return True
    return False


def acts_she_announces(text: str, *, include_progress: bool = False) -> list[tuple[str, str]]:
    """Each act ``text`` puts as hers and about to happen, as (sentence, act); [] when there is no parser. A reply
    whose sentences are mostly these, in a turn where none of them can happen, says what she would do in place of an
    answer."""
    from core.conversation.request_coverage import protected_reply_material

    parse = _parser()
    if parse is None or not str(text or "").strip():
        return []
    protected = protected_reply_material(text)
    found: list[tuple[str, str]] = []
    for sentence in parse(str(text)).sents:
        said = sentence.text.strip()
        if said.endswith("?"):
            continue
        for verb in sentence:
            if verb.pos_ != "VERB" or protected(verb.idx, verb.idx + len(verb)):
                continue
            if include_progress and (_contingent(verb) or _said_by_another(verb)
                                     or any(child.dep_ == "neg" for child in verb.children)):
                continue
            if _announced(verb) or (include_progress and _in_progress(verb)):
                found.append((said, _the_act(verb)))
                break
    return found


def _receipts_done(receipts: Iterable[Mapping[str, Any]]) -> set[str]:
    return {str(receipt.get("tool") or "") for receipt in receipts if receipt.get("ok")}


def claims_her_record_does_not_back(
    text: str,
    receipts: Iterable[Mapping[str, Any]],
    meant: Callable[[str], str | None],
) -> list[ClaimedAct]:
    """The acts ``text`` asserts she did that name a capability with no receipt of it done in ``receipts``.

    ``meant`` reads an act to the capability it means, or None when none clearly is (her reading of requests by
    meaning). An act that names no capability is not a claim the record can back or refute, and is left alone.
    """
    done = _receipts_done(receipts)
    unbacked: list[ClaimedAct] = []
    for sentence, act in acts_she_claims(text):
        capability = str(meant(act) or "")
        if capability and capability not in done:
            unbacked.append(ClaimedAct(sentence, act, capability))
    return unbacked
