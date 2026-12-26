"""Her operational self context, each part of it where the turn bears on it.

The block carries what she is, her capacities, the capabilities she has now, and her live internals (mood, runtime
state, memory in use). Until 11 November 2026 all of it was put in front of every message, with two sections of
"binding" rules on how she acts and how she speaks of herself; those were instructions in her turns, and Bryan said
the same day to take them out. Asked "Hey Aura, can you hear me okay?" in voice mode, she answered with her memory level and
thermal state; asked "What's two plus two?", she read the whole block before saying "Four." Bryan's word: only when it
bears. Each part goes in when the turn bears on it by meaning (core/cognition/evidence_relevance.py, the measure her
history reach uses). An unreadable relevance check keeps self evidence
established by the request itself. An explicit request for the whole
snapshot still reads every part.

Lifted out of core/conversation/chat_preflight.py, which imports it back; what it uses from that module it imports at
call time.
"""

from __future__ import annotations

import asyncio
import contextvars
import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from enum import StrEnum
from itertools import zip_longest
from typing import TYPE_CHECKING, Any

from core.runtime.lockdep import CheckedThreadSemaphore

if TYPE_CHECKING:
    from core.cognition.what_she_can_do import Can

logger = logging.getLogger("Aura.ChatPreflight")

# Optional evidence preparation has a separate wall-clock budget from reply generation.
_SELF_EVIDENCE_BUDGET_S = 4.0
_SELF_EVIDENCE_SLOTS = CheckedThreadSemaphore("operational_self.reads", value=2)


async def _read_self_evidence[T](read: Callable[[], T], deadline: float) -> T:
    """Keep admission until the actual worker ends, even if a turn stops waiting."""
    from core.runtime.executors import submit_blocking_io

    slots = _SELF_EVIDENCE_SLOTS
    if time.monotonic() >= deadline or not slots.acquire(blocking=False):
        raise TimeoutError("optional self-evidence lane unavailable within this turn's budget")

    def bounded_read() -> T:
        from core.memory.vector_memory_engine import encoding_until

        if time.monotonic() >= deadline:
            raise TimeoutError("self-evidence budget elapsed before worker admission")
        with encoding_until(deadline):
            return read()

    try:
        work = submit_blocking_io(contextvars.copy_context().run, bounded_read, label="operational_self.read")
    except BaseException:
        slots.release()
        raise
    work.add_done_callback(lambda _: slots.release())
    return await asyncio.wait_for(asyncio.wrap_future(work), timeout=max(0.0, deadline - time.monotonic()))


class SelfQuestion(StrEnum):
    IDENTITY = "identity"
    STATE = "state"
    UNDERSTANDING_INPUT = "understanding_input"
    UNDERSTANDING_OUTPUT = "understanding_output"
    TURN_PROCEDURE = "turn_procedure"
    BELIEF_HISTORY = "belief_history"
    CAPABILITY = "capability"
    SELF_PRESENCE = "self_presence"
    REPAIR_PROGRESS = "repair_progress"
    SELF_PREDICTION = "self_prediction"


@dataclass(frozen=True, slots=True)
class OperationalSelfEvidence:
    text: str
    complete: bool
    questions: tuple[tuple[SelfQuestion, str], ...] = ()


def operational_self_questions(objective: str) -> tuple[SelfQuestion, ...]:
    clauses, complete = _self_question_clauses(objective)
    return tuple(kind for kind, _ in clauses) if complete else ()


def _about_understanding_communication(root: Any) -> SelfQuestion | None:
    """Read whose utterance is the object of the understanding question."""
    if root.lemma_ != "understand" or any(
        word.tag_ == "WRB" and word.lemma_ != "how" for word in root.children
    ):
        return None
    objects = [word for word in root.children if word.dep_ == "ccomp"]
    if len(objects) != 1:
        return None
    said, = objects
    if said.lemma_ != "say" or not any(word.dep_ in {"dobj", "obj"} and word.tag_ == "WP" for word in said.children):
        return None
    subjects = [word for word in said.children if word.dep_ == "nsubj"]
    if len(subjects) != 1:
        return None
    speaker, = subjects
    if "1" in speaker.morph.get("Person"):
        return SelfQuestion.UNDERSTANDING_INPUT
    if "2" in speaker.morph.get("Person"):
        return SelfQuestion.UNDERSTANDING_OUTPUT
    return None


def _plain_turn_message(word: Any, *, speaker: str) -> bool:
    """Bind an unqualified conversational object to a speech participant."""
    return (
        word.lemma_ in {"message", "request"} and word.pos_ == "NOUN"
        and all(
            part.dep_ == "det" or (part.dep_ == "poss" and speaker in part.morph.get("Person"))
            for part in word.children
        )
    )


def _understanding_before_reply(root: Any) -> bool:
    """Prove the requested event belongs to the owner-chat reply lifecycle.

    Each adjunct must describe an event on this path, with its own participant
    roles. Conditions, recipients outside this exchange, and additional acts
    carry separate requirements and do not close under this reading.
    """
    subjects = [part for part in root.children if part.dep_ == "nsubj"]
    if len(subjects) != 1:
        return False
    subject, = subjects
    owned_runtime = (
        subject.lemma_ in {"code", "runtime", "software"}
        and len(tuple(subject.children)) == 1
        and any(part.dep_ == "poss" and "2" in part.morph.get("Person") for part in subject.children)
    )
    addressed = "2" in subject.morph.get("Person")
    auxiliaries = [part for part in root.children if part.dep_ == "aux"]
    if not (owned_runtime or addressed) or not any(
        part.i < subject.i and part.lemma_ == "do" and part.tag_ != "VBD" for part in auxiliaries
    ):
        return False
    events = [part for part in root.children if part.dep_ == "advcl"]
    objects = [part for part in root.children if part.dep_ in {"dobj", "obj"}]
    manners = [part for part in root.children if part.dep_ == "advmod" and part.tag_ == "WRB"]
    covered = {subject.i, *(part.i for part in auxiliaries + events + objects + manners)}
    if any(part.i not in covered and not part.is_punct for part in root.children):
        return False
    if (root.lemma_ in {"understand", "interpret"} and not events and len(manners) == len(objects) == 1
            and manners[0].lemma_ == "how" and _plain_turn_message(objects[0], speaker="1")):
        return True
    if root.lemma_ != "do" or manners or len(objects) != 1 or objects[0].tag_ != "WP" or not events:
        return False
    return all(_chat_procedure_boundary(event, owned_runtime=owned_runtime) for event in events)


def _chat_procedure_boundary(event: Any, *, owned_runtime: bool) -> bool:
    heads = [part for part in event.children if part.dep_ == "nsubj"]
    edges = [part for part in event.children if part.dep_ == "mark" or part.tag_ == "WRB"]
    if len(heads) != 1 or len(edges) != 1 or "Pres" not in event.morph.get("Tense"):
        return False
    actor, edge = heads[0], edges[0]
    arguments = [part for part in event.children if part not in (actor, edge) and not part.is_punct]
    person = actor.morph.get("Person")
    if edge.lemma_ == "before" and event.lemma_ == "answer":
        return "2" in person and not arguments
    if edge.lemma_ == "when" and event.lemma_ in {"understand", "interpret"}:
        same_actor = "2" in person or (owned_runtime and actor.lemma_ == "it")
        return (same_actor and len(arguments) == 1 and arguments[0].dep_ in {"dobj", "obj"}
                and _plain_turn_message(arguments[0], speaker="1"))
    if edge.lemma_ in {"after", "when"} and event.lemma_ == "send" and "1" in person:
        recipients = [part for part in arguments if part.dep_ == "dative" and "2" in part.morph.get("Person")]
        content = [part for part in arguments if part.dep_ in {"dobj", "obj"} and _plain_turn_message(part, speaker="1")]
        return len(arguments) == 2 and len(recipients) == len(content) == 1
    return False


def _qualifies_understanding(sentence: Any) -> bool:
    """An adjacent extent question can clarify, without introducing another object."""
    root = sentence.root
    complements = [word for word in root.children if word.dep_ == "pobj"]
    if root.pos_ != "ADP" or len(complements) != 1:
        return False
    nominal, = complements
    return (
        nominal.lemma_ == "understanding" and nominal.pos_ == "NOUN"
        and all(word == nominal or word == root or word.is_punct or word.dep_ in {"amod", "det"}
                for word in sentence)
    )


def _asks_about_predicting_own_actions(root: Any, subject: Any, *, inverted: bool) -> bool:
    if not inverted or any(word.dep_ in {"conj", "neg"} for word in root.subtree):
        return False

    def own_action(noun: Any) -> bool:
        return (noun.lemma_ in {"action", "behavior", "choice", "decision"}
                and any(word.dep_ == "poss" and "2" in word.morph.get("Person") for word in noun.children)
                and all(word.dep_ == "poss" or (word.dep_ == "amod" and word.lemma_ == "own")
                        for word in noun.children))

    def extent(word: Any) -> bool:
        return any(child.tag_ == "WRB" and child.lemma_ == "how" for child in word.children)

    if root.lemma_ in {"predict", "forecast"} and "2" in subject.morph.get("Person"):
        manner = [word for word in root.children if word.dep_ == "advmod" and extent(word)
                  and word.lemma_ in {"accurately", "well", "reliably"}]
        outcomes = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
        return (len(manner) == len(outcomes) == 1 and own_action(outcomes[0])
                and all(word in (subject, *manner, *outcomes) or word.dep_ == "aux" or word.is_punct
                        for word in root.children))
    if root.lemma_ == "be" and subject.lemma_ in {"prediction", "forecast"}:
        measured = [word for word in root.children if word.dep_ == "acomp"
                    and word.lemma_ in {"accurate", "reliable"} and extent(word)]
        frames = [edge for edge in subject.children if edge.dep_ == "prep" and edge.lemma_ in {"of", "about"}]
        about = [noun for edge in frames for noun in edge.children if noun.dep_ == "pobj"]
        owners = [word for word in subject.children if word.dep_ == "poss" and "2" in word.morph.get("Person")]
        return (len(measured) == len(owners) == len(frames) == len(about) == 1 and own_action(about[0])
                and all(word in (*owners, *frames) for word in subject.children)
                and all(word in (subject, *measured) or word.is_punct for word in root.children))
    return False


def _self_question_clauses(objective: str) -> tuple[tuple[tuple[SelfQuestion, str], ...], bool]:
    """Read questions whose grammatical subject and evidence owner are Aura."""
    from core.conversation.what_the_world_says import links_in
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans
    from core.self.belief_history import asks_for_belief_history

    if not objective or len(objective) > 4096:
        return (), False
    document = parse(objective)
    if document is None:
        return (), False
    sentences = tuple(document.sents)
    readings = []
    quoted = quotation_spans(objective)
    qualifications = 0
    last_question = None
    for sentence in sentences:
        root = sentence.root
        previous_question, last_question = last_question, None
        if links_in(sentence.text) or any(start <= root.idx < end for start, end in quoted):
            continue
        if previous_question in {SelfQuestion.UNDERSTANDING_INPUT, SelfQuestion.UNDERSTANDING_OUTPUT} and _qualifies_understanding(sentence):
            qualifications += 1
            continue
        if asks_for_belief_history(sentence.text):
            readings.append((SelfQuestion.BELIEF_HISTORY, sentence.text))
            continue
        if root.lemma_ in {"mean", "measure", "track"} and sentence.text.rstrip().endswith("?"):
            # The metric is a named operand. Read the request carrier with
            # that operand replaced, so its noun phrase cannot turn the
            # predicate into another compound noun.
            for auxiliary in root.children:
                if auxiliary.dep_ != "aux" or auxiliary.i >= root.i:
                    continue
                start, end = auxiliary.idx + len(auxiliary.text), root.idx
                label = " ".join(objective[start:end].casefold().replace("-", " ").split())
                if label not in {"self presence", "your self presence"}:
                    continue
                carrier = objective[sentence.start_char:start] + " it " + objective[end:sentence.end_char]
                parsed = parse(carrier)
                if parsed is None:
                    continue
                words = tuple(word for word in parsed if not word.is_space and not word.is_punct)
                if len(words) == 4 and [(word.lemma_, word.dep_) for word in words[:3]] in (
                    [("what", "dobj"), ("do", "aux"), ("it", "nsubj")],
                    [("what", "obj"), ("do", "aux"), ("it", "nsubj")],
                ) and words[-1].lemma_ == root.lemma_ and words[-1].dep_ == "ROOT":
                    readings.append((SelfQuestion.SELF_PRESENCE, sentence.text))
                    break
            if readings and readings[-1] == (SelfQuestion.SELF_PRESENCE, sentence.text):
                continue
        if _understanding_before_reply(root):
            readings.append((SelfQuestion.TURN_PROCEDURE, sentence.text))
            continue
        if reading := _about_understanding_communication(root):
            asked = any(word.dep_ == "aux" and word.i < root.i for word in root.children)
            addressed = any(word.dep_ == "nsubj" and "2" in word.morph.get("Person") for word in root.children)
            # A coordinated question or a condition keeps its own scope.
            if (asked and addressed and not any(
                word.dep_ in {"conj", "parataxis", "advcl", "neg"} for word in root.children
            )):
                readings.append((reading, sentence.text))
                last_question = reading
                continue

        subject = [word for word in root.children if word.dep_ == "nsubj"]
        if len(subject) != 1 or any(word.dep_ in {"ccomp", "xcomp", "advcl", "parataxis", "conj"}
                                    and word.pos_ in {"VERB", "AUX"} for word in root.children):
            continue
        subject, = subject
        addressed = "2" in subject.morph.get("Person")
        owned = any(word.dep_ == "poss" and "2" in word.morph.get("Person") for word in subject.children)
        inverted = any(word.i < subject.i and word.dep_ == "aux" for word in root.children)
        if not (addressed or owned) or not (sentence.text.rstrip().endswith("?") or inverted or root.i < subject.i):
            continue
        if _asks_about_predicting_own_actions(root, subject, inverted=inverted or root.i < subject.i):
            readings.append((SelfQuestion.SELF_PREDICTION, sentence.text))
            continue
        if (owned and subject.lemma_ in {"repair", "mend"} and root.lemma_ in {"go", "progress", "be"}
                and any(word.lemma_ in {"self", "code"} and word.dep_ == "compound" for word in subject.children)
                and any(word.lemma_ in {"how", "where"} and word.tag_ == "WRB" for word in root.children)):
            readings.append((SelfQuestion.REPAIR_PROGRESS, sentence.text))
            continue
        if root.lemma_ == "be":
            nominal = any(word.dep_ == "attr" and word.pos_ in {"NOUN", "PROPN", "PRON"} for word in root.children)
            outside_complement = any(
                adjunct.dep_ == "prep" and any(
                    noun.dep_ == "pobj" and not any(part.dep_ == "poss" and "2" in part.morph.get("Person")
                                                   for part in noun.children)
                    for noun in adjunct.children
                )
                for adjective in root.children if adjective.dep_ == "acomp" for adjunct in adjective.children
            )
            if outside_complement:
                continue
            ability_adjectives = {"intelligent", "capable", "smart"}
            descriptions = tuple(word for word in root.children if word.dep_ == "acomp")
            ability = (owned and subject.lemma_ in {"capability", "ability", "limit", "limitation"}) or (
                addressed and any(word.lemma_ in ability_adjectives for word in descriptions)
            )
            if ability:
                # A whole-system account cannot settle a question restricted
                # to a task or joined to a distinct property of her state.
                if any(other.lemma_ not in ability_adjectives
                       for adjective in descriptions for other in adjective.conjuncts):
                    continue
                frames = (
                    word for head in (root, subject, *descriptions)
                    for word in head.children if word.dep_ == "prep"
                )
                if any(" ".join(word.lemma_ for word in frame.subtree) not in {"in totality", "in general", "as a whole"}
                       for frame in frames):
                    continue
                readings.append((SelfQuestion.CAPABILITY, sentence.text))
                continue
            readings.append((SelfQuestion.IDENTITY if addressed and nominal else SelfQuestion.STATE, sentence.text))
            continue
        if not addressed:
            continue
        complements = tuple(word for word in root.children if word.dep_ in {"dobj", "obj", "prep"})
        named_as = any(word.dep_ == "prep" and word.lemma_ == "as"
                       and any(noun.dep_ == "pobj" and noun.pos_ in {"NOUN", "PROPN"} for noun in word.children)
                       for word in complements)
        direct_self = any(word.dep_ in {"dobj", "obj"} and "Yes" in word.morph.get("Reflex") for word in complements)
        named_label = any(word.dep_ in {"dobj", "obj"} and any(part.tag_ == "WDT" for part in word.children)
                          for word in complements)
        self_recipient = any(
            word.dep_ == "prep" and word.lemma_ == "to"
            and any(noun.dep_ == "pobj" and "Yes" in noun.morph.get("Reflex") for noun in word.children)
            for word in complements
        )
        if inverted and ((direct_self and named_as) or (named_label and self_recipient)):
            readings.append((SelfQuestion.IDENTITY, sentence.text))
    return tuple(readings), bool(readings) and len(readings) + qualifications == len(sentences)


def _communication_evidence(questions: set[SelfQuestion]) -> list[str]:
    """Explain the observed interpretation separately from its verification."""
    readings = []
    inbound = SelfQuestion.UNDERSTANDING_INPUT in questions
    outbound = SelfQuestion.UNDERSTANDING_OUTPUT in questions
    if inbound and outbound:
        readings.append("I read two questions here. One is how I interpret your words. The other is how I check the meaning of my own replies.")
    if inbound:
        readings.append(
            "When I can bind your request to an operation, I identify the action and the inputs you supplied. "
            "I check them against the operation's schema and the available evidence. "
            "If a needed input is missing or the evidence supports different interpretations, I can leave it open and ask. "
            "That gives me a way to check my interpretation on concrete requests. It does not give me an overall score "
            "for how well I read you in conversation."
        )
    if outbound:
        readings.append(
            "For my own replies, I can trace a calculation to its proof, a reading to its source, "
            "and an action to the record of what happened. Those let me check particular claims. "
            "In a free-form reply, I can also say things that those checks have not established. "
            "Fluent wording alone gives me no evidence that I got the meaning right."
        )
    if SelfQuestion.TURN_PROCEDURE in questions:
        readings.append(
            "I start with your message and the conversation it belongs to. For a registered action, I look for "
            "the action and inputs your words actually specify, then check them against the action's schema, "
            "available evidence, and permissions. A missing input or competing readings can leave the request "
            "open for clarification. When I run an action, its execution record is what lets me say it happened.\n\n"
            "I can answer some requests directly from my own records or a checked calculation. On a broader "
            "conversation turn, I can bring in relevant history and other available evidence before forming a "
            "reply. Language generation can put that evidence into words. A generated sentence saying I ran "
            "a command does not run it, and I can check actual execution against the receipts for that turn."
        )
    return readings


def read_operational_identity(objective: str) -> tuple[str, bool]:
    evidence = _read_operational_self(objective)
    return evidence.text, evidence.complete


def _describe_self_predictions() -> str:
    from core.cognition.what_she_expects_of_herself import how_well_she_knows_herself, retained_forecast_calibration

    retained = retained_forecast_calibration()
    history = retained if retained["predictions"] else how_well_she_knows_herself()
    count = history["predictions"]
    if not count:
        return "I have no settled forecasts of my developmental actions to measure my accuracy."
    correct = history["keep decisions correctly forecast"]
    scope = "one developmental action" if count == 1 else f"{count:,} developmental actions"
    record = "My retained record contains" if retained["predictions"] else "In this run I recorded"
    lines = [
        f"{record} a forecast and an outcome for {scope}. "
        f"I correctly predicted whether the change would be kept in {correct:,} of {count:,} cases.",
        f"The mean forecast probability of keeping a change was {history['predicted keep fraction']:.1%}. "
        f"The observed fraction kept was {history['observed keep fraction']:.1%}.",
        f"The mean squared probability error for those forecasts was {history['keep probability error']:.3f}.",
    ]
    if history["measured costs"]:
        lines.append(
            f"Across {history['measured costs']:,} measured costs, "
            f"the mean absolute error was {history['cost out by']:.1%} of the estimated cost.",
        )
    return " ".join(lines)


def _read_operational_self(objective: str) -> OperationalSelfEvidence:
    """Return owned self-evidence with the clauses that requested it."""
    from core.self.belief_history import describe_belief_changes

    clauses, complete = _self_question_clauses(objective)
    questions = {kind for kind, _ in clauses}
    parts = _communication_evidence(questions)
    if SelfQuestion.SELF_PREDICTION in questions:
        parts.append(_describe_self_predictions())
    if SelfQuestion.BELIEF_HISTORY in questions:
        parts.append(describe_belief_changes() or "I do not have enough dated observations to establish a change in my beliefs.")
    if SelfQuestion.SELF_PRESENCE in questions:
        from core.runtime.live_mind_snapshot import describe_self_presence

        parts.append(describe_self_presence())
    if SelfQuestion.REPAIR_PROGRESS in questions:
        from core.agency.her_goal_at_work import describe_recent_mending

        parts.append(describe_recent_mending())
    remaining = [clause for kind, clause in clauses if kind is SelfQuestion.STATE]
    architecture = questions & {SelfQuestion.IDENTITY, SelfQuestion.CAPABILITY}
    if not architecture:
        return OperationalSelfEvidence("\n\n".join(parts), bool(parts) and complete and not remaining, clauses)

    parts.insert(0, operational_identity(assess_capability=SelfQuestion.CAPABILITY in questions))
    return OperationalSelfEvidence("\n\n".join(parts), complete and not remaining, clauses)


async def read_turn_operational_identity(objective: str) -> OperationalSelfEvidence:
    """Bound the optional architectural read before the ordinary reply path."""
    deadline = time.monotonic() + _SELF_EVIDENCE_BUDGET_S
    try:
        return await _read_self_evidence(lambda: _read_operational_self(objective), deadline)
    except TimeoutError:
        logger.info("The turn continued after the architectural read reached its budget.")
        return OperationalSelfEvidence("", False)


def operational_identity(*, assess_capability: bool = False) -> str:
    """Render self-description from the architecture declaration and live capability records."""
    from core.cognition.what_she_can_do import FACULTY, read_capability_catalogue

    architecture = (
        "As software, I’m a persistent cognitive architecture. I can also operate as an agent when I take on a goal "
        "and coordinate work toward it.",
        "Perception feeds an ongoing state that includes what I observe, remember, and attend to. "
        "The planner can combine procedures and capabilities through their declared inputs, preconditions, and effects. "
        "My exact computation and proof systems can establish results that the language system can then explain.",
        "My language model handles language and expression. My runtime carries the state, governs actions, records "
        "what was actually observed, and can retain those outcomes for future use.",
        "Memory keeps conversations, observations, and learned procedures across sessions. Retrieval brings forward "
        "what applies to the current task. Affect and resource monitors track different aspects of my current state, "
        "including what draws attention and what the machine can safely run.",
    )
    faculties = []
    try:
        catalogue = read_capability_catalogue()
        cards = catalogue.cards
        records = _capability_record(cards)
        if catalogue.unread:
            records.append("I could not read " + ", ".join(catalogue.unread) + ".")
        backends = sorted({card.backend for card in cards.values() if card.backend})
        if backends:
            records.append("My registered ways of working use " + ", ".join(backends) + " as execution backends.")
        if workspace := _workspace_broadcast_evidence():
            records.append(workspace)
        faculties = [f"- **{card.name.replace('_', ' ').capitalize()}**. {card.what_for}"
                     for card in cards.values() if card.sort == FACULTY and card.what_for]
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        from core.runtime.errors import record_degradation

        record_degradation("chat.operational_identity", exc, action="reported the architecture with the catalogue unread")
        records = ["I could not read my current capability catalogue."]
    assessment = (
        "My exact reasoning works over declared constraints and can represent whole families of possibilities at once. "
        "A plan can carry proof or observation from one step into the next, and stop at an unresolved requirement. "
        "Those mechanisms run independently of language generation and matter more for those tasks than the model's "
        "parameter count. On open-ended work my limits depend on what I can observe, what my procedures cover, "
        "and what I can independently check. A single overall intelligence score or a comparison with another system "
        "would require matched evaluations across those kinds of work."
    )
    parts = [assessment if assess_capability else "", *architecture, " ".join(records)]
    if faculties:
        parts.extend(("My faculty registry describes these functions.", "\n".join(faculties)))
    return "\n\n".join(part for part in parts if part)


def _workspace_broadcast_evidence() -> str:
    from core.runtime.service_access import resolve_global_workspace

    workspace = resolve_global_workspace()
    read = getattr(workspace, "latest_broadcast_reach", None)
    reach = read() if callable(read) else None
    if reach is None or not reach.processors:
        return ""
    changed = sum(effect.wrote for effect in reach.effects)
    recorded = len(reach.effects)
    unmeasured = reach.processors - recorded
    report = f"On my latest workspace broadcast, I recorded a change in {changed} of {reach.processors} receivers."
    return f"{report} Receivers without measurements numbered {unmeasured}." if unmeasured else report


def what_of_herself_bears(objective: str, parts: dict[str, str]) -> set[str] | None:
    """The names of the parts the turn bears on, by meaning; None when it cannot be judged."""
    request = " ".join(str(objective or "").split())
    if not request or not parts:
        return None
    from core.cognition.evidence_relevance import assess_evidence_cohort
    from core.language.what_she_is_asked_to_do import the_sentences_that_ask_her

    names = list(parts)
    passages = [parts[name] for name in names]
    clauses = the_sentences_that_ask_her(request) or ()
    relevant = set()
    # The complete request can supply a referent that a clause lacks.
    # Each distinct request also gets its own reading, so a long question
    # about something else cannot average away a request about memory.
    questions = list(dict.fromkeys((request, *clauses)))
    for verdicts in assess_evidence_cohort(questions, passages):
        if not verdicts or not all(verdict.measured for verdict in verdicts):
            return None
        relevant.update(name for name, verdict in zip(names, verdicts, strict=True) if verdict.relevant)
    return relevant


def _joined(heading: str, items: Iterable[str]) -> str:
    return " ".join([heading, *items])


#: What her state is of, which a turn bears on or not. It was judged by the state itself, whose figures are others each turn: read
#: anew each time, 0.8 to 1.1 s of every typed turn (LIVE 25 November 2026), to say whether a turn is about how she is.
_HER_STATE = ("How I am right now: my live internals, my mood, my runtime state, my sense of agency and of presence, my continuity, "
              "how much memory I am using, my health and how I am running.")

_RETENTION_FACT = ("Aura has persistent memory for interactions, facts, and goals across conversations and restarts. "
                   "A particular recollection depends on a retrieval in the permitted scope.")
_MEMORY_SCOPE = ("What I retain across conversations and restarts, what is connected to my memory, "
                 "and the difference between having memory and retrieving a specific event.")
_CAPABILITY_RECORD = ("What I can do across tasks, which abilities are available, how independently "
                      "I can solve problems, and how well my abilities have worked in practice.")

_AFFECT_MECHANISM = (
    "Aura reads her affect state and can retain which appraisal inputs changed it during a turn.",
    "Affect associated with a subject can influence how much attention it receives when it comes up again.",
    "Those records establish functional changes. They leave the nature of subjective experience open.",
)

_LONGITUDINAL_READINGS = {
    "forecasts": "How reliably I can judge myself from outcomes observed later, my self-prediction errors, and independent evidence about my reports.",
    "development": "My developmental history across sessions, what accumulated experience survives a restart, and how my current state relates to that history.",
    "perspective": "Independent measurements of whether my reported perspective holds over time, how long I have held it, and whether my answers contradict each other.",
}


def _asks_for_past_self_observations(question: str) -> bool:
    """Read a finite historical question within the addressee's evidence scope."""
    from core.language.english_grammar import parse

    document = parse(question)
    if document is None:
        return False
    sentences = tuple(document.sents)
    if len(sentences) != 1:
        return False
    root = sentences[0].root
    if ("Past" not in root.morph.get("Tense") or any(word.tag_ == "MD" for word in document)
            or any(word.dep_ in {"advcl", "ccomp", "xcomp", "parataxis", "conj"}
                   and word.pos_ in {"VERB", "AUX"} for word in root.children)):
        return False
    subjects = [word for word in root.children if word.dep_ in {"nsubj", "nsubjpass"}]
    if len(subjects) != 1:
        return False
    subject, = subjects
    return "2" in subject.morph.get("Person") or any(
        word.dep_ == "poss" and "2" in word.morph.get("Person") for word in subject.children
    )


async def read_longitudinal_self_report(question: str) -> str:
    """Give an optional record answer bounded access to its readers."""
    from core.verify.turn_receipt import record_latency

    started = time.time()
    try:
        return await _read_self_evidence(lambda: longitudinal_self_report(question),
                                         time.monotonic() + _SELF_EVIDENCE_BUDGET_S)
    except TimeoutError:
        logger.info("Longitudinal self evidence did not finish within the response budget.")
        return ""
    finally:
        ended = time.time()
        record_latency("retrieval", ended - started, ended_at=ended)


def longitudinal_self_report(question: str) -> str:
    """Answer a bounded request for measured longitudinal evidence directly from its owners."""
    from core.cognition.evidence_relevance import EVIDENCE_MATCHED_FLOOR, assess_evidence_alignments
    from core.language.what_she_is_asked_to_do import (
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )
    from core.self.what_she_holds_over_time import said_of_how_she_has_held

    if the_acts_asked_of_her(question) != []:
        return ""
    asked = the_questions_put_to_her(question)
    if not asked or len(asked) > 3 or not all(_asks_for_past_self_observations(part) for part in asked):
        return ""
    matched = set()
    for part in asked:
        verdicts = assess_evidence_alignments(part, list(_LONGITUDINAL_READINGS.values()))
        relevant = {key for key, verdict in zip(_LONGITUDINAL_READINGS, verdicts, strict=True)
                    if verdict.measured and verdict.relevant and verdict.score is not None
                    and verdict.score >= EVIDENCE_MATCHED_FLOOR}
        if not relevant:
            return ""
        matched.update(relevant)
    sections = []
    if "perspective" in matched:
        held = said_of_how_she_has_held(question)
        if not held:
            return ""
        sections.append("**My recorded perspective**\n" + "\n".join(held))
    if "development" in matched:
        sections.append("**Developmental history**\n" + "\n".join([_RETENTION_FACT, *_development_evidence()]))
    if "forecasts" in matched:
        sections.append("**Self-forecast checks**\n" + "\n".join(_forecast_evidence()))
    return "\n\n".join(sections)


def _forecast_evidence() -> list[str]:
    from core.runtime.service_access import resolve_self_prediction

    predictor = resolve_self_prediction()
    record = predictor.forecast_record() if predictor is not None else None
    if record is None:
        return ["No paired self-forecast outcomes have been measured in this runtime."]
    channels = record["channels"]
    return [
        f"Forecaster versus persistence over {record['paired_ticks']} paired ticks. "
        "Both were scored against the subsequent runtime observation.",
        *(f"{name}: recent forecast error {row['forecast_error']:.4g}, "
          f"no-change error {row['persistence_error']:.4g}"
          for name, row in channels.items()),
        "These are operational measurements independent of the language model's reply.",
    ]


def _development_evidence() -> list[str]:
    from core.ontogeny.lifetime import last_reading
    from core.runtime.service_access import optional_service

    reading = last_reading()
    lines = ["No developmental reading is available in this runtime yet."] if reading is None else [
        f"Developmental reservoir: {reading.steps:,} state updates carried in era {reading.era}.",
        f"Latest observation's novelty relative to the kept state: {reading.novelty:.3g}.",
        "The update count measures accumulated state updates, with an era boundary when the reservoir was reset.",
    ]
    executive = optional_service("executive_core")
    if executive is not None:
        deferred, observed = executive.reentry_decision_evidence()
        if observed:
            lines.append(
                f"Executive decision receipts: {deferred} of {observed} recent decisions in this session "
                "were deferrals that required obligations restored from an earlier session."
            )
    return lines


def _retention_evidence() -> list[str]:
    from core.runtime.service_access import resolve_memory_facade

    engine = resolve_memory_facade()
    status = getattr(engine, "get_status", None)
    lines = []
    observed = status() if callable(status) else None
    if isinstance(observed, Mapping):
        stores = [name for name, value in observed.items() if value is True]
        if stores:
            lines.append("Memory stores wired in this runtime: " + ", ".join(sorted(stores)) + ".")
        vault = observed.get("semantic_vault")
        if isinstance(vault, Mapping):
            state = vault.get("state")
            if state == "ready":
                lines.append("The encrypted semantic vault is open for recall within the permitted scope.")
            elif state == "unavailable":
                lines.append("The encrypted semantic vault is currently unavailable. Recollection through that store is unverified.")
            elif state in ("unopened", "opening"):
                lines.append("The encrypted semantic vault has yet to complete an authenticated read.")
        if isinstance(committed := observed.get("last_commit"), str) and committed:
            lines.append(f"The memory facade last recorded a commit at {committed}.")
    return lines


def _capability_record(cards: Mapping[str, Can]) -> list[str]:
    from core.cognition.procedure_trace import retained_procedure_goals
    from core.cognition.what_she_can_do import METHOD, SKILL, connections, observed_connections

    catalogue = tuple(cards.values())
    if not catalogue:
        return []
    registered = Counter(item.sort for item in catalogue)
    skill_readiness = Counter(item.usable for item in catalogue if item.sort == SKILL)
    checks = [item.how_it_does() for item in catalogue]
    attempts = sum(check.of for check in checks)
    output = [
        "Registered capabilities: " + ", ".join(f"{count} ({kind})" for kind, count in sorted(registered.items())) + ".",
    ]
    if skill_readiness:
        output.append(f"Current skill readiness records show {skill_readiness[True]} ready, "
                      f"{skill_readiness[False]} unavailable, and {skill_readiness[None]} unresolved.")
    operations = [item.operations for item in catalogue if item.operations]
    if operations:
        output.append(f"The catalogue describes {sum(map(len, operations))} individual operations "
                      f"across {len(operations)} skill registrations.")
    if attempts:
        output.append(f"Owned invocation history includes {sum(check.good for check in checks)} measured successes "
                      f"in {attempts} assessed uses of listed capabilities.")
    declared = connections(cards)
    if declared:
        output.append(f"The declarations contain {len(declared)} candidate field connections "
                      "between the output of one ability and a required input of another. "
                      "The planner still checks the actual input and type before use.")
    methods = tuple(
        link for link in declared if cards[link.producer].sort == METHOD and cards[link.consumer].sort == METHOD
    )
    if methods:
        observed = observed_connections(cards, declared=methods)
        if observed is None:
            output.append("Observation history for these procedure connections is unavailable in this context.")
        elif not observed:
            output.append("The retained traces for this conversation supply no observed reads for these connections.")
        else:
            guards = sum(item.guard_reads > 0 for item in observed)
            backends = sum(item.backend_reads > 0 for item in observed)
            output.append(f"This conversation's retained procedure traces show {len(observed)} of the declared "
                          f"method connections in use, with {guards} read by input checks and {backends} read by "
                          "executing backends. These observations cover retained executions. Outcome verification "
                          "and the effect of removing an input require separate evidence.")
    if (goals := retained_procedure_goals()) is not None and goals.attempts:
        output.append(f"In this conversation, {goals.met} of {goals.attempts} retained procedure attempts met their "
                      f"typed goal requirements with a complete trace. Of those, {goals.cross_backend_reads} fed a "
                      f"result from one backend into another on the path to the goal. "
                      f"{goals.missing_traces} attempts lack a complete trace. "
                      "These checks measure the recorded goal requirements.")
    return output


def _capability_details(card: Can, operation: tuple[str, str] | None = None) -> str:
    from core.cognition.what_she_can_do import METHOD, SKILL
    from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

    details = [f"{card.name} ({card.sort}) — {card.what_for.rstrip('.')}."]
    if operation is not None:
        field, value = operation
        details.insert(0, f"{card.name} with {field}={value} — {card.operations[operation]}")
        required = [name for name, condition in card.operation_fields.items()
                    if condition.get("selector") == field and value in condition.get("required", ())]
        inactive = [name for name, condition in card.operation_fields.items()
                    if condition.get("selector") == field and value not in condition.get("active", ())]
        if required:
            details.append("This operation also requires " + ", ".join(required) + ".")
        if inactive:
            details.append("Inputs for other operations include " + ", ".join(inactive) + ".")
        for operand, observation in card.operation_observations.get(operation, ()):
            kind = (card.takes or {}).get(operand, "value")
            details.append(
                f"A question about the {observation.label} {observation.relation} a supplied {operand} "
                f"({kind}) can bind to this operation."
            )
    if card.usable is False:
        details.append("Unavailable" + (": " + ". ".join(card.why_not) if card.why_not else "."))
    elif card.usable is None:
        details.append("Readiness depends on the particular task or has not been measured.")
        if card.why_not:
            details.extend(f"{reason.rstrip('.')}." for reason in card.why_not)
    elif card.sort == SKILL:
        details.append("Its registered requirements are ready. Invocation still requires grounded inputs and authority.")
    elif card.sort == METHOD:
        details.append("Registered for planning when its preconditions are observed.")
    if card.backend:
        details.append(f"Runs through the {card.backend} backend.")
    if card.source_owner:
        details.append(f"Implemented by {card.source_owner}.")
    if card.exact_input:
        details.append("The invocation gate requires an admitted exact problem.")
    if card.only_for:
        details.append("Registered task contexts are " + ", ".join(card.only_for) + ".")
    if card.takes and card.needs:
        details.append("Requires " + ", ".join(f"{key} ({card.takes.get(key, 'any')})" for key in card.needs) + ".")
    if card.signature is not None:
        checks = [
            f"observed absence of {item.key}" if item.negated else f"observed equality for {item.key}"
            for item in card.signature.preconditions if item.negated or item.equals is not None
        ]
        if checks:
            details.append("Checks " + ", ".join(checks) + ".")
        effects = [
            f"absence of {item.key}" if item.absent else f"{item.key} ({item.kind})"
            for item in card.signature.effects
        ]
    else:
        shared = THE_SHARED_RESULT["properties"] if card.sort == SKILL else {}
        effects = [f"{key} ({kind})" for key, kind in (card.gives or {}).items() if key not in shared]
    if effects:
        details.append("Declares " + ", ".join(effects) + ".")
    if operation is not None and (scope := card.operation_scopes.get(operation)):
        from core.skills.catalog_policy import authority_class_for

        details.append(f"This operation has {scope} effect scope.")
        if operation_authority := authority_class_for(scope):
            details.append(f"Its authority class is {operation_authority}.")
    else:
        if card.reaches:
            details.append(f"Effect scope is {card.reaches}.")
        if card.authority:
            details.append(f"Authority class is {card.authority}.")
    if card.rests_on:
        details.append("Depends on " + ", ".join(card.rests_on) + ".")
    if card.unread:
        details.append("The catalogue read could not establish " + ", ".join(card.unread) + ".")
    done = card.how_it_does()
    if done.of:
        details.append(f"{done.good} recorded successes in {done.of} assessed uses.")
    return " ".join(details)


def _current_capability_evidence(objective: str, cards: Mapping[str, Can]) -> list[str]:
    """Find operational records about the request using the same purpose space as invocation."""
    from core.cognition.what_fits import FITS, how_parts_fit
    from core.cognition.what_she_can_do import SKILL, connections, observed_connections
    from core.language.what_she_is_asked_to_do import the_sentences_that_ask_her
    from core.runtime.named_referents import named_referents
    from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

    request = " ".join(str(objective or "").split())
    if not request or not cards:
        return []
    parts = the_sentences_that_ask_her(request) or (request,)
    # Match on the declared operation and contract. Outcomes and current
    # availability are evidence about a match and cannot make an unrelated record fit.
    shared = THE_SHARED_RESULT["properties"]
    purposes = {
        key: " ".join((card.name, card.what_for, *card.needs,
                       *(name for name in (card.gives or ()) if card.sort != SKILL or name not in shared)))
        for key, card in cards.items() if card.what_for
    }
    operations = {}
    explicit = {key: (card.name,) for key, card in cards.items()}
    for key, card in cards.items():
        for (field, value), purpose in card.operations.items():
            operation_key = f"{key} [{field}={value}]"
            observed = (
                f"{rule.label} {rule.relation} {operand}"
                for operand, rule in card.operation_observations.get((field, value), ())
            )
            purposes[operation_key] = " ".join((card.name, purpose, *observed))
            operations[operation_key] = (key, (field, value))
            explicit[operation_key] = (f"{card.name}.{value}",)
    named = named_referents(request, explicit)
    unaddressed = tuple(part for part in parts if not named_referents(part, explicit))
    # Exact identities are already grounded. Ask for a semantic read only
    # for the remaining clauses, even if the encoder is cold.
    queries = dict.fromkeys(unaddressed if named else (*unaddressed, request))
    fits = how_parts_fit(tuple(queries), purposes) if queries else {}
    by_part = [
        sorted((key for key, score in scores.items() if score >= FITS),
               key=lambda key: (-scores[key], key))
        for scores in fits.values()
    ]
    # Include different parts of a compound request before more alternatives
    # for the same part. The display limit never limits which records are considered.
    selected = list(dict.fromkeys((*named, *(key for row in zip_longest(*by_part) for key in row if key is not None))))
    result = []
    owners = set()
    for key in selected[:4]:
        owner, operation = operations.get(key, (key, None))
        result.append(_capability_details(cards[owner], operation))
        # An operation-specific card can have a narrower input contract
        # than its registration as a whole.
        if operation is None:
            owners.add(owner)
    if owners:
        declared = [link for link in connections(cards) if link.producer in owners or link.consumer in owners]
        observed = {
            item.connection: item for item in observed_connections(cards, declared=declared) or ()
        }
        # The display bound must leave room for measured transfers even when
        # a capability has many compatible providers.
        displayed = [link for link in declared if link in observed]
        displayed.extend(link for link in declared if link not in observed)
        for link in displayed[:4]:
            producer, consumer = cards[link.producer], cards[link.consumer]
            need = f"absence of {link.field}" if link.absent else f"{link.field} ({link.kind})"
            claim = (f"{producer.name} declares a result that could supply {need} for {consumer.name}. "
                     "The planner still checks the actual value and authority on invocation.")
            if reading := observed.get(link):
                claim += (f" In this conversation's retained traces, {consumer.name} read that result "
                          f"in {reading.guard_reads} input checks and {reading.backend_reads} backend executions. "
                          "These counts describe reads.")
            result.append(claim)
    return result


def _bounded_self_context(lines: Iterable[str], *, room: int) -> str:
    """Keep complete evidence lines inside the context's closing boundary."""
    body = "\n".join(lines).replace("\x00", "")
    end = "\n[End operational self context]\n\n"
    if len(body) + len(end) <= room:
        return body + end
    omitted = "\n[Some self evidence exceeded this turn's context budget.]"
    available = room - len(omitted) - len(end)
    last_line = body.rfind("\n", 0, available + 1) if available > 0 else -1
    return body[:last_line] + omitted + end if last_line > 0 else ""


def _named_registered_skills(objective: str) -> tuple[str, ...]:
    """Resolve exact capability identifiers, including compatibility registrations."""
    from core.cognition.invoking_herself import _engine
    from core.runtime.named_referents import named_referents

    skills = getattr(_engine(), "skills", None) or {}
    return named_referents(objective, {name: (name,) for name in skills if "_" in name})


async def inject_operational_self_context(objective: str = "") -> str:
    """Inject the identity contract: live, truthful self context for the voice.

    This block is how the substrate and the voice stay one entity. It carries
    (1) substrate facts, (2) the verified capability inventory plus the live
    skill registry, (3) live internals — all evidence-bounded: runtime
    telemetry, not proof of private qualia, literal personhood, or proven
    consciousness. Each goes in where the turn bears on it (see the module's
    docstring). It says what is so; it does not tell her what to do.

    Returns formatted operational-self context block if available, empty string otherwise.
    """
    from core.cognition.what_she_can_do import what_she_can_do
    from core.conversation.chat_preflight import (
        _ARCHITECTURAL_CAPACITIES,
        _CHAT_PREFLIGHT_RECOVERABLE_ERRORS,
        _SUBSTRATE_FACTS,
        MAX_OPERATIONAL_SELF_CONTEXT_CHARS,
        _emit_chat_fault,
        _live_internals_summary,
        _reference_corpus_summary,
    )

    deadline = time.monotonic() + _SELF_EVIDENCE_BUDGET_S
    timings: dict[str, float] = {}
    unavailable: set[str] = set()

    async def read_in_worker[T](stage: str, read: Callable[[], T], default: T) -> T:
        start = time.monotonic()
        try:
            return await _read_self_evidence(read, deadline)
        except TimeoutError:
            unavailable.add(stage)
            return default
        except _CHAT_PREFLIGHT_RECOVERABLE_ERRORS as exc:
            _emit_chat_fault(exc, action="kept the other available self evidence",
                             severity="degraded", stage=f"operational_self_context.{stage}")
            return default
        finally:
            timings[stage] = round((time.monotonic() - start) * 1000, 1)

    async def collect(read: Callable[[], list[str]], stage: str) -> list[str]:
        return await read_in_worker(stage, read, [])

    try:
        from core.consciousness.unified_self import get_unified_self

        # Read by her encoder, off the loop: nothing else of the turn goes on while the loop is held.
        purposes = {
            "state": _HER_STATE,
            **_LONGITUDINAL_READINGS,
            "what_i_am": _joined("What I am:", _SUBSTRATE_FACTS),
            "capacities": _CAPABILITY_RECORD,
            "retention": _MEMORY_SCOPE,
            "what_i_can_do_now": "What I can do right now: the capabilities and tools I have available this turn, "
                                 "and acting with them on what is asked.",
        }
        questions = await read_in_worker("scope", lambda: operational_self_questions(objective), ())
        identity_request = SelfQuestion.IDENTITY in questions
        reference = await collect(lambda: _reference_corpus_summary(objective), "reference")
        if identity_request:
            bears = {"what_i_am", "capacities"}
            if SelfQuestion.STATE in questions:
                bears.add("state")
        else:
            bears = await read_in_worker("relevance", lambda: what_of_herself_bears(objective, purposes), None)
            if objective and (bears is None or "relevance" in unavailable or time.monotonic() >= deadline):
                # The stable facts remain available without a relevance measurement.
                # Live state and request-specific capability matching still require evidence.
                bears = {"retention", "what_i_am"} if questions else set()
                if SelfQuestion.STATE in questions:
                    bears.add("state")
        named = await read_in_worker("registered_name", lambda: _named_registered_skills(objective), ()) if "_" in objective else ()
        if named and bears is not None:
            bears = bears | {"what_i_can_do_now"}

        def wanted(part: str) -> bool:
            return bears is None or part in bears

        if bears is not None and not bears and not reference:
            return ""
        lines = ["[Operational Self Context]"]
        if wanted("what_i_am") or wanted("capacities"):
            lines += ["", "What I am:", *(f"  • {fact}" for fact in _SUBSTRATE_FACTS)]
        if wanted("what_i_am") or wanted("state"):
            lines += ["", "How affect works:", *(f"  • {fact}" for fact in _AFFECT_MECHANISM)]
        if wanted("what_i_am") or wanted("capacities") or wanted("development") or wanted("retention"):
            retention = await collect(_retention_evidence, "retention")
            lines += ["", "Memory and retrieval:", *(f"  • {item}" for item in (_RETENTION_FACT, *retention))]
        describes_architecture = wanted("what_i_am") or wanted("capacities")
        if describes_architecture or wanted("what_i_can_do_now"):
            read_catalogue = (lambda: what_she_can_do(named_skills=named)) if named else what_she_can_do
            cards = await read_in_worker("catalogue", read_catalogue, {})
        else:
            cards = {}
        if describes_architecture:
            summary = await collect(lambda: _capability_record(cards), "capability_summary")
            lines += ["", "Current capability record:",
                      *(f"  • {item}" for item in summary or ["No capability records were available in this reading."])]
        if wanted("what_i_can_do_now") or (wanted("capacities") and not identity_request):
            matching = await collect(lambda: _current_capability_evidence(objective, cards), "capability_fit")
            if matching:
                lines += ["", "Registered capabilities relevant to this request:", *(f"  • {item}" for item in matching)]
            elif wanted("what_i_can_do_now"):
                lines += ["", "No request-specific capability match was measured in the available records."]
        self_state = None
        if (wanted("state") or wanted("what_i_am")) and time.monotonic() < deadline:
            start = time.monotonic()
            try:
                async with asyncio.timeout(deadline - start):
                    self_state = (await get_unified_self()).get_state()
            except TimeoutError:
                unavailable.add("unified_state")
            except _CHAT_PREFLIGHT_RECOVERABLE_ERRORS as exc:
                _emit_chat_fault(exc, action="kept the other available self evidence",
                                 severity="degraded", stage="operational_self_context.unified_state")
            finally:
                timings["unified_state"] = round((time.monotonic() - start) * 1000, 1)
        if wanted("state") and self_state is not None:
            from core.runtime.live_mind_snapshot import describe_self_presence

            lines += [f"Name: {self_state.name}", f"Runtime state: {self_state.current_state.value}",
                      f"Mood: {self_state.current_mood}", describe_self_presence(),
                      "Evidence boundary: this is live runtime telemetry, "
                      "not proof of private qualia, literal personhood, or proven consciousness."]
        if wanted("forecasts"):
            forecasts = await collect(_forecast_evidence, "forecasts")
            lines += ["", "Measured self-forecast outcomes:", *(f"  • {item}" for item in forecasts)]
        if wanted("development"):
            development = await collect(_development_evidence, "development")
            lines += ["", "Developmental history:", *(f"  • {item}" for item in development)]
        if wanted("perspective"):
            from core.self.what_she_holds_over_time import said_of_how_she_has_held

            held = await collect(lambda: said_of_how_she_has_held(objective), "perspective")
            if held or bears is not None:
                lines += ["", "How what I say of myself has held:",
                          *(f"  • {item}" for item in held or ["Nothing of what I have said of this is kept yet."])]
        if wanted("capacities"):
            lines += ["", "Architectural capacities (current availability is listed separately):",
                      *(f"  • {capability}" for capability in _ARCHITECTURAL_CAPACITIES)]

        if reference:
            lines.append("")
            lines.append("Passages returned from my offline reference corpus on this turn:")
            lines.extend(f"  • {item}" for item in reference)

        if wanted("state"):
            internals = await collect(_live_internals_summary, "internals")
            if internals:
                lines += ["", "Current internals (live):", *(f"  • {item}" for item in internals)]

        if wanted("what_i_am") and self_state is not None and self_state.identity_commitments:
            lines += ["", "My commitments in this conversation:",
                      *(f"  • {commitment}" for commitment in self_state.identity_commitments[:3])]

        return _bounded_self_context(lines, room=MAX_OPERATIONAL_SELF_CONTEXT_CHARS)

    except _CHAT_PREFLIGHT_RECOVERABLE_ERRORS as exc:
        _emit_chat_fault(
            exc,
            action="continued without operational self context",
            severity="degraded",
            stage="operational_self_context.inject",
        )
        return ""

    finally:
        if unavailable:
            logger.info("Optional self evidence unavailable for this turn: %s", ", ".join(sorted(unavailable)))
        if timings:
            logger.info("Operational self evidence reads (ms): %s", timings)


__all__: list[Any] = ["inject_operational_self_context", "what_of_herself_bears"]
