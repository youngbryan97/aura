"""Read attributed trials and explicitly complete choices from a plain-language account."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.finite_trace_model import (
    ActionInventoryObservation,
    FiniteTraceSpec,
    OutcomeInventoryObservation,
    StateObservation,
    TransitionObservation,
)
from core.language.typography import quotation_spans

if TYPE_CHECKING:
    from core.learning.constrained_wording import AnchoredForm, ConditionalField, RecordWordings
    from core.learning.paired_wording import LearnedWording

    TrialReading = LearnedWording | RecordWordings | AnchoredForm

_QUOTE = r'(?:"[^"\r\n]{1,96}"|“[^”\r\n]{1,96}”)'
_SEPARATOR = r"(?:\s*,\s*(?:(?:and|or)\s+)?|\s+(?:and|or)\s+)"
_LIST = rf"{_QUOTE}(?:{_SEPARATOR}{_QUOTE})*"
_TOKEN = re.compile(_QUOTE)
_QUESTION = re.compile(
    rf"(?:(?:how (?:can|do) I (?:guarantee|ensure) reaching)|can I guarantee reaching)"
    rf" (?P<goal>{_QUOTE}) (?:from|starting (?:at|from)) (?P<start>{_QUOTE})(?: given these trials)?\?",
    re.IGNORECASE,
)
_AVAILABLE = re.compile(
    rf"(?:at|in) (?P<state>{_QUOTE}),? (?:the (?:only|full set of) (?:choices|controls|actions) (?:was|were|is|are)"
    rf"|I could (?:only|choose only)) (?P<items>{_LIST})\.",
    re.IGNORECASE,
)
_STOPPED = re.compile(
    rf"(?:(?:at|in) (?P<state>{_QUOTE}),? (?:the trial (?:ended|stopped)|there (?:are|were) no (?:controls|choices|actions))"
    rf"|(?P<after>{_QUOTE}) was an end state)\.",
    re.IGNORECASE,
)
_ATTEMPT = (
    re.compile(
        rf"(?:at|in|from) (?P<state>{_QUOTE}),? I (?:tried|chose|selected|used) (?P<action>{_QUOTE})"
        rf" and (?:reached|got to|ended up at|landed in) (?P<after>{_QUOTE})\.",
        re.IGNORECASE,
    ),
    re.compile(
        rf"when I (?:tried|chose|selected|used) (?P<action>{_QUOTE}) (?:at|in|from) (?P<state>{_QUOTE}),? "
        rf"I (?:reached|got to|ended up at|landed in) (?P<after>{_QUOTE})\.",
        re.IGNORECASE,
    ),
)
_OUTCOMES = re.compile(
    rf"(?:at|in) (?P<state>{_QUOTE}),? (?P<action>{_QUOTE}) (?:can|could) only (?:lead to|reach) "
    rf"(?P<items>{_LIST})\.",
    re.IGNORECASE,
)


_ARRIVAL = re.compile(
    rf"(?:I (?:reached|got to|landed in|ended up at)|it (?:led|took) me to) (?P<after>{_QUOTE})\.?",
    re.IGNORECASE,
)
_INVENTORY = re.compile(rf"only (?P<items>{_LIST})\.?", re.IGNORECASE)
_TRANSLATION = re.compile(r"Entry (?P<number>[1-9]\d?) means (?P<report>.+)", re.IGNORECASE)
_SEPARATE = "Separate trial: "
_TRIAL_LOG = re.compile(
    r"(?:(?P<continuous>my (?:continuous|uninterrupted) trial (?:log|notes|records)"
    r"|I (?:logged|recorded) (?:one|a single) (?:continuous|uninterrupted) run)"
    r"|my (?:trial (?:log|notes|records)|recorded trials)|I (?:logged|recorded) these trials)\s*:\s*",
    re.IGNORECASE,
)


def possible_trial_reply(text: str) -> bool:
    """A whole trial report or an answer fragment with a named observation."""
    if len(text) > 4096 or ('"' not in text and "“" not in text):
        return False
    words = text.strip()
    return any(form.fullmatch(words + ".") for form in _ATTEMPT) or any(form.fullmatch(words) for form in (
        _ARRIVAL, _INVENTORY, *_ATTEMPT, _AVAILABLE, _STOPPED, _OUTCOMES,
    ))


def possible_trial_shorthand(text: str) -> bool:
    """Bound the candidate. Only replay against the learned form can accept it."""
    words = text.strip()
    if not 0 < len(words) <= 256 or not words.isprintable():
        return False
    bare = _TOKEN.sub(" label ", words.removesuffix("."))
    return not any(mark in bare for mark in ".?!") and len(re.findall(r"\w+", bare)) >= 3


def possible_trial_transfer(text: str) -> bool:
    """Look for a whole trial question with a local paired translation."""
    if len(text) > 4096 or "?" not in text:
        return False
    sentences = _sentences(text.strip(), layout=True)
    paired = (" (" in text and ")" in text) or any(_TRANSLATION.fullmatch(row) for row in sentences)
    return paired and any(_QUESTION.fullmatch(sentence) for sentence in sentences)


def with_trial_reply(account: str, reply: str) -> str:
    """Keep the end of an unpunctuated note when attaching a new observation."""
    separator = " " if account.rstrip().endswith((".", "?", "!")) else "\n"
    if not _TRANSLATION.fullmatch(reply) and not any(
        form.fullmatch(reply) for form in (_AVAILABLE, _STOPPED, _OUTCOMES)
    ) and any((header := _TRIAL_LOG.match(row)) and header["continuous"]
              for row in _sentences(account, layout=True)):
        # A reply about a missing choice need not start where the
        # original run finished. Keep it out of syntax induction.
        reply = _SEPARATE + reply
    return account + separator + reply


def trial_question(gap: dict[str, Any] | None) -> str:
    if not gap:
        return ""
    if gap.get("kind") == "translate_record":
        return (f"Entry {gap['entry']} ({gap['record']!r}) has more than one possible reading. "
                "Where did you start, what did you try, and where did you end up in that entry?")
    place, control, kind = gap["state"], gap.get("action"), gap["kind"]
    if kind in ("observe", "observe_outcome"):
        return f"Which state did you reach when you tried {control!r} at {place!r}?"
    if kind in ("observe_actions", "observe_state"):
        return f"Which controls were available at {place!r}, or did the trial end there?"
    if kind in ("observe_outcome_inventory", "reconcile"):
        return f"What are all the possible outcomes of {control!r} at {place!r}?"
    return ""


def _quote(label: str) -> str | None:
    if '"' not in label:
        return f'"{label}"'
    if "”" not in label and "“" not in label:
        return f"“{label}”"
    return None


def trial_reply(words: str, gap: dict[str, Any] | None) -> str | None:
    """Only the requested slots can be borrowed. A new outcome comes from the owner."""
    if not gap or not possible_trial_reply(words):
        return None
    words = words.strip()
    if any(form.fullmatch(words + ".") for form in _ATTEMPT):
        words += "."
    if gap.get("kind") == "translate_record":
        if any(form.fullmatch(words) for form in _ATTEMPT):
            return f"Entry {gap['entry']} means {words}"
        return None
    state, action, kind = gap["state"], gap.get("action"), gap["kind"]
    place, control = _quote(state), _quote(action) if action else None
    forms: tuple[re.Pattern[str], ...]
    if kind in ("observe", "observe_outcome"):
        forms = _ATTEMPT
        if (result := _ARRIVAL.fullmatch(words)) and place and control:
            words = f'At {place} I tried {control} and reached {result["after"]}.'
    elif kind in ("observe_actions", "observe_state"):
        forms = (_AVAILABLE, _STOPPED)
        if (items := _INVENTORY.fullmatch(words)) and place:
            words = f'At {place} the only controls were {items["items"]}.'
    elif kind in ("observe_outcome_inventory", "reconcile"):
        forms = (_OUTCOMES,)
        if (items := _INVENTORY.fullmatch(words)) and place and control:
            words = f'At {place} {control} can only reach {items["items"]}.'
    else:
        return None
    for form in forms:
        if match := form.fullmatch(words):
            try:
                if _label(match["state"] or match["after"]) != state:
                    return None
                if action and _label(match["action"]) != action:
                    return None
            except ValueError:
                return None
            return words
    return None


def learned_trial_reply(
    words: str, gap: dict[str, Any] | None, original_account: str, *, wording_source: str | None = None,
) -> str | None:
    """Recover only the new trial answering the last checked observation request."""
    from core.language.action_authority import action_source
    from core.learning.constrained_wording import AnchoredForm

    if (not gap or gap.get("kind") not in {"observe", "observe_outcome"}
            or not possible_trial_shorthand(words) or not action_source(words).allows(0, len(words))):
        return None
    earlier = checked_trial_wording(wording_source) if wording_source is not None else None
    if wording_source is not None and earlier is None:
        return None
    decoded = _decode_account(original_account, earlier=earlier)
    if decoded is None or (wording := decoded[2]) is None or isinstance(wording, AnchoredForm):
        return None
    phrase = words.strip().removesuffix(".")
    try:
        event = TransitionObservation.model_validate(wording.read(phrase))
    except ValueError:
        return None
    if event.before != gap["state"] or event.action != gap["action"] or event.after not in decoded[0].states:
        return None
    # Keep the report in its own words. Converting it to an explicit trial
    # would promote a learned reading to an independent training example.
    sentence = phrase + "."
    if possible_trial_reply(sentence):
        return None
    replay = _decode_account(with_trial_reply(original_account, sentence), earlier=earlier)
    if (replay is None or replay[2] != wording
            or replay[0].observations != [*decoded[0].observations, event]):
        return None
    return sentence


class TransitionAccount(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(min_length=1, max_length=4096)
    wording_source: str | None = Field(default=None, min_length=1, max_length=4096)


def transition_account_source(text: str) -> dict[str, str] | None:
    # Delivered dialogue trims outer whitespace. Hash the same account on
    # the first read and on replay, preserving every character within it.
    return {"text": text.strip()} if account_reading(text) is not None else None


def _label(quoted: str) -> str:
    words = quoted[1:-1].strip()
    if words and words.isprintable():
        return words
    raise ValueError("a state or control needs an exact name")


def _sentences(text: str, *, layout: bool = False) -> tuple[str, ...]:
    """Punctuation inside actual labels stays part of the label."""
    protected = quotation_spans(text, include_unclosed=True)
    cursor = 0
    sentences = []
    pattern = r"[.?!;]|\r\n|[\n\r]" if layout else r"[.?!]"
    for stop in re.finditer(pattern, text):
        if any(start <= stop.start() < end for start, end in protected):
            continue
        mark = stop[0]
        if mark not in ".?!":
            row = text[cursor:stop.start()].strip()
            if mark != ";" and _TRIAL_LOG.fullmatch(row):
                # Leave a heading on its own line attached to the first record.
                continue
            if row:
                sentences.append(row + ".")
            elif mark == ";":
                return ()
        else:
            sentences.append(text[cursor:stop.end()].strip())
        cursor = stop.end()
    if tail := text[cursor:].strip():
        if not layout:
            return ()
        sentences.append(tail + ".")
    return tuple(sentences)


def _log_domains(
    inventories: list[ActionInventoryObservation], stopped: set[str],
) -> tuple[dict[str, set[str]], set[tuple[str, str]]]:
    choices: dict[str, set[str]] = {}
    for inventory in inventories:
        state, actions = inventory.state, set(inventory.actions)
        if state in stopped or len(actions) != len(inventory.actions) or choices.setdefault(state, actions) != actions:
            raise ValueError("The control inventories disagree.")
    legal = {(place, action) for place, actions in choices.items() for action in actions}
    fields = {"before": set(choices), "action": {action for _, action in legal}, "after": choices.keys() | stopped}
    return fields, legal


def _outcome_limits(
    outcomes: list[OutcomeInventoryObservation], legal: set[tuple[str, str]],
) -> ConditionalField:
    from core.learning.constrained_wording import ConditionalField

    # A listed set can rule out an interpretation. A choice with no
    # outcome inventory gives no information about its target.
    cases: dict[tuple[str, ...], frozenset[str]] = {}
    for outcome in outcomes:
        pair = outcome.state, outcome.action
        labels = frozenset(outcome.successors)
        if pair not in legal or cases.setdefault(pair, labels) != labels:
            raise ValueError("The outcome inventories disagree with each other or with the controls.")
    return ConditionalField(("before", "action"), "after", cases)


def _logged_wording(
    inventories: list[ActionInventoryObservation], stopped: set[str], records: list[str],
    outcomes: list[OutcomeInventoryObservation], *, continuous: bool, translations: dict[int, dict[str, str]],
) -> RecordWordings:
    from core.learning.constrained_wording import infer_record_wordings

    fields, legal = _log_domains(inventories, stopped)
    relations: dict[tuple[str, ...], set[tuple[str, str]]] = {("before", "action"): legal}
    links = (("after", "before"),) if continuous else ()
    try:
        return infer_record_wordings(fields, relations, records, adjacent_fields=links, translations=translations)
    except ValueError:
        if not outcomes:
            raise
    guard = _outcome_limits(outcomes, legal)
    return infer_record_wordings(fields, relations, records, conditional_fields=(guard,),
                                 adjacent_fields=links, translations=translations)


@dataclass(frozen=True)
class TranslationNeeded:
    """A particular entry where two surviving readings predict different roles."""

    entry: int
    record: str


def _read_trials(
    sentences: tuple[str, ...], *, start: str, goal: str, question_at: int, earlier: TrialReading | None = None,
) -> tuple[FiniteTraceSpec, str, TrialReading | None] | TranslationNeeded | None:
    from core.learning.constrained_wording import AnchoredForm, anchored_run
    from core.learning.paired_wording import LearnedWording, learn_wording

    names = set()
    observed: list[TransitionObservation] = []
    stopped = set()
    inventories = []
    outcomes = []
    examples: list[tuple[tuple[str, ...], str]] = []
    unknown: list[str] = []
    log = False
    continuous = False
    anchor = None
    anchor_index = -1
    separate: list[str] = []
    translations: dict[int, dict[str, str]] = {}
    explanation = ""
    wording: TrialReading | None = None
    for position, sentence in enumerate(sentences):
        if header := _TRIAL_LOG.match(sentence):
            if log or observed or unknown or not sentence.endswith("."):
                return None
            log = True
            continuous = bool(header["continuous"])
            first = sentence[header.end():]
            if continuous and (event := next((m for form in _ATTEMPT if (m := form.fullmatch(first))), None)):
                anchor = {"before": _label(event["state"]), "action": _label(event["action"]),
                          "after": _label(event["after"])}
                anchor_index = position
            else:
                unknown.append(first[:-1])
        elif continuous and sentence.startswith(_SEPARATE) and sentence.endswith("."):
            separate.append(sentence[len(_SEPARATE):])
        elif log and (reference := _TRANSLATION.fullmatch(sentence)):
            # In a linked run the full first trial already occupies entry one.
            index = int(reference["number"]) - 1 - int(anchor is not None)
            event = next((one for form in _ATTEMPT if (one := form.fullmatch(reference["report"]))), None)
            if event is None or index in translations or not 0 <= index < len(unknown):
                return None
            translations[index] = {"before": _label(event["state"]), "action": _label(event["action"]),
                                   "after": _label(event["after"])}
        elif match := _AVAILABLE.fullmatch(sentence):
            state = _label(match["state"])
            items = [_label(item[0]) for item in _TOKEN.finditer(match["items"])]
            inventories.append(ActionInventoryObservation(state=state, actions=items))
            names.add(state)
        elif match := _STOPPED.fullmatch(sentence):
            state = _label(match["state"] or match["after"])
            names.add(state)
            stopped.add(state)
        elif match := _OUTCOMES.fullmatch(sentence):
            state, action = _label(match["state"]), _label(match["action"])
            items = [_label(item[0]) for item in _TOKEN.finditer(match["items"])]
            outcomes.append(OutcomeInventoryObservation(state=state, action=action, successors=items))
        elif match := next((one for form in _ATTEMPT if (one := form.fullmatch(sentence)) is not None), None):
            state, action, after = (_label(match[field]) for field in ("state", "action", "after"))
            observed.append(TransitionObservation(before=state, action=action, after=after))
            names.update((state, after))
        elif sentence.endswith(").") and " (" in sentence:
            long, _, short = sentence[:-2].rpartition(" (")
            event = next((one for form in _ATTEMPT if (one := form.fullmatch(long + "."))), None)
            if event is None:
                return None
            state, action, after = (_label(event[field]) for field in ("state", "action", "after"))
            examples.append(((state, action, after), short))
            observed.append(TransitionObservation(before=state, action=action, after=after))
            names.update((state, after))
        elif sentence.endswith("."):
            if separate or (anchor and (position != anchor_index + 1 + len(unknown)
                                        or anchor_index < question_at <= position)):
                return None
            unknown.append(sentence[:-1])
        else:
            return None
    if anchor and not unknown:
        return None
    if isinstance(earlier, AnchoredForm) and not anchor:
        return None
    if earlier is not None and not isinstance(earlier, AnchoredForm):
        # The earlier account provides syntax alone. Require an independent
        # local translation and at least one additional record to read.
        if log or not examples or not unknown:
            return None
        from core.learning.constrained_wording import RecordWordings, recheck_record_wordings

        available = {(item.state, action) for item in inventories for action in item.actions}
        sources = {item.state for item in inventories}
        labels = sources | stopped
        if start not in labels or sources & stopped:
            return None
        forms = earlier.forms if isinstance(earlier, RecordWordings) else (earlier,)
        # A full report can reveal a destination whose controls are still
        # unknown. Only inventoried labels can ground a translation or shorthand.
        domains = {"before": sources, "action": {a for _, a in available}, "after": labels}
        wording = recheck_record_wordings(forms, domains, examples)
        remaining = set(wording.forms)
        for phrase in unknown:
            form, event = wording.match(phrase)
            trial = TransitionObservation.model_validate(event)
            if trial not in observed:
                remaining.discard(form)
            observed.append(trial)
        if remaining:
            return None
        if any((row.before, row.action) not in available for row in observed):
            return None
        order = " / ".join(", ".join(role for _, role, _ in form.bindings) for form in wording.forms)
        noun = "order" if len(wording.forms) == 1 else "orders"
        explanation = (f"I checked the earlier field {noun} ({order}) against the new paired evidence. "
                       "I used only this account's controls and observations for the policy. ")
    elif examples or unknown:
        controls = {item for reading in inventories for item in reading.actions}
        controls.update(trial.action for trial in observed)
        if anchor:
            if observed or examples or set(translations) != ({0} if earlier is not None else set()):
                return None
            fields, legal = _log_domains(inventories, stopped)
            if start not in fields["after"]:
                return None
            limits = (_outcome_limits(outcomes, legal),) if outcomes else ()
            wording, chain = anchored_run(
                fields, {("before", "action"): legal}, unknown, anchor=anchor, link=("after", "before"),
                conditional_fields=limits, previous=earlier, translation=translations.get(0),
            )
            observed.extend(TransitionObservation.model_validate(row) for row in chain)
            unknown.clear()
            order = ", ".join(wording.order)
            explanation = (f"I read each short entry as {order}. I assumed the continuous run carried each "
                           "result forward as the next starting state, beginning with the full trial. ")
            if earlier is None:
                explanation += "I inferred the order from two short entries and checked the rest separately. "
            else:
                explanation += "I checked the earlier field order against your translation and the remaining entries. "
        elif log:
            # Later, fully worded answers to a gap are observations only.
            # They cannot participate in choosing the log's field order.
            if examples or start not in stopped | {item.state for item in inventories}:
                return None
            # Explicit trials are collected separately. Linking across
            # such a trial would invent an adjacency in the raw report.
            if continuous and observed:
                return None
            from core.learning.constrained_wording import AmbiguousRecord

            try:
                wording = _logged_wording(inventories, stopped, unknown, outcomes,
                                          continuous=continuous, translations=translations)
            except AmbiguousRecord as ambiguity:
                if goal in stopped:
                    return TranslationNeeded(ambiguity.index + 1, unknown[ambiguity.index])
                return None
            constraints = "the available controls and stated outcome limits" if wording.conditions else "the available controls"
            if translations:
                constraints += " and your explanation of " + ", ".join(f"entry {i + 1}" for i in translations)
            orders = [", ".join(role for _, role, _ in form.bindings) for form in wording.forms]
            if continuous:
                listed = " / ".join(orders)
                explanation = (f"In order of first appearance, the fields are {listed}. "
                               f"I used {constraints} and your report of a continuous run. "
                               "Each result must be the next starting state. Only one assignment fits "
                               "the first two entries of each wording. I checked the remaining entries separately. ")
            elif len(orders) == 1:
                explanation = (f"The fields give {orders[0]}, in that order. "
                               "I assumed each log entry describes one trial in the same order. "
                               f"Only one order fits {constraints} in the first two entries. "
                               "I checked that order against the remaining entries. ")
            else:
                listed = " / ".join(orders)
                explanation = (f"I found {len(orders)} recurring wordings. In order of first appearance, "
                               f"their fields are {listed}. I assumed one trial per entry. "
                               f"For each wording only one order fits {constraints} in its "
                               "first two entries. I checked it against the remaining entries. ")
        elif examples:
            inventory_names = stopped | {item.state for item in inventories} | {
                action for item in inventories for action in item.actions
            }
            wording = learn_wording(("before", "action", "after"), examples, names=frozenset(inventory_names))
            wording.require_asserted()
            explanation = f"I inferred this from {len(examples) - 1} paired trials and checked it on another. "
        else:
            from core.learning.parallel_wording import align_observations

            # Neither the question nor an inferred trial may introduce
            # a label needed to read another observation.
            places = stopped | {item.state for item in inventories} | {
                state for trial in observed for state in (trial.before, trial.after)
            }
            aligned = align_observations(
                {"before": places, "action": controls, "after": places},
                [(trial.before, trial.action, trial.after) for trial in observed], unknown,
            )
            wording = aligned.wording
            duplicate = {j for _, j in aligned.matches}
            unknown = [words for i, words in enumerate(unknown) if i not in duplicate]
            explanation = (f"I matched {len(aligned.matches)} records by their labels and checked the wording on "
                           "one held apart. This assumes the same wording reports the same kind of trial throughout. ")
        for phrase in unknown:
            if wording is None or isinstance(wording, AnchoredForm):
                return None
            trial = TransitionObservation.model_validate(wording.read(phrase))
            if trial.before not in names or trial.after not in names or trial.action not in controls:
                return None
            observed.append(trial)
        for report in separate:
            attempt = next((one for form in _ATTEMPT if (one := form.fullmatch(report))), None)
            if attempt is None:
                if wording is None or isinstance(wording, AnchoredForm):
                    return None
                trial = TransitionObservation.model_validate(wording.read(report[:-1]))
            else:
                trial = TransitionObservation(before=_label(attempt["state"]), action=_label(attempt["action"]),
                                              after=_label(attempt["after"]))
            if trial.before not in names or trial.action not in controls:
                return None
            names.add(trial.after)
            observed.append(trial)
        if not log:
            if not isinstance(wording, LearnedWording):
                return None
            order = ", ".join(role for _, role, _ in wording.bindings)
            explanation = f"The changing words give {order}, in that order. " + explanation
    if not observed:
        return None
    # Being asked to reach a label cannot supply an observation of a
    # completed trial there. An unobserved goal retains its inventory gap.
    if goal not in stopped:
        return None
    states = {name: StateObservation(
        observation=name, terminal=(1 if name == goal else -1) if name in stopped else None,
    ) for name in sorted(names | {start, goal})}
    spec = FiniteTraceSpec(start=start, states=states, observations=observed, action_inventories=inventories,
                          outcome_inventories=outcomes, require_outcome_inventories=bool(outcomes),
                          show_policy=True)
    return spec, explanation, wording


def read_transition_account(text: str) -> dict[str, Any] | None:
    """Compile complete narrative clauses into the shared finite-world form."""
    parsed = decode_account(text)
    return parsed[0].model_dump(mode="json") if parsed else None


def decode_account(text: str, *, wording_source: str | None = None) -> tuple[FiniteTraceSpec, str] | None:
    parsed = account_reading(text, wording_source=wording_source)
    return (parsed[0], parsed[1]) if isinstance(parsed, tuple) else None


def account_reading(
    text: str, *, wording_source: str | None = None,
) -> tuple[FiniteTraceSpec, str, TrialReading | None] | TranslationNeeded | None:
    earlier = checked_trial_wording(wording_source) if wording_source is not None else None
    if wording_source is not None and earlier is None:
        return None
    return _parse_trials(text, earlier=earlier)


def checked_trial_wording(text: str) -> TrialReading | None:
    """Recover the form only after independently proving the source policy."""
    from core.cognition.finite_trace_model import learn_finite_trace

    source = _decode_account(text)
    if source is None or source[2] is None:
        return None
    try:
        proof = learn_finite_trace(source[0], retain_outcomes=False)
    except ValueError:
        return None
    return source[2] if proof.get("status") == "proved" else None


def has_checked_trial_wording(text: str) -> bool:
    """Require an independent complete policy and an induced record reading."""
    return checked_trial_wording(text) is not None


def _decode_account(
    text: str, *, earlier: TrialReading | None = None,
) -> tuple[FiniteTraceSpec, str, TrialReading | None] | None:
    result = _parse_trials(text, earlier=earlier)
    return result if isinstance(result, tuple) else None


def _parse_trials(
    text: str, *, earlier: TrialReading | None = None,
) -> tuple[FiniteTraceSpec, str, TrialReading | None] | TranslationNeeded | None:
    if len(text) > 4096 or text.count('"') + text.count("“") < 8 or "?" not in text:
        return None
    text = text.strip()
    messages = _read_account_sentences(_sentences(text), earlier)
    if messages is None and any(mark in text for mark in (";", "\n", "\r")):
        messages = _read_account_sentences(_sentences(text, layout=True), earlier)
    return messages


def _read_account_sentences(
    sentences: tuple[str, ...], earlier: TrialReading | None,
) -> tuple[FiniteTraceSpec, str, TrialReading | None] | TranslationNeeded | None:
    if not 3 <= len(sentences) <= 48:
        return None
    questions = [(index, match) for index, sentence in enumerate(sentences)
                 if (match := _QUESTION.fullmatch(sentence)) is not None]
    if len(questions) != 1:
        return None
    index, question = questions[0]
    try:
        return _read_trials(
            sentences[:index] + sentences[index + 1:],
            start=_label(question["start"]), goal=_label(question["goal"]), question_at=index, earlier=earlier,
        )
    except ValueError:
        return None
