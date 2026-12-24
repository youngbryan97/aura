"""Bind the direction of measured pairs before fitting any calculation.

One question or a directed heading supplies the two roles. In each
observation a grammatical relation must tell us which literal was supplied
and which was returned. The order of the pair can change within one source.
No score, fit or predicted output can change that assignment.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.language.measured_speech import AccountedSpeech, measured_speech
from core.language.quantity_relations import require_point_observations
from core.language.word_forms import same_lexeme_inflected
from core.learning.measurement_words import MeasurementText, measurement_text
from core.learning.prose_observations import _INTEGER, _SEQUENCE, reported_value, valid_label
from core.learning.semantic_program_ir import SemanticValue, semantic_value_to_json

_LITERAL = re.compile(rf"{_SEQUENCE.pattern}|(?<![\w.+-]){_INTEGER}(?!\w|\.\d)")
_SENTENCE = re.compile(r"[^.?!;\n]+[.?!;\n]?")
# A heading is necessary to keep a program. A prediction can instead
# derive two anchors from the owner's question.
_HEADING = re.compile(r"(.+?)\s*(?:->|→)\s*(.+?):")
_ROLE = r"[^\W\d_]+(?: [^\W\d_]+){0,4}"
_PREDICATE = r"(?:show|print|return|produce|emit|display|yield|output|give|read)"
_QUESTION = re.compile(
    rf"(?:(?:can|could|would) you (?:work out|tell me|calculate) )?"
    rf"what(?: (?P<kind>order|sequence|value|number|list|result))? "
    rf"(?:(?:will|would|does) (?P<subject>{_ROLE})|(?P<embedded>{_ROLE}) (?:will|would)) "
    rf"(?P<verb>{_PREDICATE}) "
    rf"(?:(?:for|from|with) (?:(?P<input>{_ROLE}) )?|(?:if|when) i (?P<act>feed in|enter|supply|use|put in) )@$"
)
_NAMED = re.compile(rf"what (?:is|was|would be) (?:the )?(?P<out>{_ROLE}) "
                    rf"(?:for|with|when) (?:the )?(?P<name>[^\W\d_]+(?: [^\W\d_]+){{0,4}}?)(?: is| of| =)? @")
# Grammatical evidence of direction, independent of the computation.
_REPORT = r"(?:i (?:got|saw|recorded|measured|observed)|it (?:gave|returned|showed|read))"
_FROM = re.compile(rf"(?:{_REPORT} )?@ (?:from|for) @")
_FOR = re.compile(rf"(?:for|with) @,? {_REPORT} @")
_TRANSFORM = re.compile(r"@ (?:came (?:back|out) as|showed up as|turned into|became|gave|yielded|produced|returned|->|→) @")
_JOIN = re.compile(r"\s*(?:,\s*and\b|\band\b|,)\s+")
# Non-numeric context cannot silently consume a second instruction.
_CONTEXT = re.compile(rf"(?:(?:the|my) (?P<device>{_ROLE}) (?:keeps|has) a (?P<record>{_ROLE}) of {_ROLE}"
                      rf"|i (?:found|kept|dug up|checked) (?:the|my) (?P<notes>{_ROLE}))")
_SOURCE = re.compile(
    rf"(?:one more|another)(?: from (?:today|yesterday)(?: on (?:that|the same) (?P<device>{_ROLE}))?)?: "
)
_DIVIDER = re.compile(r"\s+([|:•⋮◇◆·※]{1,6})\s+")

# In a question with a pronominal subject the predicate itself can name
# the reading. Require the actual reports to establish the same relation.
_WORD = r"[^\W\d_]+"
_RELATION = re.compile(
    rf"(?:(?:any idea|do you know|can you tell me|could you tell me) )?"
    rf"what(?: number| value| list)? "
    rf"(?:(?:will|does|would|did) it|it(?:['’]ll| will| would| did)) (?P<verb>{_WORD}) "
    rf"(?:(?:if|when) i (?P<act>{_WORD}(?: in| on| into| up)?)|for|from|with) @"
)
_TRANSFORM_QUESTION = re.compile(
    rf"what(?: (?:value|number|list|result))? "
    rf"(?:(?:does|will|would|did) it (?P<direct>{_WORD}) @ (?P<marker>to|into)"
    rf"|(?:does|will|would|did) it (?:give|produce|return) (?:when|if) it (?P<indirect>{_WORD}) @)"
)
_ACTION_QUESTION = re.compile(
    rf"what(?: (?:value|number|list|result))? (?:will|would|did|do|should) i "
    rf"(?:get|see|receive|read) (?:if|when) i (?P<action>{_WORD}) @"
)
_CONVERSION = re.compile(
    rf"(?:(?P<actor>it|(?:the|my|our|a|an) {_ROLE}) )?(?:(?:also|even|then) )?"
    rf"(?P<verb>{_WORD}) @ (?P<marker>to|into) @",
)
_RECEPTION = r"(?:get|got|receive|received|see|saw|read|observed|recorded|measured)"
_GIVEN_ACTION = re.compile(rf"(?:when|after) i (?P<action>{_WORD}) @,? i {_RECEPTION} @")
_RECEIVED_FIRST = re.compile(rf"(?P<receiver>i {_RECEPTION} )?@ (?:when|after) i (?P<action>{_WORD}) @")
_SETUP = re.compile(rf"i (?:got (?:the|my) (?P<device>{_ROLE}) working|(?:tried|tested) (?:the|my) (?P<tested>{_ROLE}))")


@dataclass(frozen=True, slots=True)
class PairReading:
    field: str
    outcome: str
    rows: tuple[tuple[SemanticValue, SemanticValue], ...]
    spans: tuple[tuple[tuple[int, int], tuple[int, int]], ...]
    question: tuple[int, int] | None
    query: SemanticValue | None
    speech: AccountedSpeech
    layouts: tuple[tuple[str, bool], ...]
    relation: str = ""

    def evidence(self) -> dict:
        return {
            "schema": "aura.directed_pairs.v1", "field": self.field, "outcome": self.outcome,
            "value_spans": [[list(a), list(b)] for a, b in self.spans],
            "question_input": list(self.question) if self.question else None,
            **({"observed_predicate": self.relation} if self.relation else {}),
            "learned_columns": {symbol: [self.outcome, self.field] if reverse else [self.field, self.outcome]
                                for symbol, reverse in self.layouts},
            "cases": [[semantic_value_to_json(a), semantic_value_to_json(b)] for a, b in self.rows],
            **self.speech.evidence(),
        }


@dataclass(frozen=True, slots=True)
class _Frame:
    field: str
    outcome: str
    verb: str = ""
    action: str = ""
    relation: bool = False
    construction: str = ""
    marker: str = ""

    def direction(
        self, clause: str, records: set[str], devices: set[str], *,
        inherits: bool = False,
    ) -> tuple[bool, bool] | None:
        """Return (reversed, shares an anchor with the question)."""
        if self.relation and clause == f"{self.field} @ -> {self.outcome} @":
            return False, False
        if self.construction == "conversion":
            return _conversion_direction(self, clause, devices, inherits)
        if self.construction == "condition":
            clause = clause.removeprefix("then ")
            if given := _GIVEN_ACTION.fullmatch(clause):
                return (False, True) if same_lexeme_inflected(self.verb, given["action"]) else None
            if received := _RECEIVED_FIRST.fullmatch(clause):
                if (received["receiver"] or inherits) and same_lexeme_inflected(self.verb, received["action"]):
                    return True, bool(received["receiver"])
            return None
        if self.relation:
            return _relation_direction(self, clause)
        if same := re.fullmatch(rf"on the same (?P<device>{_ROLE}) i (?:also )?got @ from @", clause):
            if same["device"] in devices | {"machine", "device"}:
                return True, False
            return None
        if lead := _SOURCE.match(clause):
            if lead["device"] and lead["device"] not in devices:
                return None
            clause = clause[lead.end():]
        if any(clause == f"the {record} for @ reads @" for record in records):
            return False, False
        if _FROM.fullmatch(clause):
            return True, False
        if _FOR.fullmatch(clause):
            return False, False
        if _TRANSFORM.fullmatch(clause):
            return False, False
        if clause == f"{self.outcome} @ for {self.field} @":
            return True, True
        if clause in (f"{self.field} @ -> {self.outcome} @", f"{self.field} @ gave {self.outcome} @",
                      f"{self.field} @, {self.outcome} @"):
            return False, True
        if not self.verb:
            return None
        # The question supplies the missing verb. Preserve the object when
        # inflecting it. A verb from an unrelated question cannot anchor a pair.
        subject = re.escape(self.outcome)
        past = {"feed in": "fed in", "put in": "put in", "use": "used", "supply": "supplied",
                "give": "gave", "read": "read", "output": "output", "produce": "produced", "emit": "emitted"}
        action = past.get(self.action, self.action + "ed") if self.action else ""
        forms = {self.verb, self.verb + "s", past.get(self.verb, self.verb + "ed")}
        first, _, second = clause.partition("@")
        names = {"", self.field, "for", "the " + self.field}
        head = self.field.split()[-1]
        if head not in self.outcome.split():
            names.add(head)
        if action:
            names.update((action, "i " + action))
        if first.strip() not in names:
            return None
        tail = second.lstrip(", ")
        for form in forms:
            if ((first.strip() in {self.field, head} and tail == f"{form} as @")
                    or re.fullmatch(rf"(?:the )?{subject} {form} @", tail)):
                return False, True
        return None


def _role(phrase: str) -> str:
    if not valid_label(phrase):
        raise ValueError("A measurement needs an unambiguous role.")
    return phrase


def _conversion_direction(
    frame: _Frame, clause: str, devices: set[str], inherits: bool,
) -> tuple[bool, bool] | None:
    if reading := _CONVERSION.fullmatch(clause):
        if not same_lexeme_inflected(frame.verb, reading["verb"]):
            return None
        if frame.marker and frame.marker != reading["marker"]:
            return None
        actor = reading["actor"]
        if actor and actor != "it":
            name = _role(actor.split(" ", 1)[1])
            if devices and name not in devices:
                return None
            devices.add(name)
        return False, True
    markers = (frame.marker,) if frame.marker else ("to", "into")
    if inherits and clause in {f"@ {marker} @" for marker in markers}:
        return False, False
    return None


def _relation_direction(frame: _Frame, clause: str) -> tuple[bool, bool] | None:
    """Unify an utterance with the question before examining either number.

    The input may precede the predicate, or follow a reporting clause
    with an explicit source preposition. Adjacent reports can omit the
    subject. A new named subject cannot take over an existing relation.
    """
    clause = clause.removeprefix("then ")
    backwards = re.fullmatch(rf"it (?P<verb>{_WORD}) @ (?:for|from|with) @", clause)
    if backwards and same_lexeme_inflected(frame.verb, backwards["verb"]):
        return True, True
    reported = re.fullmatch(
        rf"(?:(?:i )?(?P<action>{_WORD})(?P<particle> in| on| into| up)? )?"
        rf"@(?:(?:,| and)? it)? (?P<verb>{_WORD}) @", clause,
    )
    if not reported or not same_lexeme_inflected(frame.verb, reported["verb"]):
        return None
    if reported["action"]:
        verb, _, particle = frame.action.partition(" ")
        if (not verb or not same_lexeme_inflected(verb, reported["action"])
                or particle != (reported["particle"] or "").strip()):
            return None
    return False, True


def _frame(question: str) -> _Frame:
    if named := _NAMED.fullmatch(question):
        return _Frame(_role(named["name"]), _role(named["out"]))
    if converted := _TRANSFORM_QUESTION.fullmatch(question):
        verb = _role(converted["direct"] or converted["indirect"])
        return _Frame("input", verb, verb=verb, relation=True,
                      construction="conversion", marker=converted["marker"] or "")
    if conditioned := _ACTION_QUESTION.fullmatch(question):
        return _Frame("input", "result", verb=_role(conditioned["action"]), relation=True, construction="condition")
    if relation := _RELATION.fullmatch(question):
        return _Frame("input", _role(relation["verb"]), relation["verb"], relation["act"] or "", True)
    if not (ask := _QUESTION.fullmatch(question)):
        raise ValueError("The question must identify one result and one input.")
    subject = ask["subject"] or ask["embedded"]
    name = re.sub(r"^(?:the|my|our) ", "", subject)
    field = ask["input"] or "input"
    return _Frame(_role(field), _role(name), ask["verb"], ask["act"] or "")


def _pieces(clause: str) -> list[str]:
    """Split only between complete pairs. Keep commas separating a pair's roles."""
    if "@" not in clause or clause.count("@") % 2:
        raise ValueError("An observation needs a complete pair.")
    pieces = []
    start = 0
    for boundary in _JOIN.finditer(clause):
        if clause[start:boundary.start()].count("@") == 2:
            pieces.append(clause[start:boundary.start()])
            start = boundary.end()
    pieces.append(clause[start:])
    if any(piece.count("@") != 2 for piece in pieces):
        raise ValueError("The boundaries of the measured pairs are unclear.")
    return pieces


def _columns(frame: _Frame, clause: str, layouts: dict[str, bool], *, learn: bool) -> bool | None:
    """Infer column order from named cells. Bare cells must inherit an earlier layout.

    No symbol here has a built-in direction. Each is local to this source.
    Values are still masked when a layout is learned or challenged.
    """
    parts = _DIVIDER.split(clause)
    if len(parts) == 1:
        return None
    if len(parts) != 3:
        raise ValueError("The record must have exactly two columns.")
    left, separator, right = parts

    def names(cell: str) -> set[str]:
        return {key for key in (frame.field, frame.outcome) if cell in {
            "@", f"{key} @", f"@ {key}", f"{key}=@",
        }}

    possible = {a == frame.outcome for a in names(left) for b in names(right) if a != b}
    if separator in layouts:
        if layouts[separator] not in possible:
            raise ValueError("The same column layout changes direction.")
        return layouts[separator]
    if not learn or len(possible) != 1 or "@" in (left, right):
        raise ValueError("An unfamiliar layout needs both role names before any omissions.")
    layouts[separator] = possible.pop()
    return layouts[separator]


def read_pairs(text: str, *, asking: bool, max_rows: int) -> PairReading:
    """Candidate syntax is decided from words and positions, never from fitting a rule."""
    if ("@" in text or len(text) > 4096 or text.count("?") != int(asking)
            or any(ch in text for ch in '"“”\x60!')):
        raise ValueError("The full source needs one clear observation task.")
    speech = measured_speech(text, punctuated_opening=True, lists=True)
    try:
        return _read_pairs(speech, MeasurementText(speech.text), asking, max_rows)
    except ValueError:
        view = measurement_text(speech.text)
        if not view.boundaries:
            raise
        return _read_pairs(speech, view, asking, max_rows)


def _read_pairs(speech: AccountedSpeech, view: MeasurementText, asking: bool, max_rows: int) -> PairReading:
    require_point_observations(view.text)
    literals = tuple(_LITERAL.finditer(view.text))
    paired = len(literals) - int(asking)
    if not 8 <= paired <= 2 * max_rows or paired % 2:
        raise ValueError("At least four complete observations must fit the reading budget.")
    masked = _LITERAL.sub("@", view.text)
    if re.search(r"[\d\[\]]", masked):
        raise ValueError("A measurement was only partly read.")
    items = []
    frame = None
    query = None
    records = set()
    devices = set()
    cursor = 0
    setup = False
    for match in _SENTENCE.finditer(masked):
        if masked[cursor:match.start()].strip():
            raise ValueError("There is material outside the reported readings.")
        cursor = match.end()
        body = " ".join(match[0].casefold().split())
        if not body:
            continue
        if body.endswith("?"):
            if body.count("@") != 1 or frame:
                raise ValueError("The question needs one input.")
            frame = _frame(body[:-1].strip())
            query = 2 * len(items)
            continue
        body = body.rstrip(".;").strip()
        if asking and not items and not setup and (trial := _SETUP.fullmatch(body)):
            _role(trial["device"] or trial["tested"])
            setup = True
            continue
        if not asking and not items and frame is None and (head := _HEADING.fullmatch(body)):
            frame = _Frame(*map(_role, head.groups()))
            continue
        if not items and (context := _CONTEXT.fullmatch(body)):
            if context["device"]:
                device = context["device"]
                devices.update((device, device.split()[-1]))
            record = context["record"] or context["notes"].split()[-1]
            records.add(record.removesuffix("s"))
            continue
        for within_sentence, clause in enumerate(_pieces(body)):
            index = len(items) * 2 + int(query is not None)
            items.append((clause, literals[index:index + 2], within_sentence))
    if (masked[cursor:].strip() or not frame or frame.field == frame.outcome
            or len(items) * 2 + int(asking) != len(literals) or (query is not None) != asking):
        raise ValueError("The statement does not specify a unique pair of roles.")

    def value(match: re.Match[str]) -> SemanticValue:
        v = reported_value(match[0])
        if v is None:
            raise ValueError("An observation contains an invalid literal.")
        return v

    linked = not asking
    anchors = 0
    action_seen = False
    if setup and not frame.relation:
        raise ValueError("The context does not establish a common measured predicate.")
    spans, rows = [], []
    layouts: dict[str, bool] = {}
    # When retaining a procedure, check rows cannot teach the source grammar.
    train = len(items)
    if not asking:
        from core.learning.observed_procedure import support_size

        train = support_size(len(items))
    inherited = False
    for number, (clause, pair, within_sentence) in enumerate(items):
        if len(pair) != 2:
            raise ValueError("A reported pair is incomplete.")
        order = None if frame.relation else _columns(frame, clause, layouts, learn=number < train)
        reading = (frame.direction(clause, records, devices, inherits=bool(within_sentence and inherited))
                   if order is None else (order, True))
        if not reading:
            raise ValueError("The direction of an observed pair is ambiguous.")
        reverse, shares_anchor = reading
        inherited = shares_anchor or (bool(within_sentence) and inherited)
        first, second = reversed(pair) if reverse else pair
        linked |= shares_anchor
        anchors += int(shares_anchor)
        if frame.relation and shares_anchor and not reverse:
            action_seen |= not clause.removeprefix("then ").startswith("@")
        rows.append((value(first), value(second)))
        spans.append((view.span(first.span()), view.span(second.span())))
    if frame.relation and frame.action and not action_seen:
        raise ValueError("The input action must occur in the reports.")
    if (not linked or (frame.relation and anchors < 2) or len({x for x, _ in rows}) != len(rows)
            or len({(type(x), type(y)) for x, y in rows}) != 1):
        raise ValueError("The observations need common roles, distinct inputs and consistent types.")
    request = literals[query] if query is not None else None
    given = value(request) if request else None
    if request and type(given) is not type(rows[0][0]):
        raise ValueError("The new input must have the observed type.")
    return PairReading(frame.field, frame.outcome, tuple(rows), tuple(spans),
                       view.span(request.span()) if request else None, given, speech, tuple(layouts.items()),
                       frame.verb if frame.relation else "")
