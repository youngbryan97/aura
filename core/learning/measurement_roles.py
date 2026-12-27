"""Align measurements by the clauses they occupy, before looking at their values.

Infer a set of roles from the first complete case. Preserve which measurements
are conditions, which are reported, and both sides of each quantity. Only the
order of peers, grammatical question movement and presentation can vary.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.language.measured_speech import measured_speech
from core.language.quantity_relations import require_point_observations
from core.learning.measurement_words import measurement_text
from core.learning.prose_observations import read_named_values, valid_label
from core.learning.repeated_observations import PassageReading

_SLOT = re.compile(r"\bhow\s+(?:many|much)\b|(?<!\S)[+-]?[0-9]{1,10}(?!\S)", re.I)
_CONTEXT = re.compile(r"\b(?:with|given|for)\b", re.I)
_SEPARATOR = re.compile(r"\s*(?:[,;]\s*(?:and\b)?|\band\b)\s*", re.I)
_SENTENCE = re.compile(r"[^.?]+[.?]")
_AUXILIARY = re.compile(r"(?:(.+?) )?(do|does|did|will|can|is|are|was|were) (.+)")


@dataclass(frozen=True, slots=True)
class Role:
    context: str
    before: str
    after: str

    def name(self) -> str:
        return " ".join(part for part in (self.context, self.before, "□", self.after) if part)

    def identity(self) -> tuple[str, ...]:
        """Count an assignment once, even when its article, case or copula changes."""
        if not self.after:
            try:
                label, = read_named_values(self.before + " 0")
            except ValueError:
                pass
            else:
                return self.context, label
        return self.context, self.before.casefold(), self.after.casefold()


@dataclass(frozen=True, slots=True)
class _Reading:
    role: Role
    span: tuple[int, int]
    value: int | None


def _words(text: str, *, initial: bool = False) -> str:
    label = " ".join(text.split())
    if initial and label and label.split()[0].istitle():
        label = label[0].lower() + label[1:]
    if label and not valid_label(label.casefold()):
        raise ValueError("The measured phrase must be fully accounted for.")
    return label


def _clause(text: str, start: int, end: int, context: str) -> _Reading:
    chunk = text[start:end]
    slots = list(_SLOT.finditer(chunk))
    if len(slots) != 1:
        raise ValueError("Each clause must name exactly one quantity.")
    slot, = slots
    before = _words(chunk[:slot.start()], initial=not text[:start].rstrip() or text[:start].rstrip().endswith((".", "?")))
    after = _words(chunk[slot.end():])
    if not before and not after:
        raise ValueError("The quantity needs a role.")
    value = None if slot[0][0].isalpha() else int(slot[0])
    return _Reading(Role(context, before, after), (start + slot.start(), start + slot.end()), value)


def _peers(text: str, start: int, end: int, context: str) -> list[_Reading]:
    readings = []
    for separator in _SEPARATOR.finditer(text, start, end):
        readings.append(_clause(text, start, separator.start(), context))
        start = separator.end()
    readings.append(_clause(text, start, end, context))
    return readings


def _sentence(text: str, sentence: re.Match[str]) -> list[_Reading]:
    start, end = sentence.start(), sentence.end() - 1
    markers = list(_CONTEXT.finditer(text, start, end))
    if not markers:
        return _peers(text, start, end, "")
    if len(markers) != 1:
        raise ValueError("An observation needs one unambiguous condition boundary.")
    marker, = markers
    context = marker[0].casefold()
    if text[start:marker.start()].strip():
        # The outcome precedes the conditions. Only an optional separating
        # comma may intervene, never another unparsed instruction.
        main = text[start:marker.start()].rstrip().removesuffix(",")
        given = _peers(text, marker.end(), end, context)
        result = _clause(text, start, start + len(main), "")
    else:
        boundary = text.rfind(",", marker.end(), end)
        if boundary < 0:
            raise ValueError("Separate the conditions from the measured result.")
        given = _peers(text, marker.end(), boundary, context)
        result = _clause(text, boundary + 1, end, "")
    return [*given, result]


def _question_roles(role: Role) -> set[Role]:
    """Undo English auxiliary inversion, retaining the subject and unit."""
    if role.context:
        raise ValueError("A stated condition cannot become the missing outcome.")
    possible = {role}
    if role.before or not (match := _AUXILIARY.fullmatch(role.after)):
        return possible
    units, auxiliary, predicate = match.groups()
    if auxiliary in {"do", "does", "did"}:
        subject, space, verb = predicate.rpartition(" ")
        if not space:
            return possible
        forms = {verb}
        if auxiliary == "does":
            forms = {verb + ("es" if verb.endswith(("s", "sh", "ch", "x", "z")) else "s")}
            if verb.endswith("y"):
                forms = {verb[:-1] + "ies"}
        elif auxiliary == "did":
            forms = {verb + "ed"} if not verb.endswith("e") else set()
        prefixes = {f"{subject} {form}" for form in forms}
    elif auxiliary in {"will", "can"}:
        subject, space, verb = predicate.rpartition(" ")
        prefixes = {f"{subject} {auxiliary} {verb}"} if space else set()
    else:
        prefixes = {f"{predicate} {auxiliary}"}
    return possible | {Role("", prefix, units or "") for prefix in prefixes}


def has_explicit_measurements(text: str, passage: PassageReading) -> bool:
    """A repeated numeric frame must not erase the roles its first case declares.

    Inference already checked the same words and punctuation in every case.
    Keep multi-quantity phrases such as "3 beams of 5 lumens each" available
    to that reader when there is no individual clause for each value.
    """
    frame = ".".join(text.strip().split(".")[:passage.sentences_per_case]).casefold() + "."
    roles = set()
    directed = False
    for case in _SENTENCE.finditer(frame):
        try:
            quantities = _sentence(frame, case)
        except ValueError:
            continue
        for item in quantities:
            identity = item.role.identity()
            if identity in roles:
                raise ValueError("A repeated frame assigns multiple values to one measurement.")
            roles.add(identity)
            directed |= bool(item.role.context)
    return directed and passage.sentences_per_case == 1


def question_names_condition(text: str) -> bool:
    """Never recover an unknown in a condition by using a weaker positional frame."""
    last = measurement_text(text[text.rfind(".") + 1:]).text
    case = _SENTENCE.fullmatch(last.rstrip())
    if case is None:
        return False
    try:
        readings = _sentence(last, case)
    except ValueError:
        return False
    return any(reading.value is None and reading.role.context for reading in readings)


_LINKS = (
    re.compile(r"think of (.+?) as (.+)\.", re.I),
    re.compile(r"(?:when I say|by) (.+?),? I mean (.+)\.", re.I),
    re.compile(r"(.+?) (?:is|are) like (.+)\.", re.I),
)


def _link_label(phrase: str) -> str:
    from core.language.typography import quotation_spans

    if quotation_spans(phrase) == ((0, len(phrase)),):
        phrase = phrase[1:-1]
    if not valid_label(phrase.casefold()) or _CONTEXT.search(phrase) or _SLOT.search(phrase):
        raise ValueError("An analogy must name two complete roles.")
    return phrase


def measurement_role_link(sentence: str) -> tuple[str, str] | None:
    """Read a complete clause that relates two named measurements."""
    for form in _LINKS:
        if link := form.fullmatch(sentence.strip()):
            alias, name = link.groups()
            return _link_label(alias), _link_label(name)
    return None


def _partition(text: str, max_rows: int) -> tuple[list[re.Match[str]], tuple[tuple[str, str, int, int], ...]]:
    """Move just the question for alignment. Never sort or rewrite the evidence."""
    sentences = list(_SENTENCE.finditer(text))
    if "".join(sentence[0] for sentence in sentences) != text.rstrip():
        raise ValueError("The measurements must cover the whole problem.")
    examples = []
    links = []
    used = set()
    question = None
    for sentence in sentences:
        words = sentence[0].strip()
        if words.endswith("?"):
            question = sentence
            continue
        link = measurement_role_link(words)
        if link is None:
            examples.append(sentence)
            continue
        alias, name = link
        if alias == name or {alias, name} & used:
            raise ValueError("A role cannot participate in competing or chained analogies.")
        used.update((alias, name))
        links.append((alias, name, sentence.end() - len(words), sentence.end()))
    if question is None or not 2 <= len(examples) <= max_rows:
        raise ValueError("The measurements need observations and a single question.")
    return [*examples, question], tuple(links)


def _match_question(row: list[_Reading], roles: tuple[Role, ...], links: tuple) -> list[_Reading]:
    """Only whole, uniquely identified units may move. Preserve conditions and predicates."""
    names = [role.after for role in roles]
    translated = {alias: name for alias, name, _, _ in links}
    if any(alias in names or names.count(name) != 1 for alias, name in translated.items()):
        raise ValueError("A comparison must point to exactly one measured role.")
    matched = []
    consumed = set()
    for item in row:
        candidates = _question_roles(item.role) if item.value is None else {item.role}
        matches = []
        for candidate in candidates:
            label = candidate.after
            role = Role(candidate.context, candidate.before, translated.get(label, label))
            if role in roles:
                matches.append((role, label))
        if len(matches) != 1:
            raise ValueError("The question must identify one observed role per quantity.")
        (role, label), = matches
        if label in translated:
            consumed.add(label)
        matched.append(_Reading(role, item.span, item.value))
    if consumed != translated.keys():
        raise ValueError("Every stated comparison must participate in the question.")
    return matched


def _short_question(
    text: str, sentences: list[re.Match[str]], roles: tuple[Role, ...], links: tuple,
) -> tuple[list[_Reading], int]:
    """Resolve omitted frames only by unique unit and direction in the measured cases.

    E.g. '3 rolls. 5 cuts. How many pieces?' No reordering based on what a
    program would predict. Each fragment consumes its entire source sentence.
    """
    units = [role.after for role in roles]
    if not all(units) or len(set(units)) != len(units) or sum(not r.context for r in roles) != 1:
        raise ValueError("Incomplete clauses need unique units and one reported outcome.")
    aliases = {alias: name for alias, name, _, _ in links}
    if any(alias in units or name not in units for alias, name in aliases.items()):
        raise ValueError("Each alias must refer to exactly one unit.")
    given = []
    consumed = set()
    boundary = sentences[-1].end()
    for sentence in reversed(sentences):
        if sentence.end() != boundary:
            raise ValueError("The question fragments must be adjacent.")
        start, stop = sentence.start(), sentence.end() - 1
        boundary = start
        # An explicit marker still has to match the observed condition.
        marker = _CONTEXT.match(text, start + len(sentence[0]) - len(sentence[0].lstrip()))
        row = _peers(text, marker.end() if marker else start, stop, marker[0].casefold() if marker else "")
        for item in row:
            source = item.role
            name = aliases.get(source.after, source.after)
            if name not in units:
                raise ValueError("A fragment needs a complete observed unit.")
            role = roles[units.index(name)]
            if (item.value is None) != (not role.context):
                raise ValueError("Only the observed outcome can be unknown.")
            if source.context and source.context != role.context or source.before and source.before != role.before:
                raise ValueError("The stated parts of the measurement must agree.")
            if source.after in aliases:
                consumed.add(source.after)
            given.append(_Reading(role, item.span, item.value))
        if len(given) >= len(roles):
            break
    if consumed != aliases.keys() or len(given) != len(roles) or {item.role for item in given} != set(roles):
        raise ValueError("A fragment was unmatched or assigned twice.")
    return given, boundary


def align_measurements(
    text: str, *, max_inputs: int, max_rows: int, offset: int = 0, min_observations: int = 4,
) -> PassageReading:
    """Prove a one-to-one alignment of complete sentences with the inferred roles."""
    if len(text) > 4096 or text.count("?") != 1 or offset < 0:
        raise ValueError("The measurements need one question.")
    require_point_observations(text)
    speech = measured_speech(text)
    view = measurement_text(speech.text)
    text = view.text
    if view.boundaries:
        require_point_observations(text)
    if re.search(r"[0-9],[0-9]", text):
        raise ValueError("A comma inside a number cannot separate two measurements.")
    cases, links = _partition(text, max_rows + max_inputs)
    query = cases[-1]
    # A leading fragment can precede the question mark. A statement
    # after the question is necessarily an example. Use it as the frame
    # only if the first statement is incomplete, preserving field order.
    try:
        first = _sentence(text, cases[0])
    except ValueError:
        if cases[-2].start() < query.end():
            raise
        first = []
    following = next((case for case in cases[:-1] if case.start() >= query.end()), None)
    if following is not None and len(later := _sentence(text, following)) > len(first):
        first = later
    roles = tuple(item.role for item in first)
    if not 2 <= len(roles) <= max_inputs + 1 or len({role.identity() for role in roles}) != len(roles):
        raise ValueError("Each field needs a distinct, bounded role.")
    if min_observations < 4 and (sum(not role.context for role in roles) != 1
                                 or not all(valid_label(role.after) for role in roles)):
        raise ValueError("Sparse measurements require explicit conditions and labelled quantities.")
    query_start = query.start()
    recovered = False
    try:
        row = _match_question(_sentence(text, query), roles, links)
        if len(row) != len(roles):
            raise ValueError("The final sentence alone is incomplete.")
    except ValueError:
        # Only adjacent fragments immediately before the question can
        # supply a missing condition. Never borrow an earlier example.
        preceding = [s for s in cases[:-1] if s.end() <= query.start()]
        row, query_start = _short_question(text, [*preceding, query], roles, links)
        recovered = True
    examples = [s for s in cases[:-1] if s.end() <= query_start or s.start() >= query.end()]
    if not 2 <= min_observations <= len(examples) <= max_rows:
        raise ValueError("The question cannot count as evidence for itself.")
    records = [_sentence(text, sentence) for sentence in examples] + [row]
    aligned = []
    target = None
    for i, row in enumerate(records):
        assignments = {}
        for item in row:
            role = item.role
            if item.value is None:
                if i != len(records) - 1 or target is not None:
                    raise ValueError("Only the final measurement may have one unknown.")
                target = roles.index(role)
            if role in assignments:
                raise ValueError("A role was assigned twice in one case.")
            assignments[role] = item
        if assignments.keys() != set(roles):
            raise ValueError("Every case must have the same complete set of measurements.")
        aligned.append(tuple(assignments[role] for role in roles))
    if target is None:
        raise ValueError("No measured quantity was requested.")
    inputs = tuple(column for column in range(len(roles)) if column != target)
    for column in inputs:
        series = [row[column].value for row in aligned]
        if len(set(series[:-1])) == 1 and series[-1] != series[0]:
            raise ValueError("The question changes a fixed measurement.")
    inputs = tuple(column for column in inputs if len({row[column].value for row in aligned[:-1]}) > 1)
    values = tuple(tuple(row[column].value for column in inputs) for row in aligned)
    if len(set(values[:-1])) != len(records) - 1:
        raise ValueError("Supply distinct input measurements.")

    def source(index: int) -> int:
        return offset + view.original(index)

    return PassageReading(
        inputs=values, outputs=tuple(row[target].value for row in aligned[:-1]),
        spans=tuple(tuple((source(a), source(b)) for a, b in (item.span for item in row)) for row in aligned),
        input_columns=inputs, target_column=target, sentences_per_case=1,
        roles=tuple(role.name() for role in roles), units=tuple(role.after for role in roles),
        repairs=tuple(tuple(offset + pos for pos in edit) for edit in speech.repairs),
        opening_end=offset + speech.opening_end,
        correspondences=tuple((alias, name, source(a), source(b)) for alias, name, a, b in links),
        question_span=(source(query.end() - len(text[query_start:query.end()].lstrip())), source(query.end())),
        recovered_frame=recovered,
    )


def observed_measurements(
    text: str, *, max_inputs: int, max_rows: int, min_rows: int = 4,
) -> tuple[tuple[str, ...], str, list[dict], dict]:
    """Read a source sample without appending an invented question.

    An explicit condition determines input direction. Only a unique unit
    after every value can name a register. Keep the entire predicate for
    within-sample agreement, even though the new domain can use other verbs.
    """
    if not 0 < len(text) <= 4096 or "?" in text:
        raise ValueError("The source must contain only bounded observations.")
    require_point_observations(text)
    speech = measured_speech(text, punctuated_opening=True)
    opening = measured_speech(text)
    if opening.opening_end > speech.opening_end and _CONTEXT.match(opening.text, opening.opening_end):
        speech = opening
    view = measurement_text(speech.text)
    if view.boundaries:
        require_point_observations(view.text)
    cases = list(_SENTENCE.finditer(view.text))
    if not min_rows <= len(cases) <= max_rows or "".join(case[0] for case in cases) != view.text.rstrip():
        raise ValueError("The source must consist of complete measurements.")
    records = [_sentence(view.text, case) for case in cases]
    roles = tuple(item.role for item in records[0])
    targets = [role for role in roles if not role.context]
    if len(targets) != 1 or not 2 <= len(roles) <= max_inputs + 1:
        raise ValueError("The observed conditions must have a single outcome.")
    target = targets[0]
    ordered = (*sorted((role for role in roles if role.context), key=lambda r: r.after), target)
    names = tuple(role.after for role in ordered)
    if len(set(names)) != len(names) or not all(valid_label(name) for name in names):
        raise ValueError("Each measurement must carry a distinct unit name.")
    rows = []
    spans = []
    for case in records:
        assigned = {item.role: item for item in case}
        if len(assigned) != len(case) or set(assigned) != set(roles) or any(item.value is None for item in case):
            raise ValueError("A source observation changed or repeated a measured role.")
        rows.append({"inputs": [assigned[role].value for role in ordered[:-1]], "output": assigned[target].value})
        spans.append([list(view.span(assigned[role].span)) for role in ordered])
    return names[:-1], names[-1], rows, {
        **speech.evidence(), "roles": [role.name() for role in ordered], "value_spans": spans,
    }
