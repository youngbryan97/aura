"""Use a speaker's local column order to bind abbreviated measurement rows.

Rows have to say which side was returned. Named settings in the question
can arrive in another order. Arithmetic never chooses the column mapping.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.language.measured_speech import AccountedSpeech, measured_speech
from core.language.quantity_relations import require_point_observations
from core.learning.learned_layout import (
    LayoutGap,
    LearnedLayout,
    compact_question,
    learn_layout,
    record_spans,
)
from core.learning.measurement_words import MeasurementText, measurement_text
from core.learning.prose_observations import _INTEGER, valid_label
from core.learning.repeated_observations import PassageReading

_WORD = r"[^\W\d_]{1,40}"
_PHRASE = rf"{_WORD}(?:[ \t]+{_WORD}){{0,4}}?"
_FIELDS = rf"{_PHRASE}(?:[ \t]*[/,|][ \t]*{_PHRASE}){{1,7}}"
_ORDER = re.compile(
    rf"(?:(?:my|the|our) {_WORD} )?in (?P<names>{_FIELDS}) order"
    rf"(?: (?:reads|says))?(?:\s*:\s*|\s+)"
    rf"|(?:inputs? )?(?P<open>\()?(?P<columns>{_FIELDS})(?(open)\))\s*(?:->|→)\s*(?P<out>{_PHRASE})\s*:\s*",
    re.I,
)
_ORDER_SENTENCE = re.compile(
    rf"(?:(?:each|every|a|the) (?:pair|triple|tuple|row)(?: in (?:the |my )?(?P<ledger>{_PHRASE}))?"
    rf" (?:lists?|gives?|shows?)"
    rf"|(?:the|my|our) (?P<record>{_PHRASE}) (?:lists|records|gives|shows)"
    rf"|(?:the|my|our) (?P<table>{_PHRASE}) (?:uses|records) (?:pairs|triples|tuples|rows) that (?:list|give|show)) "
    r"(?P<roles>[^.?!\n()]{1,220})\.\s*", re.I,
)
_ORDER_HINT = re.compile(r" (?:in (?:that|this) order|in each (?:pair|triple|tuple|row))\s*$", re.I)
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")
_ALIASES = re.compile(
    rf"(?:(?:at|in|on) (?:the )?{_WORD},? )?(?:i|we|they) call (?P<body>[^.?!\n]{{1,360}})\.\s*", re.I,
)
_ALIAS = re.compile(rf"(?:the )?(?P<label>{_PHRASE}) (?:a |an )?(?P<name>{_WORD})", re.I)
_TUPLE = rf"\(\s*{_INTEGER}(?:\s*,\s*{_INTEGER}){{1,7}}\s*\)"
_ROW_END = r"(?P<end>\s*(?:;|[,.](?!\d))\s*(?:and\s+)?|\s+and\s+|\s*\n\s*|\s*$)"
_ROW = re.compile(
    rf"(?:(?P<before>{_TUPLE})\s*(?:→|->|\bgave\b|\byielded\b|\breturned\b)\s*(?P<after>{_INTEGER})"
    rf"|(?P<output>{_INTEGER})\s+(?:for|from)\s+(?P<inputs>{_TUPLE}))"
    + _ROW_END, re.I,
)
# A result label belongs to the report, independent of which value came first.
_RESULT = rf"(?:the (?P<label>{_PHRASE})|(?P<pronoun>it))"
_LABELED_ROWS = tuple(
    re.compile(form + _ROW_END, re.I)
    for form in (
        rf"{_RESULT} (?:is|was) (?P<output>{_INTEGER}) (?:for|from) (?P<inputs>{_TUPLE})",
        rf"{_RESULT} (?:for|from) (?P<inputs>{_TUPLE}) (?:is|was) (?P<output>{_INTEGER})",
        rf"for (?P<inputs>{_TUPLE}),? (?:{_RESULT} (?:is|was) )?(?P<output>{_INTEGER})",
    )
)
_FIELD = re.compile(
    rf"(?:(?:the )?(?P<name>{_PHRASE})(?:\s*[:=]\s*|(?:['’]s| is| are)? (?:down at |up at |at |on |set to )?[ \t]*)"
    rf"(?P<value>{_INTEGER})|(?P<number>{_INTEGER})[ \t]+(?P<following>{_PHRASE}))"
    r"(?:\s*,\s*(?:and )?|\s+and\s+|$)", re.I,
)
_QUERY = re.compile(
    rf"(?:what(?: is|['’]s| would be) (?:the )?(?P<out>{_PHRASE}) (?:for|when|with) (?P<after>.+)"
    rf"|what (?P<asked_result>{_PHRASE}) (?:will|would|should) i (?:get|see) (?:for|with) (?P<measurements>.+)"
    rf"|(?:now |with |if )?(?P<before>.+), (?:what (?:will|should|would) i (?:see|get)"
    rf"|what(?: is|['’]s) (?:the )?(?P<target>{_PHRASE})))\?", re.I,
)


def _name(text: str) -> str:
    label = " ".join(text.lower().split())
    if not valid_label(label):
        raise ValueError("Each column needs a distinct role.")
    return label


def _described_order(text: str) -> tuple[str, ...]:
    """The speaker may state the order by rank or by a list with an order cue."""
    hint = _ORDER_HINT.search(text)
    has_order_cue = hint is not None and "order" in hint[0].lower()
    roles = _ORDER_HINT.sub("", text)
    parts = re.split(r"\s*,\s*(?:and )?|\s+(?:and then|and|followed by|then)\s+", roles, flags=re.I)
    if not 2 <= len(parts) <= len(_ORDINALS):
        raise ValueError("An order statement needs distinct column names.")
    names, ranks = [], []
    for part in parts:
        name, _, tail = part.lower().rpartition(" ")
        if tail in _ORDINALS:
            names.append(_name(name))
            ranks.append(_ORDINALS.index(tail))
        else:
            names.append(_name(part))
    if ranks:
        if set(ranks) != set(range(len(parts))):
            raise ValueError("The stated positions do not assign all of the columns once.")
        return tuple(name for _, name in sorted(zip(ranks, names, strict=True)))
    if not has_order_cue and not re.search(r"\b(?:followed by|then)\b", roles, re.I):
        raise ValueError("The statement needs to say how its columns are ordered.")
    return tuple(names)


@dataclass(frozen=True, slots=True)
class Table:
    fields: tuple[str, ...]
    output: str
    examples: tuple[tuple[int, ...], ...]
    spans: tuple[tuple[tuple[int, int], ...], ...]
    speech: AccountedSpeech
    view: MeasurementText
    start: int
    aliases: dict[str, str]
    layout: LearnedLayout | None = None


def _header(text: str) -> tuple[tuple[str, ...], str, int, dict[str, str]]:
    start = len(text) - len(text.lstrip())
    aliases = {}
    if introduction := _ALIASES.match(text, start):
        for part in re.split(r",\s*(?:and )?|\s+and\s+", introduction["body"], flags=re.I):
            match = _ALIAS.fullmatch(part)
            if not match or _name(match["label"]) in aliases:
                raise ValueError("The column aliases must be unambiguous.")
            aliases[_name(match["label"])] = _name(match["name"])
        start = introduction.end()
    head = _ORDER.match(text, start)
    if head:
        declaration = head["names"] or head["columns"]
        if len(set(re.findall(r"[/,|]", declaration))) != 1:
            raise ValueError("The declaration uses inconsistent delimiters.")
        fields = tuple(_name(s) for s in re.split(r"[/,|]", declaration))
        output = _name(head["out"]) if head["out"] else "result"
    elif head := _ORDER_SENTENCE.match(text, start):
        if source := (head["ledger"] or head["record"] or head["table"]):
            _name(source)
        fields, output = _described_order(head["roles"]), ""
    else:
        raise ValueError("An ordered table needs its input order.")
    labels = set(fields) | {output}
    if (len(labels) != len(fields) + 1 or set(aliases) & labels or
            aliases and (len(aliases) != len(fields) or set(aliases.values()) != set(fields))):
        raise ValueError("The declared names must identify the same set of inputs.")
    return fields, output, head.end(), aliases


def _rows(text: str, max_rows: int) -> Table:
    if "(" not in text or ")" not in text or len(text) > 4096:
        raise ValueError("A table must contain parenthesized input groups.")
    speech = measured_speech(text, punctuated_opening=True)
    if speech.opening_end and _ORDER.match(text.lstrip()):
        # In an unparenthesized header even a discourse marker may be a column.
        speech = AccountedSpeech(text[:speech.opening_end] + speech.text[speech.opening_end:], speech.repairs, 0)
    view = measurement_text(speech.text)
    require_point_observations(view.text)
    try:
        fields, output, pos, aliases = _header(view.text)
    except ValueError:
        inferred = learn_layout(view, max_rows)
        assert not isinstance(inferred, LayoutGap)
        return Table(inferred.fields, inferred.outcome, inferred.examples, inferred.spans,
                     speech, view, inferred.end, {}, inferred.layout)
    examples, spans = [], []
    while True:
        row = _ROW.match(view.text, pos)
        if row:
            if not output:
                raise ValueError("The first report needs to name its observed quantity.")
            group = "before" if row["before"] else "inputs"
            result_group = "after" if row["before"] else "output"
        else:
            row = next((accepted for form in _LABELED_ROWS if (accepted := form.match(view.text, pos))), None)
            if row is None:
                break
            if row["label"]:
                named = _name(row["label"])
                if (output and named != output) or named in fields or named in aliases:
                    raise ValueError("A report changes which quantity was observed.")
                output = named
            if not output:
                raise ValueError("The first report needs to name its observed quantity.")
            group, result_group = "inputs", "output"
        start = row.start(group)
        inputs = tuple((start + m.start(), start + m.end()) for m in re.finditer(_INTEGER, row[group]))
        if len(inputs) != len(fields) or len(examples) >= max_rows:
            raise ValueError("The row does not match the declared column count or exceeds the row limit.")
        coordinates = (*inputs, row.span(result_group))
        spans.append(tuple(map(view.span, coordinates)))
        examples.append(tuple(int(view.text[a:b]) for a, b in coordinates))
        pos = row.end()
    if view.text[:pos].rstrip().lower().endswith(" and"):
        raise ValueError("The last reported row is incomplete.")
    if not output or len(examples) < 4 or len(set(row[:-1] for row in examples)) != len(examples):
        raise ValueError("Supply at least four distinct settings in the declared order.")
    return Table(fields, output, tuple(examples), tuple(spans), speech, view, pos, aliases)


def _assignments(table: Table) -> tuple[dict[str, tuple[int, int]], tuple[int, int], list]:
    source = table.view.text.rstrip()
    if table.layout and compact_question(source, table.start):
        spans = record_spans(source[table.start:], table.layout, table.output, question=True)
        assigned = {key: (a + table.start, b + table.start) for key, (a, b) in spans.items()}
        hole = assigned.pop(table.output)
        return assigned, hole, []
    question = _QUERY.fullmatch(source.rstrip(), table.start)
    if not question:
        raise ValueError("The table needs one fully named question.")
    target_group = next((key for key in ("out", "target", "asked_result") if question[key]), "")
    target = question[target_group] if target_group else None
    if target and _name(target) != table.output:
        raise ValueError("The question names a different result.")
    group = next(key for key in ("after", "before", "measurements") if question[key])
    pos = 0
    assignments = {}
    links = []
    phrase = question[group]
    offset = question.start(group)
    while item := _FIELD.match(phrase, pos):
        name_group = "name" if item["name"] else "following"
        value_group = "value" if item["value"] else "number"
        name = _name(item[name_group])
        field = table.aliases.get(name, name)
        if name != field:
            links.append((name, field, *table.view.span((offset + item.start(name_group), offset + item.end(name_group)))))
        if field in assignments:
            raise ValueError("The question sets a column twice.")
        assignments[field] = (offset + item.start(value_group), offset + item.end(value_group))
        pos = item.end()
    if phrase.rstrip().lower().endswith((",", " and")) or pos != len(phrase) or set(assignments) != set(table.fields):
        raise ValueError("Name all inputs in this measurement.")
    return assignments, question.span(target_group) if target else (question.end() - 1, question.end()), links


def layout_gap(text: str) -> LayoutGap | None:
    """Only a well-formed named question can be put on hold for another witness."""
    from core.learning.active_procedure import _MAX_ROWS

    if len(text) > 4096 or text.count("?") != 1 or text.count("(") < 4:
        return None
    try:
        speech = measured_speech(text, punctuated_opening=True)
        view = measurement_text(speech.text)
        require_point_observations(view.text)
        gap = learn_layout(view, _MAX_ROWS - 1, diagnose=True)
        if isinstance(gap, LayoutGap):
            _assignments(Table(gap.roles[:-1], gap.roles[-1], (), (), speech, view, gap.end, {}))
            return gap
    except ValueError:
        return None
    return None


def complete_layout(previous: str, delivered: str, said: str) -> str | None:
    """Use one new paired example to resolve the delivered request, with fresh source spans."""
    from core.learning.active_procedure import _MAX_ROWS

    gap = layout_gap(previous)
    example = said.strip().removesuffix(".").rstrip()
    if (not gap or gap.question() != delivered or example.count("(") != 1
            or not example.endswith(")") or example.startswith("(")):
        return None
    combined = previous[:gap.insert_at] + example + ". " + previous[gap.insert_at:]
    try:
        reading = ordered_question(combined, _MAX_ROWS - 1)
    except ValueError:
        return None
    if (not reading.layout or gap.roles != reading.roles or len(reading.outputs) != gap.count + 1
            or 1 not in dict(reading.layout.events)):
        return None
    return combined


def ordered_question(text: str, max_rows: int) -> PassageReading:
    table = _rows(text, max_rows)
    source = table.view.text.rstrip()
    assignments, hole, links = _assignments(table)
    query = tuple(assignments[k] for k in table.fields)
    values = tuple(int(source[a:b]) for a, b in query)
    for i, value in enumerate(values):
        if len({row[i] for row in table.examples}) == 1 and table.examples[0][i] != value:
            raise ValueError("The question changes an untested constant.")
    names = (*table.fields, table.output)
    return PassageReading(
        inputs=(*(row[:-1] for row in table.examples), values),
        outputs=tuple(row[-1] for row in table.examples),
        spans=(*table.spans, (*map(table.view.span, query), table.view.span(hole))),
        input_columns=tuple(range(len(table.fields))), target_column=len(table.fields), sentences_per_case=1,
        roles=names, units=names, repairs=table.speech.repairs, opening_end=table.speech.opening_end,
        correspondences=tuple(links), question_span=table.view.span((table.start, len(source))), ordered_rows=True,
        layout=table.layout,
    )


def ordered_examples(text: str, max_rows: int) -> tuple[tuple[str, ...], str, list[dict], dict]:
    table = _rows(text, max_rows)
    if table.view.text[table.start:].strip() or text.rstrip().endswith(","):
        raise ValueError("Only complete observations may teach this procedure.")
    fields = tuple(sorted(table.fields))
    order = tuple(table.fields.index(name) for name in fields)
    rows = [{"inputs": [row[i] for i in order], "output": row[-1]} for row in table.examples]
    return fields, table.output, rows, {
        "schema": "aura.ordered_observations.v1", "column_order": list(table.fields),
        **({**table.layout.evidence(), "notation": table.layout.record()} if table.layout else {}),
        "value_spans": [[list(span) for span in case] for case in table.spans], **table.speech.evidence(),
    }
