"""Use a speaker's local column order to bind abbreviated measurement rows.

Rows have to say which side was returned. Named settings in the question
can arrive in another order. Arithmetic never chooses the column mapping.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from core.language.measured_speech import AccountedSpeech, measured_speech
from core.language.quantity_relations import require_point_observations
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
_ALIASES = re.compile(
    rf"(?:(?:at|in|on) (?:the )?{_WORD},? )?(?:i|we|they) call (?P<body>[^.?!\n]{{1,360}})\.\s*", re.I,
)
_ALIAS = re.compile(rf"(?:the )?(?P<label>{_PHRASE}) (?:a |an )?(?P<name>{_WORD})", re.I)
_TUPLE = rf"\(\s*{_INTEGER}(?:\s*,\s*{_INTEGER}){{1,7}}\s*\)"
_ROW = re.compile(
    rf"(?:(?P<before>{_TUPLE})\s*(?:→|->|\bgave\b|\byielded\b|\breturned\b)\s*(?P<after>{_INTEGER})"
    rf"|(?P<output>{_INTEGER})\s+(?:for|from)\s+(?P<inputs>{_TUPLE}))"
    rf"(?P<end>\s*(?:;|[,.](?!\d))\s*(?:and\s+)?|\s+and\s+|\s*\n\s*|\s*$)", re.I,
)
_FIELD = re.compile(
    rf"(?:the )?(?P<name>{_PHRASE})(?:\s*[:=]\s*|(?:['’]s| is)? (?:down at |up at |at |on |set to )?[ \t]*)"
    rf"(?P<value>{_INTEGER})(?:\s*,\s*(?:and )?|\s+and\s+|$)", re.I,
)
_QUERY = re.compile(
    rf"(?:what(?: is|['’]s| would be) (?:the )?(?P<out>{_PHRASE}) (?:for|when|with) (?P<after>.+)"
    rf"|(?:now |with |if )?(?P<before>.+), (?:what (?:will|should|would) i (?:see|get)"
    rf"|what(?: is|['’]s) (?:the )?(?P<target>{_PHRASE})))\?", re.I,
)


def _name(text: str) -> str:
    label = " ".join(text.lower().split())
    if not valid_label(label):
        raise ValueError("Each column needs a distinct role.")
    return label


@dataclass(frozen=True, slots=True)
class Table:
    fields: tuple[str, ...]
    output: str
    examples: tuple[tuple[int, ...], ...]
    spans: tuple[tuple[tuple[int, int], ...], ...]
    speech: AccountedSpeech
    start: int
    aliases: dict[str, str]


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
    if not head:
        raise ValueError("An ordered table needs its input order.")
    declaration = head["names"] or head["columns"]
    if len(set(re.findall(r"[/,|]", declaration))) != 1:
        raise ValueError("The declaration uses inconsistent delimiters.")
    fields = tuple(_name(s) for s in re.split(r"[/,|]", declaration))
    output = _name(head["out"]) if head["out"] else "result"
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
    require_point_observations(speech.text)
    fields, output, pos, aliases = _header(speech.text)
    examples, spans = [], []
    while row := _ROW.match(speech.text, pos):
        group = "before" if row["before"] else "inputs"
        start = row.start(group)
        inputs = tuple((start + m.start(), start + m.end()) for m in re.finditer(_INTEGER, row[group]))
        if len(inputs) != len(fields) or len(examples) >= max_rows:
            raise ValueError("The row does not match the declared column count or exceeds the row limit.")
        coordinates = (*inputs, row.span("after" if row["before"] else "output"))
        spans.append(coordinates)
        examples.append(tuple(int(speech.text[a:b]) for a, b in coordinates))
        pos = row.end()
    if speech.text[:pos].rstrip().lower().endswith(" and"):
        raise ValueError("The last reported row is incomplete.")
    if len(examples) < 4 or len(set(row[:-1] for row in examples)) != len(examples):
        raise ValueError("Supply at least four distinct settings in the declared order.")
    return Table(fields, output, tuple(examples), tuple(spans), speech, pos, aliases)


def ordered_question(text: str, max_rows: int) -> PassageReading:
    table = _rows(text, max_rows)
    source = table.speech.text
    question = _QUERY.fullmatch(source.rstrip(), table.start)
    if not question:
        raise ValueError("The table needs one fully named question.")
    target = question["out"] or question["target"]
    if target and _name(target) != table.output:
        raise ValueError("The question names a different result.")
    group = "after" if question["after"] else "before"
    pos = 0
    assignments = {}
    links = []
    phrase = question[group]
    offset = question.start(group)
    while item := _FIELD.match(phrase, pos):
        name = _name(item["name"])
        field = table.aliases.get(name, name)
        if name != field:
            links.append((name, field, offset + item.start("name"), offset + item.end("name")))
        if field in assignments:
            raise ValueError("The question sets a column twice.")
        assignments[field] = (offset + item.start("value"), offset + item.end("value"))
        pos = item.end()
    if phrase.rstrip().lower().endswith((",", " and")) or pos != len(phrase) or set(assignments) != set(table.fields):
        raise ValueError("Name all inputs in this measurement.")
    query = tuple(assignments[k] for k in table.fields)
    values = tuple(int(source[a:b]) for a, b in query)
    for i, value in enumerate(values):
        if len({row[i] for row in table.examples}) == 1 and table.examples[0][i] != value:
            raise ValueError("The question changes an untested constant.")
    names = (*table.fields, table.output)
    return PassageReading(
        inputs=(*(row[:-1] for row in table.examples), values),
        outputs=tuple(row[-1] for row in table.examples),
        spans=(*table.spans, (*query, question.span("out" if question["out"] else "target")
                              if target else (question.end() - 1, question.end()))),
        input_columns=tuple(range(len(table.fields))), target_column=len(table.fields), sentences_per_case=1,
        roles=names, units=names, repairs=table.speech.repairs, opening_end=table.speech.opening_end,
        correspondences=tuple(links), question_span=question.span(), ordered_rows=True,
    )


def ordered_examples(text: str, max_rows: int) -> tuple[tuple[str, ...], str, list[dict], dict]:
    table = _rows(text, max_rows)
    if table.speech.text[table.start:].strip() or text.rstrip().endswith(","):
        raise ValueError("Only complete observations may teach this procedure.")
    fields = tuple(sorted(table.fields))
    order = tuple(table.fields.index(name) for name in fields)
    rows = [{"inputs": [row[i] for i in order], "output": row[-1]} for row in table.examples]
    return fields, table.output, rows, {
        "schema": "aura.ordered_observations.v1", "column_order": list(table.fields),
        "value_spans": [[list(span) for span in case] for case in table.spans], **table.speech.evidence(),
    }
