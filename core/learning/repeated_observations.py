"""Infer the variable positions in repeated passages with a single missing value.

No nouns, units, predicates or arithmetic operators are supplied by the
reader. The unknown in the question identifies the dependent column. All
other words and punctuation have to recur, including any qualification.
A column which never varied is part of the setting, not a free input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from core.language.action_authority import action_source
from core.language.measured_speech import AccountedSpeech, measured_speech
from core.language.quantity_relations import require_point_observations
from core.learning.learned_layout import LearnedLayout
from core.learning.measurement_words import MeasurementText, measurement_text

# Whole words and signed integers only. Splitting a range, a code or a
# decimal into observations would change what the person actually supplied.
_TOKEN = re.compile(
    r"(?P<space>\s+)|(?P<hole>\bhow\s+(?:many|much)\b)|"
    r"(?P<integer>(?<![\w+.-])[+-]?[0-9]{1,10}(?!\w|[.,][0-9]))|"
    r"(?P<word>[^\W\d_]+(?:['’-][^\W\d_]+)*)|(?P<punctuation>[.,?])",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class PassageReading:
    inputs: tuple[tuple[int, ...], ...]
    outputs: tuple[int, ...]
    spans: tuple[tuple[tuple[int, int], ...], ...]
    input_columns: tuple[int, ...]
    target_column: int
    sentences_per_case: int
    roles: tuple[str, ...] = ()
    repairs: tuple[tuple[int, int, int], ...] = ()
    opening_end: int = 0
    question_span: tuple[int, int] | None = None
    correspondences: tuple[tuple[str, str, int, int], ...] = ()
    recovered_frame: bool = False
    units: tuple[str, ...] = ()
    ordered_rows: bool = False
    layout: LearnedLayout | None = None
    case_ends: tuple[int, ...] = ()

    def reported_row(self, values: list[int], result: int) -> str:
        if self.layout:
            return self.layout.encode(dict(zip(self.roles, (*values, result), strict=True)))
        return f"({', '.join(map(str, values))}) -> {result}."

    def evidence(self) -> dict:
        """Each pair is a half-open character interval in the original turn."""
        return {
            "schema": "aura.aligned_measurements.v1" if self.roles else "aura.repeated_observations.v1",
            **({"roles": list(self.roles)} if self.roles else {}),
            **({"opening_end": self.opening_end, "repairs": [list(span) for span in self.repairs]}
               if self.roles or self.opening_end or self.repairs else {}),
            **({"recovered_frame": "unique_units_and_direction"} if self.recovered_frame else {}),
            **({"ordered_rows": True} if self.ordered_rows else {}),
            **(self.layout.evidence() if self.layout else {}),
            **({"question_span": list(self.question_span)} if self.question_span else {}),
            **({"correspondences": [
                {"question_role": alias, "observed_role": name, "span": [a, b]}
                for alias, name, a, b in self.correspondences
            ]} if self.correspondences else {}),
            "sentences_per_case": self.sentences_per_case,
            "value_spans": [[list(span) for span in case] for case in self.spans],
            "input_columns": list(self.input_columns),
            "target_column": self.target_column,
            "inputs": [list(row) for row in self.inputs],
            "outputs": list(self.outputs),
        }


def passage_surface(text: str) -> tuple[MeasurementText, AccountedSpeech]:
    """Account for cardinal spelling and explicit self-correction in the same source coordinates."""
    if not action_source(text).allows(0, len(text)):
        raise ValueError("The passage does not assert these observations.")
    numbers = measurement_text(text)
    return numbers, measured_speech(numbers.text, punctuated_opening=True)


def infer_passages(
    text: str, *, max_inputs: int, max_rows: int, min_observations: int = 4, offset: int = 0,
) -> PassageReading:
    """Find a unique segmentation that accounts for the whole problem."""
    if not 2 <= min_observations <= max_rows or offset < 0:
        raise ValueError("The alignment requires at least two observed cases and a source offset.")
    if len(text) > 4096 or not text.rstrip().endswith("?") or text.count("?") != 1:
        raise ValueError("The repeated cases need one final question.")
    numbers, speech = passage_surface(text)
    text = speech.text
    require_point_observations(text)
    tokens = []
    ends = []
    cursor = 0
    slots = []
    holes = []
    while cursor < len(text):
        match = _TOKEN.match(text, cursor)
        if match is None:
            raise ValueError("A passage contains material outside the whole-number reading.")
        cursor = match.end()
        if match.lastgroup == "space":
            continue
        ends.append(cursor)
        if match.lastgroup in ("hole", "integer"):
            if match.lastgroup == "hole":
                holes.append(len(slots))
            slots.append(match)
            tokens.append(None)
        else:
            tokens.append("." if match[0] == "?" else match[0])
    if len(holes) != 1 or not any(token and token.isalpha() for token in tokens):
        raise ValueError("There must be one missing quantity in a passage.")
    # Fix the shortest repeating sentence frame before looking at any values.
    # Repeated or inconsistent measurements must never turn into extra
    # independent variables by concatenating two cases into one.
    for cases in range(min(len(slots), tokens.count(".")), min_observations, -1):
        width, remainder = divmod(len(tokens), cases)
        if remainder or len(slots) % cases or tokens[width - 1] != ".":
            continue
        frame = tokens[:width]
        if frame * cases == tokens:
            break
    else:
        raise ValueError("The cases do not establish a unique alignment of all the quantities.")
    if cases - 1 > max_rows:
        raise ValueError("The number of observations exceeds the reading budget.")
    columns = len(slots) // cases
    target = holes[0] - (cases - 1) * columns
    if not 0 <= target < columns:
        raise ValueError("Only the final case may have a missing quantity.")
    groups = [slots[start:start + columns] for start in range(0, len(slots), columns)]
    known = groups[:-1]
    variables = []
    for index in range(columns):
        if index == target:
            continue
        if len({int(row[index][0]) for row in known}) > 1:
            variables.append(index)
        elif int(groups[-1][index][0]) != int(known[0][index][0]):
            raise ValueError("A fixed condition changed in the requested case.")
    if not 1 <= len(variables) <= max_inputs:
        raise ValueError("The repeated frame must have a bounded set of varying inputs.")
    inputs = tuple(tuple(int(row[i][0]) for i in variables) for row in groups)
    if len(set(inputs[:-1])) != len(known):
        raise ValueError("The repeated frame contains duplicate input cases.")

    def at(position: int) -> int:
        return offset + numbers.original(position)

    return PassageReading(
        inputs=inputs, outputs=tuple(int(row[target][0]) for row in known),
        spans=tuple(tuple((at(item.start()), at(item.end())) for item in row) for row in groups),
        input_columns=tuple(variables), target_column=target,
        sentences_per_case=frame.count("."),
        repairs=tuple((at(begin), at(kept), at(end)) for begin, kept, end in speech.repairs),
        opening_end=at(speech.opening_end) if speech.opening_end else 0,
        case_ends=tuple(at(end) for end in ends[width - 1::width]),
    )
