"""Infer the variable positions in repeated passages with a single missing value.

No nouns, units, predicates or arithmetic operators are supplied by the
reader. The unknown in the question identifies the dependent column. All
other words and punctuation have to recur, including any qualification.
A column which never varied is part of the setting, not a free input.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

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

    def evidence(self) -> dict:
        """Each pair is a half-open character interval in the original turn."""
        return {
            "schema": "aura.repeated_observations.v1",
            "sentences_per_case": self.sentences_per_case,
            "value_spans": [[list(span) for span in case] for case in self.spans],
            "input_columns": list(self.input_columns),
            "target_column": self.target_column,
            "inputs": [list(row) for row in self.inputs],
            "outputs": list(self.outputs),
        }


def infer_passages(
    text: str, *, max_inputs: int, max_rows: int, min_observations: int = 4, offset: int = 0,
) -> PassageReading:
    """Find a unique segmentation that accounts for the whole problem."""
    if not 2 <= min_observations <= max_rows or offset < 0:
        raise ValueError("The alignment requires at least two observed cases and a source offset.")
    if len(text) > 4096 or not text.rstrip().endswith("?") or text.count("?") != 1:
        raise ValueError("The repeated cases need one final question.")
    tokens = []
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
        if match.lastgroup in ("hole", "integer"):
            if match.lastgroup == "hole":
                holes.append(len(slots))
            slots.append(match)
            tokens.append(None)
        else:
            tokens.append("." if match[0] == "?" else match[0])
    if len(holes) != 1 or not any(token and token.isalpha() for token in tokens):
        raise ValueError("There must be one missing quantity in a passage.")
    found = []
    for cases in range(min_observations + 1, min(max_rows + 1, len(slots) // 2) + 1):
        width, remainder = divmod(len(tokens), cases)
        if remainder or len(slots) % cases or tokens[width - 1] != ".":
            continue
        frame = tokens[:width]
        if frame * cases != tokens:
            continue
        columns = len(slots) // cases
        target = holes[0] - (cases - 1) * columns
        if not 0 <= target < columns:
            continue
        groups = [slots[start:start + columns] for start in range(0, len(slots), columns)]
        known = groups[:-1]
        variables = []
        for index in range(columns):
            if index == target:
                continue
            if len({int(row[index][0]) for row in known}) > 1:
                variables.append(index)
            elif int(groups[-1][index][0]) != int(known[0][index][0]):
                break
        else:
            if not 1 <= len(variables) <= max_inputs:
                continue
            inputs = tuple(tuple(int(row[i][0]) for i in variables) for row in groups)
            if len(set(inputs[:-1])) != len(known):
                continue
            found.append(PassageReading(
                inputs=inputs, outputs=tuple(int(row[target][0]) for row in known),
                spans=tuple(tuple((offset + item.start(), offset + item.end()) for item in row) for row in groups),
                input_columns=tuple(variables), target_column=target,
                sentences_per_case=frame.count("."),
            ))
    if len(found) != 1:
        raise ValueError("The cases do not establish a unique alignment of all the quantities.")
    return found[0]
