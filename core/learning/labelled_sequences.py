"""Transfer checked list computations by preserving the identity of each object.

Every input list in one application uses the same alphabet. Positions and
counts are integers. The only observation allowed on an object is equality
with another object. This makes the result independent of numbering.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from core.learning.procedure_induction import Program
from core.learning.prose_observations import NamedValues, read_named_values
from core.learning.semantic_program_ir import MAX_SEMANTIC_SEQUENCE_ITEMS, SemanticValue
from core.utils.english_cardinals import spoken_integer_spans

_LIST = re.compile(r"\[([^\[\]\n]*)\]")
_BARE = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*")
_NAME = re.compile(r"[\w]+(?:[ -][\w]+){0,5}")
type LabelValues = dict[str, int | tuple[str, ...]]


def _objects(body: str) -> tuple[str, ...]:
    if not body.strip():
        return ()
    if '"' in body:
        names = json.loads("[" + body + "]")
    else:
        names = [part.strip() for part in body.split(",")]
        if any(not _BARE.fullmatch(word) or word.casefold() in {"true", "false"}
               or spoken_integer_spans(word, measurement_separators=True) for word in names):
            raise ValueError("Use quoted names for objects that might be readings.")
    if (len(names) > MAX_SEMANTIC_SEQUENCE_ITEMS
            or any(type(word) is not str or len(word) > 64 or not _NAME.fullmatch(word) for word in names)):
        raise ValueError("Each object needs a short literal name.")
    return tuple(names)


def read_labelled_inputs(text: str) -> LabelValues:
    """Parse list literals first. The ordinary grammar must bind every list once."""
    if len(text) > 4096 or "[" not in text or text.count("[") != text.count("]"):
        raise ValueError("Supply a complete series of labelled lists.")
    lists = []

    def point(match: re.Match) -> str:
        lists.append(_objects(match[1]))
        return f"[{len(lists) - 1}]"

    pointed = _LIST.sub(point, text)
    if len(lists) != text.count("[") or not any(lists):
        raise ValueError("Supply a nonempty alphabet of objects.")
    assigned = read_named_values(pointed, allow_sequences=True)
    if [v for v in assigned.values() if isinstance(v, tuple)] != [(i,) for i in range(len(lists))]:
        raise ValueError("Every list must be assigned exactly once.")
    result = {}
    for name, value in assigned.items():
        if isinstance(value, tuple):
            result[name] = lists[value[0]]
        elif type(value) is int:
            result[name] = value
        else:
            raise ValueError("An index must be an integer.")
    return result


@dataclass(frozen=True)
class LabelledApplication:
    artifact: dict
    arguments: tuple[int | tuple[str, ...], ...]
    alphabet: tuple[str, ...]

    def number(self, alphabet: tuple[str, ...]) -> tuple[SemanticValue, ...]:
        table = {name: i for i, name in enumerate(alphabet)}
        return tuple(tuple(table[x] for x in arg) if isinstance(arg, tuple) else arg for arg in self.arguments)


def labelled_application(
    artifact: dict, values: NamedValues | LabelValues, fields: list[str],
) -> LabelledApplication | None:
    arguments = tuple(values[name] for name in fields)
    alphabet = tuple(dict.fromkeys(
        word for arg in arguments if isinstance(arg, tuple) for word in arg if type(word) is str
    ))
    if not alphabet:
        return None
    if any(type(arg) is not int and (not isinstance(arg, tuple) or any(type(x) is not str for x in arg))
           for arg in arguments):
        raise ValueError("The list inputs need one shared alphabet.")
    return LabelledApplication(artifact, arguments, alphabet)


def result_kind(program: Program, arguments: tuple) -> str:
    """Prove renaming commutes with each instruction by induction over its inputs."""
    kinds = ["sequence" if isinstance(value, tuple) else "integer" for value in arguments]
    for instruction in program.instructions:
        op = instruction.op
        args = tuple(kinds[index] for index in instruction.args)
        if op in {"front", "tail", "reversed_"} and args == ("sequence",):
            result = "sequence"
        elif ((op in {"head", "last"} and args == ("sequence",))
              or (op == "at" and args == ("sequence", "integer"))):
            result = "object"
        elif ((op == "length" and args == ("sequence",))
              or (op == "count_of" and args == ("sequence", "object"))
              or (op in {"add", "sub", "mul", "idiv", "mod"} and args == ("integer", "integer"))
              or (op in {"absv", "neg"} and args == ("integer",))):
            result = "integer"
        else:
            raise ValueError(f"The saved operation {op} cannot be justified for objects known only by name.")
        kinds.append(result)
    return kinds[program.result_register]


def decode(kind: str, alphabet: tuple[str, ...], value: SemanticValue) -> int | str | tuple[str, ...]:
    if kind == "integer" and type(value) is int:
        return value
    if kind == "object" and type(value) is int and 0 <= value < len(alphabet):
        return alphabet[value]
    if kind == "sequence" and isinstance(value, tuple) and all(0 <= i < len(alphabet) for i in value):
        return tuple(alphabet[i] for i in value)
    raise ValueError("The checked result left the alphabet of the supplied objects.")
