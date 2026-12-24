"""Bind a new measurement vocabulary to earlier checked roles."""

from __future__ import annotations

from dataclasses import dataclass
from json import dumps

from core.language.quantity_relations import require_point_observations
from core.learning.measurement_roles import measurement_role_link
from core.learning.observed_procedure import read_application_inputs
from core.learning.prose_observations import named_joint_question, named_question
from core.learning.semantic_program_ir import MAX_SEMANTIC_PROGRAM_INPUTS


@dataclass(frozen=True, slots=True)
class TransferredMeasurementQuestion:
    condition: str
    targets: tuple[str, ...]
    pairs: tuple[tuple[str, str], ...]


def transferred_measurement_question(text: str, *, max_results: int) -> TransferredMeasurementQuestion | None:
    """Require each link to be spoken and each named role to be accounted for."""
    if len(text) > 4096 or text.count("?") != 1 or not text.rstrip().endswith("?"):
        return None
    *sentences, question = text.split(".")
    if not 2 <= len(sentences) <= MAX_SEMANTIC_PROGRAM_INPUTS + max_results:
        return None
    sources = {}
    originals = set()
    try:
        for sentence in sentences:
            if (link := measurement_role_link(sentence + ".")) is None:
                return None
            alias, original = (value.casefold() for value in link)
            if alias == original or alias in sources or original in originals:
                return None
            sources[alias] = original
            originals.add(original)
        if sources.keys() & originals:
            return None
        require_point_observations(question)
        try:
            condition, alias = named_question(question, forecast=True)
            targets = (alias,)
        except ValueError:
            condition, targets = named_joint_question(question)
        readings = read_application_inputs(condition)
        if (len(targets) > max_results or set(targets) & readings.keys()
                or set(sources) != set(targets) | readings.keys()):
            return None
        mapped = {sources[name]: value for name, value in readings.items()}
        rewritten = ", ".join(f"{name}={dumps(value, ensure_ascii=False)}" for name, value in mapped.items())
        if read_application_inputs(rewritten) != mapped:
            return None
    except ValueError:
        return None
    return TransferredMeasurementQuestion(rewritten, tuple(sources[name] for name in targets), tuple(sources.items()))
