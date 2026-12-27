"""Predict a new named outcome from conditional observations in an ordinary turn."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from itertools import accumulate
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, ConfigDict, Field

from core.cognition.prediction_disagreement import _calculation, disagreement
from core.language.quantity_relations import require_point_observations
from core.learning.learned_layout import compact_question
from core.learning.measurement_notes import align_notes, complete_note, note_question
from core.learning.measurement_revision import read_input_revision, read_value_replacement
from core.learning.measurement_roles import (
    align_measurements,
    has_explicit_measurements,
    observed_measurements,
    question_names_condition,
)
from core.learning.measurement_words import measurement_text
from core.learning.observation_pairs import PairReading, read_pairs
from core.learning.ordered_observations import layout_gap, ordered_question
from core.learning.procedure_induction import Program, TaskInstance
from core.learning.prose_observations import (
    ObservationValue,
    named_question,
    named_value_spans,
    observation_periods,
    read_named_values,
    read_observations,
    sequence_speech,
    split_conditional,
    valid_label,
)
from core.learning.repeated_observations import PassageReading, assignment_note, infer_passages, passage_surface
from core.learning.semantic_program_ir import (
    MAX_SEMANTIC_PROGRAM_INPUTS,
    SemanticValue,
    semantic_value_to_json,
)
from core.learning.tabular_observations import TableQuestionSource, read_table_question

if TYPE_CHECKING:
    from core.language.measured_speech import AccountedSpeech
    from core.learning.active_procedure import ProcedureObservationPool

_TEXT_LIMIT = 4096
_COMPOSITION_ROUNDS = 2


class ObservationPrediction(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    text: str = Field(min_length=1, max_length=_TEXT_LIMIT)


@dataclass(frozen=True, slots=True)
class _Question:
    target: str
    fields: tuple[str, ...]
    observations: tuple[TaskInstance, ...]
    inputs: tuple[ObservationValue, ...]
    passage: PassageReading | None = None
    reference: str = ""
    speech: AccountedSpeech | None = None
    pairs: PairReading | None = None
    table: TableQuestionSource | None = None


def _destination(text: str, start: int, arity: int, limit: int) -> PassageReading:
    body = text[start:]
    try:
        passage = align_measurements(
            body, max_inputs=arity, max_rows=limit, min_observations=2, offset=start,
        )
    except ValueError:
        passage = infer_passages(body, max_inputs=arity, max_rows=limit, min_observations=2, offset=start)
        _, accounted = passage_surface(body)
        if question_names_condition(accounted.text) or has_explicit_measurements(accounted.text, passage):
            raise ValueError("The stated conditions did not align.") from None
        return passage
    # A fixed named input or the other side of a correspondence cannot
    # disappear when the transfer enumerates possible register orders.
    if len(passage.roles) != arity + 1 or len(passage.input_columns) != arity:
        raise ValueError("A transfer must account for each measured role.")
    return passage


def _paired_passages(text: str, limit: int) -> tuple[str, PassageReading]:
    """Find the boundary without relying on a tag or on a paragraph break.

    A source with named roles can teach a second, sparsely observed frame.
    Never search for a split based on which answers agree with the model.
    """
    from core.learning.observed_procedure import read_procedure_examples

    found = []
    for count, stop in enumerate(re.finditer(r"\.", text), 1):
        if count < 4:
            continue
        if count > limit - 2:
            break
        prefix = text[:stop.end()]
        try:
            source, _ = read_procedure_examples(prefix)
        except ValueError:
            # Every longer prefix must include this failed sentence.
            break
        arity = len(source["fields"])
        if arity > 3:
            continue
        try:
            target = _destination(text, stop.end(), arity, limit - count)
        except ValueError:
            continue
        if len(target.input_columns) == arity:
            found.append((prefix, target))
    if len(found) != 1:
        raise ValueError("The two sets of observations need a unique boundary and matching input counts.")
    return found[0]


def _transfer_roles(text: str, passage: PassageReading) -> tuple[tuple[str, ...], str]:
    """Recover explicit field names from the first complete instance of the repeated frame."""
    if passage.units:
        if len(set(passage.units)) != len(passage.units):
            raise ValueError("The second frame needs distinct measured roles.")
        return tuple(passage.units[i] for i in passage.input_columns), passage.units[passage.target_column]
    frame = ".".join(text.strip().split(".")[:passage.sentences_per_case])
    if re.search(r"\b(?:when|if)\s+", frame, re.I):
        condition, outcome = split_conditional(frame)
        inputs = tuple(read_named_values(condition))
        result, = read_named_values(outcome)
        outcome_last = bool(re.match(r"(?:when|if)\s+", frame, re.I))
        if passage.target_column != (len(inputs) if outcome_last else 0):
            raise ValueError("The missing quantity must be the stated outcome.")
        names = (*inputs, result) if outcome_last else (result, *inputs)
    else:
        # Preserve named measurements even when other sentences in the
        # same passage describe unnamed quantities.
        columns = []
        # Read one conjunct at a time. A duplicate in a compound assignment
        # must survive as a collision, never as two anonymous columns.
        for sentence in re.split(r"[.,;]\s*(?:and\s+)?|\s+and\s+", frame, flags=re.I):
            try:
                columns.extend(read_named_values(sentence))
            except ValueError:
                for _ in re.finditer(r"[0-9]+", sentence):
                    columns.append(f"column {len(columns) + 1}")
        names = tuple(columns)
    if len(set(names)) != len(names) or len(names) != len(passage.spans[0]):
        raise ValueError("The new measurements must have distinct, unambiguous roles.")
    if any(valid_label(name) and i != passage.target_column and i not in passage.input_columns
           for i, name in enumerate(names)):
        raise ValueError("A named input cannot be dropped as a fixed setting during transfer.")
    return tuple(names[i] for i in passage.input_columns), names[passage.target_column]


def _aligned_question(
    passage: PassageReading, *, fields: tuple[str, ...] = (), target: str = "", reference: str = "",
) -> _Question:
    observed = tuple(TaskInstance(row, output)
                     for row, output in zip(passage.inputs[:-1], passage.outputs, strict=True))
    fields = fields or tuple(passage.roles[i] for i in passage.input_columns)
    return _Question(target or passage.roles[passage.target_column], fields, observed, passage.inputs[-1], passage, reference)


def procedure_examples_from_prediction(text: str) -> dict[str, Any]:
    """Train on supplied measurements from the checked request. Omit its forecast."""
    from core.learning.object_forecast import read_object_forecast
    from core.learning.observed_procedure import partition_named_rows
    from core.learning.passage_procedure import passage_examples

    if forecast := read_object_forecast(text):
        return forecast.examples
    reading = _read_question(text)
    if not reading.reference and reading.passage and not reading.passage.roles:
        return passage_examples(text, reading.passage)
    if reading.reference or not valid_label(reading.target) or not all(map(valid_label, reading.fields)):
        raise ValueError("The reading needs one set of measured inputs and a named outcome.")
    fields = tuple(sorted(reading.fields))
    order = tuple(reading.fields.index(name) for name in fields)
    rows = [{"inputs": [semantic_value_to_json(row.inputs[i]) for i in order],
             "output": semantic_value_to_json(row.output)} for row in reading.observations]
    layout = reading.passage.layout if reading.passage else None
    return partition_named_rows(fields, reading.target, rows, notation=layout.record() if layout else None)


def _question_with_sequences(
    label: str, fields: tuple[str, ...], rows: list[dict], inputs: tuple[ObservationValue, ...],
    speech: AccountedSpeech,
) -> _Question:
    cases = tuple(TaskInstance(tuple(row["inputs"]), row["output"]) for row in rows)
    input_types = tuple(map(type, inputs))
    output_type = type(cases[0].output)
    if (any(kind not in (int, tuple) for kind in (*input_types, output_type))
            or any(tuple(map(type, row.inputs)) != input_types or type(row.output) is not output_type for row in cases)):
        raise ValueError("Each field must keep its whole-number or integer-list type across all cases.")
    if len({row.inputs for row in cases}) != len(cases):
        raise ValueError("Supply distinct observed cases so each observation is counted once.")
    return _Question(label, fields, cases, inputs, speech=speech)


def _read_question(text: str) -> _Question:
    from core.learning.active_procedure import _MAX_ROWS

    if table := read_table_question(text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1):
        source, label, fields, rows, inputs = table
        cases = tuple(TaskInstance(tuple(row["inputs"]), row["output"]) for row in rows)
        if len({row.inputs for row in cases}) != len(cases):
            raise ValueError("Supply distinct observed cases so each observation is counted once.")
        return _Question(label, fields, cases, inputs, table=source)
    try:
        return _structured_question(text)
    except ValueError as original:
        try:
            return _aligned_question(align_notes(text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1))
        except ValueError:
            pass
        try:
            reading = read_pairs(text, asking=True, max_rows=_MAX_ROWS - 1)
        except ValueError:
            try:
                return _aligned_question(ordered_question(text, _MAX_ROWS - 1))
            except ValueError:
                raise original from None
        if reading.query is None:
            raise original
        cases = tuple(TaskInstance((x,), y) for x, y in reading.rows)
        return _Question(reading.outcome, (reading.field,), cases, (reading.query,),
                         speech=reading.speech, pairs=reading)


def _structured_question(text: str) -> _Question:
    from core.learning.active_procedure import _MAX_ROWS

    speech = sequence_speech(text)
    if speech is not None:
        text = speech.text
    require_point_observations(text)
    lists = speech is not None
    boundaries = observation_periods(text, allow_sequences=lists)
    if len(boundaries) < 4:
        raise ValueError("The observations need a final question about a new case.")
    end = boundaries[-1]
    examples, question = text[:end], text[end + 1:]
    if not question.rstrip().endswith("?"):
        if lists:
            raise ValueError("After listing the cases, end with the complete question about the new inputs.")
        try:
            passage = align_measurements(text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1)
        except ValueError:
            reference, passage = _paired_passages(text, _MAX_ROWS - 1)
            fields, target = _transfer_roles(text[len(reference):], passage)
            return _aligned_question(passage, fields=fields, target=target, reference=reference)
        return _aligned_question(passage)
    # A known conditional schema remains one data set, even when clauses
    # trade places. Only failure to identify that schema may start a search
    # for two frames. Failed checks on named inputs must stay failures.
    try:
        fields, target, rows = read_observations(
            examples, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1,
            exact_rational=True, allow_sequences=lists,
        )
    except ValueError:
        if lists or re.search(r"[0-9][./][0-9]", text) or not re.search(r"\bhow\s+(?:many|much)\b", text, re.IGNORECASE):
            raise
        if question_names_condition(text):
            raise ValueError("The question asks for a condition rather than a measured outcome.") from None
        reference = ""
        try:
            passage = infer_passages(text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1)
            _, accounted = passage_surface(text)
            if question_names_condition(accounted.text) or has_explicit_measurements(accounted.text, passage):
                raise ValueError("Use the measured conditions and outcome.")
            _transfer_roles(accounted.text, passage)
        except ValueError:
            try:
                passage = align_measurements(text, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1)
            except ValueError:
                reference, passage = _paired_passages(text, _MAX_ROWS - 1)
                fields, target = _transfer_roles(text[len(reference):], passage)
            else:
                return _aligned_question(passage)
        else:
            names = assignment_note(text[:passage.case_ends[0]])
            if names and len(names) == len(passage.spans[0]):
                fields = tuple(names[i] for i in passage.input_columns)
                target = names[passage.target_column]
            else:
                fields = tuple(f"column {i + 1}" for i in passage.input_columns)
                target = "missing quantity"
        return _aligned_question(passage, fields=fields, target=target, reference=reference)

    condition, label = named_question(question)
    values = read_named_values(condition, exact_rational=True, allow_sequences=True)
    if label != target or values.keys() != set(fields):
        raise ValueError("The question and observations must name the same inputs and outcome.")
    if speech is not None:
        return _question_with_sequences(label, fields, rows, tuple(values[field] for field in fields), speech)
    kinds = {type(values[field]) for field in fields} | {type(value) for row in rows for value in row["inputs"]}
    outputs = {type(row["output"]) for row in rows}
    numeric = {int, Fraction}
    if ((kinds != {bool} and not kinds <= numeric) or (outputs != {bool} and not outputs <= numeric)
            or (kinds == {bool} and outputs != {bool})):
        raise ValueError("The observations and question disagree on their input or outcome types.")
    input_type = Fraction if Fraction in kinds else bool if kinds == {bool} else int
    output_type = Fraction if Fraction in outputs else bool if outputs == {bool} else int
    observed = tuple(TaskInstance(tuple(input_type(value) for value in row["inputs"]), output_type(row["output"]))
                     for row in rows)
    if len({row.inputs for row in observed}) != len(observed):
        raise ValueError("Supply distinct observed cases so each observation is counted once.")
    return _Question(label, fields, observed, tuple(input_type(values[field]) for field in fields))


def read_observation_prediction(said: str) -> dict[str, str] | None:
    """Bind the entire statement or let the ordinary turn handle it."""
    from core.learning.object_forecast import read_object_forecast

    if len(said) > _TEXT_LIMIT or said.count("?") != 1:
        return None
    if read_object_forecast(said) is not None:
        return {"text": said}
    try:
        if len(re.findall(r"[.\n;]", said)) < 4 and len(re.findall(r"[0-9]+|\[\s*\]", measurement_text(said).text)) < 9:
            return None
        _read_question(said)
    except ValueError:
        return None
    return {"text": said}


def read_prediction_or_inquiry(said: str) -> dict[str, str] | None:
    """Reserve the same specialist for a recoverable measurement ambiguity."""
    return read_observation_prediction(said) or ({"text": said} if layout_gap(said) else None)


def _predict_boolean(question: _Question, asked: str, source: str) -> tuple[str, str, str, dict[str, Any]]:
    from core.cognition.boolean_law import BooleanLaw, derive_boolean_law

    rows = [{"inputs": list(one.inputs), "output": one.output} for one in question.observations]
    law_input = BooleanLaw.from_observed_rows(question.fields, rows, queries=(question.inputs,))
    _, _, method, law = derive_boolean_law(law_input.model_dump())
    evidence = {"status": "unresolved", "source_sha256": source, "law_evidence": law}
    if law["status"] != "proved":
        return asked, "an unresolved result", method, evidence
    prediction, = law["predictions"]
    value = prediction["output"]
    evidence.update(status="proved", result=value)
    return asked, str(value).lower(), method, evidence


def _predict_threshold(question: _Question, asked: str, source: str) -> tuple[str, str, str, dict[str, Any]]:
    """Check every cutoff on each exact numeric field and carry concrete rivals back."""
    from core.reasoning.observed_thresholds import predict_observed_threshold

    evidence = predict_observed_threshold(
        fields=question.fields, rows=tuple((row.inputs, row.output) for row in question.observations),
        inputs=question.inputs,
    )
    evidence["source_sha256"] = source
    scope = "Assuming a single cutoff on one measured quantity, with either direction allowed."
    result = evidence.get("result")
    reason = evidence["reason"]
    if type(result) is bool:
        method = f"{scope} Every cutoff that fits the {len(question.observations)} observations agrees."
        return asked, str(result).lower(), method, evidence
    if reason == "ambiguous":
        alternatives = []
        for rule in evidence["witnesses"]:
            comparison = "at least" if rule["sign"] == 1 else "at most"
            cutoff = rule["sign"] * Fraction(rule["cutoff"])
            result_word = str(rule["prediction"]).lower()
            alternatives.append(f'{rule["field"]} {comparison} {cutoff} gives {result_word}')
        method = (f"{scope} Both rules fit every observation. On the new inputs, "
                  + " and ".join(alternatives) + ".")
        if probe := evidence.get("proposed_observation"):
            terms = ", ".join(
                f"{field} = {value}" for field, value in zip(probe["fields"], probe["inputs"], strict=True)
            )
            method += f" An observation with {terms} would distinguish these two rules."
    elif reason == "no_fit":
        method = f"{scope} No cutoff reproduces all the observations."
    else:
        method = f"{scope} A cutoff needs observations of both outcomes."
    return asked, "an unresolved result", method, evidence


def _case_in_words(proof: Mapping[str, Any]) -> str:
    """The case she would like to see next, or nothing where it cannot be told the way she reads one."""
    probe = proof.get("proposed_observation")
    if probe is None:
        return ""
    pairs = tuple(zip(probe["fields"], probe["inputs"], strict=True))
    try:
        read_named_values(" and ".join(f"{field} is {value}" for field, value in pairs), exact_rational=True)
    except ValueError:
        return ""
    return ", ".join(f"{field} = {value}" for field, value in pairs)


def _predict_polynomial(question: _Question, asked: str, source: str) -> tuple[str, str, str, dict[str, Any]]:
    from core.reasoning.observed_affine import predict_observed_polynomial

    proof = predict_observed_polynomial(
        fields=question.fields, rows=tuple((row.inputs, row.output) for row in question.observations),
        inputs=question.inputs,
    )
    degree = proof["degree"]
    if proof["reason"] in {"no_fit", "untested"}:
        from core.reasoning.observed_quotients import predict_observed_affine_quotient

        polynomial = proof
        quotient = predict_observed_affine_quotient(
            fields=question.fields, rows=tuple((row.inputs, row.output) for row in question.observations),
            inputs=question.inputs,
        )
        if polynomial["reason"] == "no_fit" or quotient["status"] == "proved":
            # A rule that some observation has tested comes before one that would have fitted anything.
            proof = {**quotient, "polynomial_obstruction": polynomial}
    if proof["family"] == "exact_affine_quotient":
        failed = (f"Polynomial rules through degree {degree} failed the observations. " if polynomial["reason"] == "no_fit"
                  else f"No observation is left to test a polynomial rule of degree {degree}. ")
        scope = (failed + "Assuming a ratio of two affine expressions defined at every observed point "
                 "and the requested point.")
    elif "rival_product" in proof:
        left, right = (question.fields[index] for index in proof["rival_product"])
        scope = ("A constant plus a weighted sum of the measured quantities fits, and so does a constant plus a multiple of "
                 f"“{left}” times “{right}”.")
    elif degree == 1:
        scope = "Assuming a constant plus a weighted sum of the measured quantities."
    else:
        scope = (f"Lower-degree polynomial rules failed the observations. "
                 f"Assuming a polynomial of degree at most {degree}.")
    proof["source_sha256"] = source
    if proof["status"] == "proved":
        method = (f"{scope} Every fitting rule in this family gives {proof['result']}. "
                  "The exact combination of the observations verifies that value.")
        return asked, proof["result"], method, proof
    if proof["reason"] == "ambiguous":
        left, right = proof["witnesses"]
        case = _case_in_words(proof)
        method = (f"{scope} Two checked rules fit every observation and give {left['prediction']} and {right['prediction']} here. "
                  + (f"An observation with {case} would distinguish these two rules." if case
                     else "The rules need another independently observed case."))
    elif proof["reason"] == "untested":
        case = _case_in_words(proof)
        several = bool((proof.get("proposed_observation") or {}).get("first_of_several"))
        method = (f"{scope} One rule of this kind fits, and it gives {proof['untested_prediction']} here. "
                  "That rests on an observation nothing else checks, so I can't call it settled. "
                  + (f"It takes more than one new observation to test it. One with {case} would be the first." if case and several
                     else f"An observation with {case} would test it, and the rule expects "
                     f"{proof['proposed_observation']['predictions'][0]} there." if case else "More observed cases would test it."))
    elif proof["reason"] == "no_defined_fit":
        method = f"{scope} No such ratio fits with a nonzero denominator at those points."
    else:
        method = f"{scope} The observations are inconsistent with that family of rules."
    return asked, "an unresolved result", method, proof


def _candidates(
    observations: tuple[TaskInstance, ...], inputs: tuple[SemanticValue, ...],
) -> tuple[ProcedureObservationPool, list[tuple[SemanticValue, Program]]]:
    from core.learning.active_procedure import compile_observation_pool

    rows = tuple(dict.fromkeys([*(one.inputs for one in observations), inputs]))
    positions = {values: index for index, values in enumerate(rows)}
    # Transfer can repeat an observation across both sources. If they
    # disagree on the same input, the checks below reject every program.
    distinct = tuple(dict.fromkeys(observations))
    required = distinct if len({one.inputs for one in distinct}) == len(distinct) else ()
    pool = compile_observation_pool(rows, depth=_COMPOSITION_ROUNDS, required=required)
    checks = [(positions[one.inputs], one.output) for one in observations]
    target = positions[inputs]
    expected_type = type(observations[0].output)
    viable = [(values[target], program) for values, program in pool.hypotheses
              if type(values[target]) is expected_type
              and all(type(values[index]) is expected_type and values[index] == observed for index, observed in checks)]
    return pool, viable


def _transfer(
    question: _Question, source: str, evidence: dict[str, Any],
) -> tuple[str, str, str, dict[str, Any]]:
    """Freeze on source support. Test every alignment, including rival explanations."""
    from core.learning.observed_procedure import (
        _acquire,
        _check,
        _check_rows,
        _restore,
        compatible_input_orders,
        read_procedure_examples,
        reindex_inputs,
    )
    from core.learning.procedure_induction import ProcedureInducer
    from core.runtime.chat_delivery_journal import canonical_request_hash

    asked = "the prediction assuming a shared rule"
    examples, source_reading = read_procedure_examples(question.reference)
    if source_reading:
        evidence["source_reading"] = source_reading
    # A name reused in the question constrains the bijection as strongly
    # as a shared name in both samples. Preserve both sets of constraints.
    aliases = {name: alias for alias, name, _, _ in question.passage.correspondences} if question.passage else {}
    terms = tuple(aliases.get(field, field) for field in question.fields)
    if (question.target in examples["fields"] or aliases.get(question.target) in examples["fields"]
            or examples["outcome"] in (*question.fields, *terms)):
        raise ValueError("A shared name cannot change between input and outcome.")
    artifact = _acquire(
        examples, canonical_request_hash({"statement": question.reference}),
        inducer=ProcedureInducer(max_depth=_COMPOSITION_ROUNDS, max_bank=1500, max_evaluations=120_000),
    )
    frozen, original = _restore(artifact)
    evidence.update(source_sha256=source, source_artifact=artifact, reference_end=len(question.reference),
                    composition_rounds=_COMPOSITION_ROUNDS, complete_search=False)
    # Compile a separate pool per alignment. A partial operation undefined
    # on inputs from a *different* permutation may still be a valid rival.
    surviving = []
    rivals = {}
    rival_orders = {}
    evaluated = 0
    original_fields = tuple(examples["fields"])
    stated_orders = set(compatible_input_orders(original_fields, terms))
    for order in compatible_input_orders(original_fields, question.fields):
        if order not in stated_orders:
            continue
        target = tuple(TaskInstance(tuple(row.inputs[i] for i in order), row.output)
                       for row in question.observations)
        inputs = tuple(question.inputs[i] for i in order)
        pool, viable = _candidates((*original, *target), inputs)
        if not pool.complete:
            return asked, "an unresolved result", "The search stopped before checking every alignment.", evidence
        evaluated += pool.evaluated
        for result, program in viable:
            if result not in rivals:
                rivals[result] = reindex_inputs(program, order)
                rival_orders[result] = order
        if all(frozen.run(row.inputs) == row.output for row in target):
            value = frozen.run(inputs)
            if type(value) is not int:
                return asked, "an unresolved result", "A matching alignment is undefined on this question.", evidence
            surviving.append((order, value))
    evidence.update(complete_search=True, candidate_value_evaluations=evaluated,
                    matching_orders=[list(order) for order, _ in surviving],
                    distinct_predictions=sorted(rivals)[:8], prediction_count=len(rivals))
    if not surviving:
        return asked, "an unresolved result", "Every input order failed to reproduce the new observations with the frozen rule.", evidence
    if len(rivals) > 1:
        detail = disagreement(question, list(rivals.items()), source, evidence, depth=_COMPOSITION_ROUNDS)
        for witness in evidence["disagreement"]:
            value = witness["prediction"]
            mapping = rival_orders[value]
            back = tuple(sorted(range(frozen.n_inputs), key=mapping.__getitem__))
            witness["order"] = list(mapping)
            witness["source_checks"] = _check_rows(reindex_inputs(rivals[value], back), original, source)
        return asked, "an unresolved result", "The shared rule is ambiguous. " + detail, evidence
    order, expected = surviving[0]
    if set(rivals) != {expected} or any(value != expected for _, value in surviving):
        raise ValueError("The transferred calculation disagrees with the bounded search.")
    moved = reindex_inputs(frozen, order)
    inverse = tuple(sorted(range(frozen.n_inputs), key=order.__getitem__))
    restored = reindex_inputs(moved, inverse)
    if restored != frozen:
        raise ValueError("The calculation did not survive the return to its original inputs.")
    mapped = tuple(TaskInstance(tuple(row.inputs[i] for i in inverse), row.output) for row in original)
    checks = _check_rows(moved, (*mapped, *question.observations), source)
    value, receipt = _check(moved, question.inputs, source)
    back, reverse = _check(restored, tuple(question.inputs[i] for i in order), source)
    if type(value) is not int or value != expected or back != value:
        raise ValueError("The transferred calculation failed replay.")
    evidence.update(status="proved", result=value, witness=moved.to_dict(), observation_receipts=checks,
                    execution_sha256=receipt, reverse_execution_sha256=reverse, witness_order=list(order))
    if len(surviving) == 1:
        pairs = [f"{name} to {question.fields[i]}" for name, i in zip(examples["fields"], order, strict=True)]
        alignment = "I matched " + " and ".join(pairs) + "."
    else:
        alignment = f"{len(surviving)} input orders fit and give the same answer."
    method = (
        f"I learned a rule from {len(examples['support'])} cases and checked it on {len(examples['checks'])} "
        f"other cases before applying it to the second set. {alignment} "
        f"All fitting calculations in {_COMPOSITION_ROUNDS} rounds agree on this prediction. "
        f"The Floor checked all {len(checks)} observations and both versions of "
        f"`{_calculation(moved, question.inputs)} = {value}`."
    )
    return asked, str(value), method, evidence


def _what_was_read(question: _Question, text: str) -> str:
    """How the request was understood, including any number the person took back."""
    reading = "I aligned the cases by their repeated wording. " if question.passage is not None else ""
    if question.passage and question.passage.sentence_orders:
        count = len(set(question.passage.sentence_orders))
        reading = f"I matched the measurement names across {count} different sentence orders. "
    if question.pairs:
        reading = f"I read {len(question.observations)} input and result pairs, following the direction of each report. "
    if question.passage and question.passage.roles:
        reading = (f"I read “{question.target}” as the missing measurement. "
                   + "The inputs were " + ", ".join(f"“{key}”" for key in question.fields) + ". ")
    if question.passage and question.passage.recovered_frame:
        reading = "I assumed each unit kept its earlier meaning in the shorter question. " + reading
    if question.passage and question.passage.layout:
        reading = question.passage.layout.describe() + reading
    if question.passage and question.passage.correspondences:
        pairs = ", ".join(f"“{alias}” → “{name}”" for alias, name, _, _ in question.passage.correspondences)
        alignment = "Assuming the same rule carries across your analogy" if question.reference else "I matched the names you supplied"
        reading = f"{alignment} ({pairs}). " + reading
    repairs = question.passage.repairs if question.passage else ()
    if question.speech is not None:
        repairs = question.speech.repairs
    if question.reference:
        from core.learning.observed_procedure import read_procedure_examples

        _, source = read_procedure_examples(question.reference)
        repairs = (*source.get("repairs", ()), *repairs)
    if repairs:
        changes = ", ".join(
            f"{old} → {text[kept:end]}"
            for begin, kept, end in repairs
            for old in re.findall(r"^(.+?)\s*(?:[—–,]|\.\.\.)", text[begin:kept])
        )
        reading = f"I used the correction {changes}. " + reading
    return reading


def _short_rules_beside(question: _Question) -> tuple[str, frozenset[str]] | None:
    """What every short rule gives, found from the cases that differ from the requested one in a single quantity.

    A rule that fits all the cases fits those as well, so what all the rules that fit them agree on is agreed on by all.
    There are far fewer short rules to tell apart over them, and the search can finish.
    """
    for index, field in enumerate(question.fields):
        rows = tuple(row for row in question.observations if all(
            a == b for i, (a, b) in enumerate(zip(row.inputs, question.inputs, strict=True)) if i != index))
        if len(rows) > 2:
            pool, viable = _candidates(rows, question.inputs)
            if pool.complete:
                return field, frozenset(str(result) for result, _ in viable)
    return None


def _past_the_short_rules(question: _Question, asked: str, source: str) -> tuple[str, str, dict[str, Any]]:
    """What the ordinary rules give where there were more short rules than the search may form.

    A short rule can bend, and the search is what rules such a rule out. Of 21 answers that ordinary rules gave to made-up rules
    of other shapes without it, 8 were wrong. So the value is told, and it is called settled only where the cases beside the
    requested one rule the others out.
    """
    _asked, result, method, proof = _predict_polynomial(question, asked, source)
    if proof["status"] == "proved":
        beside = _short_rules_beside(question)
        if beside is not None and beside[1] <= {result}:
            return result, (f"No short rule that fits the cases where only “{beside[0]}” differs gives anything else. "
                            + method), {**proof, "short_rules": "ruled out beside the requested case", "beside": beside[0]}
        proof = {**proof, "status": "unresolved", "reason": "short_rules_untried", "untested_prediction": result}
        del proof["result"]
    return "an unresolved result", (
        "There are more short rules here than I may try, and one that bends could fit as well, so I can't call this settled. "
        + method), {**proof, "short_rules": "none of those tried reproduced every stated observation"}


def predict_from_observations(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Establish consensus over the bounded grammar, then replay a witness."""
    from core.cognition.the_floor_she_stands_on import FloorResourceLimit, OutOfFuel, Stuck
    from core.learning.object_forecast import forecast_from_objects, read_object_forecast
    from core.learning.observed_procedure import _check, _check_rows
    from core.runtime.chat_delivery_journal import canonical_request_hash

    asked = "a prediction from the stated observations"
    evidence: dict[str, Any] = {"status": "unresolved"}
    try:
        text = ObservationPrediction.model_validate(given).text
        if forecast := read_object_forecast(text):
            return forecast_from_objects(forecast, text)
        try:
            question = _read_question(text)
        except ValueError:
            if gap := layout_gap(text):
                evidence.update(proposed_layout=gap.evidence(), source_sha256=canonical_request_hash({"statement": text}))
                return asked, "an unresolved result", gap.question(), evidence
            raise
        asked = "the requested quantity" if question.passage and question.passage.roles else f"the predicted {question.target}"
        source = canonical_request_hash({"statement": text})
        if question.pairs:
            evidence["reading"] = question.pairs.evidence()
        if question.passage is not None:
            evidence["reading"] = question.passage.evidence()
        if question.table is not None:
            evidence["reading"] = {"table_layout": question.table.layout, "column_order": list(question.table.columns),
                                   "outcome_column": question.table.columns.index(question.target)}
        if question.speech is not None and (question.speech.opening_end or question.speech.repairs):
            evidence["speech"] = question.speech.evidence()
        if type(question.inputs[0]) is bool:
            return _predict_boolean(question, asked, source)
        if type(question.observations[0].output) is bool:
            return _predict_threshold(question, asked, source)
        if type(question.inputs[0]) is Fraction or type(question.observations[0].output) is Fraction:
            return _predict_polynomial(question, asked, source)
        if question.reference:
            asked, result, method, proof = _transfer(question, source, evidence)
            if question.passage and question.passage.roles:
                method = _what_was_read(question, text) + method
            return asked, result, method, proof
        pool, viable = _candidates(question.observations, question.inputs)
        answers = sorted({result for result, _ in viable})
        evidence.update(source_sha256=source, composition_rounds=_COMPOSITION_ROUNDS,
                        candidate_value_evaluations=pool.evaluated, complete_search=pool.complete,
                        distinct_predictions=[semantic_value_to_json(item) for item in answers[:8]],
                        prediction_count=len(answers),
                        observations=len(question.observations))
        if not pool.complete:
            if answers:
                return asked, "an unresolved result", "The bounded search stopped before it established agreement.", evidence
            result, method, proof = _past_the_short_rules(question, asked, source)
            return asked, result, _what_was_read(question, text) + method, {**evidence, **proof}
        if not answers:
            if any(type(value) is tuple for value in (*question.inputs, question.observations[0].output)):
                return asked, "an unresolved result", "No checked composition fits these named observations.", evidence
            # The short rules are ruled out, so the rules with numbers of their own are asked next.
            asked, result, method, proof = _predict_polynomial(question, asked, source)
            return asked, result, _what_was_read(question, text) + method, {
                **evidence, **proof, "short_rules": "none reproduced every stated observation"}
        if len(answers) > 1:
            detail = disagreement(question, viable, source, evidence, depth=_COMPOSITION_ROUNDS)
            return asked, "an unresolved result", detail, evidence
        value, program = viable[0]
        observation_checks = _check_rows(program, question.observations, source)
        verified, execution = _check(program, question.inputs, source)
        if type(verified) is not type(value) or verified != value:
            raise ValueError("The prediction disagrees with the exact replay.")
        result = semantic_value_to_json(verified)
        evidence.update(status="proved", result=result, witness=program.to_dict(),
                        observation_receipts=observation_checks, execution_sha256=execution)
        reading = _what_was_read(question, text)
        return asked, str(result), (
            reading + f"One rule that fits gives `{_calculation(program, question.inputs)} = {result}`. "
            f"Every rule I could form in {_COMPOSITION_ROUNDS} rounds that fits all {len(question.observations)} "
            "observations and is defined on these inputs gives the same prediction. "
            "The Floor replayed the calculation on every case."
        ), evidence
    except (ValueError, TypeError, FloorResourceLimit, OutOfFuel, Stuck) as exc:
        return asked, "an unresolved result", str(exc)[:240], evidence


def _question_input_span(previous: str, question: _Question, role: str) -> tuple[int, int, int] | None:
    if question.pairs:
        span = question.pairs.question
        return (0, *span) if span and role == question.pairs.field else None
    reading = question.passage
    if reading is None:
        source = question.speech.text if question.speech is not None else previous
        end = (question.table.question_start if question.table else
               observation_periods(source, allow_sequences=True)[-1] + 1)
        clause = source[end:].strip().removesuffix("?")
        condition, _ = split_conditional(clause, allow_sequences=True)
        if clause.count(condition) != 1 or role not in question.fields:
            return None
        question_text = source[end:]
        offset = end + len(question_text) - len(question_text.lstrip()) + clause.index(condition)
        left, right = named_value_spans(condition, allow_sequences=True)[role]
        return question.fields.index(role), offset + left, offset + right
    if reading.case_ends and not reading.roles and role in question.fields:
        index = question.fields.index(role)
        start, end = reading.spans[-1][reading.input_columns[index]]
        return index, start, end
    if reading.question_span is None or not reading.units:
        return None
    names = {role}
    names.update(name for alias, name, _, _ in reading.correspondences if alias == role)
    columns = [column for column in reading.input_columns if reading.units[column] in names]
    if len(columns) != 1 or reading.units[reading.target_column] in names:
        return None
    column, = columns
    start, stop = reading.spans[-1][column]
    lo, hi = reading.question_span
    if not lo <= start < stop <= hi:
        return None
    return reading.input_columns.index(column), start, stop


def _revision_site(previous: str, before: _Question, role: str) -> tuple[int, int, int] | None:
    exact = _question_input_span(previous, before, role)
    if exact is not None:
        return exact

    from core.cognition.explicit_role_addresses import noun_phrase_role

    nominal = noun_phrase_role(role)
    if not nominal:
        return None
    # A result name can share the inflection of an input name. In that
    # case the short revision doesn't have an unambiguous operand.
    if nominal == noun_phrase_role(before.target):
        return None
    compatible = [name for name in before.fields if noun_phrase_role(name) == nominal]
    if len(compatible) != 1:
        return None
    return _question_input_span(previous, before, compatible[0])


def _revise_question(previous: str, before: _Question, values: dict[str, int]) -> str | None:
    """Replace only measured input spans and independently read the result back."""
    reading = before.passage
    spans = reading.repairs if reading else before.speech.repairs if before.speech else ()
    repairs = {(kept, end): begin for begin, kept, end in spans}
    question_start = 0
    if reading:
        if reading.question_span:
            question_start = reading.question_span[0]
        elif reading.case_ends:
            question_start = reading.case_ends[-2]
        else:
            return None
    edits = []
    expected = list(before.inputs)
    assigned = set()
    for role, value in values.items():
        site = _revision_site(previous, before, role)
        if site is None:
            return None
        index, start, stop = site
        supplied = measurement_text(previous[start:stop].replace("−", "-")).text
        if (index in assigned or type(before.inputs[index]) is not int
                or not re.fullmatch(r"[+-]?[0-9]{1,10}", supplied) or int(supplied) != before.inputs[index]):
            return None
        # Supersede a previous spoken correction to this operand as a unit.
        start = repairs.get((start, stop), start)
        if start < question_start:
            return None
        edits.append((start, stop, value))
        assigned.add(index)
        expected[index] = value
    combined = previous
    boundary = len(previous)
    for start, stop, value in sorted(edits, reverse=True):
        if stop > boundary:
            return None
        combined = combined[:start] + str(value) + combined[stop:]
        boundary = start
    if read_observation_prediction(combined) is None:
        return None
    after = _read_question(combined)
    if (before.observations, before.fields, before.target, before.reference) != (
        after.observations, after.fields, after.target, after.reference
    ):
        return None
    if bool(before.pairs) != bool(after.pairs) or (before.pairs and before.pairs.layouts != after.pairs.layouts):
        return None
    if reading is None:
        if after.passage is not None:
            return None
    elif after.passage is None or (
        reading.input_columns, reading.target_column, reading.units
    ) != (after.passage.input_columns, after.passage.target_column, after.passage.units):
        return None
    return combined if after.inputs == tuple(expected) else None


def _revise_by_value(previous: str, before: _Question, old: int, new: int) -> str | None:
    """A repeated amount is ambiguous even if only one occurrence can vary."""
    reading = before.passage
    if reading is None or reading.roles or not reading.case_ends or before.reference:
        return None
    positions = []
    for column, (start, end) in enumerate(reading.spans[-1]):
        if column == reading.target_column:
            continue
        supplied = measurement_text(previous[start:end].replace("−", "-")).text
        if not re.fullmatch(r"[+-]?[0-9]{1,10}", supplied):
            return None
        if int(supplied) == old:
            positions.append(column)
    if len(positions) != 1 or positions[0] not in reading.input_columns:
        return None
    role = before.fields[reading.input_columns.index(positions[0])]
    return _revise_question(previous, before, {role: new})


def potential_observation_followup(said: str) -> bool:
    """Limit history reads to questions with values or potential measurements."""
    from core.learning.object_forecast import read_object_replacement

    if not 0 < len(said) <= _TEXT_LIMIT:
        return False
    if read_input_revision(said) is not None or read_value_replacement(said) is not None:
        return True
    if "[" in said and (said.rstrip().endswith("?") or read_object_replacement(said) is not None):
        return True
    try:
        view = measurement_text(said).text
    except ValueError:
        return False
    if not re.search(r"\b(?:true|false|[0-9]+)\b", view, re.I):
        return False
    questions = said.count("?")
    if not questions and said.count("(") == 1 and said.rstrip().endswith(")"):
        return True
    if questions == 1:
        if compact_question(said.strip()) or note_question(said, MAX_SEMANTIC_PROGRAM_INPUTS):
            return True
        return bool(re.search(r"\b(?:how\s+(?:many|much)|(?:when|if))\s+|(?:->|=>|→)", said, re.I))
    return questions == 0 and bool(
        (said.rstrip().endswith(".") and (
            re.search(r"\b(?:when|if)\s+", said, re.I) or len(re.findall(r"\b[0-9]+\b", view)) >= 3
        )) or (re.search(r"\b(?:when|if)\s+|(?:->|=>|→)", said, re.I) and is_observation_note(said))
    )


def is_observation_note(said: str) -> bool:
    """Recognize a complete note of named measurements before using it as evidence."""
    from core.learning.active_procedure import _MAX_ROWS
    from core.learning.object_observations import read_object_observations

    if not 0 < len(said) <= _TEXT_LIMIT or "?" in said:
        return False
    try:
        require_point_observations(said)
        read_observations(said, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1,
                          exact_rational=True, min_rows=1, allow_sequences=True)
    except ValueError:
        if "[" in said or "]" in said:
            try:
                read_object_observations(said, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1,
                                         min_rows=1)
            except ValueError:
                return False
            return True
        if complete_note(said, MAX_SEMANTIC_PROGRAM_INPUTS):
            return True
        if not said.rstrip().endswith("."):
            return bool(assignment_note(said))
        try:
            observed_measurements(said, max_inputs=MAX_SEMANTIC_PROGRAM_INPUTS, max_rows=_MAX_ROWS - 1, min_rows=1)
        except ValueError:
            return bool(assignment_note(said))
    return True


def _closed_note(note: str) -> str:
    """Insert a sentence boundary only after the complete note was recognized."""
    words = note.strip()
    return words if words.endswith(".") else words + "."


def prediction_from_notes(notes: tuple[str, ...], question: str) -> dict[str, str] | None:
    """Read one new question over the measurements already supplied as whole notes."""
    from core.learning.object_forecast import read_object_forecast

    from core.learning.active_procedure import _MAX_ROWS

    if not 2 <= len(notes) < _MAX_ROWS or question.count("?") != 1 or len(question) + sum(map(len, notes)) > _TEXT_LIMIT:
        return None
    separate = (bool(observation_periods(question, allow_sequences=True))
                and not note_question(question, MAX_SEMANTIC_PROGRAM_INPUTS))
    valid_note = assignment_note if separate else is_observation_note
    if not all(valid_note(note) for note in notes):
        return None
    reports = tuple(_closed_note(note) for note in notes)
    combined = " ".join((*reports, question.strip()))
    if len(combined) > _TEXT_LIMIT:
        return None
    if separate:
        # Every exchange must end at a case boundary. A misplaced
        # sentence or sample supplied inside the question cannot fill
        # a gap in another turn, even if the joined words would parse.
        try:
            passage = _read_question(combined).passage
        except ValueError:
            return None
        ends = tuple(stop - 1 for stop in accumulate(len(report) + 1 for report in reports))
        if (not passage or passage.case_ends[:-1] != ends or passage.target_column != len(passage.spans[0]) - 1):
            return None
        return {"text": combined}
    if read_object_forecast(combined) is not None:
        return {"text": combined}
    if len(observation_periods(combined, allow_sequences=True)) < 4:
        return None
    try:
        bound = _read_question(combined)
    except ValueError:
        return None
    # A new cross-domain frame needs its own observations. Here every note
    # and the question have to name the same inputs and outcome.
    if bound.reference or (bound.passage is not None and not bound.passage.roles):
        return None
    if bound.passage and bound.passage.note_spans:
        # A complete record must come from one exchange. A new question
        # cannot finish the last record or silently add a check case.
        if (len(bound.passage.note_spans) != len(notes)
                or not all(complete_note(note, MAX_SEMANTIC_PROGRAM_INPUTS) for note in notes)
                or not note_question(question, MAX_SEMANTIC_PROGRAM_INPUTS)):
            return None
    return {"text": combined}


def _same_source_rows(before: _Question, examples: str) -> bool:
    """Read the old samples without their question and require the same role assignments."""
    from core.learning.observed_procedure import _partitions, read_procedure_examples

    try:
        source, _ = read_procedure_examples(examples)
        support, checks = _partitions(source)
    except ValueError:
        return False
    fields, target = before.fields, before.target
    if before.passage:
        passage = before.passage
        if len(passage.units) != len(passage.input_columns) + 1:
            return False
        fields = tuple(passage.units[i] for i in passage.input_columns)
        target = passage.units[passage.target_column]
    if len(set(fields)) != len(fields) or set(source["fields"]) != set(fields) or source["outcome"] != target:
        return False
    order = tuple(fields.index(field) for field in source["fields"])
    rows = tuple(TaskInstance(tuple(row.inputs[i] for i in order), row.output) for row in before.observations)
    # Python treats bool and int as equal. A re-reading must preserve the
    # value types as well, so a proved predicate cannot become a count.
    return rows == (*support, *checks) and all(
        type(value) is int for row in rows for value in (*row.inputs, row.output)
    )


def _proposed_value(value: Any) -> ObservationValue:
    if isinstance(value, str):
        return Fraction(value)
    return tuple(value) if isinstance(value, list) else value


def measurement_reply(previous: str, delivered: str, value: SemanticValue) -> str | None:
    """Recover the exact question that asked for this one measured output."""
    if read_observation_prediction(previous) is None:
        return None
    before = _read_question(previous)
    if (before.passage and not before.passage.ordered_rows) or type(value) is not type(before.observations[0].output):
        return None
    _, _, question, proof = predict_from_observations({"text": previous})
    proposal = proof.get("proposed_observation")
    if (not proposal or not proposal.get("selected_trial") or proof["status"] != "unresolved"
            or question != delivered or proposal["fields"] != list(before.fields)):
        return None
    if before.passage and before.passage.ordered_rows:
        return _continue(previous, before, before.passage.reported_row(proposal["inputs"], value), False, False, proof)
    if before.table is not None:
        inputs = tuple(proposal["inputs"])
        if type(value) is not int or not all(type(item) is int for item in inputs):
            return None
        row = dict(zip((*before.fields, before.target), (*inputs, value), strict=True))
        combined = before.table.append_measurement(previous, row)
        if read_observation_prediction(combined) is None:
            return None
        after = _read_question(combined)
        return combined if after.observations == (*before.observations, TaskInstance(inputs, value)) else None
    if before.pairs:
        extra = f"{before.fields[0]} {proposal['inputs'][0]} -> {before.target} {semantic_value_to_json(value)}."
        combined = previous.rstrip() + (" " if previous.rstrip().endswith(("?", ".")) else ". ") + extra
        if read_observation_prediction(combined) is None:
            return None
        after = _read_question(combined)
        expected = TaskInstance(tuple(map(_proposed_value, proposal["inputs"])), value)
        if (after.pairs and (after.fields, after.inputs, after.target) == (before.fields, before.inputs, before.target)
                and after.observations == (*before.observations, expected)):
            return combined
        return None
    settings = ", ".join(f"{key}={v}" for key, v in zip(before.fields, proposal["inputs"], strict=True))
    note = f"{settings} -> {before.target}={semantic_value_to_json(value)}."
    return _continue(previous, before, note, False, False, proof)


def continue_observations(
    previous: str, said: str, *, allow_new_frame: bool = True, allow_input_revision: bool = False,
) -> str | None:
    """Rebind the next case to the earlier *supplied* data, never a prediction.

    For a bare observation, only a reply giving the requested distinguishing
    measurement can reopen a question. Recompute that request from source.
    """
    from core.learning.object_forecast import read_object_forecast, revise_object_forecast

    if not potential_observation_followup(said) or read_observation_prediction(previous) is None:
        return None
    if forecast := read_object_forecast(previous):
        return revise_object_forecast(forecast, said) if allow_input_revision else None
    return _continue(previous, _read_question(previous), said, allow_new_frame, allow_input_revision)


def _continue(
    previous: str, before: _Question, said: str, allow_new_frame: bool, allow_input_revision: bool,
    verified_question: dict[str, Any] | None = None,
) -> str | None:
    if revision := read_input_revision(said):
        return _revise_question(previous, before, revision) if allow_input_revision else None
    if replacement := read_value_replacement(said):
        return _revise_by_value(previous, before, *replacement) if allow_input_revision else None
    if before.pairs:
        return None
    if before.table is not None:
        combined = previous[:before.table.question_start] + said.strip()
        if read_observation_prediction(combined) is None:
            return None
        after = _read_question(combined)
        return combined if after.table == before.table and after.target == before.target and "?" in said else None
    count = before.passage.sentences_per_case if before.passage else 1
    if before.passage and before.passage.question_span:
        start, stop = before.passage.question_span
        examples = previous[:start] + " " + previous[stop:]
        earlier_question = previous[start:stop]
    elif before.passage and before.passage.case_ends:
        end = before.passage.case_ends[-2]
        examples, earlier_question = previous[:end], previous[end:]
    else:
        layout = before.speech.text if before.speech is not None else previous
        end = observation_periods(layout, allow_sequences=True)[-count] + 1
        examples, earlier_question = previous[:end], previous[end:]
    asking = "?" in said
    if before.passage and before.passage.note_spans:
        # A question in the middle of a notebook can leave an unterminated
        # last line. Never join that measurement with the next exchange.
        examples = examples.rstrip() + "\n"
    if asking:
        if compact_question(said.strip()) and not (allow_input_revision and before.passage and before.passage.layout):
            return None
        combined = examples + " " + said.strip()
    else:
        note = _closed_note(said) if count == 1 and is_observation_note(said) else said.strip()
        if type(before.inputs[0]) is bool or len(observation_periods(note, allow_sequences=True)) != count:
            return None
        combined = examples + " " + note + " " + earlier_question.strip()
    if read_observation_prediction(combined) is None:
        return None
    after = _read_question(combined)
    if after.reference and not before.reference:
        return combined if (
            asking and allow_new_frame and after.reference.strip() == examples.strip()
            and _same_source_rows(before, examples)
        ) else None
    earlier_rows = after.observations if asking else after.observations[:-1]
    if (before.reference.strip() != after.reference.strip() or before.fields != after.fields or before.target != after.target
            or before.observations != earlier_rows):
        return None
    if before.passage and (not after.passage or before.passage.target_column != after.passage.target_column
                           or before.passage.sentences_per_case != after.passage.sentences_per_case):
        return None
    if not asking:
        prior = verified_question or predict_from_observations({"text": previous})[3]
        proposal = prior.get("proposed_observation")
        if (len(after.observations) != len(before.observations) + 1 or before.inputs != after.inputs
                or not proposal or tuple(_proposed_value(value) for value in proposal["inputs"]) != after.observations[-1].inputs):
            return None
    return combined
