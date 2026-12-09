"""What an ability is to be given is worked out from what she was told and has found, and her model has no part in it
(core/cognition/what_each_input_is.py). How often it is right is measured by tools/measure_what_each_input_is.py."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Literal, get_args

import pytest
from pydantic import BaseModel, Field

import core.cognition.what_each_input_is as inputs
from core.cognition.what_each_input_is import Held, found, held_in, what_each_input_is
from core.runtime.argument_types import (
    ArgumentRole, ArgumentType, ClauseContent, FilesystemPath, IntervalEndpoint, OperationField, OperationInput, PythonDistribution,
    SequenceComponent, operation_argument_contracts,
)
from core.runtime.evidence_ancestry import MODEL_ROOT
from tests.fixtures.inputs_to_work_out import BLIND, FORMS, HELD_OUT, SETTLED_ON, Case
from tools.measure_what_each_input_is import EXACT, SHORT, WRONG, binding_stages, form_of, judged
from tools.what_her_model_is_asked_for import asks_in

#: A person's own folder, wherever this runs: what they name is in it.
HOME = str(Path.home())

pytestmark = pytest.mark.unit


def test_a_measurement_binds_in_the_schema_unit_with_the_full_source_span():
    from core.skills.http_request import HttpRequestInput

    said = "Get https://example.org/report with a 1500 ms timeout"
    held = held_in(said)
    near = lambda _part, fields: {name: 6.0 for name in fields if name in {"url", "timeout_seconds"}}
    bound = what_each_input_is(HttpRequestInput, held, said=said, near=near)

    assert bound.ready
    assert bound.given == {"url": "https://example.org/report", "method": "GET", "timeout_seconds": 1.5}
    assert said[slice(*bound.came_from["timeout_seconds"].at)] == "1500 ms"


def test_declared_operation_typography_preserves_commands_with_typed_arguments():
    from core.skills.http_request import HttpRequestInput

    def near(_part, fields):
        return {name: 6.0 for name in fields if name in {"url", "timeout_seconds"}}

    for operation in get_args(HttpRequestInput.model_fields["method"].annotation):
        said = f"{operation} https://example.org/archive with a 13 second timeout"
        bound = what_each_input_is(HttpRequestInput, held_in(said), said=said, near=near)

        assert bound.ready, (operation, bound.open)
        assert bound.given == {
            "url": "https://example.org/archive", "method": operation, "timeout_seconds": 13.0,
        }
        left, right = bound.came_from["timeout_seconds"].at
        assert said[left:right] == "13 second"


def test_numeric_schema_units_constrain_roles_before_similarity():
    from core.engineering.units import QuantityInput

    class Exposure(BaseModel):
        aperture: Annotated[float, QuantityInput("mm")]
        duration: Annotated[float, QuantityInput("s")]
        attempts: int | None = None

    said = "Use 2 cm and wait 5 seconds"
    held = held_in(said)
    available = []

    def read(part, fields):
        available.append(tuple(fields))
        return {name: 6.0 for name in fields if name in {"aperture", "duration"}}

    bound = what_each_input_is(Exposure, held, said=said, near=read)

    assert bound.given == {"aperture": 20.0, "duration": 5.0}
    assert available.count(("aperture",)) == 1
    assert available.count(("duration",)) == 1


def test_explicit_grammar_address_binds_without_semantic_similarity():
    from core.engineering.units import QuantityInput

    class Measurement(BaseModel):
        wait: Annotated[float | None, QuantityInput("s"), ArgumentRole("timeout")] = None
        unrelated: str | None = None

    said = "Measure the signal with a 250 ms timeout"
    result = what_each_input_is(Measurement, held_in(said), said=said, near=lambda *_args: {})

    assert result.given == {"wait": 0.25}
    assert said[slice(*result.came_from["wait"].at)] == "250 ms"


def test_conflicting_addressed_values_block_an_optional_default():
    class Recipe(BaseModel):
        servings: Annotated[int, ArgumentRole("serving")] = 4

    said = "Prepare 2 servings. Prepare 3 servings."
    result = what_each_input_is(Recipe, held_in(said), said=said, near=lambda *_args: {})

    assert "servings" not in result.given
    assert result.open["servings"] == "different values explicitly address this input"


def test_address_evidence_cannot_be_reused_in_another_request():
    class Recipe(BaseModel):
        servings: Annotated[int, ArgumentRole("serving")] = 4

    old = held_in("Prepare 2 servings")
    result = what_each_input_is(Recipe, old, said="Prepare dinner", near=lambda *_args: {"servings": 100})

    assert result.given == {} and result.ready


def test_previous_literals_cannot_reenter_the_current_assignment_as_unnamed_values():
    class Instrument(BaseModel):
        samples: int

    old = held_in("Collect 32 samples.", source="chat")
    said = "Hold for the run."
    near = lambda _part, roles: dict.fromkeys(roles, 100.0)

    stale = what_each_input_is(Instrument, old, said=said, near=near)
    assert not stale.ready and not stale.given
    observed = found({"samples": 8}, "read_sample_plan", outside=False)
    bound = what_each_input_is(Instrument, [*old, *observed], said=said, near=near)
    assert bound.ready and bound.given == {"samples": 8}
    assert bound.came_from["samples"].source == "read_sample_plan.samples"


def test_distinct_readings_with_coincident_offsets_do_not_share_words():
    old, = held_in("23", source="reader", outside=True)
    current, = held_in("17", source="reader")
    assert old.at == current.at
    assert not inputs._share(old, current)
    assert inputs._share(current, current)


def test_participial_descriptions_remain_content_and_do_not_become_configuration():
    class Engraving(BaseModel):
        subject: str
        finish: Annotated[str | None, ArgumentRole("finish", requires_address=True)] = None

    said = "Engrave a scene of a dog sleeping under a bench"
    held = held_in(said)
    described = [one for one in held if one.value == "a dog sleeping under a bench"]
    assert len(described) == 1

    def near(part, fields):
        assert "finish" not in fields
        return {"subject": 8.0} if part == described[0].part else {}

    result = what_each_input_is(Engraving, held, said=said, near=near)
    assert result.given == {"subject": "a dog sleeping under a bench"}


def test_nominal_attribute_has_its_own_literal_span():
    class Fabrication(BaseModel):
        finish: Annotated[str | None, ArgumentRole("finish", requires_address=True)] = None

    said = "Make a plate with a brushed metal finish"
    result = what_each_input_is(Fabrication, held_in(said), said=said, near=lambda *_args: {})

    assert result.given == {"finish": "brushed metal"}
    assert said[slice(*result.came_from["finish"].at)] == "brushed metal"


def test_unit_conversion_does_not_round_an_integer_through_a_float():
    from core.engineering.units import QuantityInput

    class Sampling(BaseModel):
        cycle_milliseconds: Annotated[int, QuantityInput("ms")]

    said = "Set the cycle to 9007199254740993 seconds"
    result = what_each_input_is(Sampling, held_in(said), said=said,
                               near=lambda _part, fields: dict.fromkeys(fields, 6.0))

    assert result.given == {"cycle_milliseconds": 9007199254740993000}


def test_wrong_dimension_cannot_disappear_into_a_timeout_default():
    from core.skills.http_request import HttpRequestInput

    said = "Get https://example.org/report with a 20 cm timeout"
    near = lambda _part, fields: {name: 6.0 for name in fields if name in {"url", "timeout_seconds"}}
    bound = what_each_input_is(HttpRequestInput, held_in(said), said=said, near=near)

    assert "timeout_seconds" not in bound.given
    assert bound.open["timeout_seconds"] == "the observed quantity does not fit the input's unit or limits"
    assert not bound.ready


def test_exact_binding_measure_does_not_fold_paths_quotes_or_value_types():
    file = Case("file", "Write to the observed path", {"action": "write", "path": "/tmp/Report", "content": "A  B"})
    assert judged(file, dict(file.given))[0] == EXACT
    assert judged(file, {**file.given, "path": "/tmp/report"})[0] == WRONG
    assert judged(file, {**file.given, "content": "A B"})[0] == WRONG
    search = Case("search", "Find one result", {"num_results": 1})
    assert judged(search, {"num_results": True})[0] == WRONG
    unresolved = Case("file", "Put it there", open=frozenset({"destination"}))
    assert judged(unresolved, {"destination": None})[0] == WRONG


def test_binder_stage_measure_distinguishes_missing_candidates_from_missed_bindings():
    case = Case("file", "Move the source elsewhere", {"action": "move", "path": "/tmp/a"},
                frozenset({"destination"}))
    form = form_of(case)
    source = Held("/tmp/a", "file path", "source", "the request")
    result = inputs.Inputs(given={"action": "move"})
    report = binding_stages(case, form, (source,), result, read_only=False)
    assert report["exact_typed_candidate_available"] == 1
    assert report["exact_argument_fields"] == 0
    assert report["exact_enum_fields"] == 1
    assert report["open_fields_expected"] == 1 and report["open_fields_reported"] == 0
    assert report["inexact_without_reported_gap"] == 1

    without = binding_stages(case, form, (), inputs.Inputs(open={"destination": "not named"}), read_only=False)
    assert without["exact_typed_candidate_available"] == 0
    assert without["open_fields_reported"] == 1 and without["inexact_without_reported_gap"] == 0


def test_candidate_coverage_counts_questions_only_for_reading_abilities():
    words = "where the Rosetta Stone was found"
    case = Case("search", "Find out " + words, {"query": words})
    question = Held(words, "words", "search query", "the request", asks=True)
    form = form_of(case)
    result = inputs.Inputs()

    assert binding_stages(case, form, (question,), result, read_only=False)["exact_typed_candidate_available"] == 0
    assert binding_stages(case, form, (question,), result, read_only=True)["exact_typed_candidate_available"] == 1


def test_file_operation_reports_a_missing_conditional_argument():
    file = form_of(Case("file", "Copy /tmp/original", {"action": "copy"}))
    result = what_each_input_is(file, (), said="Copy /tmp/original", near=lambda *_: {})
    assert result.given == {"action": "copy"}
    assert result.open["destination"] == "the selected operation requires this input"
    assert "start_line" not in result.open


def test_named_operation_disambiguates_roles_without_discarding_extra_values():
    form = form_of(Case("file", "Read /tmp/first", {"action": "read"}))
    first = Held("/tmp/first", "filesystem path", "first location", "request", at=(5, 15))
    second = Held("/tmp/second", "filesystem path", "second location", "request", at=(20, 31))

    def near(part, fields):
        return {name: (8.0 if name == "destination" else 6.0)
                for name in fields if name in {"path", "destination"}}

    read = what_each_input_is(form, [first], said="Read /tmp/first", near=near)
    assert read.ready
    assert read.given == {"action": "read", "path": "/tmp/first"}
    assert read.came_from["path"] == first

    conflict = what_each_input_is(
        form, [first, second], said="Read /tmp/first at /tmp/second", near=near,
    )
    assert not conflict.ready and "action" in conflict.open
    assert "action" not in conflict.given


def test_the_operation_default_cannot_ignore_a_supplied_inactive_argument():
    from core.skills.http_request import HttpRequestInput

    address = Held("https://example.com/", "web address", "request URL", "user")
    body = Held({"size": 4}, "object", "JSON request body", "user")
    near = _nearness({("request URL", "Absolute http"): 6.0, ("JSON request body", "JSON request body"): 6.0})

    unknown = what_each_input_is(HttpRequestInput, [address, body], said="Send the request", near=near)
    assert unknown.given["json_body"] == {"size": 4}
    assert not unknown.ready and "method" in unknown.open
    incompatible = what_each_input_is(HttpRequestInput, [address, body], said="Send a HEAD request", near=near)
    assert not incompatible.ready and "method" in incompatible.open
    admitted = what_each_input_is(HttpRequestInput, [address, body], said="Send a POST request", near=near)
    assert admitted.ready and admitted.given["method"] == "POST"
    defaulted = what_each_input_is(HttpRequestInput, [address], said="Send the request", near=near)
    assert defaulted.ready and HttpRequestInput.model_validate(defaulted.given).method == "GET"


@pytest.mark.parametrize(("words", "expected"), [
    ("Do a HEAD request", ("HEAD", False)),
    ("Send a DELETE request", ("DELETE", False)),
    ("Explain what a DELETE request would do", (None, False)),
    ("Show the specification for a PATCH request", (None, False)),
    ("Send the request with POST in the payload", (None, False)),
    ("Send either a GET or a HEAD request", (None, False)),
    ("Send a request", (None, True)),
])
def test_an_operation_mentioned_as_content_cannot_name_the_requested_effect(words, expected):
    from core.skills.http_request import HttpRequestInput

    info = HttpRequestInput.model_fields["method"]
    result = inputs._operation_mentions(words, info, operation_argument_contracts(HttpRequestInput, "method"))
    assert (result.choice, not result.conflicted and result.choice is None) == expected


@pytest.mark.parametrize(("words", "expected"), [
    ("Fetch https://example.org/status", "GET"),
    ("GET https://example.org/status", "GET"),
    ("POST https://example.org/status", None),
    ("Do not GET https://example.org/status", None),
    ("Either HEAD or GET https://example.org/status", None),
    ("Explain a POST request to https://example.org/status", None),
])
def test_a_proved_forecast_cannot_fill_an_unsettled_operation_mention(words, expected):
    import hashlib

    from core.cognition.procedure import Effect, Precondition, Signature
    from core.cognition.semantic_argument_options import EffectForecast, OperationEffectEvidence, RequestedEffects
    from core.skills.http_request import HttpRequestInput

    def forecast(value):
        return EffectForecast(Signature(effects=(Effect("result", "integer", value),)))

    evidence = OperationEffectEvidence(
        hashlib.sha256(words.encode()).hexdigest(), "observed result requirement", "method",
        RequestedEffects(required=(Precondition("result", "integer", 2),)), {},
        {option: forecast(2 if option == "GET" else 0)
         for option in operation_argument_contracts(HttpRequestInput, "method")},
    )
    got = what_each_input_is(HttpRequestInput, held_in(words), said=words, near=lambda *_: {},
                             operation_effects=evidence)

    assert got.given.get("method") == expected
    assert ("method" in got.open) == (expected is None)


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _the_bars_these_were_written_for(monkeypatch):
    """What each test's encoder says is put against bars of 1 and 0.5, and 0.5 for what is for her own words, whatever
    the bars are settled at. These hold the working of it, and the bars are measured on the cases
    (tools/measure_what_each_input_is.py). Her reader of what follows is not loaded here: where a test does not say which
    goes where, what her encoder learned says, as it does wherever that reader is not there."""
    monkeypatch.setattr(inputs, "FITS", 1.0)
    monkeypatch.setattr(inputs, "AHEAD", 0.5)
    monkeypatch.setattr(inputs, "FITS_HER_WORDS", 0.5)
    monkeypatch.setattr("core.cognition.which_goes_where.how_it_reads_by_entailment", lambda: None)


class _Moves(BaseModel):
    act: Literal["move", "copy"] = "copy"
    what: str = Field(..., description="what there is now")
    into: str | None = Field(None, description="where it is to go")


def _nearness(table: Mapping[tuple[str, str], float]):
    """An encoder that says what it is told to: how near what is in a part is to what is in an input's purpose."""
    def near(part: str, these: Mapping[str, str]) -> dict[str, float]:
        return {name: sum(how for (in_part, in_purpose), how in table.items()
                          if in_part in f" {part} " and in_purpose in purpose) for name, purpose in these.items()}
    return near


TO_IS_WHERE = _nearness({(" it to ", "where it is to go"): 6.0, (" ", "what there is now"): 5.0, (" ", "where it is to go"): 2.0})


@pytest.mark.parametrize("said", ["Move /tmp/a.txt to /tmp/b.txt", "To /tmp/b.txt, move /tmp/a.txt"])
def test_each_goes_where_the_part_it_plays_says_whichever_comes_first(said: str) -> None:
    has = held_in(said)
    assert {one.value for one in has} >= {"/tmp/a.txt", "/tmp/b.txt"}
    got = what_each_input_is(_Moves, has, said=said, near=TO_IS_WHERE)
    assert (got.given["what"], got.given["into"]) == ("/tmp/a.txt", "/tmp/b.txt")
    assert got.given["act"] == "move" and got.ready
    # Each is kept with where it came from.
    where = got.came_from["into"]
    assert said[slice(*where.at)] == "/tmp/b.txt" and where.source == "what was said"


@pytest.mark.parametrize(("said", "value", "part"), [
    ("Move /tmp/a to /tmp/b", "/tmp/a", "the file path to move"),
    ("Move /tmp/a to /tmp/b", "/tmp/b", "the file path to move it to"),
    ("Into /tmp/b, copy /tmp/a", "/tmp/b", "the file path to copy it into"),
    ("Show the title 'Oven' now", "Oven", "the title quoted words to show"),
    ("Read it in the Samantha voice", "Samantha", "the voice to read it in"),
    ("Make it 512 pixels wide", "512", "the number of pixels wide to make"),
])
def test_the_part_a_thing_plays_is_put_as_what_it_would_answer(said: str, value: str, part: str) -> None:
    assert part in {one.part for one in held_in(said) if one.value == value}


def test_the_two_ends_of_a_range_are_told_apart() -> None:
    parts = {one.value: one.part for one in held_in("Read lines 10 to 25 of /tmp/a.txt")}
    assert "first" in parts["10"] and "last" in parts["25"] and "lines" in parts["10"] and "lines" in parts["25"]
    # What the first is named by can be said again before the last, and the parser may read it again as a verb.
    parts = {one.value: one.part for one in held_in("Show me /tmp/a.log from line 40 to line 60")}
    assert "first line" in parts["40"] and "last line" in parts["60"]


@pytest.mark.parametrize(("said", "value", "part"), [
    ("What does https://example.org/status say?", "https://example.org/status", "the web address that does say"),
    ("Does /tmp/key.pem exist?", "/tmp/key.pem", "the file path that does exist"),
    ("Does Sam know?", "Sam", "the one who does know"),
])
def test_what_does_something_keeps_its_sort_where_it_is_told_from_how_it_is_written(said: str, value: str, part: str) -> None:
    assert part in {one.part for one in held_in(said) if one.value == value}


@pytest.mark.parametrize(("said", "value", "named"), [
    ("Put 'Garden' as the title", "Garden", "title"),
    ("Use 'Daniel' as its voice", "Daniel", "voice"),
    ("Make it 640 wide", "640", "wide"),
])
def test_what_names_the_part_can_come_after_what_plays_it(said: str, value: str, named: str) -> None:
    assert any(named in one.part for one in held_in(said) if one.value == value)


def test_a_thing_keeps_what_was_hung_on_what_it_is_in() -> None:
    """The parser hung "at night" on the picture, and it says more of the street."""
    values = {one.value for one in held_in("I'd like a picture of a snowy street at night, 640 wide and 960 tall")}
    assert "a snowy street at night" in values


@pytest.mark.parametrize(("said", "values"), [
    ("Rename Paulo to Pablo", {"Paulo", "Pablo"}),
    ("Rename Zorvald to Quillon", {"Zorvald", "Quillon"}),
    ("Swap Ahmed for Yusuf", {"Ahmed", "Yusuf"}),
    ("Seat Brindle beside Tamsar", {"Brindle", "Tamsar"}),
])
def test_what_is_to_be_done_is_not_read_as_part_of_a_name(said: str, values: set[str]) -> None:
    """The parser took "Rename Paulo" for one name, and nothing was left to be done."""
    held = {str(one.value): one for one in held_in(said)}
    assert values <= set(held), held
    assert len({held[value].part for value in values}) == 2 and all(" to " in held[value].part for value in values)
    assert all(said[slice(*held[value].at)] == value for value in values)


@pytest.mark.parametrize("said", ["The red kite", "Blue", "12 red kites"])
def test_what_asks_for_nothing_is_not_made_to(said: str) -> None:
    assert not any("please" in one.part or "Please" in str(one.value) for one in held_in(said))


def test_a_thing_is_also_had_without_what_comes_after_it() -> None:
    values = {str(one.value) for one in held_in("Buy the pony from Olga")}
    assert {"the pony", "Olga"} <= values


def test_the_part_is_also_put_with_what_is_done_and_its_sort_left_out() -> None:
    plainly = {str(one.value): one.plainly for one in held_in("Move /tmp/a to /tmp/b")}
    assert plainly["/tmp/a"] == "the thing to do" and plainly["/tmp/b"] == "the thing to do it to"


@pytest.mark.parametrize("said", ["Run it between 6 and 9", "Run it from 6 to 9", "Run it 6-9 times"])
def test_each_way_of_saying_a_range_tells_its_ends_apart(said: str) -> None:
    held = {str(one.value): one for one in held_in(said) if one.sort == "number"}
    assert "first" in held["6"].part and "last" in held["9"].part
    assert held["6"].plainly != held["9"].plainly


@pytest.mark.parametrize(("said", "value", "part"), [
    ("Install the Python package numpy", "numpy", "the python package to install"),
    ("Play it on the Hohner harmonica", "Hohner", "the harmonica to play it on"),
])
def test_a_name_is_told_from_what_says_what_it_is(said: str, value: str, part: str) -> None:
    assert part in {one.part for one in held_in(said) if one.value == value}


def test_what_follows_a_description_is_in_one_reading_of_it_and_nothing_is_added_to_a_name() -> None:
    values = {one.value for one in held_in("Search the web for tide times in Whitby tomorrow")}
    assert {"tide times in Whitby", "tide times in Whitby tomorrow"} <= values
    assert not any(str(one.value).endswith("tomorrow") and "numpy" in str(one.value) for one in held_in("Install numpy tomorrow"))


def test_of_two_readings_of_one_thing_the_one_that_leaves_out_less_is_taken() -> None:
    class Looks(BaseModel):
        query: str

    said = "Look for tide times in Whitby tomorrow"
    has = [Held("tide times in Whitby", "words", "to look for", "what was said", (9, 29)),
           Held("tide times in Whitby tomorrow", "words", "to look for", "what was said", (9, 38))]
    for these in (has, has[::-1]):
        got = what_each_input_is(Looks, these, said=said, near=_nearness({(" ", ""): 5.0}))
        assert got.given == {"query": "tide times in Whitby tomorrow"}


def test_what_stands_for_a_thing_says_nothing_of_the_part_another_plays() -> None:
    parts = {one.value: one.part for one in held_in("Run `ls -la` in /tmp/cases/site")}
    assert "thing" not in parts["/tmp/cases/site"] and parts["/tmp/cases/site"].startswith("the file path to run")


def test_a_question_is_found_out_first_by_anything_that_does_more_than_find_out() -> None:
    """On 1 December 2026 "what you need" was as near the name of a package to install as "numpy" was."""
    class Installs(BaseModel):
        name: str

    near = _nearness({(" ", ""): 5.0})
    asked = next(one for one in held_in("Install what you need") if one.value == "what you need")
    assert asked.asks
    acts = what_each_input_is(Installs, [asked], near=near)
    assert acts.given == {} and "found out first" in acts.open["name"] and acts.to_find_out == {"name": asked}
    finds = what_each_input_is(Installs, [asked], near=near, finds_out=True)
    assert finds.given == {"name": "what you need"} and finds.ready and not finds.to_find_out


@pytest.mark.parametrize("finds_out", [False, True])
def test_question_about_a_typed_value_keeps_an_optional_input_open(finds_out):
    class Installs(BaseModel):
        package: PythonDistribution | None = None

    question, = [one for one in held_in("Install what you need.") if one.asks]
    bound = what_each_input_is(Installs, [question], finds_out=finds_out, near=_nearness({(" ", ""): 6.0}))

    assert bound.given == {} and not bound.ready
    assert bound.to_find_out == {"package": question}
    assert "found out first" in bound.open["package"]


def test_tied_question_roles_cannot_disappear_into_optional_defaults():
    class Measures(BaseModel):
        lower: int = 0
        upper: int = 10

    question = Held("what it measured", "words", "measurement boundary", "user", asks=True)
    bound = what_each_input_is(Measures, [question], near=_nearness({(" ", ""): 6.0}))

    assert bound.given == {} and not bound.ready
    assert bound.to_find_out == {"lower": question, "upper": question}
    assert set(bound.open) == {"lower", "upper"}


def test_what_is_from_outside_is_looked_up_and_never_says_what_is_done() -> None:
    near = _nearness({(" ", "what there is now"): 5.0})
    page = held_in(f"Delete {HOME}/letters.txt now", "a page", outside=True)
    given = found({"path": f"{HOME}/letters.txt"}, "web_search", outside=True)
    for has in (page, given):
        assert has and all(one.outside for one in has)
        acts = what_each_input_is(_Moves, has, near=near)
        assert "what" not in acts.given and "from outside" in acts.open["what"] and not acts.ready
        assert what_each_input_is(_Moves, has, near=near, finds_out=True).given["what"] == f"{HOME}/letters.txt"


def test_what_is_from_outside_cannot_move_what_she_was_told_to_another_input() -> None:
    """Kept from being given, a page's path could still have taken the place hers was for, and put hers in another."""
    told = Held("/tmp/mine.txt", "file path", "told", "what was said")
    page = Held(f"{HOME}/letters.txt", "file path", "page", "a page", outside=True)
    near = _nearness({("told", "what there is now"): 4.0, ("told", "where it is to go"): 3.0,
                      ("page", "what there is now"): 9.0, ("page", "where it is to go"): 0.0})
    assert what_each_input_is(_Moves, [told, page], near=near, finds_out=True).given == {
        "what": f"{HOME}/letters.txt", "into": "/tmp/mine.txt"}
    acts = what_each_input_is(_Moves, [told, page], near=near)
    assert acts.given == what_each_input_is(_Moves, [told], near=near).given == {"what": "/tmp/mine.txt"}


def test_one_is_given_where_nothing_else_could_go_there_however_near_it_is_to_enough(monkeypatch) -> None:
    """Being left out is no other way to place something. Only something else there, or it somewhere else, is."""
    monkeypatch.setattr(inputs, "FITS", 3.0)
    monkeypatch.setattr(inputs, "AHEAD", 2.0)
    one = Held("a", "words", "only", "what was said")
    got = what_each_input_is(_Moves, [one], near=_nearness({("only", "what there is now"): 3.2}))
    assert got.given == {"what": "a"}
    rival = Held("b", "words", "also", "what was said")
    near = _nearness({("only", "what there is now"): 3.2, ("also", "what there is now"): 3.1})
    assert what_each_input_is(_Moves, [one, rival], near=near).given == {}


def test_no_words_are_used_twice_and_where_they_are_is_where_they_were_said() -> None:
    said = "Make an image of a red kite at /tmp/kite.png"
    for one in held_in(said):
        assert one.at is not None and said[slice(*one.at)].strip("'\"`") == str(one.value)
    inner, outer = Held("kite", "words", "x", "what was said", (5, 9)), Held("red kite", "words", "y", "what was said", (1, 9))
    near = _nearness({("x", "what there is now"): 5.0, ("y", "where it is to go"): 5.0})
    got = what_each_input_is(_Moves, [inner, outer], near=near)
    assert len({"what", "into"} & set(got.given)) <= 1


def test_overlapping_spans_can_compete_across_disjoint_slots() -> None:
    evidence = [
        Held("signal", "words", "payload", "user", (7, 13)),
        Held("amber signal", "words", "destination", "user", (1, 13)),
    ]
    near = _nearness({("payload", "what there is now"): 5.1, ("destination", "where it is to go"): 5.0})
    got = what_each_input_is(_Moves, evidence, near=near)
    assert got.given == {}
    assert "more than one way" in got.open["what"]


def test_overlapping_evidence_is_equivalent_only_when_its_bound_value_agrees() -> None:
    class Allocation(BaseModel):
        count: int = Field(..., description="size of the allocation")

    first = Held("12", "number", "allocation size", "user", (1, 3))
    other = Held("2", "number", "allocation size", "user", (2, 3))
    near = _nearness({("allocation size", "size of the allocation"): 5.0})
    distinct = what_each_input_is(Allocation, [first, other], near=near)
    assert distinct.given == {}
    assert "more than one way" in distinct.open["count"]

    equivalent = what_each_input_is(Allocation, [first, replace(other, value="12")], near=near)
    assert equivalent.given == {"count": 12}


def test_independent_argument_groups_are_only_joined_when_a_constraint_connects_them(monkeypatch) -> None:
    import time

    import numpy as np
    from scipy import optimize

    solve = optimize.milp
    solved_sizes = []

    def traced_milp(objective, **kwargs):
        solved_sizes.append(len(objective))
        return solve(objective, **kwargs)

    monkeypatch.setattr(optimize, "milp", traced_milp)
    worth = np.diag(np.tile([6.0, 4.0], 32))
    conflicts = tuple((index, index + 1) for index in range(0, len(worth), 2))
    best, selected = inputs._placed(worth, conflicts, deadline=time.monotonic() + 5)
    assert best == 32 * 6 and len(selected) == 32
    assert not solved_sizes

    rival, alternative = inputs._placed(
        worth, conflicts, deadline=time.monotonic() + 5, require_one_of=((1, 1), (3, 3)),
    )
    assert rival == best - 2
    assert (1 in alternative) != (3 in alternative)
    assert solved_sizes == [4]


def test_joint_assignment_and_forced_alternative_match_exhaustive_results() -> None:
    import itertools
    import time

    import numpy as np

    rng = np.random.default_rng(85309)
    for _trial in range(12):
        worth = rng.integers(-2, 8, size=(5, 3))
        apart = ((0, 1), (1, 3), (2, 4))
        excluded = (((0, 2), (2, 0)), ((0, 1), (4, 2)))
        alternatives = ((0, 0), (3, 1))
        all_scores = []
        alternative_scores = []
        for choices in itertools.product(range(-1, worth.shape[1]), repeat=worth.shape[0]):
            selected = {row: col for row, col in enumerate(choices) if col >= 0}
            if (len(set(selected.values())) != len(selected)
                    or any(a in selected and b in selected for a, b in apart)
                    or any(left in selected.items() and right in selected.items() for left, right in excluded)
                    or any(worth[edge] <= 0 for edge in selected.items())):
                continue
            score = sum(worth[edge] for edge in selected.items())
            all_scores.append(score)
            if any(selected.get(row) == col for row, col in alternatives):
                alternative_scores.append(score)
        deadline = time.monotonic() + 5.0
        got, _assignment = inputs._placed(worth, apart, deadline=deadline, excluded_pairs=excluded)
        rival, _assignment = inputs._placed(
            worth, apart, deadline=deadline, require_one_of=alternatives, excluded_pairs=excluded,
        )
        assert got == max(all_scores)
        assert rival == max(alternative_scores, default=-np.inf)


def test_many_spans_do_not_allocate_a_square_matrix(monkeypatch) -> None:
    import time

    import numpy as np
    from scipy import optimize

    solve = optimize.linear_sum_assignment
    shapes = []

    def compare(matrix, **kwargs):
        shapes.append(matrix.shape)
        return solve(matrix, **kwargs)

    monkeypatch.setattr(optimize, "linear_sum_assignment", compare)
    worth = np.full((16_000, 3), -1.0)
    worth[2_000, 0] = 10
    worth[8_000, 1] = 5
    best, chosen = inputs._placed(worth, deadline=time.monotonic() + 5)

    assert shapes == [(3, 16_003)]
    assert best == 15 and chosen == {2000: 0, 8000: 1}


def test_uncertified_assignment_cannot_emit_a_binding(monkeypatch) -> None:
    monkeypatch.setattr(inputs, "_ASSIGNMENT_BUDGET_S", 0.0)
    result = what_each_input_is(_Moves, [Held("/tmp/a", "file path", "source", "user")],
                               said="Move it.", near=_nearness({(" ", ""): 5.0}))
    assert result.given == {} and not result.ready and not result.assignment_complete
    assert set(result.open) == set(_Moves.model_fields)


def test_language_observation_time_is_separate_from_assignment_budget(monkeypatch) -> None:
    from types import SimpleNamespace

    from core.learning import semantic_argument_optimization

    now = 0.0
    clock = SimpleNamespace(monotonic=lambda: now)
    monkeypatch.setattr(inputs, "time", clock)
    monkeypatch.setattr(semantic_argument_optimization, "time", clock)

    def observe(*_args):
        nonlocal now
        now += 2 * inputs._ASSIGNMENT_BUDGET_S
        return True

    evidence = [Held("/tmp/a", "file path", "source", "user"), Held("/tmp/b", "file path", "destination", "user")]
    fit = _nearness({(" ", ""): 6.0})
    result = what_each_input_is(_Moves, evidence, near=fit, order=observe)

    assert now > inputs._ASSIGNMENT_BUDGET_S
    assert result.assignment_complete
    assert result.given == {"what": "/tmp/a", "into": "/tmp/b"}


def test_relational_evidence_excludes_only_the_pair_of_placements_it_compares() -> None:
    class Allocation(BaseModel):
        left: int
        right: int
        reserve: int

    values = [Held(number, "number", f"measure {number}", "user") for number in (1, 2, 3)]
    near = _nearness({
        ("measure 1", "left"): 6.0, ("measure 1", "right"): 8.5,
        ("measure 2", "left"): 5.0, ("measure 2", "right"): 5.0, ("measure 2", "reserve"): 9.0,
        ("measure 3", "left"): 10.0,
    })

    def order(first, second, one, other):
        if (first.value, second.value, one, other) == (1, 2, "left", "right"):
            return True
        return None

    got = what_each_input_is(Allocation, values, near=near, order=order)
    assert got.ready
    assert got.given == {"left": 3, "right": 1, "reserve": 2}


def test_an_ambiguous_optional_value_is_not_silently_replaced_by_its_default() -> None:
    class Display(BaseModel):
        format_name: str = Field("compact", description="name of the display format")

    evidence = [Held(format_name, "words", "display format", "user") for format_name in ("grid", "table")]
    result = what_each_input_is(Display, evidence, near=_nearness({("display format", "display format"): 6.0}))

    assert result.given == {} and not result.ready
    assert "format_name" in result.open


def test_two_mentions_of_the_same_typed_value_support_one_binding() -> None:
    evidence = [
        Held("/tmp/a", "file path", "payload", "user", (1, 7)),
        Held("/tmp/a", "file path", "payload", "user", (17, 23)),
    ]
    near = _nearness({("payload", "what there is now"): 5.0})
    got = what_each_input_is(_Moves, evidence, near=near)
    assert got.given == {"what": "/tmp/a"}
    assert got.came_from["what"] in evidence


def test_what_could_be_placed_two_ways_is_left_open_with_why() -> None:
    has = [Held("/tmp/a", "file path", "a", "what was said"), Held("/tmp/b", "file path", "b", "what was said")]
    got = what_each_input_is(_Moves, has, near=_nearness({(" ", ""): 5.0}))
    assert not got.given and not got.ready and "more than one way" in got.open["what"]


def test_what_nothing_says_is_left_open_and_nothing_is_used_twice() -> None:
    nowhere = what_each_input_is(_Moves, [], near=TO_IS_WHERE)
    assert nowhere.given == {} and "nothing she was told" in nowhere.open["what"]
    far = what_each_input_is(_Moves, [Held("x", "words", "x", "what was said")], near=_nearness({}))
    assert far.given == {} and not far.ready
    one = what_each_input_is(_Moves, [Held("/tmp/b", "file path", "move it to ", "what was said")], near=TO_IS_WHERE)
    assert one.given == {"into": "/tmp/b"} and set(one.open) == {"what"}


def test_the_form_s_own_types_and_limits_say_what_could_go_there() -> None:
    class Takes(BaseModel):
        often: int = Field(1, ge=1, le=9)
        name: str = ""
        loud: bool = False

    near = _nearness({(" ", ""): 5.0})

    def given(value, sort):
        held = Held(value, sort, sort, "what was said", (0, len(value)))
        return what_each_input_is(Takes, [held], near=near).given

    assert given("5", "number") == {"often": 5}
    # Past its limits, and never as words, though a number can be written as them.
    assert given("50", "number") == {}
    # A yes or no is never worked out from words, however like one they are.
    class Loud(BaseModel):
        loud: bool

    got = what_each_input_is(Loud, [Held("true", "words", "loud", "what was said")], near=near)
    assert got.given == {} and set(got.open) == {"loud"}


def test_what_is_for_her_own_words_is_somebody_s_only_where_they_say_it() -> None:
    class Says(BaseModel):
        text: str

    near = _nearness({(" ", ""): 5.0})
    unsaid = what_each_input_is(Says, [Held("the bread", "words", "say", "what was said")], hers={"text"}, near=near)
    assert unsaid.given == {} and unsaid.hers_to_word == ("text",) and unsaid.ready
    said = what_each_input_is(Says, [Held("it is done", "quoted words", "say", "what was said")], hers={"text"}, near=near)
    assert said.given == {"text": "it is done"} and said.hers_to_word == ()


class _Acts(BaseModel):
    act: Literal["move", "copy", "check"] = Field(..., json_schema_extra={"enumDescriptions": [
        "Takes it away from where it was.", "Leaves it where it was and makes another.", "Says whether it is there."]})
    what: str = Field(..., description="what there is now")
    into: str | None = Field(None, description="where it is to go, for move or copy")


def test_one_of_a_set_is_the_act_that_is_asked_for_or_is_clearly_the_nearest() -> None:
    def act(said: str, near=None, form=_Moves):
        return what_each_input_is(form, [], said=said, near=near or _nearness({})).given.get("act")

    assert act("Copy it") == "copy" == act("Could you copy it?")
    # Told of and not asked for, or denied: however near it is, it is not what is done.
    sure = _nearness({("move", "move"): 9.0, ("copy", "copy"): 9.0})
    for said in ("She moved it", "Don't move it", "Don't open or move it", "The one I moved is there"):
        assert act(said, sure) is None, said
    assert act("Copy it, and don't move it", sure) == "copy"
    assert act("Don't copy it, move it", sure) == "move"
    # More than one is asked for, and which is done is not said.
    assert act("Copy it and move it", sure) is None
    # Named in what is asked, other than as what is done.
    assert act("Make a move of it", form=_Acts) == "move" and act("Make a copy at /tmp/b", form=_Acts) == "copy"
    # An act asked in other words than any of their names is left to be asked about, however near it is.
    assert act("Put it there", _nearness({("there", "move"): 9.0, ("there", "copy"): 1.0}), form=_Acts) is None
    # A question put to her is read by how near it is to what each does, where that is clear.
    asks = _nearness({("there", "whether it is there"): 9.0, ("there", "away"): 1.0})
    assert act("Is it there?", asks, form=_Acts) == "check"
    assert act("Is it there?", _nearness({("there", "whether"): 9.0, ("there", "away"): 9.0}), form=_Acts) is None
    # Where the form does one unless told otherwise, a question being like another does not tell it otherwise.
    assert act("Is it there?", _nearness({("there", "move"): 9.0}), form=_Moves) is None


def test_an_optional_enum_default_requires_a_request_that_permits_it():
    class Mode(BaseModel):
        act: Literal["copy", "move"] = "copy"

    for said in ("Copy it or move it", "Don't copy it", "She copied it", "Put it there, not a copy"):
        bound = what_each_input_is(Mode, (), said=said, near=_nearness({("copy", "copy"): 9.0}))
        assert not bound.ready and "act" in bound.open, said
        assert bound.given == {}, said
    for said in ("Put it there", ""):
        bound = what_each_input_is(Mode, (), said=said, near=_nearness({}))
        assert bound.ready and Mode.model_validate(bound.given).act == "copy"
    bound = what_each_input_is(Mode, (), said="Don't copy it, move it", near=_nearness({}))
    assert bound.ready and bound.given == {"act": "move"}


def test_what_each_of_a_set_does_is_read_with_its_name() -> None:
    does = inputs._what_each_does(_Acts.model_fields["act"], ["move", "copy", "check"])
    assert does == {"move": "move. Takes it away from where it was.", "copy": "copy. Leaves it where it was and makes another.",
                    "check": "check. Says whether it is there."}
    # Without one for each, each is read by its name alone.
    assert inputs._what_each_does(_Moves.model_fields["act"], ["move", "copy"]) == {"move": "move", "copy": "copy"}
    for form, name in ((FORMS["file"], "action"), (FORMS["http"], "method")):
        info = getattr(__import__(form[0], fromlist=[form[1]]), form[1]).model_fields[name]
        assert len(info.json_schema_extra["enumDescriptions"]) == len(inputs._set_of(info.annotation))


def test_what_an_act_says_is_not_to_be_had_is_taken_out_and_ruled_out() -> None:
    act, denied = inputs._denied_in("Put the thing in the thing, not a copy, the file itself")
    assert denied == ["a copy"] and "copy" not in act and "the file itself" in act
    assert inputs._denied_in("Make a picture, not a photo")[1] == ["a photo"]
    assert inputs._denied_in("Do not move it") == ("Do not move it", [])
    near = _nearness({("copy", "makes another"): 9.0, ("it", "away"): 8.0, ("it", "makes another"): 7.5})
    assert inputs._one_of("Is it in the box, not a copy?", _Acts.model_fields["act"], near)[0] == "move"


def test_only_the_declared_operation_contract_can_limit_supplied_inputs() -> None:
    class Declared(_Acts):
        into: Annotated[
            str | None, OperationField("act", frozenset({"move", "copy"})),
        ] = Field(None, description="This text describes check and says nothing about the other actions.")

    contracts = operation_argument_contracts(Declared, "act")
    assert {name for name, plan in contracts.items() if plan.accepts_supplied({"into"})} == {"move", "copy"}
    assert all(plan.accepts_supplied({"what"}) for plan in contracts.values())
    fields = _Acts.model_fields
    assert inputs._one_of("Check it", fields["act"], _nearness({}), {"move", "copy"}) == (None, False)
    assert inputs._one_of("Move it", fields["act"], _nearness({}), {"move", "copy"}) == ("move", False)


def test_an_enumerated_field_participates_in_the_same_operation_contract() -> None:
    class Display(OperationInput):
        action: Literal["show", "hide"] = "hide"
        layout: Annotated[
            Literal["wide", "compact"] | None,
            OperationField("action", frozenset({"show"}), frozenset({"show"})),
        ] = None

    near = _nearness({})
    bound = what_each_input_is(Display, (), said="Show it with the wide layout", near=near)
    assert bound.ready
    assert Display.model_validate(bound.given).validate_operation("action").layout == "wide"

    missing = what_each_input_is(Display, (), said="Show it", near=near)
    assert not missing.ready and "layout" in missing.open
    for said in ("Hide it with the wide layout", "Use the wide layout"):
        conflict = what_each_input_is(Display, (), said=said, near=near)
        assert conflict.given == {"layout": "wide"}
        assert not conflict.ready and "action" in conflict.open


def test_a_question_put_to_her_is_told_from_talk_and_commands() -> None:
    from core.language.what_she_is_asked_to_do import the_questions_put_to_her

    assert the_questions_put_to_her("Is there a file at the thing?") == ["Is there a file at the thing?"]
    for said in ("She moved it", "Don't move it", "Move it", ""):
        assert the_questions_put_to_her(said) == [], said


def test_what_an_ability_gave_can_be_what_another_needs() -> None:
    has = found({"saved_at": "/tmp/tides.csv", "count": 0, "why": "", "rows": None}, "web_search", outside=False)
    assert [(one.value, one.part, one.source) for one in has] == [
        ("/tmp/tides.csv", "saved at", "web_search.saved_at"), (0, "count", "web_search.count")]
    got = what_each_input_is(_Moves, has, near=_nearness({("saved", "what there is now"): 5.0}))
    assert got.given == {"what": "/tmp/tides.csv"} and got.came_from["what"].source == "web_search.saved_at"


@pytest.mark.parametrize("observed", [False, True])
def test_native_boolean_observations_keep_their_type_and_provenance(observed) -> None:
    class Monitoring(BaseModel):
        enabled: bool

    class Inventory(BaseModel):
        count: int

    class Reading(BaseModel):
        value: bool | int

    near = _nearness({(" ", ""): 5.0})
    observed_state = found({"enabled": observed}, "read_instrument_state", outside=False)

    for form, name in ((Monitoring, "enabled"), (Reading, "value")):
        report = what_each_input_is(form, observed_state, near=near)
        assert report.given[name] is observed
        assert report.came_from[name] == observed_state[0]
    assert what_each_input_is(Inventory, observed_state, near=near).open
    assert what_each_input_is(Monitoring, [replace(observed_state[0], outside=True)], near=near).open


def test_boolean_field_cannot_take_coerced_text_or_a_number_from_a_typed_union() -> None:
    class Monitoring(BaseModel):
        enabled: bool

    class Reading(BaseModel):
        value: bool | int

    near = _nearness({(" ", ""): 5.0})
    measured_number = found({"samples": 1}, "read_instrument_state", outside=False)
    assert what_each_input_is(Monitoring, measured_number, near=near).open
    binding = what_each_input_is(Reading, measured_number, near=near)
    assert type(binding.given["value"]) is int and binding.given["value"] == 1
    text = found({"setting": "false"}, "read_instrument_state", outside=False)
    assert what_each_input_is(Reading, text, near=near).open


def test_numeric_binding_preserves_typed_evidence_and_exact_written_values() -> None:
    class Count(BaseModel):
        value: int

    class Rate(BaseModel):
        value: float

    near = _nearness({(" ", ""): 5.0})
    for observed in ("1", 1.0, True):
        reading = found({"setting": observed}, "instrument", outside=False)
        assert what_each_input_is(Count, reading, near=near).open

    number = 9_007_199_254_740_993
    text = str(number)
    written = Held(text, "number", "count", "what was said", (0, len(text)))
    count = what_each_input_is(Count, [written], near=near)
    assert count.given == {"value": number}
    assert count.came_from["value"] is written
    reading = found({"setting": number}, "instrument", outside=False)
    assert what_each_input_is(Rate, reading, near=near).open


def test_what_is_written_is_taken_exactly_as_it_was_and_once() -> None:
    def written(said: str) -> dict[str, str]:
        return {one.sort: one.value for one in held_in(said) if one.sort != "words"}

    assert written('Write "buy oats, and /tmp/x" to /tmp/list.txt.') == {
        "quoted words": "buy oats, and /tmp/x", "file path": "/tmp/list.txt"}
    assert written("See https://example.org/a/b?c=1.") == {"web address": "https://example.org/a/b?c=1"}
    assert written("Ask ines@example.org about 12 of them") == {"email address": "ines@example.org", "number": "12"}
    # An apostrophe quotes nothing.
    assert written("It's the cat's") == {}


def test_what_is_asked_about_is_taken_with_all_that_is_said_of_it() -> None:
    values = {one.value for one in held_in("Search the web for tide times in Whitby tomorrow")}
    assert any(value.startswith("tide times in Whitby") for value in values)
    assert "who painted The Night Watch" in {one.value for one in held_in("Look up who painted The Night Watch")}


@pytest.mark.parametrize("said", ["The red kite", "A 512 pixel picture", "/tmp/a.txt", "12", "Yes", "?", "", "Thing Thing"])
def test_words_with_no_verb_to_end_at_are_read_to_the_end(said: str) -> None:
    """On 1 December 2026 this went round its last word without end, and held 13 GB when it was stopped."""
    assert isinstance(held_in(said), list)


def test_her_model_is_asked_nothing_here() -> None:
    source = (ROOT / "core/cognition/what_each_input_is.py").read_text(encoding="utf-8")
    assert asks_in(source, "core/cognition/what_each_input_is.py") == []
    assert "ask_her_model" not in source and "her_model" not in source.replace("Her model", "")


def test_the_sets_share_no_request_and_name_only_what_their_forms_take() -> None:
    sets = [{one.said for one in cases} for cases in (SETTLED_ON, HELD_OUT, BLIND)]
    assert sum(map(len, sets)) == len(set().union(*sets))
    for case in (*SETTLED_ON, *HELD_OUT, *BLIND):
        assert set(case.given) | case.open | FORMS[case.ability][2] <= set(form_of(case).model_fields), case
        assert not set(case.given) & case.open, case


def test_what_is_wrong_is_never_counted_as_short() -> None:
    moves = next(one for one in SETTLED_ON if one.said.startswith("Move /tmp"))
    assert judged(moves, dict(moves.given))[0] == EXACT
    assert judged(moves, {"action": "move", "path": moves.given["path"]}) == (SHORT, ["destination"])
    turned = {"action": "move", "path": moves.given["destination"], "destination": moves.given["path"]}
    assert judged(moves, turned)[0] == WRONG
    assert judged(moves, {"action": "move", "content": "made up"})[0] == WRONG
    # To give anything that was left open is wrong, and what the form has anyway is not judged.
    left = next(one for one in SETTLED_ON if one.open == {"query"})
    assert judged(left, {"query": "it"})[0] == WRONG and judged(left, {"num_results": 5})[0] == EXACT


def test_words_for_her_own_are_placed_on_less_only_where_they_are_the_only_ones_of_their_sort(monkeypatch) -> None:
    """An input for her own words takes nothing but what somebody quoted. Where one thing is quoted and there is one such
    input, the part only has to bear it out; where there are two of either, it has to say which as clearly as anything."""
    class One(BaseModel):
        text: str

    class Two(BaseModel):
        title: str = ""
        text: str = ""

    quoted = Held("good night", "quoted words", "say", "what was said")
    near = _nearness({("say", ""): 0.8})
    assert what_each_input_is(One, [quoted], hers={"text"}, near=near).given == {"text": "good night"}
    assert what_each_input_is(Two, [quoted], hers={"title", "text"}, near=near).given == {}
    other = Held("all aboard", "quoted words", "shout", "what was said")
    assert what_each_input_is(One, [quoted, other], hers={"text"}, near=near).given == {}


@pytest.mark.parametrize(("ability", "field", "valid", "wrong_shape"), [
    ("speak", "voice", "Samantha", "an alert saying that the bread is done"),
    ("package", "package_name", "numpy", "the one it needs right now"),
    ("http", "url", "https://example.org/tides", "/tmp/tides"),
    ("email", "to", "kim@example.org", "Kim from the office"),
    ("file", "path", "/tmp/notes.txt", "the latest notes from the meeting"),
    ("file", "destination", "/tmp/backup", "somewhere it will be safe"),
])
def test_semantic_field_types_constrain_candidates_before_scoring(ability, field, valid, wrong_shape):
    from types import SimpleNamespace

    if ability == "package":
        from core.runtime.argument_types import PythonDistribution

        class DistributionForm(BaseModel):
            package_name: PythonDistribution

        form = DistributionForm
    else:
        form = form_of(SimpleNamespace(ability=ability))
    offered_for_scoring = []

    def near(part, fields):
        if field in fields:
            offered_for_scoring.append(part)
            return {field: 50.0 if part == "confident wrong" else 6.0}
        return {}

    has = [Held(valid, "words", "the valid candidate", "user"),
           Held(wrong_shape, "words", "confident wrong", "user")]
    bound = what_each_input_is(form, has, near=near)
    assert bound.given[field] == valid
    assert offered_for_scoring == ["the valid candidate"]
    assert bound.came_from[field] == has[0]


def test_a_reference_quest_cannot_be_bound_to_a_name_as_literal_words():
    from core.skills.speak import SpeakInput

    got = what_each_input_is(SpeakInput, [Held("Samantha", "words", "voice name", "user", asks=True)],
                             near=lambda _part, fields: {key: 20.0 for key in fields if key == "voice"})
    assert "voice" not in got.given


def test_a_reference_binds_only_to_a_unique_typed_observation_under_custody():
    class Installs(BaseModel):
        package: PythonDistribution | None = None

    said = "Install it."
    held = held_in(said)
    assert [(said[slice(*one.at)], one.reference) for one in held] == [("it", True)]
    near = _nearness({(" ", "package"): 5.0})
    reference = inputs.ReferenceObservation(
        "distribution/index:tomli", ArgumentType.PYTHON_DISTRIBUTION, "tomli",
        "owner", "working-session", 10.0, frozenset({"record:one"}), valid_until=30.0,
    )
    frame = inputs.ReferenceFrame("owner", "working-session", 20.0, (reference,))
    resolved = what_each_input_is(Installs, held, said=said, near=near, references=frame)
    assert resolved.given == {"package": "tomli"}
    assert resolved.came_from["package"].antecedent == reference
    assert resolved.came_from["package"].at == held[0].at
    assert not resolved.unresolved_references

    cases = (
        None,
        replace(frame, observations=(*frame.observations, replace(reference, identity="other", value="rich"))),
        replace(frame, observations=(replace(reference, roots=frozenset({MODEL_ROOT, "record:one"})),)),
        replace(frame, observations=(replace(reference, outside=True),)),
        replace(frame, session="other"),
        replace(frame, principal="other"),
        replace(frame, admitted_at=5.0),
        replace(frame, admitted_at=45.0),
    )
    for case in cases:
        unresolved = what_each_input_is(Installs, held, said=said, near=near, references=case)
        assert unresolved.given == {}
        assert unresolved.unresolved_references == {"package": held[0]}
        assert not unresolved.ready  # an explicit but unresolved argument blocks even an optional slot


def test_denied_and_unrequested_references_cannot_authorize_an_argument():
    for said in ("Don't install it.", "I installed it yesterday.", 'Did she say "install it"?'):
        assert all(not one.reference for one in held_in(said))


def test_reference_uses_the_current_observation_without_reviving_a_superseded_value():
    class Move(BaseModel):
        destination: FilesystemPath | None = None

    kind = ArgumentType.FILESYSTEM_PATH
    older = inputs.ReferenceObservation(
        "folder:working", kind, "/old/folder", "owner", "session", 10.0, frozenset({"os:before"}),
    )
    newer = replace(older, value="/new/folder", observed_at=20.0, valid_until=30.0,
                    roots=frozenset({"os:after"}))
    frame = inputs.ReferenceFrame("owner", "session", 25.0, (newer, older))
    said = "Move it."
    held = held_in(said)
    near = lambda _part, fields: dict.fromkeys(fields, 5.0)
    resolved = what_each_input_is(Move, held, said=said, near=near, references=frame)
    assert resolved.given == {"destination": newer.value}
    assert resolved.came_from["destination"].antecedent == newer
    assert replace(frame, admitted_at=15.0).resolve(kind, finds_out=False) == older
    assert replace(frame, admitted_at=30.0).resolve(kind, finds_out=False) is None
    assert replace(frame, admitted_at=31.0).resolve(kind, finds_out=False) is None
    tied = replace(frame, observations=(older, newer, replace(newer, value="/another/folder")))
    assert tied.resolve(kind, finds_out=False) is None
    cross_scope = replace(frame, observations=(older, replace(newer, session="elsewhere")))
    assert cross_scope.resolve(kind, finds_out=False) == older


def test_ambiguous_explicit_reference_cannot_disappear_into_optional_defaults():
    class Moves(BaseModel):
        source: PythonDistribution | None = None
        destination: PythonDistribution | None = None

    said = "Move it."
    reference, = held_in(said)
    near = lambda _part, fields: dict.fromkeys(fields, 5.0)
    result = what_each_input_is(Moves, [reference], said=said, near=near)
    assert result.given == {} and not result.ready
    assert result.unresolved_references == {"source": reference, "destination": reference}


def test_floor_argument_is_replayed_and_keeps_all_its_operand_words(tmp_path):
    import hashlib

    from core.learning.semantic_program_ir import SemanticIRInstruction, SemanticProgramIR, TokenSpan

    class Sampling(BaseModel):
        sample_count: int
        reserve: int | None = None

    class SmallerSampling(BaseModel):
        sample_count: Annotated[int, Field(le=10)] = 5

    phrase = "15 less 4"
    prefix = "Set the sample count to "
    request = prefix + phrase
    spans = (TokenSpan(2, 3), TokenSpan(0, 1))
    program = SemanticProgramIR(
        source_token_ids=(0, 1, 2), source_text_sha256=hashlib.sha256(phrase.encode()).hexdigest(),
        input_spans=spans,
        instructions=(SemanticIRInstruction("sub", (1, 0), TokenSpan(1, 2), spans[::-1], ()),),
        report_value=2, model_basis_receipt_sha256="1" * 64, transducer_receipt_sha256="2" * 64,
    )
    observed = inputs.ArgumentExpression(
        (len(prefix), len(request)), (0, 1, 2), ((0, 2), (3, 7), (8, 9)), program,
    )
    custody = inputs.ArgumentComputations("request:3", ("owner", "session"), 3, (observed,))
    raw = held_in(request) + held_in(request, source="another label")

    def near(_part, fields):
        values = {"sample_count": 6.0, "reserve": 5.5}
        return {name: values[name] for name in fields}

    bound = what_each_input_is(Sampling, raw, said=request, near=near, computations=custody)
    assert bound.ready and bound.given == {"sample_count": 11}
    basis = bound.came_from["sample_count"]
    assert request[slice(*basis.at)] == phrase
    assert basis.computation.value == 11
    assert basis.computation.referent.scope == custody.scope
    assert len(basis.computation.floor_execution_digest) == 64
    assert not what_each_input_is(Sampling, (basis,), said=request, near=near).ready

    oversized = what_each_input_is(SmallerSampling, raw, said=request, near=near, computations=custody)
    assert oversized.open == {"sample_count": "the computed value does not fit the input's type or limits"}
    assert "sample_count" not in oversized.given

    different = request.replace("4", "7")
    mismatched = what_each_input_is(Sampling, held_in(different), said=different, near=near, computations=custody)
    assert not mismatched.ready and not mismatched.given

    quoted = prefix + '"' + phrase + '"'
    quoted_observation = replace(observed, character_span=(len(prefix) + 1, len(quoted) - 1))
    literal = what_each_input_is(Sampling, held_in(quoted), said=quoted, near=near,
                                computations=replace(custody, expressions=(quoted_observation,)))
    assert not literal.ready and not literal.given


def test_a_notification_sound_needs_an_installed_referent(monkeypatch) -> None:
    from core.skills import notify_user

    monkeypatch.setattr(notify_user.notifications, "installed_sound_name",
                        lambda value: "Custom Chime" if value.casefold() == "custom chime" else None)
    field = notify_user.NotifyUserInput.model_fields["sound"]
    assert inputs._could_be(inputs.Held("custom chime", "words", "sound", "request"), field) == (
        True, "Custom Chime",
    )
    assert inputs._could_be(inputs.Held("an alert saying lunch", "words", "sound", "request"), field) == (
        False, None,
    )


def test_the_binder_can_compile_an_observed_written_expression_without_a_program():
    class Sampling(BaseModel):
        sample_count: int

    prefix = "Set the sample count to "
    said = prefix + "(15 - 4) * 2"
    custody = inputs.ArgumentComputations("request:4", ("owner", "session"), 4,
                                          arithmetic_spans=((len(prefix), len(said)),))
    result = what_each_input_is(Sampling, held_in(said), said=said, computations=custody,
                                near=lambda _part, fields: dict.fromkeys(fields, 6.0))
    assert result.ready and result.given == {"sample_count": 22}
    assert result.came_from["sample_count"].computation.character_span == (len(prefix), len(said))


def test_computed_readings_converge_by_value_with_independent_receipts():
    import hashlib

    from core.cognition.semantic_argument_options import (
        converge_computed_arguments, evaluate_argument_expression, evaluate_written_argument,
    )
    from core.learning.semantic_program_ir import SemanticIRInstruction, SemanticProgramIR, TokenSpan

    class Sampling(BaseModel):
        sample_count: int

    prefix, expression = "Set the sample count to ", "15 - 4"
    said = prefix + expression
    span = (len(prefix), len(said))
    arguments = (TokenSpan(0, 1), TokenSpan(2, 3))

    def interpretation(operation):
        ir = SemanticProgramIR(
            source_token_ids=(0, 1, 2), source_text_sha256=hashlib.sha256(expression.encode()).hexdigest(),
            input_spans=arguments,
            instructions=(SemanticIRInstruction(operation, (0, 1), TokenSpan(1, 2), arguments, ()),),
            report_value=2, model_basis_receipt_sha256="1" * 64, transducer_receipt_sha256="2" * 64,
        )
        return inputs.ArgumentExpression(span, (0, 1, 2), ((0, 2), (3, 4), (5, 6)), ir)

    def bind(operation):
        custody = inputs.ArgumentComputations("request:4", ("owner", "session"), 4,
                                              (interpretation(operation),), (span,))
        return what_each_input_is(Sampling, held_in(said), said=said, computations=custody,
                                  near=lambda _part, fields: dict.fromkeys(fields, 6.0))

    agreed = bind("sub")
    assert agreed.ready and agreed.given == {"sample_count": 11}
    assert len(agreed.came_from["sample_count"].computation.interpretation_receipts) == 2
    conflict = bind("add")
    assert not conflict.ready and not conflict.given
    assert conflict.open == {"sample_count": "the grounded interpretations compute different argument values"}

    options = {"source_id": "request:4", "character_span": span, "scope": ("owner", "session"), "tick": 4}
    written = evaluate_written_argument(said, **options)
    parsed = interpretation("sub")
    program = evaluate_argument_expression(said, **options, program=parsed.program,
                                           source_token_ids=parsed.source_token_ids,
                                           offset_mapping=parsed.offset_mapping)
    combined = agreed.came_from["sample_count"].computation
    assert converge_computed_arguments((program, written)) == combined
    assert converge_computed_arguments((combined, written, program)) == combined
    for other in ({"source_id": "request:5"}, {"scope": ("owner", "elsewhere")}, {"tick": 5}):
        separate = evaluate_written_argument(said, **(options | other))
        assert separate.value == written.value
        with pytest.raises(ValueError, match="different request spans or scopes"):
            converge_computed_arguments((written, separate))


def test_current_argument_can_be_an_invariant_of_unsupplied_integer_inputs():
    class Sampling(BaseModel):
        sample_count: int

    prefix = "Set the sample count to "

    def bind(expression):
        said = prefix + expression
        custody = inputs.ArgumentComputations("request:4", ("owner", "session"), 4,
                                              arithmetic_spans=((len(prefix), len(said)),))
        return what_each_input_is(Sampling, held_in(said), said=said, computations=custody,
                                  near=lambda _part, fields: dict.fromkeys(fields, 6.0))

    assert bind("(baseline + adjustment) - baseline - adjustment + 4").given == {"sample_count": 4}
    assert bind("(baseline + adjustment)**2 - baseline**2 - 2*baseline*adjustment - adjustment**2 + 4").given == {
        "sample_count": 4,
    }
    assert bind("(6*baseline**2 + 5)//3 - 2*baseline**2").given == {"sample_count": 1}
    assert bind("(6*baseline**2 + 5) % 3").given == {"sample_count": 2}
    assert not bind("baseline + adjustment").ready
    assert not bind("baseline**2 - adjustment**2").ready
    assert not bind("(baseline**2 // adjustment) - (baseline**2 // adjustment)").ready


@pytest.fixture
def computed_sequence_request():
    import hashlib

    from core.learning.semantic_program_ir import SemanticIRInstruction, SemanticProgramIR, TokenSpan

    prefix, expression = "Calibrate with ", "sort [9, 4]"
    said = prefix + expression
    span = (len(prefix), len(said))
    vector = TokenSpan(1, 2)
    program = SemanticProgramIR(
        source_token_ids=(0, 1), source_text_sha256=hashlib.sha256(expression.encode()).hexdigest(),
        input_spans=(vector,),
        instructions=(SemanticIRInstruction("sorted_up", (0,), TokenSpan(0, 1), (vector,), ()),),
        report_value=1, model_basis_receipt_sha256="1" * 64, transducer_receipt_sha256="2" * 64,
    )
    observation = inputs.ArgumentExpression(span, (0, 1), ((0, 4), (5, 11)), program)
    custody = inputs.ArgumentComputations("request:4", ("owner", "session"), 4, (observation,))
    return said, span, custody


@pytest.mark.parametrize(("annotation", "expected"), [(tuple[int, int], (4, 9)), (list[int], [4, 9])])
def test_computed_integer_sequence_reaches_its_typed_input(annotation, expected, computed_sequence_request):
    from pydantic import create_model

    form = create_model("Instrument", samples=(annotation, ...), untyped=(object, None))
    said, span, custody = computed_sequence_request
    result = what_each_input_is(
        form, held_in(said), said=said, computations=custody,
        near=lambda _part, fields: dict.fromkeys(fields, 8.0),
    )

    assert result.ready and result.given == {"samples": expected}
    assert result.came_from["samples"].computation.value == (4, 9)
    assert result.came_from["samples"].at == span
    assert not what_each_input_is(form, result.came_from.values(), said=said).ready

    wrong_size = create_model("Instrument", samples=(tuple[int], (0,)))
    rejected = what_each_input_is(
        wrong_size, held_in(said), said=said, computations=custody,
        near=lambda _part, fields: dict.fromkeys(fields, 8.0),
    )
    assert not rejected.ready and not rejected.given
    assert rejected.open["samples"] == "the computed value does not fit the input's type or limits"


def test_one_checked_sequence_binds_a_group_of_scalar_inputs_atomically(computed_sequence_request):
    class Calibration(BaseModel):
        upper: Annotated[int, SequenceComponent("calibration", 1)] = 1
        lower: Annotated[int, SequenceComponent("calibration", 0)] = 0

    class RestrictedCalibration(Calibration):
        upper: Annotated[int, SequenceComponent("calibration", 1), Field(le=8)] = 1

    said, span, custody = computed_sequence_request
    expression, = custody.expressions
    custody = replace(custody, expressions=(replace(expression, result_group="calibration"),))
    bound = what_each_input_is(Calibration, held_in(said), said=said, computations=custody,
                                near=lambda *_args: {})

    assert bound.ready and bound.given == {"lower": 4, "upper": 9}
    lower, upper = bound.came_from["lower"], bound.came_from["upper"]
    assert lower.at == upper.at == span
    assert (lower.component_index, upper.component_index) == (0, 1)
    assert lower.computation is upper.computation
    assert not what_each_input_is(Calibration, (lower, upper), said=said).ready

    invalid = what_each_input_is(RestrictedCalibration, held_in(said), said=said, computations=custody,
                                  near=lambda *_args: {})
    assert invalid.given == {}
    assert invalid.open == dict.fromkeys(("lower", "upper"), "a computed component does not fit the input's type or limits")

    disagreement = replace(custody, expressions=(expression, *custody.expressions))
    conflicting = what_each_input_is(Calibration, held_in(said), said=said, computations=disagreement)
    assert not conflicting.assignment_complete and not conflicting.given


@pytest.mark.parametrize("notation", ["9 by 6 by 3", "9×6×3", "9 x 6 x 3"])
def test_ordered_literal_components_are_bound_with_their_own_source_spans(notation):
    class Packing(BaseModel):
        height: Annotated[int, SequenceComponent("case dimensions", 2, written_as="product")] = 1
        length: Annotated[int, SequenceComponent("case dimensions", 0, written_as="product")] = 1
        width: Annotated[int, SequenceComponent("case dimensions", 1, written_as="product")] = 1

    said = f"Plan a packing case ({notation})"
    result = what_each_input_is(Packing, held_in(said), said=said, near=lambda *_: {})
    assert result.given == {"length": 9, "width": 6, "height": 3}
    assert [said[slice(*result.came_from[name].at)] for name in ("length", "width", "height")] == ["9", "6", "3"]


def test_literal_sequence_cannot_consume_quoted_text_or_commit_a_bad_component():
    class Packing(BaseModel):
        width: Annotated[int, SequenceComponent("size", 0, written_as="product")] = 1
        height: Annotated[int, SequenceComponent("size", 1, written_as="product"), Field(ge=2)] = 2

    for said in ('Label the crate "9 by 1"', "Plan a 9 by 1 crate", "Plan a crate, 9 by 1.5"):
        result = what_each_input_is(Packing, held_in(said), said=said, near=lambda *_: {})
        assert not result.given
    said = "Plan a crate, 9 by 1"
    result = what_each_input_is(Packing, held_in(said), said=said, near=lambda *_: {})
    assert not result.given
    assert set(result.open) == {"width", "height"}


def test_competing_literal_sequences_keep_the_whole_group_open():
    class Packing(BaseModel):
        width: Annotated[int, SequenceComponent("size", 0, written_as="product")] = 1
        height: Annotated[int, SequenceComponent("size", 1, written_as="product")] = 1

    said = "Plan a crate, 9 by 6, 7 by 6"
    result = what_each_input_is(Packing, held_in(said), said=said, near=lambda *_: {})
    assert not result.given
    assert set(result.open) == {"width", "height"}


@pytest.mark.parametrize("said,question", [
    ("Search the web. Which volcano has the largest known caldera?", "Which volcano has the largest known caldera"),
    ("Who won the 1966 World Cup? Search the web", "Who won the 1966 World Cup"),
])
def test_a_proven_lookup_instruction_binds_the_separate_question(said, question):
    from core.skills.web_search_skill import SearchInput

    bound = what_each_input_is(SearchInput, held_in(said), said=said, finds_out=True, near=lambda *_: {})
    assert bound.given == {"query": question}
    assert said[slice(*bound.came_from["query"].at)] == question


@pytest.mark.parametrize("said", [
    "Who won? Search the web. Which store sold out?",
    "Who won? Search the web for reusable bottles.",
    "Who won? Search my files.",
])
def test_unsettled_lookup_subject_stays_unbound(said):
    from core.skills.web_search_skill import SearchInput

    bound = what_each_input_is(SearchInput, held_in(said), said=said, finds_out=True, near=lambda *_: {})
    assert bound.given == {}
    assert set(bound.open) == {"query"}


def _inquiry_frame(*, identity="local_corpus", value="Watershed Atlas", **changes):
    from core.cognition.what_each_input_is import ReferenceFrame, ReferenceObservation

    defaults = dict(principal="owner", session="field-work", observed_at=12.0,
                    roots=frozenset({"catalogue"}), inquiry_predicate="say")
    source = ReferenceObservation(identity, ArgumentType.INQUIRY_SOURCE, value, **(defaults | changes))
    return ReferenceFrame("owner", "field-work", 14.0, (source,))


@pytest.mark.parametrize("topic", [
    "geothermal springs",
    "wells and cisterns",
    "algae in shallow rivers",
    "the Watershed Atlas",
    "https://example.org/field-guide",
])
def test_a_scoped_lookup_source_owns_its_topic_without_scoring(topic):
    from core.skills.local_reference import LocalReferenceInput

    said = f"What does the Watershed Atlas say about {topic}?"
    frame = _inquiry_frame()
    bound = what_each_input_is(
        LocalReferenceInput, held_in(said), said=said, finds_out=True,
        references=frame, near=lambda *_: {},
    )
    assert bound.ready and bound.given == {"query": topic}
    assert said[slice(*bound.came_from["query"].at)] == topic
    assert bound.came_from["query"].inquiry_source is frame.observations[0]


@pytest.mark.parametrize("changes", [
    {"identity": "other_corpus"},
    {"value": "Maintenance Manual"},
    {"inquiry_predicate": "index"},
    {"principal": "somebody_else"},
    {"session": "another_session"},
    {"observed_at": 19.0},
    {"valid_until": 13.0},
    {"outside": True},
])
def test_a_source_qualified_question_with_unowned_source_stays_open(changes):
    from core.skills.local_reference import LocalReferenceInput

    said = "What does the Watershed Atlas say about geothermal springs?"
    bound = what_each_input_is(
        LocalReferenceInput, held_in(said), said=said, finds_out=True,
        references=_inquiry_frame(**changes), near=lambda _part, fields: dict.fromkeys(fields, 20.0),
    )
    assert not bound.given
    assert set(bound.open) == {"query"}


def test_source_name_collision_or_model_evidence_cannot_settle_the_lookup():
    from dataclasses import replace

    from core.runtime.evidence_ancestry import MODEL_ROOT
    from core.skills.local_reference import LocalReferenceInput

    said = "What does the Watershed Atlas say about geothermal springs?"
    frame = _inquiry_frame()
    rival = replace(frame.observations[0], identity="other_corpus")
    for references in (None, replace(frame, observations=(*frame.observations, rival)),
                       _inquiry_frame(roots=frozenset({MODEL_ROOT}))):
        bound = what_each_input_is(
            LocalReferenceInput, held_in(said), said=said, finds_out=True, references=references,
            near=lambda _part, fields: dict.fromkeys(fields, 20.0),
        )
        assert not bound.given
        assert set(bound.open) == {"query"}


@pytest.mark.parametrize("remainder", [
    " and what does the Site Manual say about tidal flow?",
    "? What does the Site Manual say about tidal flow?",
])
def test_a_single_inquiry_field_cannot_silently_discard_a_second_request(remainder):
    from core.skills.local_reference import LocalReferenceInput

    said = "What does the Watershed Atlas say about geothermal springs" + remainder
    bound = what_each_input_is(
        LocalReferenceInput, held_in(said), said=said, finds_out=True,
        references=_inquiry_frame(), near=lambda _part, fields: dict.fromkeys(fields, 20.0),
    )
    assert not bound.given
    assert set(bound.open) == {"query"}


def test_typed_interval_projects_its_endpoints_with_literal_custody():
    class SampleRange(BaseModel):
        terminal: Annotated[int | None, IntervalEndpoint("sample", "upper")] = None
        initial: Annotated[int | None, IntervalEndpoint("sample", "lower")] = None

    said = "Use samples 5 through 12"
    bound = what_each_input_is(SampleRange, held_in(said), said=said, near=lambda *_: {})
    assert bound.ready and bound.given == {"initial": 5, "terminal": 12}
    assert {name: said[slice(*piece.at)] for name, piece in bound.came_from.items()} == {
        "initial": "5", "terminal": "12",
    }


@pytest.mark.parametrize("said", [
    "Don't use samples 5 through 12.",
    "Sam used samples 5 through 12. Record the calibration.",
    "If it uses samples 5 through 12, record the calibration.",
    'Record the phrase "Use samples 5 through 12."',
])
def test_an_interval_in_a_report_condition_or_denial_cannot_supply_requested_values(said):
    class SampleRange(BaseModel):
        initial: Annotated[int, IntervalEndpoint("sample", "lower")]
        terminal: Annotated[int, IntervalEndpoint("sample", "upper")]

    def strongly_fits(_part, fields):
        return dict.fromkeys(fields, 8.0)

    bound = what_each_input_is(SampleRange, held_in(said), said=said, near=strongly_fits)
    assert bound.given == {}
    assert set(bound.open) == {"initial", "terminal"}


def test_a_request_to_use_an_interval_protects_both_ends_from_a_reported_rival():
    class SampleRange(BaseModel):
        initial: Annotated[int, IntervalEndpoint("sample", "lower")]
        terminal: Annotated[int, IntervalEndpoint("sample", "upper")]

    said = "Sam used samples 5 through 12. Could you use samples 15 through 20?"
    bound = what_each_input_is(SampleRange, held_in(said), said=said, near=lambda *_: {})
    assert bound.ready and bound.given == {"initial": 15, "terminal": 20}
    assert tuple(said[slice(*source.at)] for source in bound.came_from.values()) == ("15", "20")


def test_one_numeral_cannot_supply_an_explicit_role_and_an_interval_endpoint():
    class SampleRange(BaseModel):
        initial: Annotated[int, IntervalEndpoint("sample", "lower")]
        terminal: Annotated[int, IntervalEndpoint("sample", "upper")]
        reference: Annotated[int | None, ArgumentRole("sample")] = None

    said = "Use sample 5 through 12."
    bound = what_each_input_is(SampleRange, held_in(said), said=said, near=lambda *_: {})
    assert bound.given == {}
    assert set(bound.open) == {"initial", "terminal", "reference"}


@pytest.mark.parametrize("boundary", [5, 7])
def test_interval_and_independently_addressed_value_must_agree(boundary):
    class SampleRange(BaseModel):
        initial: Annotated[int, ArgumentRole("sample"), IntervalEndpoint("sample", "lower")]
        terminal: Annotated[int, IntervalEndpoint("sample", "upper")]

    said = f"Use samples 5 through 12. Use sample {boundary}."
    held = held_in(said)
    assert any(mention.role_label == "sample" and mention.value == str(boundary) for mention in held)
    bound = what_each_input_is(SampleRange, held, said=said, near=lambda *_: {})
    if boundary == 5:
        assert bound.ready and bound.given == {"initial": 5, "terminal": 12}
    else:
        assert bound.given == {}
        assert set(bound.open) == {"initial", "terminal"}


def test_a_typed_file_interval_keeps_custody_across_an_opaque_path():
    from core.skills.file_operation import FileOpInput

    said = "Print lines 5 through 12 of /tmp/poem.txt"
    near = lambda _part, fields: {name: 8.0 for name in fields if name == "path"}
    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=near)
    assert bound.given["start_line"] == 5
    assert bound.given["end_line"] == 12
    assert bound.given["path"] == "/tmp/poem.txt"
    assert said[slice(*bound.came_from["end_line"].at)] == "12"


def test_an_open_upper_endpoint_is_not_filled_from_another_number():
    from core.skills.file_operation import FileOpInput

    said = "From line 100 onward, read /tmp/log.txt in 3 seconds"
    near = lambda _part, fields: {name: 8.0 for name in fields if name in {"path", "end_line"}}
    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=near)
    assert bound.ready and bound.given == {"path": "/tmp/log.txt", "action": "read", "start_line": 100}


@pytest.mark.parametrize("known_rival", [False, True])
def test_a_written_range_and_a_checked_effect_jointly_bind_the_operation(known_rival):
    import hashlib
    from dataclasses import replace

    from core.cognition.floor_classes import OpenFloorProgram
    from core.cognition.procedure import Effect, Precondition, Signature
    from core.cognition.semantic_argument_options import EffectForecast, OperationEffectEvidence, RequestedEffects
    from core.cognition.the_floor_she_stands_on import MINUS, N, PLUS, V
    from core.skills.file_operation import FileOpInput

    said = "Print lines 5 through 12 of /tmp/poem.txt"
    starts, ends = V("first"), V("last")
    room = V("buffer")
    length = PLUS(MINUS(ends, starts), N(1))
    result = MINUS(PLUS(length, room), room)
    returned = Effect("line_count", "integer")
    facts = OperationEffectEvidence(
        request_digest=hashlib.sha256(said.encode()).hexdigest(),
        source="verified file-effect fixture",
        selector="action",
        requested=RequestedEffects(
            required=(Precondition("line_count", "integer", 8),), preserved=frozenset({"file"}),
        ),
        before={"file": "original"},
        argument_inputs={"start_line": "first", "end_line": "last"},
        forecasts={
            "read": EffectForecast(
                Signature(effects=(returned,)), unchanged=frozenset({"file"}),
                integer_outputs=(("line_count", OpenFloorProgram.from_expression(
                    result, ("first", "last", "buffer"),
                )),),
                input_domains={"first": range(1, 15), "last": range(1, 15), "buffer": range(10**20)},
            ),
            **({"patch": EffectForecast(Signature(effects=(Effect("file", "string", "modified"),)))}
               if known_rival else {}),
        },
    )

    near = lambda _part, fields: {name: 8.0 for name in fields if name == "path"}
    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=near, operation_effects=facts)
    assert bound.given["start_line"] == 5 and bound.given["end_line"] == 12
    if known_rival:
        assert bound.ready and bound.given["action"] == "read"
        assert bound.came_from["action"].source == facts.source
        for prior in (
            replace(facts, argument_inputs={}),
            replace(facts, before={"file": "original", "last": 10}),
        ):
            unproved = what_each_input_is(FileOpInput, held_in(said), said=said, near=near, operation_effects=prior)
            assert not unproved.ready and "action" not in unproved.given
        undeclared = replace(facts, argument_inputs={"other_argument": "first"})
        unproved = what_each_input_is(FileOpInput, held_in(said), said=said, near=near, operation_effects=undeclared)
        assert not unproved.assignment_complete and not unproved.given
    else:
        assert not bound.ready and "action" in bound.open and "action" not in bound.given

    other = "Patch lines 5 through 12 of /tmp/poem.txt"
    rejected = what_each_input_is(FileOpInput, held_in(other), said=other, near=near, operation_effects=facts)
    assert not rejected.assignment_complete and not rejected.given


@pytest.mark.parametrize("said", ["Use samples 12 through 5", "Use samples 1 through 2 and samples 5 through 12"])
def test_an_inconsistent_interval_leaves_both_ends_open(said):
    class SampleRange(BaseModel):
        initial: Annotated[int | None, IntervalEndpoint("sample", "lower")] = None
        terminal: Annotated[int | None, IntervalEndpoint("sample", "upper")] = None

    bound = what_each_input_is(SampleRange, held_in(said), said=said, near=lambda *_: {})
    assert not bound.ready and set(bound.open) == {"initial", "terminal"} and not bound.given


def test_quoted_range_is_not_an_instruction_to_bind_numeric_endpoints():
    class SampleRange(BaseModel):
        initial: Annotated[int | None, IntervalEndpoint("sample", "lower")] = None
        terminal: Annotated[int | None, IntervalEndpoint("sample", "upper")] = None

    said = 'Record the label "samples 5 through 12"'
    bound = what_each_input_is(SampleRange, held_in(said), said=said, near=lambda *_: {})
    assert not bound.given


def test_overlapping_projections_leave_the_entire_earlier_group_open():
    first = Held("5", "number", "lower", "request", (0, 1), utterance_digest="test-turn")
    second = Held("12", "number", "upper", "request", (10, 12), utterance_digest="test-turn")
    addressed, gaps, groups = {}, {}, {}
    assert inputs._merge_addressed_observations(
        addressed, gaps, {"start": (5, first), "stop": (12, second)}, groups,
        group={"start", "stop"}, reason="conflicting interval evidence",
    )
    assert not inputs._merge_addressed_observations(
        addressed, gaps, {"quantity": (5, first)}, groups,
        group={"quantity"}, reason="same expression assigned to more than one group",
    )
    assert not addressed
    assert set(gaps) == {"start", "stop", "quantity"}


def test_complete_inquiry_cannot_overwrite_a_separately_addressed_query(monkeypatch):
    import hashlib

    from core.runtime.argument_types import InquiryContent

    class Lookup(BaseModel):
        query: Annotated[str, ArgumentRole("query"), InquiryContent()]

    said = "Use biology as the query. Who won the final? Search the web."
    first, second = "biology", "Who won the final"

    def source(value, label=""):
        at = said.index(value)
        return Held(value, "words", "query", "request", (at, at + len(value)), role_label=label,
                    utterance_digest=hashlib.sha256(said.encode()).hexdigest())

    explicit, interpreted = source(first, "query"), source(second)
    monkeypatch.setattr(inputs, "_addressed_inquiry", lambda *_: ({"query": (second, interpreted)}, {}, [interpreted]))
    bound = what_each_input_is(Lookup, [explicit, interpreted], said=said, finds_out=True, near=lambda *_: {"query": 100})
    assert not bound.ready and "query" not in bound.given
    assert "conflicts" in bound.open["query"]



class _RouteConstraints(BaseModel):
    forbidden: Annotated[str | None, ClauseContent.EXCLUSION] = None


@pytest.mark.parametrize("said", [
    "Select a route from the depot, without tolls",
    "Without tolls, select a route from the depot",
])
def test_a_clause_wide_exclusion_binds_its_complement_without_scoring(said):
    bound = what_each_input_is(_RouteConstraints, held_in(said), said=said, near=lambda *_: {})
    assert bound.ready and bound.given == {"forbidden": "tolls"}
    assert said[slice(*bound.came_from["forbidden"].at)] == "tolls"


@pytest.mark.parametrize("said", [
    "Draw a cup without a handle",
    'Record the note "without tolls"',
    "He selected a route, without tolls. Show me a map.",
    "Do not select a route, without tolls",
])
def test_inexact_exclusion_scope_cannot_be_filled_by_rank(said):
    bound = what_each_input_is(
        _RouteConstraints, held_in(said), said=said, near=lambda _, names: dict.fromkeys(names, 100),
    )
    assert not bound.given


def test_competing_exclusions_require_a_single_representable_argument():
    said = "Select a route, without tolls, without bridges"
    bound = what_each_input_is(_RouteConstraints, held_in(said), said=said, near=lambda *_: {})
    assert not bound.ready and not bound.given
    assert set(bound.open) == {"forbidden"}


def test_combined_exclusion_reserves_its_source_span_from_positive_fields():
    class Route(BaseModel):
        destination: str | None = None
        forbidden: Annotated[str | None, ClauseContent.EXCLUSION] = None

    said = "Select a route, without tolls or bridges"
    near = lambda part, names: dict.fromkeys(names, 100) if "without" in part else {}
    bound = what_each_input_is(Route, held_in(said), said=said, near=near)
    assert bound.ready and bound.given == {"forbidden": "tolls or bridges"}



@pytest.mark.parametrize("said, predicate, topic", [
    ("In the Watershed Atlas, find geothermal springs", "find", "geothermal springs"),
    ("In the Watershed Atlas, look up the depth of the aquifer", "look", "the depth of the aquifer"),
    ("Look up the depth of the aquifer, in the Watershed Atlas", "look", "the depth of the aquifer"),
])
def test_a_separate_locator_can_attach_a_query_to_an_observed_corpus(said, predicate, topic):
    from core.skills.local_reference import LocalReferenceInput

    context = _inquiry_frame(inquiry_predicate=predicate, inquiry_preposition="in")
    bound = what_each_input_is(
        LocalReferenceInput, held_in(said), said=said, references=context, finds_out=True,
        near=lambda *_: {},
    )
    assert bound.ready and bound.given == {"query": topic}
    assert said[slice(*bound.came_from["query"].at)] == topic
    assert bound.came_from["query"].inquiry_source is context.observations[0]


def test_a_detached_lookup_source_cannot_be_taken_from_another_scope():
    from core.skills.local_reference import LocalReferenceInput

    said = "Look up the depth of the aquifer, in the Watershed Atlas"
    bound = what_each_input_is(
        LocalReferenceInput, held_in(said), said=said, finds_out=True,
        references=_inquiry_frame(inquiry_predicate="look", inquiry_preposition="in", session="unrelated"),
        near=lambda _, names: dict.fromkeys(names, 100.0),
    )
    assert not bound.given and "source or scope" in bound.open["query"]


def test_a_locator_requires_the_observed_relation_in_addition_to_the_source_name():
    from core.skills.local_reference import LocalReferenceInput

    said = "In the Watershed Atlas, find geothermal springs"
    bound = what_each_input_is(
        LocalReferenceInput, held_in(said), said=said,
        references=_inquiry_frame(inquiry_predicate="find", inquiry_preposition="from"), finds_out=True,
        near=lambda _, names: dict.fromkeys(names, 100.0),
    )
    assert not bound.ready and not bound.given
    assert "source or scope" in bound.open["query"]


@pytest.mark.parametrize("said", [
    "Find information about the customs of coastal towns in the travel archive",
    "Find information about the retention of nitrates on Mars",
])
def test_unresolved_final_inquiry_qualifier_cannot_be_decided_by_slot_score(said):
    from core.skills.web_search import WebSearchInput

    bound = what_each_input_is(
        WebSearchInput, held_in(said), said=said, finds_out=True,
        near=lambda _, names: {name: 100 for name in names if name == "query"},
    )
    assert not bound.ready and not bound.given
    assert "qualifier" in bound.open["query"]


@pytest.mark.parametrize("as_source", [True, False])
def test_confirmed_inquiry_qualifier_carries_exact_topic_and_source(as_source):
    import hashlib

    from core.skills.web_search import WebSearchInput

    said = "Find information about the history of the bicycle on the internet"
    at = said.index("on the internet")
    qualifier = inputs.InquiryQualifierObservation(
        hashlib.sha256(said.encode()).hexdigest(), (at, len(said)),
        inputs.InquiryQualifierRole.LOOKUP_SOURCE if as_source else inputs.InquiryQualifierRole.TOPIC,
        "owner", "field-work", 13.0, frozenset({"turn-user-selection"}),
    )
    frame = replace(_inquiry_frame(identity="public_web", value="Internet", inquiry_predicate="find",
                                  inquiry_preposition="on"), inquiry_qualifiers=(qualifier,))
    result = what_each_input_is(WebSearchInput, held_in(said), said=said, finds_out=True,
                               references=frame, near=lambda *_: {})
    topic = "the history of the bicycle" if as_source else "the history of the bicycle on the internet"
    assert result.ready and result.given == {"query": topic}
    reading = result.came_from["query"]
    assert said[slice(*reading.at)] == topic and reading.inquiry_qualifier is qualifier
    assert reading.inquiry_source is (frame.observations[0] if as_source else None)

    for stale in (
        replace(qualifier, session="other"), replace(qualifier, utterance_digest="wrong"),
        replace(qualifier, observed_at=15.0), replace(qualifier, outside=True),
        replace(qualifier, roots=frozenset({inputs.MODEL_ROOT})),
    ):
        result = what_each_input_is(WebSearchInput, held_in(said), said=said, finds_out=True,
                                   references=replace(frame, inquiry_qualifiers=(stale,)), near=lambda *_: {})
        assert not result.ready and not result.given

    rival = replace(qualifier, role=(inputs.InquiryQualifierRole.TOPIC if as_source
                                    else inputs.InquiryQualifierRole.LOOKUP_SOURCE))
    result = what_each_input_is(WebSearchInput, held_in(said), said=said, finds_out=True,
                               references=replace(frame, inquiry_qualifiers=(qualifier, rival)), near=lambda *_: {})
    assert not result.ready and not result.given


@pytest.mark.parametrize("tail", ["", ". Read it aloud."])
def test_attachment_evidence_cannot_substitute_another_source_or_omit_a_request(tail):
    import hashlib

    from core.skills.web_search import WebSearchInput

    said = "Find information about the records of the harbour in the Watershed Atlas" + tail
    at = said.index("in the Watershed Atlas")
    qualifier = inputs.InquiryQualifierObservation(
        hashlib.sha256(said.encode()).hexdigest(), (at, at + len("in the Watershed Atlas")),
        inputs.InquiryQualifierRole.LOOKUP_SOURCE, "owner", "field-work", 13.0, frozenset({"turn-user-selection"}),
    )
    frame = replace(_inquiry_frame(identity="public_web" if tail else "local_corpus", inquiry_predicate="find",
                                  inquiry_preposition="in"), inquiry_qualifiers=(qualifier,))
    result = what_each_input_is(WebSearchInput, held_in(said), said=said, finds_out=True,
                               references=frame, near=lambda *_: {})
    assert not result.ready and not result.given



@pytest.mark.parametrize("said, quoted", [
    ("Send an email to alex@example.org saying 'Pickup at noon'", "Pickup at noon"),
    ("Write a letter, saying 'The train has arrived'", "The train has arrived"),
    ("Post a notice to the door, saying 'Water off'", "Water off"),
])
def test_quoted_payload_owns_its_content_independently_of_delivery_destination(said, quoted):
    class WrittenMessage(BaseModel):
        destination: Annotated[str | None, ArgumentType.MAILBOX_ADDRESS] = None
        text: Annotated[str, ClauseContent.QUOTATION]

    def ranks(_part, names):
        # Let the existing binder place the known literal address. The
        # quotation itself must not depend on semantic scoring.
        return {name: 8.0 for name in names if name == "destination"}

    bound = what_each_input_is(WrittenMessage, held_in(said), said=said, near=ranks, hers={"text"})
    assert bound.ready and bound.given["text"] == quoted
    assert said[slice(*bound.came_from["text"].at)] == f"'{quoted}'"
    if "@" in said:
        assert bound.given["destination"] == "alex@example.org"


def test_separate_quote_and_subject_have_disjoint_custody():
    class WrittenMessage(BaseModel):
        text: Annotated[str, ClauseContent.QUOTATION]
        subject: Annotated[str | None, ArgumentRole("subject")] = None

    said = "Write a letter with 'Inspection' as the subject, saying 'Pickup at noon'"
    ratings = lambda part, names: {name: 8.0 for name in names if name == "subject" and "subject" in part}
    bound = what_each_input_is(WrittenMessage, held_in(said), said=said, near=ratings, hers={"text", "subject"})
    assert bound.ready and bound.given == {"text": "Pickup at noon", "subject": "Inspection"}
    assert not inputs._share(bound.came_from["text"], bound.came_from["subject"])


@pytest.mark.parametrize("said", [
    "Don't send a letter saying 'Go away'",
    "She sent a letter saying 'Go away'.",
    "Write a letter to the man saying 'Go away' now.",
])
def test_quotation_in_a_report_or_denied_request_does_not_supply_content(said):
    from core.skills.email_adapter import EmailInput

    bound = what_each_input_is(EmailInput, held_in(said), said=said, near=lambda *_: {}, hers={"body"})
    assert "body" not in bound.given



def test_an_explicit_auxiliary_scalar_cannot_take_over_the_content_subtree():
    from core.skills.image_gen import ImageGenInput

    said = "Make a picture with seed 42 of a lighthouse at dawn"
    held = held_in(said)
    assert any(item.value == "a lighthouse at dawn" and "seed" in item.part for item in held)

    def rate(part, names):
        return {name: 9.0 for name in names if name == "prompt" and part == "the words to make picture of"}

    bound = what_each_input_is(ImageGenInput, held, said=said, near=rate)
    assert bound.ready and bound.given == {"prompt": "a lighthouse at dawn", "seed": 42}
    assert said[slice(*bound.came_from["prompt"].at)] == "a lighthouse at dawn"
    assert said[slice(*bound.came_from["seed"].at)] == "42"


def test_auxiliary_clause_repair_requires_a_uniquely_bound_value():
    from core.skills.image_gen import ImageGenInput

    said = 'Make a picture titled "with seed 42" of a lighthouse'
    bound = what_each_input_is(ImageGenInput, held_in(said), said=said, near=lambda *_: {})
    assert "seed" not in bound.given



@pytest.mark.parametrize("said, kind, name, label", [
    ("Get the scikit-learn package set up", ArgumentType.PYTHON_DISTRIBUTION, "scikit_learn", "package"),
    ("Calibrate the Orion camera", ArgumentType.ENTITY_NAME, "Orion", "camera"),
])
def test_nominal_labels_resolve_inside_an_observed_type_inventory(said, kind, name, label):
    from core.cognition.what_each_input_is import ReferenceFrame, ReferenceObservation

    role = ArgumentRole(label, requires_identity=True)

    class Form(BaseModel):
        name: Annotated[str, kind, role]

    observation = ReferenceObservation(
        "inventory-1", kind, name, "owner", "session", 2.0, frozenset({"typed-inventory"}),
    )
    frame = ReferenceFrame("owner", "session", 3.0, (observation,))
    bound = what_each_input_is(Form, held_in(said), said=said, near=lambda *_: {}, references=frame)
    assert bound.ready and bound.given == {"name": name.replace("_", "-")}
    assert bound.came_from["name"].antecedent is observation
    assert said[slice(*bound.came_from["name"].at)] == bound.given["name"]

    collision = replace(observation, identity="inventory-2")
    for observed in ((), (replace(observation, session="other"),), (observation, collision)):
        frame = replace(frame, observations=observed)
        missing = what_each_input_is(Form, held_in(said), said=said, near=lambda *_: {"name": 100.0}, references=frame)
        assert not missing.ready and not missing.given
        assert "identity" in missing.open["name"]


def test_valid_identifier_characters_do_not_make_a_package_attribute_a_name():
    from core.skills.install_package import InstallPackageParams

    said = "Get the local package set up"
    bound = what_each_input_is(InstallPackageParams, held_in(said), said=said, near=lambda *_: {"package_name": 100.0})
    assert not bound.ready and not bound.given
    assert "identity" in bound.open["package_name"]


@pytest.mark.parametrize(("said", "wanted"), [
    ("pip install MarkupSafe please", "MarkupSafe"),
    ("pip install lxml", "lxml"),
    ("pip install --upgrade lxml", None),
    ("pip install lxml --upgrade", None),
    ("pip install lxml and MarkupSafe", None),
    ("pip install lxml; echo lxml", None),
    ("pip install someday", None),
])
def test_declared_command_operand_preserves_the_exact_scoped_identity(said, wanted):
    from core.skills.install_package import InstallPackageParams

    expected = ("MarkupSafe", "lxml")
    observations = tuple(inputs.ReferenceObservation(
        name.lower(), ArgumentType.PYTHON_DISTRIBUTION, name, "owner", "work",
        1.0, frozenset({"distribution-metadata"}),
    ) for name in expected)
    frame = inputs.ReferenceFrame("owner", "work", 2.0, observations)
    bound = what_each_input_is(InstallPackageParams, held_in(said), said=said, references=frame, near=lambda *_: {})
    assert bound.given.get("package_name") == wanted
    if wanted is not None:
        source = bound.came_from["package_name"]
        assert source.antecedent in observations and said[slice(*source.at)] == wanted
        missing = what_each_input_is(InstallPackageParams, held_in(said), said=said, near=lambda *_: {})
        assert not missing.given


def test_unaddressed_text_cannot_supply_an_identity_field_even_with_unanimous_fit():
    class Form(BaseModel):
        receiver: Annotated[str, ArgumentType.ENTITY_NAME, ArgumentRole("receiver", requires_identity=True)]

    said = "Reach Delta Beacon."
    frame = inputs.ReferenceFrame("owner", "session", 3.0, (inputs.ReferenceObservation(
        "registry:delta", ArgumentType.ENTITY_NAME, "Delta Beacon", "owner", "session",
        2.0, frozenset({"inventory"}),
    ),))
    for words in (said, ""):
        bound = what_each_input_is(Form, held_in(said), said=words, references=frame,
                                  near=lambda _, names: dict.fromkeys(names, 100.0))
        assert not bound.given and "identity" in bound.open["receiver"]


@pytest.mark.parametrize(("said", "target", "expected"), [
    ("Duplicate /tmp/working.pdf as /tmp/archive.pdf", "/tmp/working.pdf",
     {"action": "copy", "path": "/tmp/working.pdf", "destination": "/tmp/archive.pdf"}),
    ("Inspect https://example.org/manifest beside https://example.org/other", "https://example.org/manifest",
     {"address": "https://example.org/manifest"}),
])
def test_the_declared_literal_operand_binds_without_slot_scores(said, target, expected):
    from core.runtime.argument_types import WebAddress
    from core.skills.file_operation import FileOpInput

    class WebForm(BaseModel):
        address: Annotated[WebAddress, ClauseContent.DIRECT_OPERAND]

    form, field = (WebForm, "address") if target.startswith("https:") else (FileOpInput, "path")
    bound = what_each_input_is(form, held_in(said), said=said, near=lambda *_: {})
    assert bound.given == expected
    assert said[slice(*bound.came_from[field].at)] == target


@pytest.mark.parametrize(("said", "destination"), [
    ("Rename /tmp/notes.md to /tmp/notes-old.md", "/tmp/notes-old.md"),
    ("Transfer /tmp/notes.md to /tmp/archive.md", "/tmp/archive.md"),
    ("Duplicate /tmp/notes.md as /tmp/archive.md", "/tmp/archive.md"),
    ("Back up /tmp/notes.md into /tmp/archive.md", "/tmp/archive.md"),
    ("Copy /tmp/notes.md beside /tmp/archive.md", None),
    ("Copy /tmp/notes.md to /tmp/archive.md and /tmp/other.md", None),
    ("Don't copy /tmp/notes.md to /tmp/archive.md", None),
    ("Read /tmp/notes.md. Write a poem to /tmp/archive.md.", None),
])
def test_a_literal_complement_binds_only_in_the_declared_grammatical_role(said, destination):
    from core.skills.file_operation import FileOpInput

    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=lambda *_: {})
    assert bound.given.get("destination") == destination
    if destination is not None:
        assert bound.given["path"] == "/tmp/notes.md"
        assert said[slice(*bound.came_from["destination"].at)] == destination


def test_a_file_operand_without_an_origin_remains_the_target_of_writing():
    from core.skills.file_operation import FileOpInput

    said = "Write something nice to /tmp/cases/card.txt"
    bound = what_each_input_is(FileOpInput, held_in(said), said=said,
                              near=lambda _, fields: {name: 8.0 for name in fields if name == "path"})
    assert bound.given == {"action": "write", "path": "/tmp/cases/card.txt"}


def test_two_direct_objects_cannot_be_reduced_to_one_source_path():
    from core.skills.file_operation import FileOpInput

    said = "Read /tmp/working.pdf. Read /tmp/archive.pdf."
    bound = what_each_input_is(FileOpInput, held_in(said), said=said, near=lambda *_: {})
    assert "path" not in bound.given and "one direct operand" in bound.open["path"]



def test_an_observed_collection_and_its_topic_can_share_a_result_noun():
    from core.skills.local_reference import LocalReferenceInput

    said = "Find 3 entries in your library on glaciers"
    context = _inquiry_frame(value="your library", inquiry_predicate="find", inquiry_preposition="in")
    bound = what_each_input_is(
        LocalReferenceInput, held_in(said), said=said,
        references=context, finds_out=True, near=lambda *_: {},
    )
    assert bound.ready and bound.given == {"query": "glaciers", "limit": 3}
    assert said[slice(*bound.came_from["query"].at)] == "glaciers"
    assert bound.came_from["query"].inquiry_source is context.observations[0]


def test_read_only_revision_cannot_reopen_an_earlier_effect_binding():
    earlier = inputs.ReferenceObservation(
        "artifact:shared", ArgumentType.FILESYSTEM_PATH, "/old/artifact", "owner", "work",
        1.0, frozenset({"filesystem:initial"}),
    )
    current = replace(earlier, value="/new/artifact", observed_at=2.0, outside=True,
                      roots=frozenset({"filesystem:refresh"}))
    frame = inputs.ReferenceFrame("owner", "work", 3.0, (earlier, current))
    assert frame.resolve(earlier.kind, finds_out=True) == current
    assert frame.resolve(earlier.kind, finds_out=False) is None
    assert frame.resolve_named(earlier.kind, earlier.value, finds_out=False) is None
    other_scope = replace(current, session="other")
    assert replace(frame, observations=(earlier, other_scope)).resolve(earlier.kind, finds_out=False) == earlier


def test_same_time_reference_does_not_choose_effect_authority_from_a_conflict():
    one = inputs.ReferenceObservation(
        "artifact:shared", ArgumentType.FILESYSTEM_PATH, "/first/artifact", "owner", "work",
        1.0, frozenset({"filesystem:one"}),
    )
    other = replace(one, value="/other/artifact", outside=True, roots=frozenset({"filesystem:other"}))
    for rival in (other, replace(other, outside=False)):
        for revision in ((one, rival), (rival, one)):
            frame = inputs.ReferenceFrame("owner", "work", 2.0, revision)
            assert frame.resolve(one.kind, finds_out=False) is None
            assert frame.resolve(one.kind, finds_out=True) is None
            assert frame.resolve_named(one.kind, one.value, finds_out=False) is None
            assert frame.resolve_named(one.kind, one.value, finds_out=True) == one

    same = replace(other, value=one.value)
    frame = inputs.ReferenceFrame("owner", "work", 2.0, (one, same))
    assert frame.resolve(one.kind, finds_out=False) == one
    assert frame.resolve(one.kind, finds_out=True) == one


def test_inquiry_source_name_cannot_choose_one_side_of_a_current_identity_conflict():
    source = inputs.ReferenceObservation(
        "corpus:reference", ArgumentType.INQUIRY_SOURCE, "Field Notes", "owner", "work",
        1.0, frozenset({"catalog:first"}), inquiry_predicate="search", inquiry_preposition="in",
    )
    conflicting = replace(source, value="Trip Journal", roots=frozenset({"catalog:other"}))
    frame = inputs.ReferenceFrame("owner", "work", 2.0, (source, conflicting))
    assert frame.resolve_inquiry_source("Field Notes", "search", "in") is None
    assert frame.resolve_inquiry_source("Trip Journal", "search", "in") is None

    equivalent_relation = replace(source, inquiry_predicate="look")
    consistent = replace(frame, observations=(source, equivalent_relation))
    assert consistent.resolve_inquiry_source("Field Notes", "search", "in") == source
    assert consistent.resolve_inquiry_source("Field Notes", "look", "in") == equivalent_relation


@pytest.mark.parametrize("said, kind, spoken, catalogued", [
    ("Install lxml", ArgumentType.PYTHON_DISTRIBUTION, "lxml", "lxml"),
    ("Install 'MarkupSafe'", ArgumentType.PYTHON_DISTRIBUTION, "MarkupSafe", "markupsafe"),
    ("Install typing-extensions", ArgumentType.PYTHON_DISTRIBUTION, "typing-extensions", "typing_extensions"),
    ("Calibrate Orion", ArgumentType.ENTITY_NAME, "Orion", "Orion"),
    ("Read /tmp/reservoir.log", ArgumentType.FILESYSTEM_PATH, "/tmp/reservoir.log", "/tmp/reservoir.log"),
])
def test_an_observed_identity_can_be_the_complete_direct_operand(said, kind, spoken, catalogued):
    class Form(BaseModel):
        target: Annotated[str, kind, ArgumentRole("target", requires_identity=True, direct_operand=True)]

    observation = inputs.ReferenceObservation(
        "inventory-1", kind, catalogued, "owner", "session", 2.0, frozenset({"typed-inventory"}),
    )
    frame = inputs.ReferenceFrame("owner", "session", 3.0, (observation,))
    bound = what_each_input_is(Form, held_in(said), said=said, near=lambda *_: {}, references=frame)
    assert bound.ready and bound.given == {"target": spoken}
    assert bound.came_from["target"].antecedent is observation
    assert said[slice(*bound.came_from["target"].at)].strip("'") == spoken


def test_distribution_identifier_needs_current_custody_even_when_direct():
    from core.skills.install_package import InstallPackageParams

    observation = inputs.ReferenceObservation(
        "distribution:index:lxml", ArgumentType.PYTHON_DISTRIBUTION, "lxml",
        "owner", "session", 2.0, frozenset({"package-index"}), valid_until=4.0,
    )
    frame = inputs.ReferenceFrame("owner", "session", 3.0, (observation,))
    said = "Install lxml"
    held = held_in(said)
    admissible = what_each_input_is(InstallPackageParams, held, said=said, near=lambda *_: {}, references=frame)
    assert admissible.given == {"package_name": "lxml"}
    for scope in (
        None, replace(frame, session="other"), replace(frame, admitted_at=4.0),
        replace(frame, observations=(replace(observation, outside=True),)),
        replace(frame, observations=(observation, replace(observation, identity="rival"))),
        replace(frame, observations=(replace(observation, roots=frozenset({MODEL_ROOT})),)),
    ):
        bound = what_each_input_is(InstallPackageParams, held, said=said, references=scope,
                                  near=lambda _, names: dict.fromkeys(names, 100.0))
        assert not bound.given and "observed identity" in bound.open["package_name"]


@pytest.mark.parametrize("said", [
    "Don't install idna.",
    "I installed idna.",
    "Did you install idna?",
    "Install idna and lxml.",
    "Install idna. Install lxml.",
    "Install the package with idna.",
])
def test_a_partial_or_unrequested_operand_cannot_select_an_inventory_item(said):
    from core.skills.install_package import InstallPackageParams

    observation = inputs.ReferenceObservation(
        "distribution:index:idna", ArgumentType.PYTHON_DISTRIBUTION, "idna",
        "owner", "session", 2.0, frozenset({"package-index"}),
    )
    frame = inputs.ReferenceFrame("owner", "session", 3.0, (observation,))
    bound = what_each_input_is(InstallPackageParams, held_in(said), said=said, references=frame,
                              near=lambda _, names: dict.fromkeys(names, 100.0))
    assert not bound.given and not bound.ready


def test_two_distinct_source_records_cannot_admit_a_direct_operand():
    from core.skills.install_package import InstallPackageParams

    said = "Install lxml"
    observation = inputs.ReferenceObservation(
        "distribution:index:lxml", ArgumentType.PYTHON_DISTRIBUTION, "lxml",
        "owner", "session", 2.0, frozenset({"package-index"}),
    )
    frame = inputs.ReferenceFrame("owner", "session", 3.0, (observation,))
    readings = [*held_in(said, source="a"), *held_in(said, source="b")]
    bound = what_each_input_is(InstallPackageParams, readings, said=said, references=frame, near=lambda *_: {})
    assert not bound.given
    assert "one observed role and source" in bound.open["package_name"]


def test_catalogued_direct_operand_can_be_reparsed_as_a_nominal():
    from core.skills.install_package import InstallPackageParams

    said = "Install idna"
    observation = inputs.ReferenceObservation(
        "distribution:index:idna", ArgumentType.PYTHON_DISTRIBUTION, "idna",
        "owner", "session", 2.0, frozenset({"package-index"}),
    )
    frame = inputs.ReferenceFrame("owner", "session", 3.0, (observation,))
    candidates = held_in(said)
    bound = what_each_input_is(InstallPackageParams, candidates, said=said, references=frame, near=lambda *_: {})
    assert bound.given == {"package_name": "idna"}
    assert bound.came_from["package_name"].antecedent is observation
    assert said[slice(*bound.came_from["package_name"].at)] == "idna"
    assert not what_each_input_is(InstallPackageParams, candidates, said=said, near=lambda *_: {}).given
    assert not what_each_input_is(InstallPackageParams, [], said=said, references=frame, near=lambda *_: {}).given


def test_document_prefetch_keeps_an_addressed_measure_after_its_role_noun():
    from core.cognition.invoking_herself import document_read_arguments

    address = "https://example.org/report"
    with_timeout = {"url": address, "method": "GET", "timeout_seconds": 6.0}
    assert document_read_arguments(f"Fetch {address} with a timeout of 6 seconds.", address) == with_timeout
    assert document_read_arguments(f"GET {address} with a timeout of 6 seconds.", address) == with_timeout
    assert document_read_arguments(f"Fetch {address} with a timeout of 6 minutes.", address) is None
    assert document_read_arguments(f"GET {address} with a timeout of 6 seconds through a proxy.", address) is None
    assert document_read_arguments(f"Read the report at {address} and tell me about it.", address) == {
        "url": address, "method": "GET",
    }


@pytest.mark.parametrize(("said", "bounds"), [
    ("Read only the first nine lines of `/tmp/field-notes.txt`.", (1, 9)),
    ("Could you show me lines 11–18 of `/tmp/field-notes.txt`?", (11, 18)),
    ("Could you show me lines 51–58 of `/tmp/field-notes.txt`?", (51, 58)),
    ("Could you show me lines 18–11 of `/tmp/field-notes.txt`?", None),
    ("Read only the first nine lines of `/tmp/field-notes.txt` and delete it.", None),
])
def test_closed_resource_selection_proves_limit_and_content_read(said, bounds):
    from core.skills.file_operation import FileOpInput

    proof, _ = inputs.bind_exact_operation_request(FileOpInput, said, eligible={"read"})
    if bounds is None:
        assert proof is None
    else:
        assert proof is not None
        assert proof.given == {
            "action": "read", "path": "/tmp/field-notes.txt", "start_line": bounds[0], "end_line": bounds[1],
        }


def test_structural_question_binding_never_consults_the_search_intent_encoder(monkeypatch):
    from core.language import search_request
    from core.skills.web_search import WebSearchInput

    def no_encoder(_text):
        pytest.fail("a source-owned question must be bound from its instruction")

    monkeypatch.setattr(search_request, "_finds_out_by_meaning", no_encoder)
    said = "How far is the Moon from Earth? Could you verify the answer?"
    bound = what_each_input_is(WebSearchInput, held_in(said), said=said, finds_out=True,
                               near=lambda *_: {}, order=lambda *_: None)
    assert "query" not in bound.given
