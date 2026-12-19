import hashlib
from typing import Annotated, ClassVar, Literal

import pytest
from pydantic import Field

from core.cognition.what_each_input_is import (
    bind_exact_operation_request,
    bind_named_command,
    unresolved_endpoint_request,
    unresolved_named_endpoint_request,
)
from core.engineering.units import QuantityInput
from core.runtime.argument_types import ArgumentRole, ArgumentType, ClauseContent, OperationInput
from core.skills.file_operation import FileOpInput
from core.skills.http_request import HttpRequestInput
from core.skills.install_package import InstallPackageParams, InstallPackageSkill


@pytest.fixture(scope="module", autouse=True)
def _grammars_loaded():
    """Each request is read by the grammars themselves, whichever test comes first and however busy the machine is."""
    from core.language.english_grammar import prewarm_binding_grammars

    prewarm_binding_grammars()


@pytest.mark.parametrize(("said", "expected"), [
    ("Remove that duplicate folder for me.", "delete"),
    ("Remove the older file.", "delete"),
    ("Remove that diagnostic log.", "delete"),
    ("Remove that duplicate csv for me.", "delete"),
    ("Delete that old cellar report for me", "delete"),
    ("Delete my draft.", "delete"),
    ("Remove the filter from that file.", None),
    ("Remove the old repository.", None),
    ("Remove that log if the experiment passed.", None),
    ("Remove the old log from that server.", None),
    ("Delete that report from my inbox.", None),
    ("Don't remove that folder.", None),
    ("Remove that folder after I confirm.", None),
    ("Remove /tmp/architecture/notes.txt.", None),
])
def test_effect_description_can_leave_a_typed_object_open(said, expected):
    pending = []
    bound, _ = bind_exact_operation_request(FileOpInput, said, eligible={"delete"}, on_pending=pending.append)
    assert bound is None
    if expected is None:
        assert not pending
    else:
        (question,) = pending
        assert question.operation == expected
        assert question.observed == {"action": expected} and question.missing == {"path"}


def test_effect_description_requires_one_operation_with_the_requested_object_type():
    def binding_for(form):
        pending = []
        bound, _ = bind_exact_operation_request(
            form, "Suspend that subscription.", eligible={"hold"}, action_selector="operation", on_pending=pending.append,
        )
        assert bound is None
        return pending

    class SubscriptionInput(OperationInput):
        operation_operand_kinds: ClassVar[dict[str, str]] = {"identifier": "subscription"}
        operation: Literal["hold", "retire"] = Field(json_schema_extra={
            "enumDescriptions": ["Suspends a subscription.", "Ends a subscription."],
        })
        identifier: Annotated[str, ClauseContent.DIRECT_OPERAND]

    class AmbiguousSubscriptionInput(SubscriptionInput):
        operation: Literal["hold", "retire"] = Field(json_schema_extra={
            "enumDescriptions": ["Suspends a subscription.", "Suspends a subscription."],
        })

    question, = binding_for(SubscriptionInput)
    assert question.observed == {"operation": "hold"} and question.missing == {"identifier"}
    assert binding_for(AmbiguousSubscriptionInput) == []


@pytest.mark.parametrize("said", [
    "Please pip install attrs.",
    "Could you install attrs with pip?",
    "Please use pip to install `attrs`.",
    "Please use pip to install attrs.",
    "I need you to install attrs with pip.",
    "Install the Python distribution `attrs` using pip.",
    "Install the distribution 'attrs' with pip for me.",
    "Would you install the package attrs using pip?",
    "Run pip install attrs for me.",
])
def test_an_explicit_command_instrument_retains_the_observed_distribution(said):
    calls = []

    def resolve(kind, value):
        calls.append((kind, value))
        return "attrs"

    assert bind_named_command(InstallPackageParams, said, resolve) == (
        {"package_name": "attrs"}, "install", "",
    )
    assert calls == [(ArgumentType.PYTHON_DISTRIBUTION, "attrs")]


@pytest.mark.parametrize("name", ["orjson", "sympy", "polars", "zstandard"])
def test_typed_distribution_does_not_depend_on_the_names_nominal_attachment(name):
    looked_up = []

    def resolve(kind, identity):
        looked_up.append((kind, identity))
        return identity if identity == name else None

    request = f"Please install the {name} Python package"
    assert bind_named_command(InstallPackageParams, request, resolve) == ({"package_name": name}, "install", "")
    assert looked_up == [(ArgumentType.PYTHON_DISTRIBUTION, name)]


def test_package_binding_uses_the_verified_distribution_identity(monkeypatch):
    from types import SimpleNamespace

    def observe(name):
        assert name == "demo-project"
        return SimpleNamespace(metadata={"Name": "Demo_Project"})

    monkeypatch.setattr("importlib.metadata.distribution", observe)
    resolve = InstallPackageSkill.resolve_command_operand
    assert resolve(ArgumentType.PYTHON_DISTRIBUTION, "Demo.Project") == "demo-project"
    assert resolve(ArgumentType.PYTHON_DISTRIBUTION, "Demo_Project") == "demo-project"
    assert resolve(ArgumentType.PYTHON_DISTRIBUTION, "Demo-Project[extras]") is None


def test_a_distribution_description_must_match_its_installed_import_namespace(monkeypatch):
    from importlib.metadata import PackageNotFoundError
    from types import SimpleNamespace

    def observe(name):
        if name.casefold() != "hydrokit":
            raise PackageNotFoundError(name)
        return SimpleNamespace(metadata={"Name": "HydroKit"}, read_text=lambda _: "watershed\n")

    monkeypatch.setattr("importlib.metadata.distribution", observe)
    resolve = InstallPackageSkill.resolve_command_operand
    verify = InstallPackageSkill.verify_command_operand_description
    assert bind_named_command(
        InstallPackageParams, "Install the watershed library HydroKit", resolve, verify_description=verify,
    ) == ({"package_name": "hydrokit"}, "install", "")
    for request in ("Install the ocean library HydroKit", "Install the watershed library HydroKit tomorrow"):
        assert bind_named_command(InstallPackageParams, request, resolve, verify_description=verify)[0] is None


@pytest.mark.parametrize("said", [
    "Do you use pip to install attrs?",
    "Please use pip to not install attrs.",
    "Use gcc to install attrs.",
    "Use pip to install attrs tomorrow.",
    "I told you to install attrs with pip.",
    "I will tell you to install attrs with pip.",
    "I need you to install attrs with pip tomorrow.",
    "Install the Python distribution `attrs` using pip tomorrow.",
    "Install the Python distribution `attrs` using gcc.",
    "Run pip install attrs for Jamie.",
    "Run pip install attrs and pytest.",
    "Run pip install attrs --upgrade.",
])
def test_a_command_instrument_keeps_scope_on_the_affirmative_act(said):
    def no_inventory(*_):
        pytest.fail("An unbound request reached its distribution inventory")

    assert bind_named_command(InstallPackageParams, said, no_inventory)[0] is None


@pytest.mark.parametrize("said", [
    "Use pip to install an extra package.",
    "I need you to install a Python package with pip.",
])
def test_command_instrument_keeps_the_operation_and_requests_an_exact_name(said):
    resolved, operation, _ = bind_named_command(
        InstallPackageParams, said, lambda *_: pytest.fail("A description cannot name a distribution"),
        on_pending=(pending := []).append,
    )
    assert resolved is None and operation == "install"
    assert len(pending) == 1
    assert pending[0].operation == operation and pending[0].missing == frozenset({"package_name"})


@pytest.mark.parametrize("said", [
    'Append "one more entry" to the end of /tmp/field.log.',
    'Could you append "one more entry" to the end of /tmp/field.log?',
])
def test_ordered_resource_boundary_is_composed_with_a_declared_operation(said):
    result, detail = bind_exact_operation_request(FileOpInput, said, eligible={"append"})
    assert not detail and result is not None
    assert result.given == {"action": "append", "path": "/tmp/field.log", "content": "one more entry"}
    assert result.came_from["path"].utterance_digest == hashlib.sha256(said.encode()).hexdigest()


def test_a_boundary_address_alone_does_not_authorize_an_append():
    for said in (
        'Compare "one more entry" to the end of /tmp/field.log.',
        'Do not append "one more entry" to the end of /tmp/field.log.',
    ):
        result, _ = bind_exact_operation_request(FileOpInput, said, eligible={"append"})
        assert result is None


@pytest.mark.parametrize("said,want", [
    ("Could you issue a HEAD request for https://example.org/notes?", {"method": "HEAD"}),
    ("Send a GET request to https://example.org/notes.", {"method": "GET"}),
    ("Make an HTTP GET request to https://example.org/notes.", {"method": "GET"}),
    ("HEAD https://example.org/notes with a 2-second timeout.", {"method": "HEAD", "timeout_seconds": 2.0}),
    ("Use HEAD, not GET, on https://example.org/notes.", {"method": "HEAD"}),
    ("GET https://example.org/notes, but do not POST to it.", {"method": "GET"}),
    ("Send a HEAD request, not DELETE, to https://example.org/notes with a 6 second timeout.",
     {"method": "HEAD", "timeout_seconds": 6.0}),
    ("Send a GET request, not PUT, to https://example.org/notes with a 13 second timeout.",
     {"method": "GET", "timeout_seconds": 13.0}),
])
def test_named_http_method_covers_its_endpoint_and_attached_options(said, want):
    result, detail = bind_exact_operation_request(HttpRequestInput, said, eligible={"head", "get"})
    assert not detail and result is not None
    assert result.given == {"url": "https://example.org/notes", **want}
    assert {item.utterance_digest for item in result.came_from.values()} == {
        hashlib.sha256(said.encode()).hexdigest(),
    }


@pytest.mark.parametrize(("connector", "setting", "seconds", "literal"), [
    (". ", "Use a timeout of 8 seconds", 8.0, "8 seconds"),
    (" and ", "use an 8-second timeout", 8.0, "8-second"),
    (". ", "The timeout should be 800 ms", 0.8, "800 ms"),
    (" and ", "use 4 seconds as the timeout", 4.0, "4 seconds"),
])
def test_a_separate_setting_binds_to_one_declared_operation(connector, setting, seconds, literal):
    said = "Make an HTTP HEAD request to https://example.org/field" + connector + setting + "."
    result, detail = bind_exact_operation_request(HttpRequestInput, said, eligible={"head"})
    assert not detail and result is not None
    assert result.given == {"url": "https://example.org/field", "method": "HEAD", "timeout_seconds": seconds}
    assert said[slice(*result.came_from["timeout_seconds"].at)] == literal
    assert {part.utterance_digest for part in result.came_from.values()} == {hashlib.sha256(said.encode()).hexdigest()}


@pytest.mark.parametrize("tail", [
    "Use a timeout of 8 metres.",
    "Use a timeout of 65 seconds.",
    "Use a timeout of 0 seconds.",
    "Use a timeout of 8 seconds if needed.",
    "Use a timeout of 8 seconds. Use a timeout of 9 seconds.",
    "Use an 8-second timeout. Send a GET to https://example.org/elsewhere.",
    "Use https://example.org/elsewhere as the request.",
])
def test_settings_cannot_widen_the_effect_or_supply_an_unproved_value(tail):
    said = f"HEAD https://example.org/field. {tail}"
    result, _ = bind_exact_operation_request(HttpRequestInput, said, eligible={"head", "get"})
    assert result is None


def test_independent_settings_keep_a_role_ambiguous_across_the_full_schema():
    class TwoTimeouts(HttpRequestInput):
        read_timeout_seconds: Annotated[float | None, ArgumentRole("timeout"), QuantityInput("s")] = None

    said = "HEAD https://example.org/field. Use a timeout of 8 seconds."
    result, _ = bind_exact_operation_request(TwoTimeouts, said, eligible={"head"})
    assert result is None


def test_named_http_method_cannot_create_an_unobserved_endpoint():
    request = "Could you make a HEAD request to the census endpoint? I still need its address."
    held = unresolved_named_endpoint_request(HttpRequestInput, request, eligible={"head"})
    assert held is not None
    assert held.operation == "head" and held.observed == {"method": "HEAD"}
    assert held.missing == frozenset({"url"})
    assert not unresolved_named_endpoint_request(
        HttpRequestInput, "Could you make a HEAD request every hour?", eligible={"head"},
    )


@pytest.mark.parametrize("said", (
    "Ping the lake monitoring API.",
    "Ping the regional ocean monitoring API.",
    "Ping the lake-monitoring API.",
))
def test_a_complete_endpoint_description_keeps_the_missing_address_open(said):
    assert unresolved_endpoint_request(HttpRequestInput, said) == ("ping", "url")


@pytest.mark.parametrize("said", (
    "Don't ping the lake monitoring API.",
    "Ping the lake monitoring API and notify the operator.",
    "Ping the lake monitoring API every day.",
))
def test_a_nominal_endpoint_cannot_drop_another_requirement(said):
    assert unresolved_endpoint_request(HttpRequestInput, said) is None


@pytest.mark.parametrize("directive", [
    "PATCH this JSON to https://example.org/labels/7:",
    "Please PATCH to https://example.org/labels/7 with the JSON body",
])
def test_structured_operation_binds_the_complete_payload_at_its_owned_span(directive):
    request = directive + ' {"label":"ink","batch":[2,3]}.'
    result, detail = bind_exact_operation_request(HttpRequestInput, request, eligible={"patch"})
    assert not detail and result is not None
    assert result.given == {
        "method": "PATCH", "url": "https://example.org/labels/7", "json_body": {"label": "ink", "batch": [2, 3]},
    }
    payload = result.came_from["json_body"]
    assert request[slice(*payload.at)] == '{"label":"ink","batch":[2,3]}'
    assert payload.utterance_digest == hashlib.sha256(request.encode()).hexdigest()
    assert bind_exact_operation_request(HttpRequestInput, request, eligible={"get"})[0] is None


@pytest.mark.parametrize("request_text", [
    'GET this JSON to https://example.org/labels/7: {"label":"ink"}.',
    'PATCH this JSON to https://example.org/labels/7: {"label":"ink","label":"sand"}.',
    'PATCH this JSON to https://example.org/labels/7: {"batch":NaN}.',
    'PATCH this JSON to https://example.org/labels/7: {"label":"ink"}. Then open the link.',
    'Do not PATCH this JSON to https://example.org/labels/7: {"label":"ink"}.',
    'Please do not PATCH to https://example.org/labels/7 with the JSON body {"label":"ink"}.',
])
def test_payload_as_text_cannot_supply_a_different_effect(request_text):
    assert bind_exact_operation_request(HttpRequestInput, request_text, eligible={"get", "patch"})[0] is None


@pytest.mark.parametrize("range_text", ["14–16", "14-16", "14 through 16"])
def test_ordered_file_edit_keeps_the_observed_bounds_with_the_address(range_text):
    request = f'In /tmp/ledger.txt, replace lines {range_text} with "Day two".'
    result, detail = bind_exact_operation_request(FileOpInput, request, eligible={"patch"})
    assert not detail and result is not None
    assert result.given == {"action": "patch", "start_line": 14, "end_line": 16,
                            "path": "/tmp/ledger.txt", "content": "Day two"}


@pytest.mark.parametrize("range_text", ["14–16", "14 through 16", "14 to 16"])
def test_ordered_file_read_maps_an_independently_expressed_closed_interval(range_text):
    request = f"Show me lines {range_text} of /tmp/ledger.txt."
    result, detail = bind_exact_operation_request(FileOpInput, request, eligible={"read"})
    assert not detail and result is not None
    assert result.given == {"action": "read", "start_line": 14, "end_line": 16, "path": "/tmp/ledger.txt"}


def test_distinct_named_file_effect_must_exclude_the_denied_effect():
    operands = "/tmp/source.txt to /tmp/mirror.txt"
    result, detail = bind_exact_operation_request(
        FileOpInput, f"Copy {operands}, but do not move the source.", eligible={"copy", "move"},
    )
    assert not detail and result is not None
    assert result.given == {"action": "copy", "path": "/tmp/source.txt", "destination": "/tmp/mirror.txt"}
    result, detail = bind_exact_operation_request(
        FileOpInput, f"Copy {operands}. Do not delete the original. Do not move the source.", eligible={"copy"},
    )
    assert not detail and result is not None
    assert result.given == {"action": "copy", "path": "/tmp/source.txt", "destination": "/tmp/mirror.txt"}
    fronted = f"Do not move the original. Copy {operands}. Do not delete the source."
    result, detail = bind_exact_operation_request(FileOpInput, fronted, eligible={"copy", "move"})
    assert not detail and result is not None
    assert result.given == {"action": "copy", "path": "/tmp/source.txt", "destination": "/tmp/mirror.txt"}
    assert fronted[slice(*result.came_from["path"].at)] == "/tmp/source.txt"
    assert fronted[slice(*result.came_from["destination"].at)] == "/tmp/mirror.txt"
    for request in (
        f"Do not copy the original. Copy {operands}.",
        f"Do not move the original unless you are done. Copy {operands}.",
        f"Copy {operands}, but do not copy the source.",
        f"Copy {operands}. Do not copy the source.",
        f"Copy {operands}. I did not move the source.",
        f"Copy {operands}. Do not move the source unless you first delete the backup.",
        f"Copy {operands}. Delete the source.",
        f"Move {operands}, but do not delete the source.",
        f"Copy {operands}, then delete the source.",
    ):
        assert bind_exact_operation_request(FileOpInput, request, eligible={"copy", "move", "delete"})[0] is None


@pytest.mark.parametrize(("said", "mode"), [
    ("Copy /tmp/source.txt into /tmp/reports/manifest. Leave the original where it is.", "endpoint"),
    ("Could you copy /tmp/source.txt as /tmp/reports/manifest and leave the original where it is?", "exact"),
    ("Copy /tmp/source.txt to /tmp/reports/manifest. Keep the original.", "endpoint"),
    ("Keep /tmp/source.txt where it is and copy it as /tmp/reports/manifest.", "exact"),
    ("Keep /tmp/source.txt. Copy it as /tmp/reports/manifest.", "exact"),
])
def test_a_source_preservation_clause_does_not_rebind_the_destination(said, mode):
    inputs, _ = bind_exact_operation_request(FileOpInput, said, eligible={"copy", "move"})
    assert inputs is not None
    given = FileOpInput.bound_execution_arguments(said, inputs)
    assert given is not None and given == (
        {"path": "/tmp/source.txt", "destination": "/tmp/reports/manifest", "action": "copy"}
        | ({"destination_mode": mode} if mode is not None else {})
    )
    assert said[slice(*inputs.came_from["destination"].at)] == "/tmp/reports/manifest"
    assert inputs.came_from["destination"].utterance_digest == hashlib.sha256(said.encode()).hexdigest()


@pytest.mark.parametrize("said", [
    "Move /tmp/source.txt to /tmp/manifest. Keep the original.",
    "Copy /tmp/source.txt as /tmp/manifest. Leave the original with Sam.",
    "Copy /tmp/source.txt as /tmp/manifest. Keep the original if I ask.",
    "Copy /tmp/source.txt as /tmp/manifest. Leave the original where they are.",
    "Keep /tmp/source.txt where it is and move it to /tmp/manifest.",
    "Keep /tmp/source.txt where it is and copy them as /tmp/manifest.",
    "Keep /tmp/source.txt where it was and copy it as /tmp/manifest.",
    "Keep /tmp/source.txt where it is and copy it as /tmp/manifest only if I ask.",
])
def test_a_retention_clause_cannot_discharge_a_conflicting_or_other_effect(said):
    assert bind_exact_operation_request(FileOpInput, said, eligible={"copy", "move"})[0] is None


def test_file_transfer_keeps_the_source_when_its_destination_is_unstated():
    held = []
    result, _ = bind_exact_operation_request(
        FileOpInput, "Move /tmp/receipt.txt.", eligible={"move"}, on_pending=held.append,
    )
    assert result is None
    assert len(held) == 1
    assert held[0].operation == "move"
    assert held[0].observed == {"action": "move", "path": "/tmp/receipt.txt"}
    assert held[0].missing == frozenset({"destination"})
def test_negative_effect_apposition_is_checked_against_the_declared_named_action():
    from core.cognition.what_each_input_is import bind_exact_operation_request
    from core.skills.http_request import HttpRequestInput

    url = "https://station.example.org/status"
    request = f"Make a HEAD request to {url}"
    bound, _ = bind_exact_operation_request(HttpRequestInput, request + ", not a GET.", eligible={"head", "get"})
    assert bound is not None and bound.given == {"method": "HEAD", "url": url}
    for suffix in (", not a HEAD.", ", not a GET unless it fails.", ", not a GET, but also fetch the body."):
        assert bind_exact_operation_request(HttpRequestInput, request + suffix, eligible={"head", "get"})[0] is None


def test_located_existential_questions_preserve_the_literal_operand():
    from core.cognition.what_each_input_is import literal_existence_question
    from core.runtime.argument_types import ArgumentType

    path = "/tmp/packing-list.txt"
    for question in (f"Is there anything at {path}?", f"Is there a file at {path}?"):
        reading = literal_existence_question(question, ArgumentType.FILESYSTEM_PATH, observed_kinds={"file"})
        assert reading is not None and reading.value == path
    for question in (f"Was there anything at {path}?", f"Is there anything at {path} if I install the update?"):
        assert literal_existence_question(question, ArgumentType.FILESYSTEM_PATH, observed_kinds={"file"}) is None


def test_http_budget_can_precede_its_named_operation_and_keep_the_locus():
    from core.cognition.what_each_input_is import bind_exact_operation_request
    from core.skills.http_request import HttpRequestInput

    def read(request):
        return bind_exact_operation_request(HttpRequestInput, request, action_selector="method", eligible={"head", "delete"})[0]

    assert read("Allow sixteen seconds for the HEAD request to https://sample.example/clock.").given == {
        "url": "https://sample.example/clock", "method": "HEAD", "timeout_seconds": 16.0,
    }
    assert read("Request DELETE at https://sample.example/staging.").given == {
        "url": "https://sample.example/staging", "method": "DELETE",
    }
    for request in (
        "Allow sixteen seconds for the HEAD request if the gate closes to https://sample.example/clock.",
        "Request DELETE or HEAD at https://sample.example/staging.",
        "Do not request DELETE at https://sample.example/staging.",
    ):
        assert read(request) is None


@pytest.mark.parametrize("denial", ["HEAD", "UNKNOWN", "DELETE or POST"])
def test_nominal_operation_cannot_discard_a_conflicting_or_unproved_exclusion(denial):
    request = f"Send a HEAD request, not {denial}, to https://example.org/notes."
    assert bind_exact_operation_request(HttpRequestInput, request, eligible={"head", "get"})[0] is None


def test_resource_name_survives_a_compound_under_the_declared_environment():
    from core.cognition.what_each_input_is import bind_named_command
    from core.skills.install_package import InstallPackageParams

    def resolve(_kind, value):
        return value if value == "sympy" else None

    def read(text):
        return bind_named_command(InstallPackageParams, text, resolve)[0]

    assert read("Please install the sympy Python package") == {"package_name": "sympy"}
    assert read("Please install the alternative sympy Python package") is None
