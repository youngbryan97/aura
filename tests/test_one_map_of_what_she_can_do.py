"""One map of what she can do, made from what there is each time it is asked for (core/cognition/what_she_can_do.py).
Everything here is made up, but for her own catalogue of skills at the end."""
from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from core.capability_engine import SkillMetadata, SkillRequirements
from core.cognition import a_decision_asked_of_her_mind as deciding
from core.cognition import invoking_herself as invoking
from core.cognition import what_she_can_do as can
from core.cognition.what_she_can_do import FACULTY, METHOD, SKILL, VIEW, WAY, Done, feeds, what_she_can_do


class Tides(BaseModel):
    harbour: str
    day: str = "today"


class Tide(BaseModel):
    at: float


class TideTable(BaseModel):
    table: list[Tide]
    note: str = ""
    ok: bool = True
    summary: str = ""


class Boat(BaseModel):
    table: list[Tide]
    note: str
    summary: str
    crew: int | None = None


def _skill(name, *, takes=None, gives=None, **how):
    return SkillMetadata(name=name, description=f"What {name} is for.", input_model=takes, output_model=gives,
                         effect_scope=how.pop("effect_scope", "read_only"), **how)


@pytest.fixture
def hers(monkeypatch):
    """A place for each thing she has, with nothing in any of them. Her ways of thinking register as they are first
    imported, so they are imported before they are emptied: whichever test is first, nothing registers here."""
    from core.cognition import her_ways_of_thinking  # noqa: F401 - read, it registers them
    from core.cognition import procedure
    from core.metacognition import faculty_model

    kept = {}
    engine = SimpleNamespace(skills={}, read_skill_availability=lambda *_: (True, None))
    faculties = faculty_model.FacultyRegistry()
    methods = procedure.ProcedureRegistry()
    monkeypatch.setattr(invoking, "_engine", lambda: engine)
    monkeypatch.setattr(invoking, "_WAYS", {})
    monkeypatch.setattr(deciding, "_ANSWERERS", {})
    monkeypatch.setattr(deciding, "_RESTS_ON", {})
    monkeypatch.setattr("core.runtime.what_she_learned.recall", lambda name: kept.get(name))
    monkeypatch.setattr(faculty_model, "get_faculty_registry", lambda: faculties)
    monkeypatch.setattr(procedure, "get_procedure_registry", lambda: methods)
    return SimpleNamespace(skills=engine.skills, kept=kept, faculties=faculties, methods=methods, engine=engine)


# ── what is there ────────────────────────────────────────────────────────────


def test_what_is_added_is_in_it_and_what_is_taken_away_is_not(hers):
    assert what_she_can_do() == {}
    hers.skills["tides"] = _skill("tides", takes=Tides, gives=TideTable)
    one = what_she_can_do()[f"{SKILL}:tides"]
    assert one.what_for == "What tides is for." and one.takes == {"harbour": "string", "day": "string"} and one.needs == ("harbour",)
    assert one.gives["table"] == "array of Tide" and one.reaches == "read_only" and one.usable is True and not one.unread
    del hers.skills["tides"]
    assert what_she_can_do() == {}


def test_what_cannot_be_used_now_says_why_and_can_be_again(hers):
    hers.skills["tides"] = _skill("tides", enabled=False)
    off = what_she_can_do()[f"{SKILL}:tides"]
    assert off.usable is False and off.why_not == ("it is turned off",)
    hers.skills["tides"] = _skill("tides", requirements=SkillRequirements(packages=["a_package_that_is_not_there"]),
                                  dependency_ready=False, dependency_errors=["no harbour"])
    lacks = what_she_can_do()[f"{SKILL}:tides"]
    assert lacks.usable is False and "no harbour" in lacks.why_not and any("a_package_that_is_not_there" in why for why in lacks.why_not)
    assert lacks.rests_on == ("package:a_package_that_is_not_there",)
    hers.skills["tides"] = _skill("tides")
    assert what_she_can_do()[f"{SKILL}:tides"].usable is True


def test_a_missing_readiness_owner_leaves_the_skill_unmeasured(hers):
    hers.skills["tides"] = _skill("tides", takes=Tides)
    del hers.engine.read_skill_availability
    one = what_she_can_do()[f"{SKILL}:tides"]
    assert one.usable is None and one.why_not == ("the readiness owner could not be read",)
    assert one.takes == {"harbour": "string", "day": "string"}


def test_reading_the_catalogue_does_not_load_skill_implementations(hers, monkeypatch):
    def unexpected_load(_meta):
        pytest.fail("a catalogue read tried to import a skill")

    monkeypatch.setattr(invoking, "_the_class", unexpected_load)
    hers.skills["tides"] = _skill("tides", schema_override=Tides.model_json_schema())
    hers.skills["unread"] = _skill("unread", module_path="another.module", class_name="DormantSkill")

    found = what_she_can_do()
    assert found[f"{SKILL}:tides"].needs == ("harbour",)
    assert found[f"{SKILL}:unread"].takes is None


def test_the_same_operation_contract_reaches_conversation_and_invocation(hers, monkeypatch):
    from core.cognition import what_fits
    from core.conversation.her_operational_self import _current_capability_evidence
    from core.skills.computer_use import ComputerUseParams

    meta = _skill("computer_use", takes=ComputerUseParams, effect_scope="foreground_desktop_control")
    hers.skills[meta.name] = meta
    cards = what_she_can_do()
    record = cards[f"{SKILL}:{meta.name}"]
    operation = ("action", "pursue_on_screen")
    assert "window pixels" in record.operations[operation]

    def fit(questions, purposes):
        return {next(iter(questions)): {key: 10.0 for key, purpose in purposes.items() if "window pixels" in purpose}}

    monkeypatch.setattr(what_fits, "how_parts_fit", fit)
    description, = _current_capability_evidence("Can you interact using what you see?", cards)
    assert "action=pursue_on_screen" in description and record.operations[operation] in description
    def fail_fit(*_args):
        pytest.fail("an exact capability name should not need the encoder")

    monkeypatch.setattr(what_fits, "how_parts_fit", fail_fit)
    description, = _current_capability_evidence("How does computer_use.pursue_on_screen work?", cards)
    assert "action=pursue_on_screen" in description and record.operations[operation] in description

    unbound = invoking.Concern("Play from what you see", "a screen goal")
    assert invoking.available_ways(unbound)[0] == []

    grounded = invoking.Concern(
        "Play from what you see", "a screen goal",
        skill_arguments={meta.name: {"action": operation[1], "target": '{"goal":"Play from what you see"}'}},
    )
    ways, purposes = invoking.available_ways(grounded)
    assert [way.name for way in ways] == [meta.name]
    assert purposes[meta.name] == record.operations[operation]
    for ready, reason in ((False, "device control is unavailable"), (None, "registration changed")):
        hers.engine.read_skill_availability = lambda *_args: (ready, reason)
        record = what_she_can_do()[f"{SKILL}:{meta.name}"]
        assert record.usable is ready and reason in record.why_not
        ways, purposes = invoking.available_ways(grounded)
        assert not ways and purposes[meta.name] == record.operations[operation]


def test_reading_a_conditional_input_uses_the_validators_own_declaration(hers):
    from core.conversation.her_operational_self import _capability_details
    from core.skills.file_operation import FileOpInput

    meta = _skill("file_operation", takes=FileOpInput, module_path="core.skills.file_operation", class_name="FileOperationSkill")
    hers.skills[meta.name] = meta
    record = what_she_can_do()[f"{SKILL}:{meta.name}"]
    move = _capability_details(record, ("action", "move"))
    read = _capability_details(record, ("action", "read"))
    assert "This operation also requires destination." in move
    assert "This operation also requires destination." not in read
    assert "This operation has state_mutation effect scope." in move
    assert "This operation has read_only effect scope." in read
    assert "core.skills.file_operation.FileOperationSkill" in read
    assert invoking.bind_skill_arguments(meta, given={"action": "move", "path": "/tmp/input"}) is None
    assert invoking.bind_skill_arguments(meta, given={"action": "read", "path": "/tmp/input"}) is not None


@pytest.mark.asyncio
async def test_invocation_can_explain_a_lost_precondition_without_echoing_inputs(hers):
    from core.conversation.failure_context import bind_failure_ledger

    meta = _skill("tides", takes=Tides)
    hers.skills[meta.name] = meta
    inputs = {"harbour": "private harbour"}
    concern = invoking.Concern("Read a tide table", "an observation", skill_arguments={meta.name: inputs})
    (way,), _ = invoking.available_ways(concern)
    with bind_failure_ledger() as failures:
        inputs["harbour"] = ["private harbour"]
        assert await way.invoke(concern) is None
        (record,) = failures.records
        assert record.capability == meta.name and "harbour (string_type)" in record.detail
        assert "private harbour" not in record.as_facts()
    with bind_failure_ledger() as failures:
        hers.engine.read_skill_availability = lambda *_: (False, "the receiver disconnected")
        assert await way.invoke(concern) is None
        (record,) = failures.records
        assert record.cause == "unavailable" and record.detail == "the receiver disconnected"


@pytest.mark.asyncio
async def test_conversation_resolves_a_qualified_operation_without_semantic_relevance(hers, monkeypatch):
    from core.cognition import what_fits
    from core.conversation import chat_preflight, her_operational_self
    from core.skills.computer_use import ComputerUseParams

    hers.skills["computer_use"] = _skill("computer_use", takes=ComputerUseParams)
    monkeypatch.setattr(her_operational_self, "what_of_herself_bears", lambda *_: set())
    monkeypatch.setattr(what_fits, "how_parts_fit", lambda *_: {})
    monkeypatch.setattr(chat_preflight, "_reference_corpus_summary", lambda *_: [])
    # What is read is asked here, and not how soon: a busy machine runs past what a turn can wait.
    monkeypatch.setattr(her_operational_self, "_SELF_EVIDENCE_BUDGET_S", 60.0)

    supplied = await her_operational_self.inject_operational_self_context("How does computer_use.pursue_on_screen work?")
    assert "action=pursue_on_screen" in supplied and "window pixels" in supplied
    other = await her_operational_self.inject_operational_self_context("How does unrelated_machine do that?")
    assert other == ""


def test_one_thing_that_cannot_be_read_is_there_and_hides_nothing(hers, monkeypatch):
    class Broken(BaseModel):
        @classmethod
        def model_json_schema(cls, *_args, **_how):
            raise ValueError("no schema")

    hers.skills.update({"broken": _skill("broken", takes=Broken), "tides": _skill("tides", takes=Tides)})
    found = what_she_can_do()
    assert found[f"{SKILL}:broken"].takes is None and found[f"{SKILL}:broken"].unread == ("what it takes",)
    assert found[f"{SKILL}:tides"].needs == ("harbour",)
    monkeypatch.setattr(can, "_ways", lambda *_args: 1 / 0 if False else (_ for _ in ()).throw(RuntimeError("no ways")))
    assert f"{SKILL}:tides" in what_she_can_do()


# ── how it has done ──────────────────────────────────────────────────────────


def test_what_was_never_tried_has_no_chance_to_give_which_is_not_nought(hers):
    hers.skills["tides"] = _skill("tides")
    one = what_she_can_do()[f"{SKILL}:tides"]
    assert one.how_it_does() == Done(0, 0) and one.how_it_does().chance is None and one.how_it_does().give_or_take is None
    assert one.took == () and one.did == {}


def test_how_it_did_is_told_by_the_sort_of_task_and_is_surer_the_more_there_is(hers):
    hers.skills["tides"] = _skill("tides")
    hers.kept[invoking.CAME_TO] = {"sailing": {"tides": [1, 0, 1]}, "cooking": {"tides": [0], "another": [1]}, "odd": "?"}
    hers.kept[invoking.KEPT] = {"tides": [2.5, [4.0, 1], [10.0, 0]]}
    one = what_she_can_do()[f"{SKILL}:tides"]
    assert one.how_it_does("sailing") == Done(2, 3, (1, 0, 1)) and one.how_it_does("cooking").chance == pytest.approx(1 / 3)
    assert one.how_it_does().good == 2 and one.how_it_does().of == 4 and one.how_it_does("gardening").chance is None
    assert one.took == ((2.5, True), (4.0, True), (10.0, False))
    few, many = Done(1, 2), Done(100, 200)
    assert few.chance == many.chance == pytest.approx(0.5) and many.give_or_take < few.give_or_take / 5


def test_how_long_is_told_as_it_was_before_the_map_was_made(hers):
    hers.kept[invoking.KEPT] = {"tides": [2.5, [4.0, 1], [10.0, 0]]}
    assert invoking._chance_in_time("tides", 5.0) == pytest.approx((invoking.done_by([(2.5, True), (4.0, True), (10.0, False)], 5.0) * 3 + 1) / 5)
    assert invoking._chance_in_time("another", 5.0) is None


# ── the other places ─────────────────────────────────────────────────────────


def test_her_ways_of_thinking_are_in_it_with_what_they_are_for(hers, monkeypatch):
    async def think(_concern):
        return None

    monkeypatch.setattr(invoking, "_WAYS", {"counting": invoking.AWay("counting", "to count", think),
                                            "a closer look": invoking.AWay("a closer look", "to look", think, frozenset({"a board"}))})
    found = what_she_can_do()
    assert found[f"{WAY}:counting"].only_for is None and found[f"{WAY}:a closer look"].only_for == ("a board",)
    assert found[f"{WAY}:counting"].usable is True
    assert found[f"{WAY}:a closer look"].usable is None


def test_an_exact_way_exposes_the_backend_and_its_registered_contract(hers):
    @invoking.a_way_she_can("checking tides", "check a tide table", exact_input=True,
                            available=lambda concern: "tides" in concern.problems,
                            input_form=Tides, backend="tide equations")
    async def think(_concern):
        return None

    one = what_she_can_do()[f"{WAY}:checking tides"]
    assert one.usable is None and one.exact_input and one.backend == "tide equations"
    assert one.needs == ("harbour",) and one.takes == {"harbour": "string", "day": "string"}


def test_what_is_heard_in_a_decision_is_in_it_with_how_it_was_borne_out(hers):
    deciding.answers("her memory", kinds=("which boat",), rests_on=("what happened",))(lambda _asked: None)
    deciding.answers("her eyes")(lambda _asked: None)
    hers.kept[deciding.KEPT] = {"which boat": {"faculties": {"her memory": [3, 4]}}}
    found = what_she_can_do()
    memory, eyes = found[f"{VIEW}:her memory"], found[f"{VIEW}:her eyes"]
    assert memory.only_for == ("which boat",) and memory.rests_on == ("what happened",) and memory.how_it_does("which boat") == Done(3, 4)
    assert eyes.only_for is None and eyes.did == {}


def test_a_faculty_that_cannot_be_measured_is_not_a_weak_one(hers):
    from core.metacognition.faculty_model import Faculty, ImprovementMetric

    def metric(name, probe):
        return ImprovementMetric(metric_id=name, unit="share", direction="higher_is_better", probe=probe, floor=0.0, target=1.0, ceiling=1.0)

    hers.faculties.declare(Faculty("memory", "to remember", "here", metrics=(metric("recalled", lambda: 0.0),), gates=("planning",)))
    hers.faculties.declare(Faculty("planning", "to plan", "here", metrics=(metric("plans", lambda: None),)))
    unasked = what_she_can_do()
    assert unasked[f"{FACULTY}:memory"].measured["recalled"].value is None
    assert unasked[f"{FACULTY}:memory"].measured["recalled"].why_not == "it was not asked for now"
    found = what_she_can_do(measure=True)
    memory, planning = found[f"{FACULTY}:memory"], found[f"{FACULTY}:planning"]
    assert memory.measured["recalled"].value == 0.0 and not memory.measured["recalled"].why_not
    assert planning.measured["plans"].value is None and planning.measured["plans"].why_not
    assert memory.limits == (f"{FACULTY}:planning",) and planning.rests_on == (f"{FACULTY}:memory",)
    assert memory.usable is None, "a measure says how well, and not whether"


def test_a_method_she_learned_is_in_it_with_when_it_holds(hers):
    from core.cognition.procedure import Backend, Effect, Precondition, ProceduralValue, Signature

    signature = Signature(preconditions=(Precondition("harbour", "string"), Precondition("storm", "flag", negated=True)),
                          effects=(Effect("table", "array of number"),))
    made = hers.methods.register("reads a tide", Backend.PLANNER, signature, value=ProceduralValue(uses=4, successes=3))
    one = what_she_can_do()[f"{METHOD}:{made.procedure_id}"]
    assert one.needs == ("harbour",) and "storm" in one.takes and one.gives == {"table": "array of number"}
    assert one.usable is None and one.how_it_does() == Done(3, 4)
    assert "supply the backend" in one.why_not[0]


# ── what feeds what ──────────────────────────────────────────────────────────


def test_what_gives_what_another_cannot_do_without_feeds_it(hers):
    from core.conversation.her_operational_self import _current_capability_evidence

    hers.skills.update({"tides": _skill("tides", takes=Tides, gives=TideTable), "boat": _skill("boat", takes=Boat)})
    found = what_she_can_do()
    assert found[f"{SKILL}:boat"].takes["crew"] == "integer"
    assert feeds(found) == {f"{SKILL}:tides": (f"{SKILL}:boat",)}
    card, connection = _current_capability_evidence("What does boat need?", found)
    assert "table (array of Tide)" in card
    assert connection.startswith("tides declares a result that could supply table (array of Tide) for boat.")
    del hers.skills["tides"]
    remaining = what_she_can_do()
    assert feeds(remaining) == {}
    assert _current_capability_evidence("What does boat need?", remaining) == [card]


def test_two_things_that_are_only_words_by_the_same_name_feed_nothing(hers):
    """A search of her library gave a ``message``, and a notification needs one."""
    class Says(BaseModel):
        message: str
        summary: str = ""
        each: list[str] = []
        how_many: int | float = 0

    class Needs(BaseModel):
        message: str
        summary: str
        each: list[str]
        how_many: int | float

    hers.skills.update({"says": _skill("says", gives=Says), "needs": _skill("needs", takes=Needs)})
    assert feeds(what_she_can_do()) == {}


def test_a_method_feeds_another_by_the_terms_both_are_learned_in(hers):
    from core.cognition.procedure import Backend, Effect, Precondition, Signature

    gives = hers.methods.register("reads a tide", Backend.PLANNER, Signature(effects=(Effect("table", "number"),)))
    needs = hers.methods.register("picks an hour", Backend.PLANNER, Signature(preconditions=(Precondition("table", "number"),)))
    hers.skills["plain"] = _skill("plain", takes=type("Plain", (BaseModel,), {"__annotations__": {"table": float}}))
    assert feeds(what_she_can_do()) == {f"{METHOD}:{gives.procedure_id}": (f"{METHOD}:{needs.procedure_id}",)}


def test_method_connections_follow_the_planners_value_and_absence_semantics(hers):
    from core.cognition.procedure import Backend, Effect, Precondition, Signature

    def register(name, *, needs=(), gives=()):
        method = hers.methods.register(name, Backend.PLANNER, Signature(preconditions=needs, effects=gives))
        return f"{METHOD}:{method.procedure_id}"

    wrong = register("writes a different value", gives=(Effect("count", "integer", value=2),))
    exact = register("writes the value", gives=(Effect("count", "integer", value=3),))
    observed = register("reads a value", gives=(Effect("count", "integer"),))
    cleared = register("clears the value", gives=(Effect("count", "integer", absent=True),))
    needs_three = register("needs three", needs=(Precondition("count", "number", equals=3),))
    needs_absence = register("awaits an empty slot", needs=(Precondition("count", "integer", negated=True),))
    graph = feeds(what_she_can_do())

    assert wrong not in graph
    assert graph[exact] == graph[observed] == (needs_three,)
    assert graph[cleared] == (needs_absence,)


def test_the_same_name_for_another_type_feeds_nothing_and_neither_does_one_that_says_nothing(hers):
    class Words(BaseModel):
        table: str

    class Anything(BaseModel):
        table: object = None

    class NeedsAnything(BaseModel):
        table: object

    class OneTide(BaseModel):
        table: Tide

    for gives, takes in ((Words, Boat), (OneTide, Boat), (Anything, NeedsAnything)):
        hers.skills.update({"gives": _skill("gives", gives=gives), "takes": _skill("takes", takes=takes)})
        assert feeds(what_she_can_do()) == {}


@pytest.mark.parametrize(("said", "kind"), [
    ({"type": "string"}, "string"), ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, "integer"),
    ({"anyOf": [{"type": "string"}, {"type": "integer"}]}, "integer or string"), ({"type": ["string", "null"]}, "string"),
    ({"type": "array", "items": {"$ref": "#/$defs/Boat"}}, "array of Boat"), ({"$ref": "#/$defs/Boat"}, "Boat"),
    ({"allOf": [{"$ref": "#/$defs/Boat"}]}, "Boat"), ({}, "any"), ({"anyOf": [{"type": "null"}]}, "any"),
])
def test_a_type_is_read_from_what_a_schema_says(said, kind):
    assert can._type(said) == kind


# ── her own ──────────────────────────────────────────────────────────────────


def test_every_skill_she_has_can_be_read(monkeypatch):
    """Her own catalogue, as it is found. Nothing is run."""
    from core.capability_engine import CapabilityEngine

    engine = CapabilityEngine()
    engine.reload_skills()
    monkeypatch.setattr(invoking, "_engine", lambda: engine)
    found = [one for one in what_she_can_do().values() if one.sort == SKILL]
    catalogued = {item["name"] for item in engine.iter_tool_catalog() if item["name"] in engine.skills}
    assert {one.name for one in found} == catalogued
    assert len(found) > 50
    assert not {one.name: one.unread for one in found if one.unread}
    assert all(one.what_for and one.usable is not None and (one.usable or one.why_not) for one in found)
    assert f"{SKILL}:notify_user" not in feeds({one.key: one for one in found}).get(f"{SKILL}:local_reference_search", ())


def test_self_knowledge_uses_the_registered_skill_owners_availability(hers, monkeypatch):
    from core.capability_engine import CapabilityEngine

    engine = CapabilityEngine.__new__(CapabilityEngine)
    engine.skills = {name: _skill(name) for name in ("tides", "weather", "pilot", "semaphore")}
    engine.active_skills = {"tides", "pilot", "semaphore"}
    engine._explicitly_deactivated_skills = {"weather"}
    engine.skill_states = {"pilot": "ERROR"}
    engine.skill_last_errors = {"pilot": "interface unavailable"}
    engine._skill_preflight_results = {"semaphore": {"ok": False, "error": "preflight missing an input"}}
    monkeypatch.setattr(invoking, "_engine", lambda: engine)

    current = what_she_can_do()

    assert current["skill:tides"].usable is True
    unready = {"weather": "inactive_by_policy", "pilot": "interface unavailable",
               "semaphore": "preflight missing an input"}
    for name, reason in unready.items():
        card = current["skill:" + name]
        assert card.usable is False and reason in card.why_not
        assert engine._catalog_item_for_skill(name, engine.skills[name])["availability_reason"] == reason

    obsolete = engine.skills["tides"]
    engine.skills["tides"] = _skill("tides")
    assert engine.read_skill_availability("tides", obsolete) == (None, "registration changed while reading it")


def test_property_reads_are_shared_by_self_knowledge_and_invocation(hers, monkeypatch):
    from typing import Annotated, Literal

    from core.cognition import what_fits
    from core.conversation.her_operational_self import _current_capability_evidence
    from core.runtime.argument_types import ArgumentType, OperationInput, OperationObservation

    class SpecimenInput(OperationInput):
        mode: Literal["measure", "archive"] = "measure"
        specimen: Annotated[
            str, ArgumentType.QUOTED_TEXT, OperationObservation("diameter", "measure"),
            OperationObservation("archive status", "archive"),
        ]

    target = SimpleNamespace(input_model=SpecimenInput, ACTION_EFFECT_SCOPES={
        "measure": "pure_compute", "archive": "state_mutation",
    })
    meta = _skill("inspect_specimen", takes=SpecimenInput, skill_class=target, effect_scope="state_mutation")
    hers.skills[meta.name] = meta

    record = what_she_can_do()[f"{SKILL}:{meta.name}"]
    measure = ("mode", "measure")
    assert record.operations == {measure: "Observes diameter."}
    assert record.operation_scopes[measure] == "pure_compute"

    def fit(questions, purposes):
        return {question: {key: 10.0 for key, purpose in purposes.items() if "diameter of specimen" in purpose}
                for question in questions}

    monkeypatch.setattr(what_fits, "how_parts_fit", fit)
    description, = _current_capability_evidence("Could you tell the diameter of a specimen?", {record.key: record})
    assert "mode=measure" in description and "diameter of a supplied specimen (string)" in description

    said = "What is the diameter of 'sample alpha'?"
    arguments, detail = invoking.bind_observed_read_arguments(meta, said)
    assert arguments == {"mode": "measure", "specimen": "sample alpha"} and detail == ""
    ways, _ = invoking.available_ways(invoking.Concern(said, "an observation", observed_request=said))
    assert len(ways) == 1 and ways[0].name == meta.name and ways[0].observed_inputs
    assert invoking.bind_observed_read_arguments(meta, "What is the archive status of 'sample alpha'?")[0] is None

    # A change to authority is reflected by both consumers of the registration.
    target.ACTION_EFFECT_SCOPES["measure"] = "state_mutation"
    assert not what_she_can_do()[record.key].operation_observations
    assert invoking.bind_observed_read_arguments(meta, said)[0] is None
