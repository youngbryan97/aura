"""A design can only be made within the program type established by Aura's runtime.

LIVE 28 November 2026 "a little app for keeping track of the books I am reading" was designed as a command-line tool, twice:
the kind was one field of the design her model wrote. Bryan, 5 December 2026: "F25 on any model decision".
"""
from __future__ import annotations

import asyncio

import pytest
from pydantic import ValidationError

from core.cognition import a_decision_asked_of_her_mind as mind
from core.making import maker, which_kind
from core.making.design import Asked, Design, Rule
from core.understanding.workbench import Work


@pytest.fixture
def nothing_kept(monkeypatch):
    monkeypatch.setattr(mind, "_kept", lambda: {})
    monkeypatch.setattr(mind, "_publish", lambda *_how: None)


def _read_as(monkeypatch, *kinds: str | None, kept: bool = False) -> None:
    """Her entailment reader, standing in, reads each of ``kinds`` as following from whatever was asked; None, not at all.
    Her records reader, standing in, reads things kept where ``kept``."""
    monkeypatch.setattr(which_kind, "follows", lambda _asked: None if kinds == (None,) else {k: k in kinds for k in which_kind.KINDS})
    monkeypatch.setattr(which_kind, "keeps_things", lambda _asked: kept)


def test_the_kind_that_alone_follows_is_her_minds_choice(nothing_kept, monkeypatch):
    _read_as(monkeypatch, "app")
    assert asyncio.run(which_kind.which_kind("a little app for my books")).chosen == "app"


def test_a_directly_named_artifact_type_wins_over_other_readings(nothing_kept, monkeypatch):
    _read_as(monkeypatch, "tool")
    assert asyncio.run(which_kind.which_kind("Build a game where I catch the moths.")).chosen == "game"
    assert not which_kind.requested_program_types("I wonder what a game like that would take.")
    assert not which_kind.requested_program_types('The phrase "Build a game." is an example.')
    assert asyncio.run(which_kind.which_kind("Build an app or a game.")).chosen is None


@pytest.mark.parametrize("asked, named", [
    ("Make me an app for my dinner party", {"app"}), ("Can you make me a website for my band?", {"site"}),
    ("I want you to make me a game about foxes", {"game"}), ("Make my sister an app for her plants", {"app"}),
    ("Make him a captain", set()), ("Make sure it is a good app", set()), ("Make me a list of apps", set()),
    ("Don't make me an app", set()), ("My friend made me an app", set()), ("He said to make him an app", set())])
def test_who_it_is_for_does_not_hide_what_is_to_be_made(asked, named):
    """22 December 2026: "Make me an app" named no kind and "Make an app" did, because the first has the form of "make me a captain"."""
    assert which_kind.requested_program_types(asked) == named
    assert which_kind.requested_program_types(asked, whole_request=True) == named


@pytest.mark.parametrize("kinds", [("app", "tool"), (), (None,)])
def test_where_more_than_one_follows_or_none_does_she_chooses_none(nothing_kept, monkeypatch, kinds):
    _read_as(monkeypatch, *kinds)
    heard = asyncio.run(which_kind.which_kind("a program that counts the words in a file"))
    assert heard.chosen is None, (kinds, heard.why)


def test_where_her_records_reader_reads_things_kept_she_says_it_is_an_app(nothing_kept, monkeypatch):
    """Measured 6 December 2026: "Could you make a little budget thing: what comes in, what goes out" follows to no kind,
    and her records reader reads what it keeps. That nothing follows says nothing against an app."""
    _read_as(monkeypatch, kept=True)
    assert asyncio.run(which_kind.which_kind("a little budget thing: what comes in and what goes out")).chosen == "app"
    _read_as(monkeypatch, "site", kept=True)
    heard = asyncio.run(which_kind.which_kind("a page for my classes with the times and the prices"))
    assert heard.chosen is None, "a site follows and her records reader speaks for an app: they stand level"
    _read_as(monkeypatch, kept=True)
    heard = asyncio.run(which_kind.which_kind("a little budget thing", options=("game", "site")))
    assert heard.chosen is None, "her records reader speaks for nothing but an app"


def test_a_kind_follows_where_the_readers_likeliest_reading_is_that_it_follows(monkeypatch):
    from core.epistemics import what_her_record_refutes as reader

    said = [s for kind in which_kind.WANTS for s in which_kind.WANTS[kind]]
    monkeypatch.setattr(reader, "entailment_logit_margins",
                        lambda _asked, sentences: [0.4 if s == which_kind.WANTS["site"][1] else -2.0 for s in sentences] if sentences == said else None)
    assert which_kind.follows("pages about my grandmother") == {"game": False, "app": False, "site": True, "tool": False}
    monkeypatch.setattr(reader, "entailment_logit_margins", lambda *_a: None)
    assert which_kind.follows("pages about my grandmother") is None


def test_nothing_that_answers_it_rests_on_her_model():
    with mind._LOCK:
        resting = [mind._RESTS_ON.get(key, frozenset()) for key in mind._ANSWERERS if key[1] is None or which_kind.WHICH_KIND in key[1]]
    assert resting and not any(mind.HER_MODEL in on for on in resting)


def test_a_design_of_the_kind_chosen_is_of_no_other():
    shape = which_kind.designed_as("app")
    assert shape.model_validate({"name": "Books", "kind": "app", "about": "Books read."}).kind == "app"
    with pytest.raises(ValidationError):
        shape.model_validate({"name": "Books", "kind": "tool", "about": "Books read."})
    with pytest.raises(ValueError, match="known program kind"):
        which_kind.designed_as("unknown")


def _designed(tmp_path, monkeypatch, writes: str, *, before: Design | None = None,
              request: str = "Could you make me a little app for keeping track of the books I am reading?",
              confirmed_kind: str | None = None):
    """Designed by a stand-in for her model that writes a design of kind ``writes`` wherever its shape lets it, and of the kind
    its shape holds it to where it does not; what it was told and the shapes it was asked in."""
    asked: list[tuple[str, type]] = []

    async def ask(prompt, shape, _room):
        asked.append((prompt, shape))
        if shape is Asked:
            return Asked(asks=["an app for my books"])
        if not (isinstance(shape, type) and issubclass(shape, Design)):
            return None
        held = shape.model_json_schema()["properties"]["kind"]
        allowed = held.get("enum") or ([held["const"]] if "const" in held else None)
        kind = writes if allowed is None or writes in allowed else allowed[0]
        return shape(name="Books", kind=kind, about="Books read.", rules=[Rule(says="books are kept")])

    async def nothing(self, *_a, **_k):
        return ""

    monkeypatch.setattr(maker._Maker, "_what_her_sources_say", nothing)
    made = maker._Maker(request, ask=ask, write=None,
                        work=Work("w", "books"), folder=tmp_path, browser=None)
    made.confirmed_kind = confirmed_kind
    return asyncio.run(made.designed(before)), asked, made.work


def test_her_model_designs_it_as_the_kind_her_mind_chose(nothing_kept, tmp_path, monkeypatch):
    _read_as(monkeypatch, "app")
    got, asked, _ = _designed(tmp_path, monkeypatch, writes="tool")
    told, shape = next((p, s) for p, s in asked if s is not Asked)
    assert got.kind == "app" and type(got) is Design
    assert "What kind of program it is, decided before it is designed: an app." in told
    assert shape is which_kind.designed_as("app")


def test_an_unresolved_program_type_waits_before_design(nothing_kept, tmp_path, monkeypatch):
    _read_as(monkeypatch, None)
    got, asked, work = _designed(tmp_path, monkeypatch, writes="tool", request="Help me keep track of my books.")
    assert got is None and asked == []
    assert any(row["what"] == "asks" and "command-line tool" in row["words"] for row in work.seen()["happened"])


def test_a_revision_keeps_its_existing_program_type(nothing_kept, tmp_path, monkeypatch):
    _read_as(monkeypatch, None)
    before = Design(name="Books", kind="app", about="Books read.")
    got, asked, _ = _designed(tmp_path, monkeypatch, writes="tool", before=before)
    assert got.kind == "app"
    assert which_kind.designed_as("app") in [shape for _, shape in asked]


def test_the_confirmed_program_type_resolves_an_earlier_choice(nothing_kept, tmp_path, monkeypatch):
    _read_as(monkeypatch, "tool")
    got, _, _ = _designed(tmp_path, monkeypatch, writes="tool", request="Build an app or a game.", confirmed_kind="app")
    assert got.kind == "app"


def test_the_kit_is_chosen_among_those_of_the_kind_her_mind_chose(nothing_kept, monkeypatch):
    from core.making import which_kit
    from core.making.kits import KITS

    seen: list[tuple[str, ...]] = []

    async def asked_of_her_mind(asked):
        seen.append(asked.options)
        return mind.Heard(asked, [], None, "")

    monkeypatch.setattr(which_kit, "ask_her_mind", asked_of_her_mind)
    design = Design(name="Books", kind="app", about="Books read.")
    asyncio.run(which_kit.which_kit("an app for my books", design, of="app"))
    asyncio.run(which_kit.which_kit("an app for my books", design))
    assert set(seen[0]) == {o for o in which_kit.OPTIONS if o == which_kit.BY_HAND or KITS[o].of == "app"}
    assert seen[1] == which_kit.OPTIONS
