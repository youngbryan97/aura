"""What is seen of a program on its own page, how it is laid out and what using it as a person does shows, is kept with the
code it was seen of (core/making/maker.py ``_in_page``): told in her record, kept with the program, seen again where the code
changed after it was finished, and held to in whether it is finished. It is kept out of the trials mends are weighed by,
where a check one trial has and the next has not counts against the next. A game is used on its page as well, and not
measured as a page is laid out (core/rebuilding/how_finished_it_is.py ``measured``).

LIVE 6 December 2026 a plant keeper was used on its page at 03:21 and mended after it; what it would have been kept as had
not been used, and the in-app result was in no record of it.
"""
from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager

import pytest

from core.making import maker
from core.making.trying import Result, Trial, page_of
from core.understanding.workbench import Work
from tests.test_a_program_is_used_as_a_person_uses_it import _CLOCK
from tests.test_an_app_holds_at_its_edges_and_each_control_acts import _design
from tests.test_making_programs import _design as _a_game


def _made(tmp_path, monkeypatch, raised: str = "pressing “Add book” raises: x is not defined"):
    made = maker._Maker("books", ask=None, write=None, work=Work("w", "books"), folder=tmp_path, browser=None)
    made.design = _design()
    made.parts = maker.Parts(functions={"view": "view(s, ui) { return ui.text('1'); }"})
    made.trial = Trial(generic=[Result("it begins", True)], rules=[Result("books are kept", True)])
    used: list[str] = []

    async def unfinished(parts, *, html=None):
        used.append(parts.code())
        made._in_page[maker._sha(html)] = [Result(maker.LOOKS, True), Result(maker.IN_USE, not raised, raised)]
        return [raised] if raised else []

    async def no_mend(*_a, **_k):
        return None

    monkeypatch.setattr(made, "_unfinished", unfinished)
    monkeypatch.setattr(made, "_a_mend", no_mend)
    monkeypatch.setattr(made, "page", lambda: f"<p>{made.parts.code()}</p>")
    return made, used


def _tried(made, title: str) -> list[dict]:
    return [r for row in made.work.seen()["happened"] if row.get("what") == "tried" and row.get("title") == title for r in row["results"]]


def test_what_is_seen_on_its_page_is_told_and_kept_and_not_put_in_its_trial(tmp_path, monkeypatch):
    made, used = _made(tmp_path, monkeypatch)
    asyncio.run(made.finished())
    assert [r.name for r in made.trial.generic] == ["it begins"], "what mends are weighed by is as it was"
    assert maker.IN_USE not in made._known and maker.LOOKS not in made._known
    assert [r["name"] for r in _tried(made, "How finished it looks")] == ["pressing “Add book” raises: x is not defined"]
    asyncio.run(made.kept())
    kept = {r["name"]: r for r in json.loads((tmp_path / "program.json").read_text(encoding="utf-8"))["tried"]}
    assert kept[maker.IN_USE]["ok"] is False and "raises" in kept[maker.IN_USE]["why"] and kept[maker.LOOKS]["ok"] is True
    assert len(used) == 1


def test_what_it_ends_as_is_used_again_where_it_changed_after_it_was_finished(tmp_path, monkeypatch):
    made, used = _made(tmp_path, monkeypatch, raised="")
    asyncio.run(made.finished())
    assert [r.ok for r in asyncio.run(made.on_its_page(made.page()))] == [True, True] and len(used) == 1, "the same page is not used twice"
    made.parts.functions["view"] = "view(s, ui) { return ui.text('2'); }"
    asyncio.run(made.on_its_page(made.page()))
    assert len(used) == 2 and used[-1] == made.parts.code()
    assert [r["name"] for r in _tried(made, "How finished it looks, as it ends")] == [maker.LOOKS, maker.IN_USE]


def test_a_page_that_cannot_be_opened_to_be_used_is_told_and_its_check_left_open(tmp_path, monkeypatch):
    made, _used = _made(tmp_path, monkeypatch)

    async def fails(parts, *, html=None):
        raise RuntimeError("the browser went away")

    monkeypatch.setattr(made, "_unfinished", fails)
    assert [(r.name, r.ok) for r in asyncio.run(made.on_its_page(made.page()))] == [("it was checked on its final page", False)]
    said = [row.get("why", "") for row in made.work.seen()["happened"] if row.get("what") == "trouble"]
    assert any("could not be used on its page" in s and "RuntimeError" in s for s in said), said


async def test_a_game_is_used_on_its_page_and_not_measured_as_a_page_is_laid_out(tmp_path):
    from core.rebuilding.how_finished_it_is import what_is_unfinished

    path = tmp_path / "game.html"
    path.write_text(page_of(_a_game(), _CLOCK), encoding="utf-8")
    seen = await what_is_unfinished(path, used_for=10, measured=False)
    assert seen.used and not seen.in_use, (seen.used, seen.in_use)
    assert seen.found == [] and seen.dead == [], "nothing of how a page is laid out is measured"

@pytest.mark.parametrize("found", [[], ["The page showed an error while pressing Add."]])
async def test_unfinished_interaction_coverage_does_not_turn_into_a_pass(tmp_path, monkeypatch, found):
    from core.rebuilding.how_finished_it_is import Unfinished

    made = maker._Maker("books", ask=None, write=None, work=Work("w", "books"), folder=tmp_path, browser=None)
    made.design = _design()
    made.parts = maker.Parts(functions={"view": "view(s, ui) { return ui.text('1'); }"})
    seen = Unfinished(used=["Typed into four fields."], in_use=found,
                      unchecked_use=["The interaction check reached its time limit."])

    async def measure(*args, **kwargs):
        return seen

    @asynccontextmanager
    async def no_webkit(wrap):
        yield None

    monkeypatch.setattr("core.rebuilding.how_finished_it_is.what_is_unfinished", measure)
    monkeypatch.setattr("core.rebuilding.used_as_a_person_uses_it.a_webkit", no_webkit)
    results = await made.on_its_page("<p>Books</p>")
    interaction = next(result for result in results if result.name == maker.IN_USE)
    assert interaction.verdict is (False if found else None)
    assert "time limit" in interaction.why
