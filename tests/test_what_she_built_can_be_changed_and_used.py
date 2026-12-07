"""What she built can be changed as asked and used for what it is for, and the request says which build.

LIVE-like 2026-10-05: "add a dark theme to the word processor you built" ran
under the ceiling that writes nothing and reached no capability; and a build
proved by being used ("then prove it works by writing a letter in it and
exporting it to my Desktop") had nowhere to keep what it exported.
"""
from __future__ import annotations

import json

from core.capabilities.where_downloads_go import _free_name
from core.phases.response_contract import requested_effect_ceiling
from core.rebuilding.rebuilding_a_program import the_build_meant
from core.skills.using_a_program import the_folder_named_in, what_to_do_with_it


def test_the_task_is_read_from_the_request():
    assert what_to_do_with_it("Rebuild Word, then prove it works by writing a letter in it and exporting it to my Desktop.") == (
        "writing a letter in it and exporting it to my Desktop"
    )
    assert what_to_do_with_it("Use the word processor you built to write a story.") == "write a story"
    assert what_to_do_with_it("Build me a habit tracker.") == ""


def test_the_folder_a_person_names_is_where_the_file_goes(tmp_path):
    assert the_folder_named_in("export it to my Desktop") == __import__("pathlib").Path.home() / "Desktop"
    assert the_folder_named_in(f"save it in {tmp_path}") == tmp_path
    assert the_folder_named_in("export it") is None
    (tmp_path / "letter.docx").write_text("x")
    assert _free_name(tmp_path / "letter.docx").name == "letter (2).docx"


def test_the_build_meant_needs_a_unique_name_or_a_managed_path(tmp_path):
    root = tmp_path / "builds"
    for name, title in (("inkwell", "Inkwell"), ("tally-board", "Tally Board"), ("tally", "Tally")):
        folder = root / name
        folder.mkdir(parents=True)
        (folder / "program.json").write_text(json.dumps({"title": title, "parts": []}))
    other = tmp_path / "elsewhere" / "inkwell"
    other.mkdir(parents=True)
    (other / "program.json").write_text(json.dumps({"title": "Inkwell"}))

    assert the_build_meant("add a dark theme to inkwell", [root]).name == "inkwell"
    assert the_build_meant("add a dark theme to Tally Board", [root]).name == "tally-board"
    assert the_build_meant("add a dark theme to the app you built", [root]) is None
    assert the_build_meant("change Inkwell and Tally", [root]) is None
    assert the_build_meant(f"change {root / 'inkwell'}", [root]).name == "inkwell"
    assert the_build_meant(f"change {root / 'inkwell'} and Tally", [root]) is None
    assert the_build_meant(f"change {other}", [root]) is None
    assert the_build_meant("change Inkwell", [root, other.parent]) is None
    (root / "borrowed").symlink_to(other, target_is_directory=True)
    assert the_build_meant(f"change {root / 'borrowed'}", [root]) is None


def test_change_skill_uses_the_observed_turn_to_bind_the_target(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from core.conversation.session_scope import user_question_var
    from core.runtime.what_this_turn_asks import Asked, hold, in_request_reading
    from core.skills import changing_a_program

    for name in ("Inkwell", "Tally"):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "program.json").write_text(json.dumps({"title": name, "parts": []}))
    called = []

    async def change(folder, asked, *_args, **_kwargs):
        called.append((folder, asked))
        return SimpleNamespace(outcomes=[], why_not="", summary=lambda: "")

    monkeypatch.setattr(changing_a_program, "where_builds_are", lambda: [tmp_path])
    monkeypatch.setattr("core.rebuilding.changing_what_was_built.change_it", change)
    skill = changing_a_program.ChangeAProgramSkill()
    request = "Add a dark theme to Inkwell"
    supplied = {"path": "Inkwell", "change": request}
    assert asyncio.run(skill.execute(supplied))["error"] == "project_identity_unresolved"
    token = user_question_var.set(request)
    try:
        with in_request_reading():
            hold(Asked(said=request, effect="talk", decision="talk"))
            assert asyncio.run(skill.execute(supplied))["error"] == "project_identity_unresolved"
            hold(Asked(said=request, effect="program_changed", decision="act"))
            asyncio.run(skill.execute({"path": "Tally", "change": "Change Tally instead"}))
    finally:
        user_question_var.reset(token)
    assert called == [(tmp_path.resolve() / "Inkwell", request)]


def test_asking_for_her_build_to_change_is_asking_for_an_effect():
    assert requested_effect_ceiling("Add a dark theme to the word processor you built.")[0] == "read_write_artifacts"
    assert requested_effect_ceiling("The app you made needs to save as PDF.")[0] == "read_write_artifacts"
    assert requested_effect_ceiling("what did you build yesterday?")[0] != "read_write_artifacts"


def test_using_what_she_built_keeps_its_export_where_the_person_said(tmp_path, monkeypatch):
    """LIVE 2026-10-05 the use of a finished build failed on an import before anything was done."""
    import asyncio
    from pathlib import Path

    from core.capabilities import where_downloads_go
    from core.container import ServiceContainer
    from core.skills.using_a_program import use_what_she_built

    desktop = tmp_path / "Desktop"

    class _Download:
        suggested_filename = "Letter.docx"

        async def save_as(self, path):
            await asyncio.to_thread(Path(path).write_bytes, b"PK\x03\x04 a letter")

    class _Engine:
        async def execute(self, skill, params, context=None):
            assert skill == "sovereign_browser" and params["url"].startswith("file://")
            await where_downloads_go._keep(_Download())
            return {"ok": True}

    monkeypatch.setattr("core.skills.using_a_program.the_folder_named_in", lambda asked: desktop)
    ServiceContainer.register_instance("capability_engine", _Engine())
    try:
        page = tmp_path / "index.html"
        page.write_text("<html></html>")
        used = asyncio.run(use_what_she_built(page, "write a letter and export it", "export it to my Desktop"))
    finally:
        ServiceContainer.register_instance("capability_engine", None)
    assert used["files"] == [str(desktop / "Letter.docx")] and (desktop / "Letter.docx").exists()


def test_the_request_is_read_once_however_many_times_the_call_carries_it():
    from core.conversation.session_scope import the_request_in

    asked = "rebuild Word, then export a letter"
    assert the_request_in({"objective": asked, "message": asked, "user_message": asked}) == asked
    assert the_request_in({"objective": "rebuild Word", "message": asked}) == asked
    assert the_request_in({"objective": "fix pong", "goal": "and win"}) == "fix pong and win"
