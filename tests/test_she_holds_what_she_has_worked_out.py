"""What she has worked out toward a goal is kept by code from her calls and handed whole to every pass of it.

Measured 28 November 2026 on her kept goals: a pass read her earlier calls only as far as one window held, so "Find
something productive" saw 12 of its 2,294 calls and read a file and line she had read before 395 times. Aura, that day:
"whether I can hold a multi-file architecture in working memory across twenty turns without dropping threads or
re-deriving things I settled an hour ago".
"""
from __future__ import annotations

import asyncio
import json

from core.agency import her_goal_at_work as work
from core.agency.what_she_has_worked_out import as_text, worked_out
from tests.test_her_goal_is_worked_by_her import GOAL, her_source  # noqa: F401 - her_source is a fixture


def _read(path, first, last, of, at=0.0):
    text = "\n".join(f"{n}: line {n}" for n in range(first, last + 1))
    return {"tool": "read_source", "args": {"path": path, "from_line": first}, "at": at,
            "result": json.dumps({"ok": True, "path": path, "lines": of, "text": text})}


STEPS = [
    _read("core/a.py", 1, 20, 40),
    _read("core/a.py", 15, 40, 40),
    {"tool": "read_source", "args": {"path": "core/b.py"}, "result": json.dumps(
        {"error": "Executive veto: denied_by_default", "ok": False, "status": "blocked_by_executive"})},
    {"tool": "find_in_source", "args": {"pattern": "evict", "where": "core"}, "result": json.dumps({"ok": True, "matches": 2})},
    {"tool": "find_in_source", "args": {"pattern": "evict", "where": "core"}, "result": json.dumps({"ok": True, "matches": 3})},
    {"tool": "edit_draft", "args": {"path": "core/a.py", "old_text": "a", "new_text": "b"}, "result": json.dumps({"ok": True})},
    {"tool": "edit_draft", "args": {"path": "core/c.py", "old_text": "x", "new_text": "y"},
     "result": json.dumps({"ok": False, "error": "the text to change is not in core/c.py"})},
    {"tool": "check_draft", "args": {}, "result": json.dumps({"ok": True, "summary": "2 passed in 0.1s"})},
]
SAID = [{"words": "The gap is in   put, which never evicts.", "at": 1.0}]
SOURCE = '''def put(key):
    return key


def get(key):
    return key


class Store:
    def keep(self):
        return 1

    def drop(self):
        return 0
'''


def test_what_her_calls_came_to_is_kept_and_a_refused_call_found_nothing():
    found = worked_out(STEPS, SAID)
    assert [(f.path, f.lines, f.read, f.reads, f.changed) for f in found.files] == [
        ("core/c.py", 0, [], 0, 1), ("core/a.py", 40, [(1, 20), (15, 40)], 2, 1)]
    assert found.searched == [{"pattern": "evict", "where": "core", "times": 2, "matches": 3}]
    assert found.changed == [{"path": "core/a.py", "ok": True, "why": ""},
                             {"path": "core/c.py", "ok": False, "why": "the text to change is not in core/c.py"}]
    assert found.checked == "2 passed in 0.1s"
    assert found.concluded == ["The gap is in put, which never evicts."]


def test_it_reads_as_the_lines_she_read_and_the_layout_of_what_she_saw(tmp_path):
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "a.py").write_text(SOURCE)
    text = as_text(worked_out([_read("core/a.py", 1, 2, 14), _read("core/a.py", 9, 11, 14)], SAID), 4000, tmp_path)
    assert text.splitlines() == [
        "Files she has read or changed, the latest first:",
        "- core/a.py, 14 lines: read 1-2, 9-11 (2 reads). def put 1-2; class Store 9-14: keep 10",
        "What she said at the end of a pass, the latest first:",
        "- The gap is in put, which never evicts.",
    ], "what she has not read of it is not laid out for her"
    whole = as_text(worked_out(STEPS, SAID), 4000, tmp_path)
    assert "- 'evict' in core: 3 lines (2 times)" in whole
    assert "- core/c.py: not made: the text to change is not in core/c.py" in whole
    assert "Her last check:\n- 2 passed in 0.1s" in whole


def test_what_does_not_fit_its_room_is_counted():
    many = [_read(f"core/m{n}.py", 1, 5, 5, at=n) for n in range(40)]
    text = as_text(worked_out(many), 400)
    assert len(text) <= 400 + len("- and 40 more\n")
    assert text.splitlines()[1].startswith("- core/m39.py"), "the latest first"
    assert text.splitlines()[-1].startswith("- and ") and text.splitlines()[-1].endswith(" more")


class _HerPasses:
    """Her passes' calls through her real tools, kept as her tool loop keeps them, and what each pass was handed."""

    def __init__(self, passes):
        self.passes, self.handed = list(passes), []

    async def think_and_act(self, objective, *, conversation, prior_turns, context, **_how):
        from core.skills import her_draft

        self.handed.append((json.loads(conversation[2]["content"]), list(prior_turns)))
        made = []
        for number, (name, args) in enumerate(self.passes.pop(0) if self.passes else []):
            skill = next(skill for skill in her_draft.HER_TOOLS if skill.name == name)()
            made.append({"id": f"c{len(self.handed)}_{number}", "tool": name, "args": args,
                         "result": json.dumps(await skill.execute(args, context), default=str)})
        return {"content": "It counts nothing yet." if made else "", "turns": len(made), "tool_calls": made}


def test_each_pass_is_handed_what_she_worked_out_before_it_and_reads_no_more_than_before(her_source, monkeypatch):  # noqa: F811
    her = _HerPasses([[("read_source", {"path": "core/notes.py"})], [("find_in_source", {"pattern": "note_count"})]])
    rooms = []
    turns_from = work.turns_from
    monkeypatch.setattr(work, "turns_from", lambda steps, room, said=None: rooms.append(room) or turns_from(steps, room, said))
    asyncio.run(work.work_a_while(GOAL, router=her))
    asyncio.run(work.work_a_while(GOAL, router=her))
    first, second = her.handed
    assert "what_she_has_worked_out" not in first[0], "nothing worked out yet"
    worked = second[0]["what_she_has_worked_out"]
    assert "- core/notes.py, 2 lines: read 1-2. def note_count 1-2" in worked
    assert "- It counts nothing yet." in worked
    room = work._what_she_reads_of_before()
    assert rooms == [room, room - len(worked)], "her latest calls have what is left of the room she reads of before"
    record = work.load(work.slug_of(GOAL))
    assert work.what_she_set_out_to_do(record)["what_she_has_worked_out"].startswith("Files she has read or changed")
