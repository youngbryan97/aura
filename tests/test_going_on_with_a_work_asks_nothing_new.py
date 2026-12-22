"""A work is gone on with until its checks hold, and what is asked of the whole of a program is no rule of it.

LIVE 28 November 2026 "could you finish it, so that everything in it works" was put into two programs as a rule in its own
words, and the check written for it failed in both: there is no one thing it asks that every other check holding is not.
Bryan, that evening: "14 of 14 need to pass every check".
"""
from __future__ import annotations

import asyncio

from core.making import maker
from core.making.design import Adds, Design, Rule
from core.making.trying import Result, Trial
from core.understanding.workbench import Work

WHOLE = "could you finish it, so that everything in it works"
SORTED = "the shopping list is sorted alphabetically"


def _design(*rules: Rule) -> Design:
    return Design(name="Supper Week", kind="app", about="Plan a week of suppers.", rules=list(rules), state={"dishes": []})


class _Reads:
    """Her model, as far as these asks go: what each thing asked adds, and every ask it was given."""

    def __init__(self, adds):
        self.adds, self.asked = adds, []

    async def ask(self, prompt, schema, most, **_how):
        self.asked.append(prompt)
        return Adds(adds=self.adds) if schema is Adds else None


def _maker(tmp_path, reads) -> maker._Maker:
    return maker._Maker("x", ask=reads.ask, write=None, work=Work("w", "x"), folder=tmp_path, browser=None)


def test_what_is_asked_of_the_whole_is_no_rule_and_what_asks_more_is(tmp_path):
    reads = _Reads([False, True])
    made = _maker(tmp_path, reads)
    design = _design(Rule(says="Dishes can be added", of="add dishes"))
    kept = asyncio.run(made._what_adds(["add dishes", WHOLE, SORTED], design))
    assert kept == ["add dishes", SORTED]
    (asked,) = reads.asked
    assert f"1. {WHOLE}" in asked and f"2. {SORTED}" in asked and "- Dishes can be added" in asked
    said = [row["words"] for row in made.work.seen()["happened"] if row.get("what") == "says"]
    assert WHOLE in said[-1]


def test_what_was_not_read_stays_as_it_was_asked(tmp_path):
    made = _maker(tmp_path, _Reads([]))
    assert asyncio.run(made._what_adds([WHOLE, SORTED], _design())) == [WHOLE, SORTED]
    assert asyncio.run(_maker(tmp_path, _Reads([True]))._what_adds(["add dishes"], _design(Rule(says="x", of="add dishes")))) == ["add dishes"]


def test_a_rule_of_the_whole_a_program_was_given_before_is_let_go_with_its_test(tmp_path, monkeypatch):
    made = _maker(tmp_path, _Reads([False]))
    made.design = _design(Rule(says="Dishes can be added", of="add dishes"), Rule(says=WHOLE, of=WHOLE))
    made.parts = maker.Parts(functions={"initial": "initial() { return { dishes: [] }; }"},
                             tests=f'test("Dishes can be added", t => {{ t.expect(true); }});\n\ntest("{WHOLE}", t => {{ t.expect(false); }});')
    monkeypatch.setattr(made, "page", lambda: "<p>it runs</p>")

    async def tried(parts=None, what="", *, quiet=False):
        return Trial(generic=[Result("it begins", True)], rules=[Result("Dishes can be added", True)])

    monkeypatch.setattr(made, "tried", tried)
    asyncio.run(made.asks_of_the_whole_let_go())
    assert [rule.says for rule in made.design.rules] == ["Dishes can be added"]
    assert WHOLE not in made.parts.tests and 'test("Dishes can be added"' in made.parts.tests
    assert not made.trial.failing()


def test_a_work_is_gone_on_with_and_nothing_is_added_to_what_was_asked(monkeypatch):
    from core.understanding import carrying_out
    from core.understanding.requests_of_her import Request
    from interface.routes import chat_carrying_out

    request = Request(id="r1", conversation="c", said="a supper planner", effect="program", added=["more"], user_held=False)

    class _Ledger:
        def get(self, work_id):
            return request if work_id == "r1" else None

    begun = []
    monkeypatch.setattr(chat_carrying_out, "get_requests_of_her", lambda: _Ledger())
    monkeypatch.setattr(carrying_out, "is_under_way", lambda request: False)
    monkeypatch.setattr(carrying_out, "begin", lambda request, **how: begun.append(request) or True)
    assert asyncio.run(chat_carrying_out.gone_on_with("r1")) == "taken up again"
    assert begun[0].added == ["more"], "nothing new is asked of it"
    assert asyncio.run(chat_carrying_out.gone_on_with("nobody")) == "no such request"
