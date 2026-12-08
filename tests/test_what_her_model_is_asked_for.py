"""Every place her code asks her model for something is found, with what its answer is used for, and no new one decides
anything (tools/what_her_model_is_asked_for.py).

Bryan, 30 November 2026: "lets really aim to remove all the places the model is relied on like this and connect things
the way they should be. real systems engineering. not model calls."
"""
from __future__ import annotations

import textwrap
from pathlib import Path

import pytest

import tools.what_her_model_is_asked_for as census
from tools.what_her_model_is_asked_for import (
    asks_in,
    baseline,
    deciding,
    reached_from,
    what_is_wrong,
)

pytestmark = pytest.mark.unit


def _uses(body: str, before: str = "") -> tuple[str, ...]:
    source = before + "async def asks(self, brain, text):\n" + textwrap.indent(textwrap.dedent(body), "    ")
    (one,) = asks_in(source, "core/made_up.py")
    return one.uses


@pytest.mark.parametrize("body", [
    "said = await brain.think(text)\nif 'YES' in said.content.upper():\n    self.go()\n",
    "said = await brain.think(text)\nlow = str(said).strip().lower()\nreturn 'accepted' in low\n",
    "said = await brain.think(text)\nreturn not said.content.startswith('no')\n",
    "words = (await brain.think(text)).content.split()\nreturn [one for one in self.options if one in words]\n",
    "while (await brain.think(text)).content != 'done':\n    self.step()\n",
    "said = await brain.think(text)\nself.next = 'left' if said == 'left' else 'right'\n",
    "said = await brain.think(text)\nmatch said:\n    case 'left':\n        self.go()\n",
])
def test_an_answer_something_is_done_by_chooses(body: str) -> None:
    assert census.CHOOSES in _uses(body)


@pytest.mark.parametrize("body", [
    "said = await brain.think(text)\nif not said:\n    return ''\nreturn said\n",
    "said = await brain.think(text)\nif said is None or not isinstance(said, dict):\n    return ''\nself.say(said)\n",
    "said = await brain.think(text)\nif hasattr(said, 'content') and said.content:\n    self.say(said.content)\n",
    "said = await brain.think(text)\nif not said.get('ok'):\n    return said.get('error')\nself.keep(said['text'])\n",
    "said = await brain.think(text)\nself.say(said.strip()[:200])\n",
    "await brain.think(text)\n",
])
def test_whether_there_was_an_answer_is_no_choice_of_its_own_and_one_passed_on_is_words(body: str) -> None:
    assert _uses(body) == (census.WORDS,)


def test_a_number_in_it_scores_and_one_read_as_data_fills() -> None:
    assert _uses("said = await brain.think(text)\nself.surprise = float(str(said).strip())\n") == (census.SCORES,)
    assert _uses("said = await brain.think(text)\nimport json\nself.run(**json.loads(said.content))\n") == (census.FILLS,)
    assert census.FILLS in _uses("import re\nsaid = await brain.think(text)\nself.run(re.findall('[a-z]+', said))\n")


def test_what_is_made_from_an_answer_is_followed_through_names_and_loops() -> None:
    assert census.CHOOSES in _uses("""
        came = await brain.think(text)
        lines = came.content.splitlines()
        for line in lines:
            first = line.split(':')[0]
            if first == 'go':
                self.go()
        """)


def test_a_yes_or_no_is_one_whatever_it_is_called_before_it_is_returned() -> None:
    """As a step's verdict was: ``passed = verdict.startswith("YES")``, and then ``return passed``."""
    read = "said = await brain.think(text)\nsays = said.strip().upper()\npassed = says.startswith('YES')\n"
    assert census.CHOOSES in _uses(read + "self.log(passed)\nreturn passed\n")
    assert census.CHOOSES in _uses(read + "return {'ok': True, 'passed': passed}\n")
    # One that is only noted, and one that says no more than that there was an answer, are not.
    assert _uses(read + "self.log(passed)\nreturn None\n") == (census.WORDS,)
    assert _uses("said = await brain.think(text)\nthere = said is not None\nreturn there\n") == (census.WORDS,)


def test_an_answer_is_followed_into_the_functions_of_its_file_that_it_is_given_to() -> None:
    """As a plan was: what her model wrote was given to a function that read it as data, and was down as words."""
    ask = "return self.read(1, words=(await brain.think(text)).content)\n"
    reads = "import json\ndef read(self, limit, words):\n    return json.loads(words)\n"
    assert census.FILLS in _uses(ask, reads)
    # Through one to the next, and round to where it began without end.
    assert census.SCORES in _uses("return first(await brain.think(text))\n",
                                  "def first(a):\n    return second(a)\ndef second(b):\n    first(b)\n    return float(b)\n")
    # By its place, with self not one of them, and only where it is the answer that is given.
    assert census.SCORES in _uses("return self.read(await brain.think(text))\n", "def read(self, a):\n    return float(a)\n")
    assert _uses("said = await brain.think(text)\nself.read(self.size)\nreturn said\n",
                 "def read(self, a):\n    return float(a)\n") == (census.WORDS,)
    # Which is called is not known where two have its name, or where it is something else's.
    assert _uses(ask, reads + "class Other:\n    def read(self, limit, words):\n        return words\n") == (census.WORDS,)
    assert _uses("return self.other.read(1, words=await brain.think(text))\n", reads) == (census.WORDS,)


def test_an_answer_returned_is_followed_back_to_what_called_for_it() -> None:
    """As a surprise was: a helper returned her model's words, and the function that called it read a number out of them
    (core/world_model/expectation_engine.py, until 7 December 2026)."""
    helper = "async def asks(self, brain, text):\n    said = await brain.think(text)\n    return str(said or '')\n"
    surprise = "async def surprise(self, text):\n    return float(await self.asks(None, text))\n"
    (ask,) = asks_in(helper + surprise, "core/made_up.py")
    assert ask.uses == (census.SCORES,) and ask.seen == ("scores at 5 in surprise, which called asks",)
    # Back through one that returns it too, and once only where one calls itself.
    passes_on = "async def passes_on(self, text):\n    return await self.asks(None, text)\n"
    tests = "async def tests(self, text):\n    if await passes_on(text) == 'go':\n        self.go()\n"
    again = "async def again(self, text):\n    await self.again(text)\n    return await self.asks(None, text)\n"
    assert asks_in(helper + passes_on + tests + again, "core/made_up.py")[0].uses == (census.CHOOSES,)
    # Not where nothing of it is returned, where two have its name, or where the call is something else's.
    keeps = "async def asks(self, brain, text):\n    self.kept = await brain.think(text)\n    return None\n"
    assert asks_in(keeps + surprise, "core/made_up.py")[0].uses == (census.WORDS,)
    two = helper + surprise + "class Other:\n    async def asks(self, brain, text):\n        return text\n"
    assert asks_in(two, "core/made_up.py")[0].uses == (census.WORDS,)
    elsewhere = "async def surprise(self, text):\n    return float(await self.other.asks(None, text))\n"
    assert asks_in(helper + elsewhere, "core/made_up.py")[0].uses == (census.WORDS,)


def test_what_an_answer_is_put_into_holds_it_and_what_that_belongs_to_does_not() -> None:
    """As her deep narrative was: kept as ``self._deep_narrative``, and every test of anything else on ``self`` after it was
    counted as a choice by her model, until 7 December 2026."""
    assert _uses("self.kept = await brain.think(text)\nif self.busy:\n    self.wait()\n") == (census.WORDS,)
    assert _uses("self.kept = await brain.think(text)\nif self.kept == 'go':\n    self.go()\n") == (census.CHOOSES,)
    assert _uses("self.kept = await brain.think(text)\nreturn float(self.kept.strip())\n") == (census.SCORES,)
    # A container a subscript puts it in holds it; the key it is put under does not.
    assert _uses("kept = {}\nkey = 'a'\nkept[key] = await brain.think(text)\nif key == 'a':\n    self.go()\n") == (census.WORDS,)
    assert _uses("kept = {}\nkept['a'] = await brain.think(text)\nif kept['a'] == 'go':\n    self.go()\n") == (census.CHOOSES,)
    # Whether what came back is to be awaited says nothing of what it says.
    assert _uses("import inspect\nsaid = brain.think(text)\nif inspect.isawaitable(said):\n    said = await said\nreturn said\n") == (census.WORDS,)


def test_one_ask_is_not_taken_for_another() -> None:
    source = textwrap.dedent("""
        async def asks(brain, text):
            first = await brain.think(text)
            second = await brain.think(text)
            if second == 'go':
                go()
            return first
        """)
    assert [one.uses for one in asks_in(source, "core/made_up.py")] == [(census.WORDS,), (census.CHOOSES,)]


def test_an_ask_belongs_to_the_function_that_makes_it() -> None:
    source = textwrap.dedent("""
        class Her:
            async def outer(self, brain):
                async def inner():
                    return await brain.think('x')
                return await inner()
        """)
    (one,) = asks_in(source, "core/made_up.py")
    assert one.function == "Her.outer.inner" and one.key == "core/made_up.py:Her.outer.inner"


@pytest.mark.parametrize(("imported", "call", "way"), [
    ("from core.rebuilding.her_model import ask_her_model\n", "ask_her_model(text, Form, 9)", "ask_her_model"),
    ("from core.rebuilding.her_model import ask_her_model as _ask\n", "_ask(text, Form, 9)", "ask_her_model"),
    ("from core.understanding.her_model_between_turns import ask\n", "ask(text, Form, 9)", "ask"),
    ("from core.cognition.what_things_are import asked_patiently\n", "asked_patiently(how, text, Form, 9)", "asked_patiently"),
    ("from core.rebuilding import her_model\n", "her_model.ask_her_model(text, Form, 9)", "ask_her_model"),
])
@pytest.mark.parametrize(("fields", "use"), [
    ("wants_to: bool", census.CHOOSES), ("which: Literal['a', 'b']", census.CHOOSES), ("worth: float | None", census.SCORES),
    ("names: list[str]", census.FILLS), ("says: str", census.WORDS)])
def test_a_form_says_what_its_answer_is_for_whatever_the_ask_is_called(imported, call, way, fields, use) -> None:
    form = f"class Form(BaseModel):\n    {fields} = None\n"
    source = imported + form + f"async def asks(text, how=None):\n    return await {call}\n"
    (one,) = asks_in(source, "core/made_up.py")
    assert one.way == way and one.uses == (use,)


@pytest.mark.parametrize("held", ["self.brain", "router", "self._llm_router", "cortex", "get_cognitive_engine()", "gate",
                                  "self.kernel.llm", "advisor"])
def test_her_model_is_known_by_the_names_it_goes_by(held: str) -> None:
    (one,) = asks_in(f"async def asks():\n    return await {held}.generate('x')\n", "core/made_up.py")
    assert one.way.endswith(".generate")


@pytest.mark.parametrize("call", ["Ed25519PrivateKey.generate()", "handle.write('x')", "ask('x')", "world.think()", "passwords.generate()"])
def test_something_else_of_the_same_name_is_not_her_model(call: str) -> None:
    assert asks_in(f"async def asks(handle, ask, world, passwords):\n    return {call}\n", "core/made_up.py") == []


def test_a_module_is_reached_from_where_she_starts_by_any_import_and_every_skill_is(tmp_path: Path) -> None:
    import ast

    made = {
        "aura_main.py": "def main():\n    from core.one import go\n",
        "core/__init__.py": "", "core/one.py": "from .two import there\n",
        "core/two.py": "def later():\n    import core.three\n",
        "core/three.py": "import importlib\nnext = importlib.import_module('core.four')\n",
        "core/four.py": "", "core/nobody.py": "", "core/skills/__init__.py": "", "core/skills/a_skill.py": "import core.five\n",
        "core/five.py": "",
    }
    sources = {}
    for name, text in made.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        sources[path] = ast.parse(text)
    reached = {path.relative_to(tmp_path).as_posix() for path in reached_from(sources, tmp_path)}
    assert {f"core/{name}.py" for name in ("one", "two", "three", "four", "five", "skills/a_skill")} <= reached
    assert "core/nobody.py" not in reached


def _fails(body: str) -> str:
    (one,) = asks_in("async def asks(brain, logger):\n" + textwrap.indent(textwrap.dedent(body), "    "), "core/made_up.py")
    return one.when_it_fails


@pytest.mark.parametrize(("body", "how"), [
    ("return await brain.think('x')\n", "raised"),
    ("try:\n    return await brain.think('x')\nexcept ValueError:\n    raise\n", "raised"),
    ("try:\n    return await brain.think('x')\nfinally:\n    logger.info('done')\n", "raised"),
    ("try:\n    return await brain.think('x')\nexcept ValueError:\n    return 0.5\n", "silent"),
    ("try:\n    return await brain.think('x')\nexcept ValueError as e:\n    logger.debug('%s', e)\n    return 0.5\n", "silent"),
    ("try:\n    return await brain.think('x')\nexcept ValueError as e:\n    logger.warning('%s', e)\n", "said"),
    ("try:\n    return await brain.think('x')\nexcept ValueError as e:\n    record_degradation('x', e)\n", "said"),
    ("try:\n    return await brain.think('x')\nexcept ValueError:\n    logger.error('x')\nexcept OSError:\n    return 0.5\n", "silent"),
    # Asked for in what catches another failure, it is that failure's and not its own.
    ("try:\n    go()\nexcept ValueError:\n    return await brain.think('x')\n", "raised"),
    # The innermost that goes on is the one it meets.
    ("try:\n    try:\n        return await brain.think('x')\n    except ValueError:\n        return 0.5\n"
     "except OSError:\n    logger.error('x')\n", "silent"),
])
def test_what_is_done_where_asking_fails_is_found(body: str, how: str) -> None:
    assert _fails(body) == how


DECIDING = "async def asks(brain):\n    said = await brain.think('x')\n    return 'yes' in said\n"


def test_a_new_one_that_decides_fails_and_fewer_do_not(monkeypatch) -> None:
    monkeypatch.setattr(census, "REVIEWED", {})
    asks = asks_in(DECIDING, "core/made_up.py")
    assert deciding(asks) == {"core/made_up.py:asks": 1}
    assert what_is_wrong(asks, {}) and what_is_wrong(asks + asks, {"core/made_up.py:asks": 1})
    assert what_is_wrong(asks, {"core/made_up.py:asks": 1}) == [] == what_is_wrong([], {"core/made_up.py:asks": 1})


def test_one_a_person_has_looked_at_is_not_counted_and_has_to_be_there(monkeypatch) -> None:
    monkeypatch.setattr(census, "REVIEWED", {"core/made_up.py:asks": ("it reads words", "tests/test_made_up.py")})
    asks = asks_in(DECIDING, "core/made_up.py")
    assert deciding(asks) == {} and what_is_wrong(asks, {}) == []
    assert "not asked there any more" in what_is_wrong([], {})[0]


def test_each_one_looked_at_says_why_and_names_a_test_that_is_there() -> None:
    for key, (why, test) in census.REVIEWED.items():
        assert why and (census.PROJECT_ROOT / test).is_file(), key


def test_nothing_of_hers_has_come_to_be_decided_by_her_model() -> None:
    asks = census.census()
    # Were it to find nothing, nothing would ever be wrong.
    assert len(asks) > 100 and any(one.reached for one in asks) and any(not one.reached for one in asks)
    assert baseline() and what_is_wrong(asks, baseline()) == []
