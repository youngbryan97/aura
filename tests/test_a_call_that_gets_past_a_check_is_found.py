"""Whether any call gets past a check is found by running what could make one (F15). Each function here is made up."""
from __future__ import annotations

import os
import subprocess
import sys
import textwrap

import pytest

from core.self_modification.what_a_refusal_rests_on import what_it_rests_on
from core.self_modification.what_gets_past_a_check import (
    pytest_invocation,
    what_got_past,
)

pytestmark = pytest.mark.unit

CHECKS = {
    "if": """
        def f(x):
            if not x:
                raise ValueError("no")  # HERE
            return 1
        """,
    "on one line": """
        def f(x):
            if not x: raise ValueError("no")  # HERE
            return 1
        """,
    "over more lines": """
        def f(x):
            if (
                x is None
                or not x
            ):
                raise ValueError(
                    "no"  # HERE
                )
            return 1
        """,
    "what would have left": """
        def f(x):
            for one in x or ():
                if one:
                    return 1
            raise ValueError("no")  # HERE
        """,
    "a method": """
        class A:
            def f(self, x):
                if not x:
                    raise ValueError("no")  # HERE
                return 1
        f = A().f
        """,
    "its own error caught again": """
        def f(x):
            try:
                if not x:
                    raise ValueError("no")  # HERE
            except ValueError:
                return 2
            return 1
        """,
}
PAST = "def test_one():\n    f([1])\n"
REFUSED = "def test_one():\n    try:\n        f([])\n    except ValueError:\n        pass\n"


def _run(tmp_path, check, tests, *, more=(), qualname="f", line=None):
    source = textwrap.dedent(check)
    (tmp_path / "planted_checks.py").write_text(source)
    (tmp_path / "test_planted.py").write_text("from planted_checks import *\nfrom planted_checks import f\n\n\n" + tests)
    made = line or next(n for n, text in enumerate(source.splitlines(), 1) if "# HERE" in text)
    rests = what_it_rests_on(source, qualname, made, "ValueError")
    plugin, env = pytest_invocation(file=tmp_path / "planted_checks.py", qualname=qualname, checked_at=rests.checked_at, made_at=rests.made_at)
    done = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--rootdir", str(tmp_path),
                           "-c", os.devnull, *plugin, *more, "test_planted.py"],
                          cwd=tmp_path, env={**os.environ, **env, "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1"}, capture_output=True, text=True, timeout=60)
    return what_got_past(done.stdout), done.stdout


@pytest.mark.parametrize("named", CHECKS, ids=lambda name: name.replace(" ", "-"))
def test_one_that_gets_past_is_found_with_the_test_it_was_in(tmp_path, named):
    qualname = "A.f" if named == "a method" else "f"
    assert _run(tmp_path, CHECKS[named], PAST, qualname=qualname)[0] == "test_planted.py::test_one"
    assert _run(tmp_path, CHECKS[named], REFUSED, qualname=qualname)[0] == "", "what is refused has not got past"


def test_one_that_never_reached_the_check_or_did_not_come_back_has_not_got_past(tmp_path):
    check = """
        def f(x):
            if x == "early":
                return 0
            if not x:
                raise ValueError("no")  # HERE
            return x[0]
        def g(x):
            return f(x)
        """
    assert _run(tmp_path, check, "def test_one():\n    f('early')\n")[0] == ""
    assert _run(tmp_path, check, "def test_one():\n    try:\n        f({1: 1})\n    except KeyError:\n        pass\n")[0] == ""
    assert _run(tmp_path, check, "def test_one():\n    g([1])\n")[0] == "test_planted.py::test_one", "it was reached through another"
    both = "def test_one():\n    for x in ([], {1: 1}, 'early'):\n        try:\n            f(x)\n        except Exception:\n            pass\n"
    assert _run(tmp_path, check, both)[0] == "", "one call is not taken for another that was given its place"


def test_only_the_function_itself_is_watched(tmp_path):
    check = textwrap.dedent(CHECKS["if"]) + "class A:\n    def f(self, x):\n        return 1\n"
    other = "from types import FunctionType\n\n\ndef test_one(tmp_path):\n    A().f([1])\n    held = {}\n    exec('def f(x):\\n    if not x:\\n        raise ValueError\\n    return 1', held)\n    held['f']([1])\n"
    assert _run(tmp_path, check, other)[0] == ""


def test_a_call_on_another_thread_and_one_in_a_fixture_count(tmp_path):
    thread = ("import threading\n\n\ndef test_one():\n    one = threading.Thread(target=f, args=([1],))\n    one.start()\n    one.join()\n")
    assert _run(tmp_path, CHECKS["if"], thread)[0] == "test_planted.py::test_one"
    (tmp_path / "conftest.py").write_text("import pytest\nfrom planted_checks import f\n\n\n@pytest.fixture(scope='session', autouse=True)\ndef made():\n    f([1])\n")
    assert _run(tmp_path, CHECKS["if"], "def test_one():\n    pass\n")[0] == "test_planted.py::test_one"


def test_what_a_failing_run_did_counts_and_one_that_did_not_end_says_nothing(tmp_path):
    assert _run(tmp_path, CHECKS["if"], "def test_one():\n    assert 0\n")[0] == "", "every test was run, and none got past"
    assert _run(tmp_path, CHECKS["if"], "def test_none():\n    pass\n", more=("-k", "nothing"))[0] == ""
    stopped = "import pytest\n\n\ndef test_one():\n    pytest.exit('stopped')\n"
    assert _run(tmp_path, CHECKS["if"], stopped)[0] is None
    assert _run(tmp_path, CHECKS["if"], "import not_there_at_all\n")[0] is None, "one it could not read may be what gets past"
    assert _run(tmp_path, CHECKS["if"], "import os\n\n\ndef test_one():\n    os._exit(0)\n")[0] is None
    assert _run(tmp_path, CHECKS["if"], PAST, more=("--collect-only",))[0] is None
    assert _run(tmp_path, CHECKS["if"], "import pytest\n\n\ndef test_one():\n    f([1])\n    pytest.exit('stopped')\n")[0] == "test_planted.py::test_one"


def test_where_python_has_nowhere_to_watch_from_nothing_is_known(tmp_path):
    taken = ("import sys\nfor slot in range(6):\n    if sys.monitoring.get_tool(slot) is None:\n"
             "        sys.monitoring.use_tool_id(slot, 'another')\n")
    (tmp_path / "took_them_all.py").write_text(taken)
    assert _run(tmp_path, CHECKS["if"], PAST, more=("-p", "took_them_all"))[0] is None


@pytest.mark.parametrize("output", ["", "1 passed", "aura-what-got-past:", "aura-what-got-past:[]", "aura-what-got-past:{}",
                                    "said aura-what-got-past:{\"past\": \"x\"}"])
def test_an_output_that_does_not_say_is_not_known(output):
    assert what_got_past(output) is None
