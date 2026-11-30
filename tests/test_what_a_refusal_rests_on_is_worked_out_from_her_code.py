"""Where what led to a refusal of hers came from is worked out from her code, and no model is asked (F15).

Each function here is made up, and what its refusal rests on was worked out by hand first. ``# HERE`` marks the line that
refuses.
"""
from __future__ import annotations

import textwrap

import pytest

from core.self_modification.what_a_refusal_rests_on import what_it_rests_on

pytestmark = pytest.mark.unit


def rests(source, qualname="f", error="ValueError", root=None, module="pkg.here"):
    source = textwrap.dedent(source)
    line = next(n for n, text in enumerate(source.splitlines(), 1) if "# HERE" in text)
    return what_it_rests_on(source, qualname, line, error, root=root, module=module)


def places(source, **how):
    found = rests(source, **how)
    return found.given, found.used, found.held


CASES = {
    "what it was given": ("""
        def f(argv):
            if any(not part for part in argv):
                raise ValueError("empty")  # HERE
        """, (("argv",), (), ())),
    "through what was made of it": ("""
        def f(argv, loud):
            words = [part.strip() for part in argv]
            kept = {word: len(word) for word in words}
            if not kept:
                raise ValueError("empty")  # HERE
        """, (("argv",), (), ())),
    "what something came back with": ("""
        import other
        def f(x):
            state = other.read()
            if state.bad:
                raise ValueError("bad")  # HERE
        """, ((), ("other.read",), ())),
    "both": ("""
        import other
        def f(x, y):
            if x > other.most():
                raise ValueError("too many")  # HERE
        """, (("x",), ("other.most",), ())),
    "what she holds": ("""
        class A:
            def f(self, x):
                if self.closed:
                    raise ValueError("closed")  # HERE
        """, ((), (), ("self.closed",))),
    "a rule of her class is not held": ("""
        class A:
            MOST = 3
            def f(self, n):
                if n > self.MOST:
                    raise ValueError("too many")  # HERE
        """, (("n",), (), ())),
    "a rule of her class that something sets is held": ("""
        class A:
            MOST = 3
            def more(self):
                self.MOST += 1
            def f(self, n):
                if n > self.MOST:
                    raise ValueError("too many")  # HERE
        """, (("n",), (), ("self.MOST",))),
    "one that is added to is held": ("""
        class A:
            NAMES = {}
            def add(self, n):
                self.NAMES[n] = 1
            def f(self, n):
                if n in self.NAMES:
                    raise ValueError("twice")  # HERE
        """, (("n",), (), ("self.NAMES",))),
    "a method of hers is used": ("""
        class A:
            def f(self, n):
                if self.busy():
                    raise ValueError("busy")  # HERE
        """, ((), ("self.busy",), ())),
    "what cannot change in the module is a rule": ("""
        import re
        MOST, NAMES, SHAPE = 3, frozenset({"a"}), 0
        PATTERN = re.compile("a+", re.I)
        def f(n, name):
            if n > MOST or name not in NAMES or PATTERN.match(name):
                raise ValueError("no")  # HERE
        """, (("n", "name"), (), ())),
    "what can change in the module is held": ("""
        SEEN = {}
        def f(name):
            if name in SEEN:
                raise ValueError("twice")  # HERE
        """, (("name",), (), ("SEEN",))),
    "a number some function sets is held": ("""
        COUNT = 0
        def more():
            global COUNT
            COUNT += 1
        def f(name):
            if COUNT > 3:
                raise ValueError("too many")  # HERE
        """, ((), (), ("COUNT",))),
    "what would have left before it": ("""
        def f(x):
            if x:
                return 1
            raise ValueError("no")  # HERE
        """, (("x",), (), ())),
    "a loop that would have left before it": ("""
        def f(items, wanted, other):
            for one in items:
                if one == wanted:
                    return one
            raise ValueError("not there")  # HERE
        """, (("items", "wanted"), (), ())),
    "what stays does not decide": ("""
        import other
        def f(x):
            if other.noisy():
                print(x)
            if x:
                return 1
            raise ValueError("no")  # HERE
        """, (("x",), (), ())),
    "what left before its own condition does not decide": ("""
        import other
        def f(x):
            if other.closed():
                return None
            if not x:
                raise ValueError("no")  # HERE
        """, (("x",), (), ())),
    "every condition it is inside does": ("""
        def f(x, y, z):
            if x:
                if y:
                    raise ValueError("no")  # HERE
        """, (("x", "y"), (), ())),
    "one that leaves inside a function it defines does not": ("""
        import other
        def f(x):
            def g():
                if other.closed():
                    return 1
            if x:
                return 1
            raise ValueError("no")  # HERE
        """, (("x",), (), ())),
    "what raised it, for what handles it": ("""
        def f(url, other):
            try:
                came = open(url)
            except OSError as error:
                raise ValueError("no") from error  # HERE
        """, (("url",), ("open",), ())),
    "what the error it handles came from": ("""
        import other
        def f(url, z):
            why = None
            try:
                other.get(url)
            except OSError as error:
                why = error
            if why:
                raise ValueError("no")  # HERE
        """, (("url",), ("other.get",), ())),
    "a value that may look outside itself": ("""
        def f(path):
            if not path.exists():
                raise ValueError("no")  # HERE
        """, (("path",), ("path.exists",), ())),
    "what is set later in a loop it is in": ("""
        import other
        def f(items):
            last = None
            for one in items:
                if last == one:
                    raise ValueError("twice")  # HERE
                last = other.ask()
        """, (("items",), ("other.ask",), ())),
    "what is set later and not round a loop is not followed": ("""
        import other
        def f(x):
            last = x
            if last:
                raise ValueError("twice")  # HERE
            last = other.ask()
        """, (("x",), (), ())),
    "what is added to what decides": ("""
        import other
        def f(x):
            found = []
            found.append(other.ask())
            if len(found) > 2:
                raise ValueError("too many")  # HERE
        """, ((), ("other.ask",), ())),
    "what is put in what decides": ("""
        import other
        def f(x):
            found = {}
            found["a"] = other.ask()
            if found:
                raise ValueError("no")  # HERE
        """, ((), ("other.ask",), ())),
    "a name set as it is asked": ("""
        def f(x):
            if (n := len(x)) > 3:
                raise ValueError(n)  # HERE
        """, (("x",), (), ())),
    "what is opened": ("""
        import other
        def f(x):
            with other.held(x) as it:
                if it:
                    raise ValueError("no")  # HERE
        """, (("x",), ("other.held",), ())),
    "what a lambda takes is what it is called with": ("""
        def f(items):
            first = sorted(items, key=lambda one: one.at)
            if first:
                raise ValueError("no")  # HERE
        """, (("items",), (), ())),
    "and what a lambda uses is followed": ("""
        import other
        def f(items):
            first = sorted(items, key=lambda one: other.rank(one))
            if first:
                raise ValueError("no")  # HERE
        """, (("items",), ("other.rank",), ())),
    "a match": ("""
        def f(x, y):
            match x:
                case [first] if y:
                    raise ValueError("no")  # HERE
        """, (("x", "y"), (), ())),
    "what it matched": ("""
        import other
        def f(y):
            match other.ask():
                case [first]:
                    if first:
                        raise ValueError("no")  # HERE
        """, ((), ("other.ask",), ())),
    "a field of one of its arguments": ("""
        def f(call):
            if call.file.name:
                raise ValueError("no")  # HERE
        """, (("call",), (), ())),
    "what is read of the machine": ("""
        import os
        def f(x):
            if os.environ:
                raise ValueError("no")  # HERE
        """, ((), ("os.environ",), ())),
    "what it was given to call": ("""
        def f(asks):
            if asks():
                raise ValueError("no")  # HERE
        """, (("asks",), (), ())),
    "a static method takes no object of hers": ("""
        class A:
            @staticmethod
            def f(x):
                if x.lower():
                    raise ValueError("no")  # HERE
        """, (("x",), (), ())),
    "nothing": ("""
        def f(x):
            raise ValueError("never")  # HERE
        """, ((), (), ())),
    "what it hands to what records it": ("""
        import other
        def f(x):
            if other.unwell(x):
                record(ValueError("unwell"))  # HERE
        """, (("x",), ("other.unwell",), ())),
}


@pytest.mark.parametrize("named", CASES, ids=lambda name: name.replace(" ", "-"))
def test_where_what_led_to_a_refusal_came_from(named):
    source, came = CASES[named]
    assert places(source, qualname="A.f" if "class A" in source else "f") == came


SAME = {
    "one that only works it out": ("def g(n):\n    return n * 2 + len(str(n))\n", True),
    "one that uses another that does": ("def h(n):\n    return n + 1\ndef g(n):\n    return h(n)\n", True),
    "one that calls itself": ("def g(n):\n    return 0 if n < 1 else g(n - 1)\n", True),
    "two that call each other": ("def h(n):\n    return g(n - 1)\ndef g(n):\n    return 0 if n < 1 else h(n)\n", True),
    "two that call each other, where one looks at the clock": (
        "import time\ndef h(n):\n    return g(n - 1) + time.time()\ndef g(n):\n    return 0 if n < 1 else h(n)\n", False),
    "one that keeps its answers": ("import functools\n@functools.lru_cache(maxsize=8)\ndef g(n):\n    return n * 2\n", True),
    "one that something else has hold of": ("import other\n@other.watched\ndef g(n):\n    return n * 2\n", False),
    "one that uses one that looks at the clock": ("import time\ndef h(n):\n    return time.time()\ndef g(n):\n    return h(n)\n", False),
    "one that reads what is kept": ("KEPT = {}\ndef g(n):\n    return KEPT.get(n)\n", False),
    "one that keeps something": ("KEPT = 0\ndef g(n):\n    global KEPT\n    KEPT = n\n    return n\n", False),
    "one that opens something": ("def g(n):\n    with open(n) as it:\n        return it\n", False),
    "one that waits": ("async def g(n):\n    return n\n", False),
    "one that makes what it gives as it goes": ("def g(n):\n    yield n\n", False),
    "one that asks a value what may be outside it": ("def g(n):\n    return n.exists()\n", False),
}


@pytest.mark.parametrize("where", ["in the same module", "in another module"])
@pytest.mark.parametrize("named", SAME, ids=lambda name: name.replace(" ", "-").replace(",", ""))
def test_a_function_that_comes_to_the_same_is_looked_through(tmp_path, named, where):
    function, same = SAME[named]
    refuses = "def f(x, y):\n    if g(x):\n        raise ValueError('no')  # HERE\n"
    if where == "in the same module":
        came = places(function + refuses)
    else:
        (tmp_path / "pkg").mkdir()
        (tmp_path / "pkg" / "there.py").write_text(function)
        came = places("from pkg.there import g\n" + refuses, root=tmp_path)
        assert came == places("from .there import g\n" + refuses, root=tmp_path) == places(
            "def f(x, y):\n    from pkg.there import g\n    if g(x):\n        raise ValueError('no')  # HERE\n", root=tmp_path)
        # Where its code cannot be read, it is not taken to come to the same.
        assert places("from pkg.there import g\n" + refuses) == (("x",), ("g",), ())
    assert came == (("x",), () if same else ("g",), ())


def test_one_taken_as_settled_with_another_is_read_again_when_that_one_is_not():
    """``h`` was read while ``g``, which it calls, was being read. ``g`` turns out to look at the clock."""
    source = ("import time\ndef h(n):\n    return g(n)\ndef g(n):\n    return h(n) + time.time()\n"
              "def f(x, y):\n    if g(x) or h(y):\n        raise ValueError('no')  # HERE\n")
    assert places(source) == (("x", "y"), ("g", "h"), ())


@pytest.mark.parametrize("source", [
    "def f(items):\n    return items['a']  # HERE\n",
    "def f(x):\n    try:\n        g()\n    except ValueError:\n        raise  # HERE\n",
    "def f(x):\n    raise KeyError('other')  # HERE\n",
])
def test_an_error_the_function_did_not_make_is_no_refusal_of_its_own(source):
    assert rests(source) is None


def test_a_line_that_is_not_in_the_function_named_says_nothing_of_it():
    source = "def f(x):\n    return x\ndef g(x):\n    raise ValueError('no')  # HERE\n"
    assert rests(source) is None and rests(source, qualname="gone") is None
    inner = "def f(x):\n    def g():\n        raise ValueError('no')  # HERE\n    return g\n"
    assert rests(inner) is None and rests(inner, qualname="f.g").given == ()
    assert what_it_rests_on("def f(:\n", "f", 1, "ValueError") is None


def test_what_it_says_names_each_place_and_what_it_was_worked_out_from():
    source = """
        import other
        class A:
            def f(self, x):
                if x and self.closed and other.ask():
                    raise ValueError("no")  # HERE
        """
    found = rests(source, qualname="A.f")
    assert found.says() == ("what it was called with (x) and what something else came back with (other.ask) "
                            "and what was being held (self.closed)")
    assert not found.only_on_what_it_was_given and len(found.function_digest) == 16
    assert found.as_kept() == {"given": ["x"], "used": ["other.ask"], "held": ["self.closed"], "function_digest": found.function_digest}
    assert rests(CASES["what it was given"][0]).only_on_what_it_was_given
    nothing = rests(CASES["nothing"][0])
    assert nothing.says() == "its own rules and nothing else" and not nothing.only_on_what_it_was_given


def test_the_refusal_her_loop_once_silenced_rests_only_on_what_it_was_given():
    """LIVE 26 November 2026 her loop added a condition after this check so that it could never refuse. What it refused
    was an argument its caller had built with an empty subtitle. Her model's answer and its own words of it disagreed."""
    from core.runtime import subprocess_gateway as gateway
    from pathlib import Path

    path = Path(gateway.__file__)
    source = path.read_text(encoding="utf-8")
    line = next(n for n, text in enumerate(source.splitlines(), 1) if "argv entries must not be empty" in text)
    found = what_it_rests_on(source, "_coerce_argv", line, "ValueError", root=path.parents[2], module="core.runtime.subprocess_gateway")
    assert found is not None and found.only_on_what_it_was_given and found.given == ("argv",)


# ── the functions of hers that something rests on ───────────────────────────


def test_the_functions_of_hers_that_what_it_says_rests_on_are_met_once_and_in_order(tmp_path):
    from core.self_modification.what_a_refusal_rests_on import functions_it_rests_on

    (tmp_path / "pkg" / "sub").mkdir(parents=True)
    (tmp_path / "pkg" / "there.py").write_text("def counted(x):\n    return x\n\n\ndef weighed(x):\n    return x\n\n\nOTHER = 1\n")
    (tmp_path / "pkg" / "sub" / "more.py").write_text("class A:\n    def b(self):\n        return 1\n\n\ndef found(x):\n    return x\n")
    source = textwrap.dedent("""
        import asyncio
        import json
        from pkg import there as scales
        from pkg.there import OTHER, counted
        from pkg.sub.more import found
        from outside import something

        def here(x):
            return x

        def unused(x):
            return here(x)

        class Shed:
            def opened(self):
                return here(1)

            async def says(self, x, scales_too):
                if not await asyncio.to_thread(here, x) or self.opened():
                    return "no"
                held = counted(x) + OTHER
                held += scales.weighed(json.dumps(something(x)))
                later = unused(x)
                return f"{held} and {found(x)}", here(2), self.gone(), scales_too.weighed()  # HERE
        """)
    line = next(n for n, text in enumerate(source.splitlines(), 1) if "# HERE" in text)
    (tmp_path / "pkg" / "here.py").write_text(source)

    def rests_on(**how):
        return functions_it_rests_on(source, "Shed.says", line, root=tmp_path, module="pkg.here", **how)

    met = rests_on()
    assert set(met) == {("pkg.there", "counted"), ("pkg.there", "weighed"), ("pkg.sub.more", "found"), ("pkg.here", "here"),
                        ("pkg.here", "Shed.opened")} and len(met) == len(set(met))
    assert met.index(("pkg.there", "counted")) < met.index(("pkg.here", "Shed.opened")), "what it says comes before what decided it"
    assert functions_it_rests_on(source, "Shed.says", line, module="pkg.here") == [one for one in met if one[0] == "pkg.here"], \
        "those in her other modules are met where they can be read"
    for qualname, at in (("Shed.gone", line), ("Shed.opened", line), ("Shed.says", 900)):
        assert functions_it_rests_on(source, qualname, at, root=tmp_path, module="pkg.here") == []
    assert functions_it_rests_on("def f(:", "f", 1) == []


def test_one_that_calls_itself_does_not_rest_on_itself():
    from core.self_modification.what_a_refusal_rests_on import functions_it_rests_on

    source = "def g():\n    return 1\n\n\ndef f(n):\n    return f(n - 1) + g()\n"
    assert functions_it_rests_on(source, "f", 6, module="pkg.here") == [("pkg.here", "g")]
