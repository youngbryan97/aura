"""Learning from a better one is hers, and her model has no part in it.

Bryan, 2 December 2026, of her learning from a better judge: "keep F25 in mind so that we dont make this a model
thing". It is held two ways.

Every module of the faculty, and every module those import however deep and wherever the import stands in the file, is
read; none may be her model's, run a model, or ask her whole mind (which may consult the model). The walk stops at her
runtime's foundation, as core/runtime/DEPS names it: the packages whose DEPS forbids them core.brain, and the peers that
file lets the foundation import (her settings, the event bus, the governance context and the rest). Past that the walk
reaches the whole of her, 3,343 modules on 2 December 2026, her model among them: her settings read the model paths
table to fill themselves in, and the runtime package wires up every service at import, her model's lanes too. An
import there says nothing about who decides. A foundation module the layering baseline still lets import core.brain is
walked like any other.

What an import cannot show, a run does: a whole practice round of the faculty, with a judge asked through the channel to
the programs her world keeps, is watched on every thread, and no function of her model's, or of the decision that asks
her whole mind, may be entered.
"""
from __future__ import annotations

import ast
import json
import re
import stat
import sys
import textwrap
import threading
from collections.abc import Callable
from functools import cache
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]

#: The faculty: the modules that choose a teacher, put it on her scale, and keep or put back what she learned.
FACULTY = (
    "core.cognition.who_judges_better",
    "core.cognition.learning_from_a_better_one",
    "core.cognition.looking_more_than_once",
    "core.agency.learning_from_a_better_one_at_a_board",
    "core.skills.a_judge_her_world_keeps",
)
#: Where her model is: its packages, the libraries that run it, and the decision that may consult it.
MODEL_PACKAGES = ("core.brain.llm", "llm")
MODEL_LIBRARIES = ("mlx_lm", "transformers", "openai", "anthropic")
ASKS_HER_WHOLE_MIND = ("core.cognition.a_decision_asked_of_her_mind",)


def _path(module: str) -> Path | None:
    base = ROOT.joinpath(*module.split("."))
    for path in (base.with_suffix(".py"), base / "__init__.py"):
        if path.exists():
            return path
    return None


def _imports(module: str) -> set[str]:
    path = _path(module)
    if path is None:
        return set()
    found = set()
    package = module if path.name == "__init__.py" else module.rsplit(".", 1)[0]
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                parts = package.split(".")
                base = ".".join(parts[:len(parts) - node.level + 1])
                name = f"{base}.{node.module}" if node.module else base
            else:
                name = node.module or ""
            found.add(name)
            # ``from a.b import c`` may name a module c as well as a thing in a.b.
            found.update(f"{name}.{alias.name}" for alias in node.names if _path(f"{name}.{alias.name}"))
    return found


@cache
def _grandfathered_into_the_brain() -> frozenset[str]:
    """Foundation modules the layering baseline lets reach core.brain still."""
    held = json.loads((ROOT / "config" / "layering_baseline.json").read_text(encoding="utf-8"))
    return frozenset(entry.split("::")[0].removesuffix(".py").replace("/", ".")
                     for entry in held["grandfathered"] if entry.split("::")[1].startswith("core.brain"))


@cache
def _foundation_peers() -> tuple[str, ...]:
    """What core/runtime/DEPS lets her runtime's foundation import: her settings, the event bus, and the rest."""
    text = (ROOT / "core" / "runtime" / "DEPS").read_text(encoding="utf-8")
    return tuple(re.findall(r'"\+([\w.]+)"', text))


def _of_the_foundation(module: str) -> bool:
    """Whether ``module`` is her runtime's foundation: in a package whose DEPS forbids it core.brain, or a peer
    core/runtime/DEPS lets that foundation import. A module the layering baseline lets import core.brain is not."""
    if module in _grandfathered_into_the_brain():
        return False
    if any(module == peer or module.startswith(peer + ".") for peer in _foundation_peers()):
        return True
    parts = module.split(".")
    for end in range(len(parts), 0, -1):
        deps = ROOT.joinpath(*parts[:end]) / "DEPS"
        if deps.exists():
            return '"-core.brain"' in deps.read_text(encoding="utf-8")
    return False


def _reached(start: tuple[str, ...]) -> dict[str, str | None]:
    """Every module reached from ``start``, each with the module it was first reached from."""
    by: dict[str, str | None] = dict.fromkeys(start)
    waiting = list(start)
    while waiting:
        module = waiting.pop(0)
        if module not in start and _of_the_foundation(module):
            continue
        for name in _imports(module):
            if name in by:
                continue
            if _path(name) is not None:
                by[name] = module
                waiting.append(name)
            elif name.split(".")[0] in MODEL_LIBRARIES:
                by[name] = module
    return by


def _the_way_to(module: str, by: dict[str, str | None]) -> str:
    way = [module]
    while by.get(way[-1]) is not None:
        way.append(str(by[way[-1]]))
    return " <- ".join(way)


def _of_the_model(module: str) -> bool:
    return (any(module == p or module.startswith(p + ".") for p in MODEL_PACKAGES)
            or module.split(".")[0] in MODEL_LIBRARIES or module in ASKS_HER_WHOLE_MIND)


def _entered_while(run: Callable[[], None]) -> set[str]:
    """The module of every Python function entered while ``run`` runs, on every thread started meanwhile too."""
    entered: set[str] = set()

    def seen(frame, event, _arg):
        if event == "call":
            entered.add(str(frame.f_globals.get("__name__", "")))

    threading.setprofile(seen)
    sys.setprofile(seen)
    try:
        run()
    finally:
        sys.setprofile(None)
        threading.setprofile(None)
    return entered


def test_no_module_of_the_faculty_reaches_her_model():
    by = _reached(FACULTY)
    assert set(FACULTY) <= set(by)
    found = sorted(m for m in by if _of_the_model(m))
    assert found == [], _the_way_to(found[0], by)


def test_the_check_finds_a_model_where_one_is_reached():
    """The same walk, from a module of her model's, finds it: a check that cannot fail would pass forever."""
    assert any(_of_the_model(m) for m in _reached(("core.brain.llm.her_sampler",)))


def test_the_walk_goes_through_a_foundation_module_the_gate_lets_reach_the_brain():
    """The stop at the foundation is no wider than the layering gate: a foundation module the baseline still lets
    import core.brain is walked through, and its import of her model found."""
    assert "core.runtime.lane_reconciler" in _grandfathered_into_the_brain()
    assert not _of_the_foundation("core.runtime.lane_reconciler")
    assert _of_the_foundation("core.runtime.what_she_learned") and _of_the_foundation("core.config")
    assert not _of_the_foundation("core.agency.searching_by_kind")
    assert any(_of_the_model(m) for m in _reached(("core.runtime.lane_reconciler",)))


#: A program that speaks the protocol from the start of the fixture's game, judging a position by its capitals less
#: the rest, for the side to move.
_PROGRAM = textwrap.dedent("""\
    #!{python}
    import sys
    position = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    for line in sys.stdin:
        words = line.split()
        if not words:
            continue
        if words[0] == "uci":
            print("id name a judge", flush=True); print("uciok", flush=True)
        elif words[0] == "isready":
            print("readyok", flush=True)
        elif words[0] == "d":
            print("Fen: " + position, flush=True)
        elif words[:2] == ["position", "fen"]:
            position = " ".join(words[2:])
        elif words[0] == "go":
            board, turn = position.split()[0], position.split()[1]
            score = sum(ch.isupper() for ch in board) - sum(ch.islower() for ch in board)
            print(f"info depth 1 score cp {{(score if turn == 'w' else -score) * 100}} pv a2a3", flush=True)
            print("bestmove a2a3", flush=True)
        elif words[0] == "quit":
            break
    """)


def test_a_whole_round_of_the_faculty_enters_no_function_of_her_model(tmp_path, monkeypatch):
    """Her practice games judged by her looks, by a better judge and by a program her world keeps asked through its
    channel; the teacher chosen from her record, what it said fitted by her own fitting, and her choices with the fit
    put to the test: watched throughout, on every thread."""
    from types import SimpleNamespace

    import core.agency.learning_from_a_better_one_at_a_board as board
    import core.skills.a_judge_her_world_keeps as channel
    from core.agency.learning_from_a_better_one_at_a_board import a_round
    from core.agency.pieces_by_their_kind import moves
    from core.agency.what_a_better_one_told_her import ABetterOne
    from core.agency.what_a_kind_is_worth import royal_kinds
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS
    from tests.test_a_practice_round_learns_from_the_judge_her_record_shows_better import (
        _judge,
        _Practice,
        _Rehearsal,
    )

    program = tmp_path / "judge"
    program.write_text(_PROGRAM.format(python=sys.executable))
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setattr(channel, "programs_an_app_keeps", lambda _app, folders=None: [program])
    practice = _Practice()
    monkeypatch.setattr(board, "_engine", lambda: practice)
    monkeypatch.setattr(board, "FIT_AT_LEAST", 200)
    monkeypatch.setattr(board, "WIDTHS_TAUGHT", (8,))
    # Her compiled search stood in for, as in the round's own tests: the fitted judgement plays the second move.
    monkeypatch.setattr(board, "search", lambda _f, position, *, weights, **_o: SimpleNamespace(
        move=moves(CHESS, position)[1 if weights.learned is not None else 0]))
    better, rehearsal = ABetterOne(), _Rehearsal()
    did: list[dict] = []

    def rounds() -> None:
        kept, close = channel.judges_her_world_keeps("an app", dict(CHESS.the_start().cells), first=0,
                                                     royal=royal_kinds(CHESS), nodes=100, forced_end=1e6)
        try:
            assert kept, "the program her world keeps was not lined up with her start"
            sampled = _judge(practice, 0.05)
            # A position no game sampled, as after a choice under test, is level to it.
            judges = {**kept, "outside": lambda place: sampled(place) if repr(place) in practice.standing else 0.0}
            for seed in range(5):
                did.append(a_round(CHESS, rehearsal, better, judges, seed=seed, seconds=60.0))
        finally:
            close()

    entered = _entered_while(rounds)
    assert any(d.get("fitted") for d in did) and any(d.get("tested") for d in did), did
    assert {"core.cognition.who_judges_better", "core.cognition.learning_from_a_better_one",
            "core.skills.a_judge_her_world_keeps", "core.cognition.a_quick_judgement_from_slow_ones"} <= entered
    assert sorted(m for m in entered if _of_the_model(m)) == []


def test_the_watch_sees_a_function_of_her_model_entered():
    from core.brain.llm.context_window_evidence import assumed

    assert any(_of_the_model(m) for m in _entered_while(lambda: assumed(8))), "a watch that cannot fail"
