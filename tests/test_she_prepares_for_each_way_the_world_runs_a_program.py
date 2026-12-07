"""Her preparation foretells each way the world has run the program she plays, in the share the world runs it that way
(core/skills/a_judge_her_world_keeps.ways_the_world_runs, core/agency/practising_between_games.
_the_way_least_prepared_for).

LIVE 6 December 2026 the world had run Stockfish at depth 24 for 988 answers and at depth 4 for 512; the last games
were her own practice at depth 4, and preparing against the way it was run last, she foretold a depth-4 program before
games at full strength.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from core.agency.practising_between_games import _the_way_least_prepared_for
from core.skills.a_judge_her_world_keeps import as_the_world_runs, ways_the_world_runs


def _a_run(session: str, at: int, go: str, answers: int, threads: str = "4") -> list[dict]:
    def when(second: int) -> str:
        return f"2026-12-01T10:{second // 60:02d}:{second % 60:02d}+00:00"

    rows = [{"at": when(at), "said": "began", "line": "/somewhere/an-engine", "session": session},
            {"at": when(at), "said": "to", "line": f"setoption name Threads value {threads}", "session": session}]
    for n in range(answers):
        rows += [{"at": when(at + 2 * n + 1), "said": "to", "line": go, "session": session},
                 {"at": when(at + 2 * n + 2), "said": "by", "line": "bestmove e2e4", "session": session}]
    return rows


def _conversation(tmp_path: Path, *runs: list[dict]) -> Path:
    path = tmp_path / "conversation.jsonl"
    path.write_text("\n".join(json.dumps(row) for run in runs for row in run) + "\n")
    return path


def test_every_way_the_world_ran_it_is_read_with_how_often(tmp_path: Path) -> None:
    kept = _conversation(tmp_path, _a_run("a", 0, "go depth 24", 5), _a_run("b", 100, "go depth 4", 2),
                         _a_run("c", 200, "go depth 24", 3))
    ways = {told.named: n for told, n in ways_the_world_runs(Path("/x/an-engine"), kept)}
    assert ways == {"go depth 24, Threads 4": 8, "go depth 4, Threads 4": 2}
    assert as_the_world_runs(Path("/x/an-engine"), kept).named == "go depth 24, Threads 4", "the last run's way"


def test_the_last_run_is_the_way_where_nothing_else_is_asked(tmp_path: Path) -> None:
    kept = _conversation(tmp_path, _a_run("a", 0, "go depth 24", 5), _a_run("b", 100, "go depth 4", 2))
    assert as_the_world_runs(Path("/x/an-engine"), kept).named == "go depth 4, Threads 4"


def test_preparation_goes_to_the_way_least_foretold_for_its_share(tmp_path: Path) -> None:
    kept = _conversation(tmp_path, _a_run("a", 0, "go depth 24", 6), _a_run("b", 100, "go depth 4", 4))
    ways = ways_the_world_runs(Path("/x/an-engine"), kept)
    by = "an-engine, as the world runs it: "
    mostly_shallow = SimpleNamespace(foretold={str(i): {"by": by + "go depth 4, Threads 4"} for i in range(7)}
                                     | {"d": {"by": by + "go depth 24, Threads 4"}})
    assert _the_way_least_prepared_for(ways, mostly_shallow).named == "go depth 24, Threads 4"
    mostly_deep = SimpleNamespace(foretold={str(i): {"by": by + "go depth 24, Threads 4"} for i in range(9)})
    assert _the_way_least_prepared_for(ways, mostly_deep).named == "go depth 4, Threads 4"
    assert _the_way_least_prepared_for(ways, None).named == "go depth 24, Threads 4", "the most asked, nothing foretold"
