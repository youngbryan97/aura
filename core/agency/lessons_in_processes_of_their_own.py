"""Lessons from a better one, gathered in processes of their own.

A lesson is games played and one judge asked about each quiet position of them
(core/agency/learning_from_a_better_one_at_a_board.py ``a_lesson``). Her searches are compiled and hold no lock of
Python's, but the rules that referee her games against another player are Python, and so is every question to the judge
and every answer read. On threads of one process all of that waits on one lock: live on 12 December 2026 a lesson was
told about 390 positions a second, where fifteen processes of one thread each had told 2,600 that morning, 174 a
process. Her own mind runs under the same lock. MEASURED the same day on a copy of her record, eight cores either way and
turn about: 474 a second on threads, with 1.7 seconds of her process's time spent each second, and 1,300 in processes
of their own, with 0.003.

So each lesson is shared among processes. Each is given her rules, her weights and where the judge is to be found,
starts a copy of the judge for itself, and plays and asks about whole batches until its time is up. It writes a batch
down as it finishes it, so one called away loses only the batch it was playing. The batches are numbered before they are
handed out, so no two processes play the same games.

Nothing here knows a game, or what a judge is.
"""
from __future__ import annotations

import io
import json
import logging
import os
import struct
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

from core.agency.learning_from_a_better_one_at_a_board import GAMES_A_ROUND, a_lesson
from core.agency.pieces_by_their_kind import FIRST, Family, Kind, Square, Step
from core.agency.searching_by_kind import Weights
from core.agency.what_a_better_one_told_her import ALesson
from core.runtime.wall_clock import monotonic_time

logger = logging.getLogger("Aura.LessonsInProcessesOfTheirOwn")

__all__ = ["LessonsApart", "apart_until_done", "judges_and_players_found", "rules_from", "rules_written"]

#: How long a process is given, past the time its lesson has, to start, finish its last batch and end, in seconds.
TO_FINISH_S = 90.0
#: How often whoever asked looks whether the lesson is over or is wanted no longer, in seconds.
LOOKED_AT_EVERY_S = 0.2
_SIZE = struct.Struct("<Q")


def rules_written(family: Family) -> dict[str, Any]:
    """The rules as plain numbers and names, for a process that has none of her memory (``rules_from``)."""
    return {**{name: value for name, value in asdict(family).items() if name not in ("kinds", "start")},
            "kinds": [asdict(kind) for kind in family.kinds.values()], "start": _start_written(family.start)}


def rules_from(written: Mapping[str, Any]) -> Family:
    """The rules ``rules_written`` wrote down."""
    def a_step(step: Mapping[str, Any]) -> Step:
        return Step(**{**step, "offsets": tuple((int(forward), int(right)) for forward, right in step["offsets"])})

    kinds = [Kind(**{**kind, "becomes": tuple(kind["becomes"]), "steps": tuple(a_step(s) for s in kind["steps"])})
             for kind in written["kinds"]]
    return Family(**{**written, "kinds": {kind.letter: kind for kind in kinds}, "start": _start_from(written["start"])})


def _start_written(start: Mapping[Square, tuple[int, str]]) -> list[list[Any]]:
    return [[row, column, side, letter] for (row, column), (side, letter) in start.items()]


def _start_from(written: Sequence[Sequence[Any]]) -> dict[Square, tuple[int, str]]:
    return {(int(row), int(column)): (int(side), str(letter)) for row, column, side, letter in written}


@dataclass(frozen=True)
class LessonsApart:
    """Where a lesson's judge and player are to be found by a process of its own: the app that keeps them, how her board
    stands at the start, which of her kinds she holds royal, how many positions each judge looks at and what one that
    sees the end forced says (core/skills/a_judge_her_world_keeps.py ``judges_her_world_keeps``)."""

    app: str
    start: Mapping[Square, tuple[int, str]]
    royal: tuple[str, ...]
    looks: tuple[int, ...]
    forced_end: float

    def written(self) -> dict[str, Any]:
        """Where they are, as plain numbers and names, for a process to find them by (``judges_and_players_found``)."""
        return {"app": self.app, "start": _start_written(self.start), "royal": list(self.royal),
                "looks": list(self.looks), "forced_end": self.forced_end}

    def lessons(self, family: Family, weights: Weights, teacher: str, *, against: str | None, setting: float | None,
                seed: int, batches: range, processes: int, seconds: float,
                called_away: Callable[[], bool] | None = None) -> list[ALesson]:
        """Lessons from ``teacher`` for ``seconds``, from as many ``processes``, in the order of their ``batches``:
        every second one of a process's her games against ``against`` at ``setting``, where given, the rest her
        practice games. Ended early where ``called_away`` says she is wanted elsewhere, with what was done by then.
        None of them where no process could be had."""
        asked = json.dumps({
            **self.written(), "rules": rules_written(family), "weights": json.loads(weights.as_json()),
            "teacher": teacher, "against": against, "setting": setting,
            "seed": int(seed), "batches": [batches.start, batches.stop], "processes": int(processes),
            "seconds": float(seconds)}).encode()
        return sorted(
            (lesson for result in apart_until_done(__name__, asked, processes=processes, seconds=seconds,
                                                   called_away=called_away) for lesson in _read(result)),
            key=lambda one: one.batch)


    def openings(self, family: Family, ways: Mapping[str, tuple[Weights, int]], player: str, setting: float,
                 openings: range, *, processes: int, seconds: float,
                 called_away: Callable[[], bool] | None = None) -> list[tuple[int, dict[str, float]]]:
        """Openings played against ``player`` with each of ``ways``, in processes of their own
        (core/agency/openings_in_processes_of_their_own.py ``openings_played``)."""
        from core.agency.openings_in_processes_of_their_own import openings_played

        return openings_played(self, family, ways, player, setting, openings, processes=processes, seconds=seconds,
                               called_away=called_away)


def apart_until_done(module: str, asked: bytes, *, processes: int, seconds: float,
                     called_away: Callable[[], bool] | None = None) -> Iterator[IO[bytes]]:
    """``module`` run as a program by as many ``processes``, each given ``asked`` and its own number and working for
    about ``seconds``; then what each had written down, in turn. Ended early where ``called_away`` says she is wanted
    elsewhere. Nothing where no process could be had."""
    from core.runtime.errors import record_degradation

    begun = [one for one in (_begun(module, asked, n) for n in range(max(1, int(processes)))) if one is not None]
    try:
        until, away = monotonic_time() + seconds + TO_FINISH_S, False
        while any(child.poll() is None for child, _result in begun):
            away = called_away is not None and called_away()
            if away or monotonic_time() >= until:
                break
            time.sleep(LOOKED_AT_EVERY_S)
        late = not away and any(child.poll() is None for child, _result in begun)
        _ended([child for child, _result in begun])
        failed = [child.returncode for child, _result in begun if child.returncode not in (0, None)]
        if late or (failed and not away):
            record_degradation(
                "agency.lessons_in_processes_of_their_own",
                RuntimeError(f"{len(failed)} of {len(begun)} processes of {module} ended with {sorted(set(failed))}"),
                severity="warning", action="what they had written down is kept")
        for _child, result in begun:
            result.seek(0)
            yield result
    finally:
        _ended([child for child, _result in begun])
        for _child, result in begun:
            result.close()


def _begun(module: str, asked: bytes, number: int) -> tuple[subprocess.Popen, IO[bytes]] | None:
    """A process begun on its share of the work, and the file it writes to; None where none can be had."""
    from core.governance_context import GovernanceViolation
    from core.runtime.subprocess_gateway import get_subprocess_gateway

    root = Path(__file__).resolve().parents[2]
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(root) + os.pathsep + environment.get("PYTHONPATH", "")
    for threads in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
        environment[threads] = "1"
    result = tempfile.TemporaryFile()  # noqa: SIM115 - read once the process has ended, and closed by whoever asked
    try:
        with tempfile.TemporaryFile() as request:
            request.write(asked)
            request.seek(0)
            # Read-only: it writes to the file it is given, and nothing of hers.
            return get_subprocess_gateway().spawn(
                [sys.executable, "-m", module, str(number)],
                cwd=root, env=environment, stdin=request, stdout=result, stderr=subprocess.DEVNULL, text=False,
                start_new_session=False, read_only=True, source="agency.lessons_in_processes_of_their_own",
                accelerator_capability="none"), result
    except (OSError, ValueError, GovernanceViolation) as why:
        logger.info("no process of its own for %s: %s", module, why)
        result.close()
        return None


def _ended(children: Sequence[subprocess.Popen]) -> None:
    """Every process ended and waited for: asked to end, then made to."""
    for child in children:
        if child.poll() is None:
            child.terminate()
    for child in children:
        try:
            child.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            child.kill()
            child.wait()


def _write(lesson: ALesson, out: IO[bytes]) -> None:
    held = io.BytesIO()
    np.savez(held, batch=np.array(lesson.batch), order=np.array(json.dumps(lesson.order)), pieces=lesson.pieces,
             glance=lesson.glance, said=lesson.said, games=lesson.games)
    out.write(_SIZE.pack(held.tell()) + held.getvalue())
    out.flush()


def _read(result: IO[bytes]) -> Iterator[ALesson]:
    """The batches a process finished writing down, in turn. One cut short as it was written is left out."""
    result.seek(0)
    while len(size := result.read(_SIZE.size)) == _SIZE.size:
        written = result.read(_SIZE.unpack(size)[0])
        if len(written) < _SIZE.unpack(size)[0]:
            return
        with np.load(io.BytesIO(written), allow_pickle=False) as held:
            yield ALesson(batch=int(held["batch"]), order=json.loads(str(held["order"])), pieces=held["pieces"],
                          glance=held["glance"], said=held["said"], games=held["games"])


def judges_and_players_found(written: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any], Callable[[], None]]:
    """The judges and the players ``LessonsApart.written`` says where to find, started for this process, by name, and
    what closes them."""
    from core.skills.a_judge_her_world_keeps import judges_that_also_play

    return judges_that_also_play(written["app"], _start_from(written["start"]), first=FIRST,
                                 royal=set(written["royal"]), nodes=tuple(int(n) for n in written["looks"]),
                                 forced_end=float(written["forced_end"]))


def a_share(asked: Mapping[str, Any], number: int, out: IO[bytes], *, wanted: Callable[[], bool] = lambda: True) -> int:
    """Process ``number``'s share of a lesson, each batch written to ``out`` as it is done, until its time is up, its
    batches run out or it is ``wanted`` no longer. How many batches it did."""
    from core.agency.what_a_kind_is_worth import _engine

    began = time.monotonic()
    engine = _engine()
    if engine is None:
        return 0
    family, weights = rules_from(asked["rules"]), Weights(**asked["weights"])
    seconds, done = float(asked["seconds"]), 0
    judges, players, close = judges_and_players_found(asked)
    try:
        ask, player = judges.get(asked["teacher"]), players.get(asked["against"])
        for batch in range(asked["batches"][0] + number, asked["batches"][1], int(asked["processes"])):
            if ask is None or time.monotonic() - began >= seconds or not wanted():
                break
            # Of two processes side by side, one begins with one kind of games and the other with the other.
            meets = player is not None and (done + number) % 2 == 1
            _write(a_lesson(engine, family, weights, ask, batch=batch, seed=int(asked["seed"]), threads=1,
                            first_part=batch * GAMES_A_ROUND, seconds=max(1.0, seconds),
                            player=player if meets else None, setting=asked["setting"] if meets else None), out)
            done += 1
    finally:
        close()
    return done


def _answer_one() -> int:
    """Read one lesson's request from the file given as this process's input, and write its share to its output."""
    if hasattr(os, "nice"):
        os.nice(10)
    asker = os.getppid()
    a_share(json.load(sys.stdin.buffer), int(sys.argv[1]), sys.stdout.buffer, wanted=lambda: os.getppid() == asker)
    return 0


if __name__ == "__main__":
    raise SystemExit(_answer_one())
