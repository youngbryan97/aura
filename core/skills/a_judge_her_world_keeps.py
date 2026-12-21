"""A judge her world keeps: a program an app she plays in keeps on this machine, asked what it makes of a position.

An app may keep programs of its own in its own folder, and the other player she meets in it may be one. Where such a
program speaks the text protocol that programs judging board positions speak (the Universal Chess Interface, Kahlen
and Huber 2000), it can be asked what it makes of a position, as anyone using the app can ask it. That makes it a judge
she can ask. Whether it is a better one than hers is for her record to say (core/cognition/who_judges_better.py), and
what it says teaches her only through core/cognition/learning_from_a_better_one.py.

A position of hers is written in the program's notation by lining her own names for the kinds up with the program's,
square by square, on the position both begin from: she learned the start from the world, and the program writes out
how it sets the start when asked. A start can line up more ways than one: turned end to end, a board whose two sides
begin alike lines up with either side as the first, and mirrored left to right, one whose royal piece and the piece
beside it trade places lines up with their names traded. So two things she knows of the start settle it: which of her
sides moves first, against whose move the program's start is, and which of her kinds she holds royal, against the
kind the notation writes as royal.

Only compiled programs are started, never a script, and only one that answers the protocol's greeting is kept: a
program that does not is quit at once. It is asked with as many positions looked at as the caller gives, so that it
can be compared with a look of hers taking as many.

The same program can also be asked to choose a move, as anyone playing it in the app asks it: of the moves her rules
allow in a position of hers, which it would play, looking at as many positions as the setting of its strength gives.
Its move is read back as one of hers, so that her own rules referee every game she plays against it.

And where she can see how the world runs the program, it can be run the same way, so that what it answers foretells
what the other player she meets there will answer. A program another one drives is told how to behave in lines: its
settings, and how long to think. Where those lines were kept as they were sent (tools/a_conversation_with_a_program_kept.py
puts a recorder in the program's place), a copy given the same settings and the same request answers as the world's
copy does, as often as the program repeats itself: run with more than one thread, it does not always.

What is particular to this protocol and its notation is here and nowhere else; nothing outside this module knows it.
"""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
import plistlib
import queue
import select
import subprocess
from collections.abc import Callable, Collection, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from core.runtime.wall_clock import monotonic_time

logger = logging.getLogger("Aura.AJudgeHerWorldKeeps")

__all__ = ["AJudge", "Answering", "AsTheWorldRunsIt", "Choosing", "Notation", "Player", "Said", "as_the_world_runs",
           "judges_her_world_keeps", "judges_that_also_play", "others_as_the_world_runs_them", "players_her_world_keeps", "programs_an_app_keeps",
           "the_program_of"]

#: How long the program is given to answer its greeting, and to answer a question, in seconds.
GREETED_WITHIN_S = 5.0
ANSWERED_WITHIN_S = 30.0
#: Files looked at at most in an app's folder, and how deep: an app's folder may hold a great deal that is not a
#: program.
LOOKED_AT_MOST = 5000
DEEPEST = 4
#: The first bytes of a compiled program on this machine: 64-bit, either byte order, and a universal one.
_COMPILED = (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca")
_FILES = "abcdefgh"
#: The kind the notation writes as royal.
_ROYAL = "K"


def _support_folders(app: str) -> list[Path]:
    """The folders an app named ``app`` keeps its own files in: under its bundle's identifier, and under its name."""
    home = Path.home()
    wanted = {app.lower(), app.lower().replace("-", " "), app.lower().replace(" ", "-")}
    found: list[Path] = []
    for applications in (Path("/Applications"), home / "Applications"):
        try:
            bundles = [b for b in applications.iterdir() if b.suffix == ".app" and b.stem.lower() in wanted]
        except OSError:
            continue
        for bundle in bundles:
            try:
                with open(bundle / "Contents" / "Info.plist", "rb") as handle:
                    identifier = plistlib.load(handle).get("CFBundleIdentifier")
            except (OSError, plistlib.InvalidFileException, ValueError):
                continue
            if identifier:
                found.append(home / "Library" / "Application Support" / str(identifier))
    found.extend(home / "Library" / "Application Support" / name for name in wanted)
    return [folder for folder in dict.fromkeys(found) if folder.is_dir()]


def _compiled(path: Path) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(4) in _COMPILED
    except OSError:
        return False


def programs_an_app_keeps(app: str, folders: list[Path] | None = None) -> list[Path]:
    """The compiled programs an app keeps in its own folders."""
    programs, looked = [], 0
    for folder in folders if folders is not None else _support_folders(app):
        base = len(folder.parts)
        for root, dirs, files in os.walk(folder):
            if len(Path(root).parts) - base >= DEEPEST:
                dirs[:] = []
            for name in files:
                looked += 1
                if looked > LOOKED_AT_MOST:
                    return programs
                path = Path(root) / name
                if os.access(path, os.X_OK) and _compiled(path):
                    programs.append(path)
    return programs


@dataclass(frozen=True)
class AsTheWorldRunsIt:
    """How the world was last seen running a program: each setting it sent, as last sent and in the order first sent,
    and the request to think it last sent that the program answered without being stopped, with the longest the
    program took to answer that request there, in seconds, and when it last answered one (seconds since the epoch)."""

    settings: tuple[tuple[str, str], ...]
    asked: str
    took_at_most_s: float
    seen_at: float = 0.0

    @property
    def named(self) -> str:
        return self.asked + "".join(f", {option} {value}" for option, value in self.settings)

    @property
    def within_s(self) -> float:
        """How long a copy is given to answer: twice the longest the world's copy took, for a copy that shares the
        machine with more than the world's did, and never less than a question is given."""
        return max(ANSWERED_WITHIN_S, 2.0 * self.took_at_most_s)


def _when(at: str) -> float | None:
    try:
        return datetime.fromisoformat(at).timestamp()
    except (TypeError, ValueError):
        return None


def as_the_world_runs(program: Path, conversation: Path) -> AsTheWorldRunsIt | None:
    """How the world runs ``program``, from the conversation kept between them (one line each said, as
    tools/a_conversation_with_a_program_kept.py keeps it): from the last run of a program of the same name in which it
    was asked to think and answered. None where it has never been seen doing so."""
    ways = ways_the_world_runs(program, conversation)
    return max(ways, key=lambda way: way[0].seen_at)[0] if ways else None


def ways_the_world_runs(program: Path, conversation: Path) -> list[tuple[AsTheWorldRunsIt, int]]:
    """Each way the world has run ``program``, from the conversation kept between them: its settings and request to
    think as one run of it last sent them, with how many answers the world had of it run that way. A program run another
    way is another player: the world may run one at the strength a person asked for, and the same one, the next game, at
    the strength her own practice asked for."""
    try:
        text = conversation.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    runs: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        session, said, words = str(row.get("session")), row.get("said"), str(row.get("line") or "").strip()
        if said == "began":
            if Path(words).name == program.name:
                runs[session] = {"settings": {}, "asked": None, "pending": None, "answered": []}
                order.append(session)
            continue
        run = runs.get(session)
        if run is None:
            continue
        if said == "to":
            if words.startswith("setoption name "):
                option, _, value = words[len("setoption name "):].partition(" value ")
                run["settings"][option.strip()] = value.strip()
            elif words.split(" ", 1)[0] == "go":
                run["pending"] = (words, _when(str(row.get("at"))))
            elif words == "stop":
                run["pending"] = None
        elif said == "by" and words.split(" ", 1)[0] == "bestmove" and run["pending"] is not None:
            asked, began = run["pending"]
            ended = _when(str(row.get("at")))
            run["answered"].append((asked, None if began is None or ended is None else ended - began))
            run["asked"], run["pending"], run["seen_at"] = asked, None, ended or 0.0
    ways: dict[tuple[tuple[tuple[str, str], ...], str], dict[str, Any]] = {}
    for session in order:
        run = runs[session]
        if run["asked"] is None:
            continue
        held = ways.setdefault((tuple(run["settings"].items()), run["asked"]), {"answers": 0, "seen_at": 0.0})
        held["answers"] += sum(1 for asked, _s in run["answered"] if asked == run["asked"])
        held["seen_at"] = max(held["seen_at"], float(run.get("seen_at") or 0.0))
    return [(AsTheWorldRunsIt(settings=settings, asked=asked,
                              took_at_most_s=max((s for run in runs.values() for said, s in run["answered"]
                                                  if said == asked and s is not None), default=0.0),
                              seen_at=held["seen_at"]), held["answers"])
            for (settings, asked), held in ways.items()]


@dataclass(frozen=True)
class Said:
    """What the program made of a position, for the side to move: a score in its own units, or the moves to a forced
    end (positive where the side to move forces it)."""

    score: float | None = None
    forced_in: int | None = None
    #: The move it would play there, written as it writes moves; None where it did not say. What it makes of the
    #: position is the score, so two sayings alike but for this are alike.
    best: str | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Notation:
    """Her names for the kinds and sides lined up with the program's, and which way round she sees the board."""

    letters: dict[str, str]
    #: Her side that the program writes in capitals.
    capitals: int
    flip_rows: bool
    flip_columns: bool
    rows: int
    columns: int

    @classmethod
    def lined_up(cls, hers: dict[tuple[int, int], tuple[int, str]], theirs_written: str, *, first: int = 0,
                 royal: Collection[str] = ()) -> Notation | None:
        """Her start (square: side, her name) against the program's start as it writes it, where her side ``first``
        moves first and she holds the kinds of ``royal`` royal. None where no way of turning the board lines every
        square up with one name of theirs for each of hers, her first side with the program's and her royal kinds
        that stand at the start with its royal one. A kind of hers that does not stand at the start gets no name, and a
        position with one is not written."""
        theirs = _board_of(theirs_written)
        if theirs is None or len(theirs) != len(hers):
            return None
        words = theirs_written.split()
        capitals_first = len(words) < 2 or words[1] == "w"
        wanted_capitals = first if capitals_first else 1 - first
        rows = 1 + max(r for r, _c in theirs)
        columns = 1 + max(c for _r, c in theirs)
        for flip_rows in (False, True):
            for flip_columns in (False, True):
                letters: dict[str, str] = {}
                capitals: int | None = None
                fits = True
                for (r, c), (side, mine) in hers.items():
                    square = (rows - 1 - r if flip_rows else r, columns - 1 - c if flip_columns else c)
                    written = theirs.get(square)
                    if written is None:
                        fits = False
                        break
                    letter, upper = written.upper(), written.isupper()
                    if capitals is None:
                        capitals = side if upper else 1 - side
                    if (side == capitals) != upper or letters.setdefault(mine, letter) != letter:
                        fits = False
                        break
                if (fits and capitals == wanted_capitals and len(set(letters.values())) == len(letters)
                        and all(letters[kind] == _ROYAL for kind in royal if kind in letters)):
                    return cls(letters, capitals, flip_rows, flip_columns, rows, columns)
        return None

    def _square(self, r: int, c: int) -> tuple[int, int]:
        return (self.rows - 1 - r if self.flip_rows else r, self.columns - 1 - c if self.flip_columns else c)

    def move_written(self, start: tuple[int, int], end: tuple[int, int], becomes: str | None = None) -> str | None:
        """A move of hers, from square ``start`` to ``end`` and, where it changes the piece, into her kind ``becomes``,
        as the program writes moves. None where the kind it becomes has no name of theirs."""
        written = ""
        for r, c in (start, end):
            r, c = self._square(int(r), int(c))
            written += f"{_FILES[c]}{r + 1}"
        if becomes:
            letter = self.letters.get(str(becomes))
            if letter is None:
                return None
            written += letter.lower()
        return written

    def written(self, place: Any) -> str | None:
        """A position of hers (cells as (row, column, side, kind), turn, unmoved squares, passable, count) in the
        program's notation. None where a kind of hers has no name of theirs."""
        cells, turn, unmoved, passable, count = place
        board: dict[tuple[int, int], str] = {}
        for r, c, side, mine in cells:
            letter = self.letters.get(str(mine))
            if letter is None:
                return None
            board[self._square(int(r), int(c))] = letter if int(side) == self.capitals else letter.lower()
        rows = []
        for r in range(self.rows - 1, -1, -1):
            row, empty = "", 0
            for c in range(self.columns):
                piece = board.get((r, c))
                if piece is None:
                    empty += 1
                    continue
                row += (str(empty) if empty else "") + piece
                empty = 0
            rows.append(row + (str(empty) if empty else ""))
        still = {self._square(int(r), int(c)) for r, c in unmoved}
        rights = ""
        for upper, home in ((True, 0), (False, self.rows - 1)):
            royal = next((c for (r, c), p in board.items() if r == home and p == (_ROYAL if upper else _ROYAL.lower())),
                         None)
            if royal is None or (home, royal) not in still:
                continue
            rook = "R" if upper else "r"
            for corner, mark in ((self.columns - 1, "K"), (0, "Q")):
                if board.get((home, corner)) == rook and (home, corner) in still:
                    rights += mark if upper else mark.lower()
        passing = "-"
        if passable:
            (pr, pc), _by = passable
            r, c = self._square(int(pr), int(pc))
            passing = f"{_FILES[c]}{r + 1}"
        to_move = "w" if int(turn) == self.capitals else "b"
        return f"{'/'.join(rows)} {to_move} {rights or '-'} {passing} {int(count)} 1"


def _board_of(written: str) -> dict[tuple[int, int], str] | None:
    try:
        ranks = written.split()[0].split("/")
    except IndexError:
        return None
    board = {}
    for i, rank in enumerate(ranks):
        r, c = len(ranks) - 1 - i, 0
        for ch in rank:
            if ch.isdigit():
                c += int(ch)
            else:
                board[(r, c)] = ch
                c += 1
    return board


class _ItsWords:
    """What a program writes, read off its pipe by whoever waits for it, as much at a time as is there.

    A thread of its own used to read it a line at a time and pass each line on. A program asked about one position says
    some fourteen lines of how its look is going before its answer. MEASURED 12 December 2026, a process that asks
    about her practice games' positions one after another spent 3.7 thousandths of a second of its own on each, where
    the program took 1.3 to answer."""

    def __init__(self, pipe: int) -> None:
        self._pipe = pipe
        self._there = select.poll()
        self._there.register(pipe, select.POLLIN | select.POLLHUP)
        #: What was read past the last whole line, and whole lines nobody has waited for yet.
        self._begun, self._lines = b"", []

    def until(self, first_word: str, within: float) -> list[str] | None:
        """Lines until one beginning with ``first_word``, that one last; None where it does not come in time, and the
        lines read meanwhile are there for the next ask."""
        deadline, word, said = monotonic_time() + within, first_word.encode(), []
        while True:
            for at, line in enumerate(self._lines):
                if line.split(b" ", 1)[0] == word:
                    said += self._lines[:at + 1]
                    del self._lines[:at + 1]
                    return [one.decode(errors="replace") for one in said]
            said += self._lines
            self._lines = []
            left = deadline - monotonic_time()
            if left <= 0 or not self._there.poll(1000 * left):
                self._lines = said
                return None
            read = os.read(self._pipe, 1 << 16)
            if not read:
                self._lines = said
                return None
            *whole, self._begun = (self._begun + read).split(b"\n")
            self._lines = [line.rstrip(b"\r") for line in whole]


class AJudge:
    """One program, started and greeted, asked about positions until it is closed."""

    def __init__(self, program: Path, process: subprocess.Popen) -> None:
        self.program = program
        self._process = process
        self._words = _ItsWords(process.stdout.fileno())
        #: The settings it was last given as the world runs it.
        self._told: tuple[tuple[str, str], ...] = ()
        #: Whether it ended and would not start again.
        self._gone = False
        #: The game it last answered in, as asked (the position it began at and the moves since), where nothing else
        #: was asked of it after: a game asked again goes on from what it worked out, as the world's run goes on.
        self._in_game: tuple[str, tuple[str, ...]] | None = None

    @classmethod
    def started(cls, program: Path) -> AJudge | None:
        """The program, where it answers the protocol's greeting; None where it does not, or will not start."""
        from core.governance_context import GovernanceViolation
        from core.runtime.subprocess_gateway import get_subprocess_gateway

        # Read-only: the program is asked what it makes of positions and writes nothing of hers.
        try:
            process = get_subprocess_gateway().spawn(
                [str(program)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
                start_new_session=False, read_only=True, source="skills.a_judge_her_world_keeps",
                accelerator_capability="none")
        except (OSError, ValueError, GovernanceViolation) as exc:
            logger.info("could not start %s: %s", program, exc)
            return None
        judge = cls(program, process)
        judge._say("uci")
        if judge._until("uciok", GREETED_WITHIN_S) is None:
            judge.close()
            return None
        for option in ("Threads value 1", "Hash value 16"):
            judge._say("setoption name " + option)
        judge._say("isready")
        if judge._until("readyok", GREETED_WITHIN_S) is None:
            judge.close()
            return None
        return judge

    def _there(self) -> bool:
        """Whether the program is there to be asked: where it has ended, it is started again, once for each time it ends.
        LIVE 13 December 2026 one of the programs she practises against ended, each game after it was broken off at its
        first question, and her run of 8,000 pairs was used up by them in minutes."""
        if self._process.poll() is None:
            return True
        if self._gone:
            return False
        again = type(self).started(self.program)
        if again is None:
            self._gone = True
            return False
        logger.info("%s had ended with %s and was started again", self.program.name, self._process.returncode)
        for pipe in (self._process.stdin, self._process.stdout):
            with contextlib.suppress(OSError):
                pipe.close()
        self._process, self._words, self._told, self._in_game = again._process, again._words, (), None
        return True

    def _say(self, text: str) -> None:
        try:
            self._process.stdin.write(text + "\n")
            self._process.stdin.flush()
        except (OSError, ValueError):
            pass

    def _until(self, first_word: str, within: float) -> list[str] | None:
        """Lines until one beginning with ``first_word``, that one last; None where it does not come in time."""
        return self._words.until(first_word, within)

    def start_written(self) -> str | None:
        """How the program writes the position it begins from, where it will say."""
        self._in_game = None
        self._say("position startpos")
        self._say("d")
        self._say("isready")
        said = self._until("readyok", GREETED_WITHIN_S) or []
        for line in said:
            if line.startswith("Fen: "):
                return line[len("Fen: "):].strip()
        return None

    def asked(self, written: str, nodes: int) -> Said:
        """What the program makes of a position written in its notation, looking at about ``nodes`` positions. Where it
        has not answered when its time is up, it is stopped, and what its search held then is what it makes of it, as
        a choice cut short is its choice (``chose``). LIVE 14 December 2026 a look sized to fifteen seconds at the
        program's last pace ran past thirty, and her preparation, finding nothing said, weighed nothing."""
        if not self._there():
            return Said()
        self._in_game = None
        self._say(f"position fen {written}\ngo nodes {int(nodes)}")
        said = self._until("bestmove", ANSWERED_WITHIN_S)
        if said is None:
            self._say("stop")
            said = self._until("bestmove", GREETED_WITHIN_S)
            if said is None:
                return Said()
        last = said[-1].split()
        best = last[1] if len(last) > 1 and last[1] != "(none)" else None
        for line in reversed(said):
            words = line.split()
            if words[:1] == ["info"] and "score" in words:
                at = words.index("score")
                try:
                    kind, value = words[at + 1], int(words[at + 2])
                except (IndexError, ValueError):
                    continue
                return Said(score=float(value), best=best) if kind == "cp" else Said(forced_in=value, best=best)
        return Said(best=best)

    def chose(self, written: str, offered: list[str], nodes: int) -> str | None:
        """The move the program would play in a position written in its notation, of the moves ``offered`` (written as
        it writes moves), looking at about ``nodes`` positions. Where it has not answered when its time is up, it is
        stopped, and the move its search held then is its choice: a look cut short still chose. LIVE 4 December 2026
        her preparation sized a look to its time at the program's last pace, a slower position ran over, and the
        answer thrown away ended the round. None where it plays none of them or does not answer even when stopped."""
        if not self._there():
            return None
        self._in_game = None
        self._say(f"position fen {written}\ngo nodes {max(1, int(nodes))} searchmoves " + " ".join(offered))
        said = self._until("bestmove", ANSWERED_WITHIN_S)
        if said is None:
            self._say("stop")
            said = self._until("bestmove", GREETED_WITHIN_S)
            if said is None:
                return None
        words = said[-1].split()
        return words[1] if len(words) > 1 and words[1] in offered else None

    def answered_as_told(self, told: AsTheWorldRunsIt, written: str, since: list[str]) -> str | None:
        """The move the program answers in the position written in its notation followed by the moves ``since``
        (written as it writes moves), run as the world runs it (``told``): its settings as sent, and asked to think as
        the world asks. A game it answered in last, and goes on, it goes on with what it worked out in it, as the world
        runs it through a game; any other it begins having forgotten every position asked before. None where it does
        not answer in time.

        Until 15 December 2026 it forgot every position before each move. The world's run had sent it no new game in a
        game: in two of her games against it, 122 moves were asked and none was sent."""
        if not self._there():
            return None
        if self._told != told.settings:
            for option, value in told.settings:
                self._say(f"setoption name {option} value {value}")
            self._told, self._in_game = told.settings, None
        before = self._in_game
        self._in_game = None
        if before is None or before[0] != written or tuple(since[:len(before[1])]) != before[1]:
            self._say("ucinewgame")
        self._say("isready")
        if self._until("readyok", ANSWERED_WITHIN_S) is None:
            return None
        self._say("position fen " + written + (" moves " + " ".join(since) if since else ""))
        self._say(told.asked)
        said = self._until("bestmove", told.within_s)
        if said is None:
            self._say("stop")
            self._until("bestmove", GREETED_WITHIN_S)
            return None
        words = said[-1].split()
        self._in_game = (written, tuple(since))
        return words[1] if len(words) > 1 else None

    def begun_again(self) -> bool:
        """Whether the program has forgotten every position it was asked about before, as it does at a new game, so that
        what it chooses in a game does not hang on what it was asked before."""
        if not self._there():
            return False
        self._in_game = None
        self._say("ucinewgame")
        self._say("isready")
        return self._until("readyok", ANSWERED_WITHIN_S) is not None

    def close(self) -> None:
        self._say("quit")
        try:
            self._process.wait(timeout=GREETED_WITHIN_S)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        for pipe in (self._process.stdin, self._process.stdout):
            with contextlib.suppress(OSError):
                pipe.close()


def _started_side_by_side(program: Path, copies: int) -> list[AJudge | None]:
    """``copies`` more of ``program``, started at once: each takes a fifth of a second to answer its greeting
    (measured 3 December 2026), and a judge started once for each of sixteen cores, one after another, took longer
    than the round it served. Each start runs in a copy of the caller's context."""
    if copies <= 0:
        return []
    with ThreadPoolExecutor(max_workers=copies) as pool:
        started = [pool.submit(contextvars.copy_context().run, AJudge.started, program) for _ in range(copies)]
        return [one.result() for one in started]


_LOOKING_AT = ", looking at "


def _named(program: Path, nodes: int) -> str:
    """A judge's name: its program, and how many positions it looks at, for a judge looking longer is another judge."""
    return f"{program.name}{_LOOKING_AT}{nodes} positions"


def the_program_of(named: str) -> str:
    """The program a judge's name names, without how many positions it looks at: asked for as long as the same time
    affords, it is one player whichever judge it was found as."""
    return named.rpartition(_LOOKING_AT)[0] or named


def _lined_up_programs(app: str, start: dict, *, first: int,
                       royal: Collection[str]) -> list[tuple[Path, AJudge, Notation]]:
    """Every program the app keeps that answers its greeting and lines up with her start, started once, with how her
    names line up with its own."""
    found = []
    for program in programs_an_app_keeps(app):
        judge = AJudge.started(program)
        if judge is None:
            continue
        written = judge.start_written()
        notation = Notation.lined_up(start, written, first=first, royal=royal) if written else None
        if notation is None:
            logger.info("%s keeps %s, whose start does not line up with hers", app, program.name)
            judge.close()
            continue
        found.append((program, judge, notation))
    return found


def _looks(nodes: int | Collection[int]) -> list[int]:
    return sorted({int(nodes)} if isinstance(nodes, int) else {int(n) for n in nodes})


def _copies_of(program: Path, judge: AJudge, copies: int, opened: list[AJudge]) -> queue.Queue:
    """``judge`` and as many more of its program as make ``copies``, each free to be taken; all added to ``opened``."""
    free: queue.Queue = queue.Queue()
    for copy in [judge, *_started_side_by_side(program, max(1, int(copies)) - 1)]:
        if copy is not None:
            opened.append(copy)
            free.put(copy)
    return free


def _closing(opened: list[AJudge]) -> Callable[[], None]:
    def close() -> None:
        for judge in opened:
            judge.close()

    return close


def _asking(free: queue.Queue, notation: Notation, look: int, forced_end: float) -> Callable[[Any], float | None]:
    """A way to ask whichever of the ``free`` copies comes first about a position, looking at ``look`` of them."""

    def ask(place: Any) -> float | None:
        written = notation.written(place)
        if written is None:
            return None
        judge = free.get()
        try:
            said = judge.asked(written, look)
        finally:
            free.put(judge)
        if said.forced_in is not None:
            # Forced in nought or fewer moves is forced against the side to move.
            return forced_end if said.forced_in > 0 else -forced_end
        return said.score

    return ask


def _playing(free: queue.Queue, notation: Notation) -> Player:
    """A player that is, for each game, whichever of the ``free`` copies comes first, with every game before
    forgotten."""

    @contextlib.contextmanager
    def a_game() -> Iterator[Choosing]:
        player = free.get()
        try:
            yield _AGame(player, notation, player.begun_again())
        finally:
            free.put(player)

    return a_game


class _AGame:
    """A copy held for one game: called, the move it would play of those offered; ``weigh``, what it makes of a
    position, with the move it would play there."""

    def __init__(self, player: AJudge, notation: Notation, answers: bool) -> None:
        self._player, self._notation, self._answers = player, notation, answers

    def __call__(self, place: Any, offered: list[tuple[Any, Any, Any]], setting: float) -> int | None:
        written = self._notation.written(place) if self._answers else None
        if written is None:
            return None
        moves = [self._notation.move_written(begins, ends, becomes) for begins, ends, becomes in offered]
        writable = [m for m in moves if m is not None]
        # Asked with no moves to choose from, the program would choose from all it knows.
        chosen = self._player.chose(written, writable, max(1, round(setting))) if writable else None
        return None if chosen is None else moves.index(chosen)

    def weigh(self, place: Any, offered: list[tuple[Any, Any, Any]], setting: float) -> tuple[Said, int | None]:
        """What the program makes of a position of hers for the side to move, looking at about ``setting`` positions,
        and the place in ``offered`` of the move it would play there (None where it is none of them)."""
        written = self._notation.written(place) if self._answers else None
        if written is None:
            return Said(), None
        said = self._player.asked(written, max(1, round(setting)))
        moves = [self._notation.move_written(begins, ends, becomes) for begins, ends, becomes in offered]
        return said, (moves.index(said.best) if said.best is not None and said.best in moves else None)


def judges_her_world_keeps(app: str, start: dict, *, first: int, royal: Collection[str], nodes: int | Collection[int],
                           forced_end: float, copies: int = 1,
                           ) -> tuple[dict[str, Callable[[Any], float | None]], Callable[[], None]]:
    """Every judge the app keeps that answers its greeting and lines up with her start, each as a way to ask it about a
    position of hers: what the position is worth to the side to move, in the judge's units, ``forced_end`` (turned to
    the side it favours) where it sees the end forced, None where it cannot say. Each judge is named by its program and
    how many positions it looks at, for a judge looking longer is another judge: each program is a judge at each of
    ``nodes``. With them, what closes them all.

    Each program is started ``copies`` times, shared by its judges at every look, and each ask takes a copy no other
    ask holds and gives it back, so that as many asks as there are copies can be answered at once from as many
    threads."""
    judges: dict[str, Callable[[Any], float | None]] = {}
    opened: list[AJudge] = []
    for program, judge, notation in _lined_up_programs(app, start, first=first, royal=royal):
        free = _copies_of(program, judge, copies, opened)
        for look in _looks(nodes):
            judges[_named(program, look)] = _asking(free, notation, look, forced_end)
    return judges, _closing(opened)


#: What a player chooses with: a position of hers, the moves her rules allow there as (start, end, the kind it becomes
#: or None), and the setting of its strength; the place in the list of the move it plays, or None where it plays none.
Choosing = Callable[[Any, list[tuple[Any, Any, Any]], float], "int | None"]


#: A player: for each game, a hold on one copy of it, with its way of choosing.
Player = Callable[[], contextlib.AbstractContextManager[Choosing]]


def players_her_world_keeps(app: str, start: dict, *, first: int, royal: Collection[str],
                            named_at: int | Collection[int], copies: int = 1,
                            ) -> tuple[dict[str, Player], Callable[[], None]]:
    """Every program the app keeps that answers its greeting and lines up with her start, each as a player of games
    against her: for each game, a hold on one copy of it that has forgotten every game before, and with it a way to
    ask which of the moves her rules allow it would play, looking at as many positions as the setting given. Each
    player is named as each judge the same program is, looking at each of ``named_at`` positions, so that the judge
    her record shows best can be found playing at whichever look it is: the program playing is the same program, at
    the setting each game gives it. With them, what closes them all.

    Each program is started ``copies`` times, and each game holds a copy no other game holds, so that as many games as
    there are copies can be played at once from as many threads."""
    players: dict[str, Player] = {}
    opened: list[AJudge] = []
    for program, judge, notation in _lined_up_programs(app, start, first=first, royal=royal):
        a_game = _playing(_copies_of(program, judge, copies, opened), notation)
        for look in _looks(named_at):
            players[_named(program, look)] = a_game
    return players, _closing(opened)


def judges_that_also_play(app: str, start: dict, *, first: int, royal: Collection[str], nodes: int | Collection[int],
                          forced_end: float,
                          ) -> tuple[dict[str, Callable[[Any], float | None]], dict[str, Player], Callable[[], None]]:
    """Every judge the app keeps (``judges_her_world_keeps``) and the same programs as players
    (``players_her_world_keeps``), each program started once for both: for a caller that asks one thing at a time, and
    asks about no position while a game is played. MEASURED 12 December 2026, a process giving a lesson and its
    programs held 509 MB with one copy for each and 186 with one for both."""
    judges: dict[str, Callable[[Any], float | None]] = {}
    players: dict[str, Player] = {}
    opened: list[AJudge] = []
    for program, judge, notation in _lined_up_programs(app, start, first=first, royal=royal):
        free = _copies_of(program, judge, 1, opened)
        a_game = _playing(free, notation)
        for look in _looks(nodes):
            judges[_named(program, look)] = _asking(free, notation, look, forced_end)
            players[_named(program, look)] = a_game
    return judges, players, _closing(opened)


#: What another player is asked with: the place a game began from, each move made since as (start, end, the kind it
#: becomes or None), and the moves her rules allow now in the same form; the place in that list of the move it
#: answers, or None where it answers none of them.
Answering = Callable[[Any, list[tuple[Any, Any, Any]], list[tuple[Any, Any, Any]]], "int | None"]


def others_as_the_world_runs_them(app: str, start: dict, *, first: int, royal: Collection[str], conversation: Path,
                                  copies: int = 1,
                                  way: Callable[[list[tuple[AsTheWorldRunsIt, int]]], AsTheWorldRunsIt] | None = None,
                                  ) -> tuple[dict[str, Answering], Callable[[], None]]:
    """Every program the app keeps that answers its greeting, lines up with her start, and was seen being run in the
    ``conversation`` kept, each as a way to foretell what the other player it is in the world answers: run with the
    settings and the request to think the world last sent it, or, with ``way``, the way it chooses among every way the
    world has run it (``ways_the_world_runs``). Each is named by its program and how the world runs it, for a program
    run another way is another player; the one the world ran last comes first. With them, what closes them all.

    Each program is started ``copies`` times, and each ask takes a copy no other ask holds, so that as many asks as
    there are copies can be answered at once from as many threads."""
    others: dict[str, Answering] = {}
    opened: list[AJudge] = []
    seen = []
    for program, judge, notation in _lined_up_programs(app, start, first=first, royal=royal):
        ways = ways_the_world_runs(program, conversation)
        # The way the world ran it last, or the one ``way`` chooses among every way it has been run.
        told = (way(ways) if way is not None else max(ways, key=lambda one: one[0].seen_at)[0]) if ways else None
        if told is None:
            judge.close()
            continue
        seen.append((program, judge, notation, told))
    for program, judge, notation, told in sorted(seen, key=lambda one: -one[3].seen_at):
        free: queue.Queue = queue.Queue()
        for copy in [judge, *_started_side_by_side(program, max(1, int(copies)) - 1)]:
            if copy is not None:
                opened.append(copy)
                free.put(copy)

        def answer(began: Any, made: list[tuple[Any, Any, Any]], offered: list[tuple[Any, Any, Any]],
                   free: queue.Queue = free, notation: Notation = notation, told: AsTheWorldRunsIt = told) -> int | None:
            written = notation.written(began)
            since = [notation.move_written(*move) for move in made]
            choices = [notation.move_written(*move) for move in offered]
            if written is None or None in since:
                return None
            other = free.get()
            try:
                answered = other.answered_as_told(told, written, since)
            finally:
                free.put(other)
            return choices.index(answered) if answered is not None and answered in choices else None

        others[f"{program.name}, as the world runs it: {told.named}"] = answer

    def close() -> None:
        for other in opened:
            other.close()

    return others, close
