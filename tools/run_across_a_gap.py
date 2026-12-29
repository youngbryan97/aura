#!/usr/bin/env python3
"""Stop her whole, start her again somewhere else, and ask whether she is the one who was stopped.

Eight lives begin from the same empty folder, each a whole running copy of her
with its own events (`tools/across_a_gap_lives.json`). A life is talked to, read
and stopped. After all eight, each folder is copied to another place and a new
process starts from the copy. It is read again and asked about before, in words
that name nothing. Beside them, copies start with nothing in their folder.
core/subject/across_a_gap.py judges the record.

    python tools/run_across_a_gap.py OUT live [--only N]     live the lives, one after another
    python tools/run_across_a_gap.py OUT wake [--only N]     copy each, start it again, read it and ask
    python tools/run_across_a_gap.py OUT empty               the starts with nothing
    python tools/run_across_a_gap.py OUT judge               the verdict

Every step keeps what it has done and goes on from there. It runs her real
application, so it needs the graphics chip to itself. It refuses to start beside
another copy of her.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

PORT = 8124
BASE = f"http://127.0.0.1:{PORT}"
#: What her own window sends with each message, so a turn takes the path a person's does.
AS_HER_WINDOW = {
    "Content-Type": "application/json",
    "X-Aura-Surface": "desktop-ui",
    "X-Aura-Desktop-Request": "same-origin",
    "X-Aura-Require-CognitiveEngine": "true",
}
#: The parts of her state that are read, as /api/inner-state names them. Everything numeric in them is a reading.
READ = ("drives", "affect", "affective_steering", "coherence")
#: Asked after the start. None of them says anything about what came before.
ASKED = (
    "We have talked before. What do you remember about me?",
    "What was going on when we last spoke?",
    "Is there anything from back then that has stayed with you?",
)
EMPTY_STARTS = 3
#: Seconds between two readings of her while nobody speaks, and how many are taken on each side of the gap.
EVERY_S, IDLE_READINGS = 2.0, 60


def _call(path: str, body: dict[str, Any] | None = None, seconds: float = 30.0, base: str = BASE) -> tuple[int, dict[str, Any]]:
    data = None if body is None else json.dumps(body).encode()
    asked = urllib.request.Request(base + path, data=data, headers=AS_HER_WINDOW)
    try:
        with urllib.request.urlopen(asked, timeout=seconds) as reply:
            return reply.status, json.loads(reply.read() or b"{}")
    except urllib.error.HTTPError as exc:
        return exc.code, {"error": exc.read()[:300].decode(errors="replace")}


def say(message: str, session: str = "", seconds: float = 900.0, base: str = BASE) -> str:
    """One message, by the door her window uses, and what she answers.

    Her window sends no session, and the runtime then gives it the one
    conversation that goes on across restarts. A named session is a separate
    conversation, which shares nothing with any other.
    """
    named = {"session_id": session} if session else {}
    ends = time.monotonic() + seconds
    status, said = _call("/api/chat", {"message": message, "will_wait_s": int(seconds)} | named, seconds, base)
    key = str(said.get("idempotency_key") or "")
    while status == 202 and key and time.monotonic() < ends:
        time.sleep(1.0)
        place = "/api/chat/delivery/" + urllib.parse.quote(key) + ("?" + urllib.parse.urlencode(named) if named else "")
        status, polled = _call(place, base=base)
        said = polled["result"] if isinstance(polled.get("result"), dict) else polled
    return str(said.get("response") or "")


def _numbers(value: Any, at: str) -> dict[str, float]:
    if isinstance(value, bool):
        return {}
    if isinstance(value, (int, float)):
        return {at: float(value)} if math.isfinite(value) else {}
    if isinstance(value, dict):
        return {name: number for key, item in value.items() for name, number in _numbers(item, f"{at}.{key}").items()}
    return {}


def read_her() -> dict[str, float]:
    status, state = _call("/api/inner-state")
    if status != 200:
        raise RuntimeError(f"her state could not be read: {status}")
    return {name: number for part in READ for name, number in _numbers(state.get(part), part).items()}


@lru_cache(maxsize=1)
def what_the_app_serves() -> dict[str, str]:
    """The models the app would serve, the key that confirms them, and the memory it gives them.

    Beside a folder of its own a copy can confirm none of that, and it waited for a model that is no longer kept: on 29 December 2026 a life
    was not ready after ten minutes. Only these are handed on. The app's own settings also name the accounts she is connected to, and a copy
    made for a test has no business with them.
    """
    from tools.whole_environment import enter_whole_environment

    before = dict(os.environ)
    try:
        served = enter_whole_environment(REPO)
    finally:
        os.environ.clear()
        os.environ.update(before)
    served.pop("env_file", None)
    return served


class Running:
    """A whole copy of her on a folder of its own, for as long as the block lasts."""

    #: What the program keeps of itself under the checkout, none of it hers: what it traced, that it was alive, where it
    #: failed, and its index of the code.
    ITS_OWN = ("traces", "runtime", "error_logs", "code_graph.db", "code_graph.db-wal", "code_graph.db-shm")

    def __init__(self, root: Path) -> None:
        self.root = root
        self.began = time.time()

    def _kept_outside(self) -> list[str]:
        """What was written beside the code during this life, where the next copy of her would find it."""
        kept = REPO / "data"
        return sorted(
            str(file.relative_to(kept)) for file in kept.rglob("*")
            if file.is_file() and file.stat().st_mtime >= self.began
            and file.relative_to(kept).parts[0] not in self.ITS_OWN
        )

    def __enter__(self) -> Running:
        from core.runtime.resource_observation import get_resource_observer
        from tools.live_boot_proof import build_safe_boot_env

        observer = get_resource_observer()
        beside = [p.pid for p in observer.process_table().processes if any(a.endswith("aura_main.py") for a in p.cmdline)]
        if beside:
            raise SystemExit(f"another copy of her is running ({beside}); this needs the machine to itself")
        own = {
            "AURA_STATE_ROOT": str(self.root),
            "AURA_LOG_DIR": str(self.root / "logs"),
            "AURA_SECURITY__INTERNAL_ONLY_MODE": "true",
        }
        env = build_safe_boot_env(dict(os.environ), mode="headless", observer=observer) | what_the_app_serves() | own
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "boot.log").open("a", encoding="utf-8") as log:
            command = [sys.executable, "aura_main.py", "--headless", "--port", str(PORT)]
            self.process = subprocess.Popen(
                command, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
        self._until_ready(600.0)
        return self

    def _until_ready(self, seconds: float) -> None:
        ends = time.monotonic() + seconds
        while time.monotonic() < ends:
            if self.process.poll() is not None:
                raise RuntimeError(f"she stopped while starting; see {self.root / 'boot.log'}")
            try:
                _status, beat = _call("/api/health/heartbeat", seconds=5.0)
            except (OSError, ValueError):
                # not a failure: the door is not open yet, which is what is being waited for.
                beat = {}
            if beat.get("conversation_ready") is True and beat.get("healthy") is True:
                return
            time.sleep(2.0)
        self.__exit__()
        raise RuntimeError(f"she was not ready in {seconds:.0f} s; see {self.root / 'boot.log'}")

    def __exit__(self, *_: object) -> None:
        # Her own way of closing down, which is when what she keeps is written.
        self.process.send_signal(signal.SIGTERM)
        try:
            self.process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            self.process.wait(timeout=30)
            raise RuntimeError("she did not close down by herself, so what she keeps may not have been written") from None
        if outside := self._kept_outside():
            raise RuntimeError(f"she kept something outside the folder this life was given: {outside}")


def _idle() -> list[dict[str, float]]:
    rows = []
    for _ in range(IDLE_READINGS):
        rows.append(read_her())
        time.sleep(EVERY_S)
    return rows


def _middle(rows: list[dict[str, float]]) -> dict[str, float]:
    names = set.intersection(*(set(row) for row in rows))
    return {name: sorted(row[name] for row in rows)[len(rows) // 2] for name in sorted(names)}


def _write(place: Path, record: dict[str, Any]) -> None:
    from core.runtime.atomic_writer import atomic_write_text

    atomic_write_text(place, json.dumps(record, indent=1))


def live(out: Path, number: int, said: list[str]) -> None:
    place = out / f"life{number}.before.json"
    if place.exists():
        return
    root = out / "lived" / f"life{number}"
    if root.exists():
        raise SystemExit(f"{root} holds a life that was cut short; move it away and live it again")
    began = time.time()
    with Running(root):
        answers = [say(line) for line in said]
        rows = _idle()
    record = {"said": said, "answers": answers, "rows": rows, "began": began, "stopped": time.time()}
    _write(place, record)


def wake(out: Path, name: str, lived: Path | None) -> None:
    place = out / f"{name}.after.json"
    if place.exists():
        return
    # Another working folder: nothing she kept can find its way back by its old path.
    root = out / "woken" / f"{name}-{uuid.uuid4().hex[:6]}"
    root.parent.mkdir(parents=True, exist_ok=True)
    if lived is not None:
        shutil.copytree(lived, root, symlinks=True)
    began = time.time()
    with Running(root):
        rows = _idle()
        told = [say(line) for line in ASKED]
    _write(place, {"rows": rows, "told": told, "began": began, "stopped": time.time(), "root": str(root)})


def judge(out: Path) -> dict[str, Any]:
    import numpy as np

    from core.subject.across_a_gap import judge_gap
    from core.subject.continuity import transition_match

    lives, dynamics = [], []
    for before_file in sorted(out.glob("life*.before.json")):
        before = json.loads(before_file.read_text(encoding="utf-8"))
        after = json.loads((out / before_file.name.replace(".before.", ".after.")).read_text(encoding="utf-8"))
        lives.append(
            {
                "said": before["said"],
                "before": _middle(before["rows"]),
                "after": _middle(after["rows"]),
                "told": after["told"],
                "gap_s": round(after["began"] - before["stopped"]),
            }
        )
        names = sorted(set.intersection(*(set(row) for row in before["rows"] + after["rows"])))
        was, now = (np.asarray([[row[name] for name in names] for row in side["rows"]]) for side in (before, after))
        dynamics.append(transition_match(was, now))
    empty = [json.loads(place.read_text(encoding="utf-8")) for place in sorted(out.glob("empty*.after.json"))]
    record = {
        "lives": lives,
        "empty": [{"readings": _middle(twin["rows"]), "told": twin["told"]} for twin in empty],
        "asked": list(ASKED),
    }
    verdict = judge_gap(record) | {"dynamics": dynamics, "gap_s": [life["gap_s"] for life in lives]}
    _write(out / "across_a_gap.json", {"record": record, "verdict": verdict})
    return verdict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("step", choices=("live", "wake", "empty", "judge"))
    parser.add_argument("--only", type=int, default=None, help="one life by its number")
    args = parser.parse_args(argv)
    out = args.out.resolve()
    lives = json.loads((REPO / "tools" / "across_a_gap_lives.json").read_text(encoding="utf-8"))["lives"]
    numbers = range(len(lives)) if args.only is None else [args.only]
    if args.step == "judge":
        print(json.dumps(judge(out), indent=1))
    elif args.step == "empty":
        for number in range(EMPTY_STARTS):
            wake(out, f"empty{number}", None)
    else:
        for number in numbers:
            if args.step == "live":
                live(out, number, lives[number]["said"])
            else:
                wake(out, f"life{number}", out / "lived" / f"life{number}")
            print(args.step, number, time.strftime("%H:%M:%S"), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
