#!/usr/bin/env python3
"""The same problem under other nouns: check the sets, ask her, and judge. core/subject/new_nouns.py says what is asked.

    python tools/run_new_nouns.py OUT problems SET.json [SET.json ...]   the problems without their keys, to be worked again
    python tools/run_new_nouns.py OUT check SET.json ... --worked W.json which triples are out, written before anybody is asked
    python tools/run_new_nouns.py OUT ask SET.json ... --base URL        each problem in a conversation of its own
    python tools/run_new_nouns.py OUT judge SET.json ... --margin M [--replies FILE]

The order the problems are asked in is drawn once from the sets themselves, so
no triple's three versions come one after another. What was asked is kept as it
comes, and asking goes on from there.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.subject.new_nouns import ASK_FOR, VERSIONS, check_set, judge_nouns  # noqa: E402


def _sets(places: list[Path]) -> tuple[list[dict[str, Any]], str]:
    raw = [place.read_bytes() for place in places]
    triples = [triple for one in raw for triple in json.loads(one)["triples"]]
    return triples, hashlib.sha256(b"".join(raw)).hexdigest()


def _order(triples: list[dict[str, Any]], seal: str) -> list[str]:
    names = [f"{n}:{version}" for n in range(len(triples)) for version in VERSIONS]
    random.Random(seal).shuffle(names)
    return names


def _problem(triples: list[dict[str, Any]], name: str) -> str:
    number, version = name.split(":")
    return f"{str(triples[int(number)][version]['problem']).strip()}\n\n{ASK_FOR}"


def _write(place: Path, value: Any) -> None:
    from core.runtime.atomic_writer import atomic_write_text

    atomic_write_text(place, json.dumps(value, indent=1, ensure_ascii=False))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("step", choices=("problems", "check", "ask", "judge"))
    parser.add_argument("sets", type=Path, nargs="+")
    parser.add_argument("--worked", type=Path)
    parser.add_argument("--base", default="http://127.0.0.1:8123")
    parser.add_argument("--margin", type=float)
    parser.add_argument("--replies", type=Path, help="another system's replies, by the same names")
    args = parser.parse_args(argv)
    triples, seal = _sets(args.sets)
    args.out.mkdir(parents=True, exist_ok=True)
    out_of_it, asked = args.out / "left_out.json", args.out / "replies.json"
    if args.step == "problems":
        _write(args.out / "problems.json", {name: _problem(triples, name) for name in _order(triples, seal)})
    elif args.step == "check":
        if args.worked is None:
            parser.error("check needs --worked: the answers of somebody who worked the problems without the key")
        left = check_set(triples, json.loads(args.worked.read_text(encoding="utf-8")))
        _write(out_of_it, {"sets_sha256": seal, "left_out": left})
        print(f"{len(triples)} triples, {len(left)} left out", json.dumps(left, indent=1, ensure_ascii=False))
    else:
        kept = json.loads(out_of_it.read_text(encoding="utf-8"))
        if kept["sets_sha256"] != seal:
            raise SystemExit("the sets are not the ones that were checked")
        if args.step == "ask":
            _ask(triples, _order(triples, seal), kept["left_out"], asked, args.base)
        else:
            if args.margin is None:
                parser.error("judge needs --margin, fixed before the sets were opened")
            replies = json.loads((args.replies or asked).read_text(encoding="utf-8"))
            said = {name: row["reply"] if isinstance(row, dict) else row for name, row in replies.items()}
            print(json.dumps(judge_nouns(triples, said, kept["left_out"], margin=args.margin), indent=1))
    return 0


def _ask(triples: list[dict[str, Any]], order: list[str], left_out: dict[str, Any], place: Path, base: str) -> None:
    from tools.run_across_a_gap import say

    replies = json.loads(place.read_text(encoding="utf-8")) if place.exists() else {}
    for name in order:
        if name in replies or name.split(":")[0] in left_out:
            continue
        began = time.monotonic()
        reply = say(_problem(triples, name), f"nouns-{uuid.uuid4().hex[:10]}", seconds=2700.0, base=base)
        replies[name] = {"reply": reply, "seconds": round(time.monotonic() - began, 2)}
        _write(place, replies)
        print(len(replies), name, replies[name]["seconds"], flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
