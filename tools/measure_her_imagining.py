"""Measure her ways of imagining on links she holds and that are hidden from them (F26).

For every element she holds with two links or more, one link is hidden, drawn with a fixed seed. Each way is run once
on what is left, with that element as its spark, and is asked whether it proposes the hidden link. Beside each way
stand two others that guess the same number of links:

- paired at random, as ontological_play pairs two concepts: another element drawn with no reason, and its links;
- the most common: the links most of her elements carry.

Nothing is written. The stores are read as her runtime reads them, through what_is_not_to_be_read. Where a part holds
more elements than ``--cases`` (her source holds one for each of some 12,000 modules), that many are drawn from it with
the seed.

With ``--starts N``, each way of starting (``STARTS``) is measured instead: N sparks drawn by each, every way of
imagining tried from each spark, and how many of the ideas held beyond chance and how many differed.

With ``--boards``, her ideas about kinds on her boards are tried as the board tries them (``shown_since``): each thing a
kind was seen to do is hidden in turn, as if the board had not yet shown it, each way imagines from that kind, and what
it proposes is ranked against everything else any kind there could do and had not been shown. Beside each way, as many
links drawn at random from what the board's kinds do, and the most common of those.

    python tools/measure_her_imagining.py [--seed N] [--cases N] [--starts N | --boards] [--json PATH]
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from core.agency import trying_on_her_board as on_her_board  # noqa: E402
from core.agency import what_she_imagines as imagining  # noqa: E402


def _without(held: imagining.Held, name: imagining.Name, hidden: imagining.Link) -> imagining.Held:
    element = held.elements[name]
    kept = imagining.Element(element.part, element.key, element.about, element.links - {hidden}, element.came_from)
    return imagining.Held([kept if e.name == name else e for e in held.elements.values()])


def _most_common(held: imagining.Held, spark: imagining.Element, size: int) -> set:
    ranked = sorted(held.carrying, key=lambda link: (-len(held.carrying[link]), link))
    return set([link for link in ranked if link not in spark.links][:size])


def _paired_at_random(held: imagining.Held, spark: imagining.Element, size: int, rng: random.Random) -> set:
    other = rng.choice(sorted(name for name in held.elements if name != spark.name))
    offered = sorted(held.elements[other].links - spark.links)
    rng.shuffle(offered)
    return set(offered[:size])


def measure(seed: int, cases_per_part: int | None = None) -> dict:
    holding = imagining.what_she_holds()
    if holding is None:
        raise SystemExit("what is not to be read could not be told: nothing was read")
    held = holding.held
    rng = random.Random(seed)
    cases = [(name, rng.choice(sorted(e.links))) for name, e in sorted(held.elements.items()) if len(e.links) >= 2]
    if cases_per_part is not None:
        by_part: dict[str, list] = collections.defaultdict(list)
        for case in cases:
            by_part[case[0][0]].append(case)
        cases = [case for part in sorted(by_part) for case in
                 (by_part[part] if len(by_part[part]) <= cases_per_part else rng.sample(by_part[part], cases_per_part))]
    rows: dict[tuple[str, str], dict[str, list]] = collections.defaultdict(lambda: collections.defaultdict(list))
    for name, hidden in cases:
        without = _without(held, name, hidden)
        spark = without.elements[name]
        for way, make in imagining.WAYS.items():
            idea = make(spark, without, random.Random(rng.random()))
            row = rows[(name[0], way)]
            if idea is None:
                row["none"].append(1)
                continue
            size = len(idea.proposes)
            row["size"].append(size)
            row["hit"].append(hidden in idea.proposes)
            row["common"].append(hidden in _most_common(without, spark, size))
            row["random"].append(hidden in _paired_at_random(without, spark, size, random.Random(rng.random())))
            row["beyond chance"].append(imagining.holds(idea, without) > imagining.chance(idea, without))
    out = {"seed": seed, "cases": collections.Counter(n[0] for n, _ in cases), "not read": holding.unread, "ways": {},
           "cases drawn per part": cases_per_part}
    for (part, way), row in sorted(rows.items()):
        ideas = len(row["hit"])
        out["ways"][f"{part} / {way}"] = {
            "cases": ideas + len(row["none"]), "ideas": ideas,
            "found the hidden link": sum(row["hit"]), "most common found it": sum(row["common"]),
            "paired at random found it": sum(row["random"]), "said to hold beyond chance": sum(row["beyond chance"]),
            "links proposed, median": statistics.median(row["size"]) if row["size"] else 0,
        }
    return out


def measure_starts(seed: int, sparks: int) -> dict:
    holding = imagining.what_she_holds()
    if holding is None:
        raise SystemExit("what is not to be read could not be told: nothing was read")
    held = holding.held
    doing = imagining.what_she_is_doing(held, holding.times)
    out: dict = {"seed": seed, "not read": holding.unread, "named by her acts": len(doing), "starts": {}}
    for way, start in imagining.STARTS.items():
        rng = random.Random(seed)
        row: collections.Counter = collections.Counter()
        parts: collections.Counter = collections.Counter()
        distinct = set()
        for _ in range(sparks):
            spark = start(held, rng, doing)
            if spark is None:
                row["no spark"] += 1
                continue
            parts[spark.part] += 1
            for make in imagining.WAYS.values():
                idea = make(spark, held, random.Random(rng.random()))
                if idea is not None:
                    row["ideas"] += 1
                    row["held beyond chance"] += imagining.holds(idea, held) > imagining.chance(idea, held)
                    distinct.add(idea.id)
        out["starts"][way] = {"sparks by part": dict(parts), "ideas": row["ideas"],
                              "held beyond chance": row["held beyond chance"], "distinct ideas": len(distinct),
                              "no spark": row["no spark"]}
    return out


def measure_boards(seed: int) -> dict:
    holding = imagining.what_she_holds()
    if holding is None:
        raise SystemExit("what is not to be read could not be told: nothing was read")
    held = holding.held
    rng = random.Random(seed)
    boards: dict[str, set] = collections.defaultdict(set)
    for e in held.elements.values():
        if e.part == "board":
            boards[e.key.partition("/")[0]] |= {(e.key, rel, target) for rel, target in e.links}
    ranks: dict[str, list[float]] = collections.defaultdict(list)
    for _, seen in sorted(boards.items()):
        ways = sorted({(rel, target) for _, rel, target in seen})
        for hidden in sorted(seen):
            name = ("board", hidden[0])
            without = _without(held, name, hidden[1:])
            spark = without.elements.get(name)
            if spark is None:
                continue
            then = seen - {hidden}
            for way, make in imagining.WAYS.items():
                idea = make(spark, without, random.Random(rng.random()))
                if idea is None or not idea.proposes:
                    continue
                size = len(idea.proposes)
                guesses = {
                    way: idea.proposes,
                    f"at random, as many as {way}": set(rng.sample([w for w in ways if w not in spark.links],
                                                                   min(size, len([w for w in ways if w not in spark.links])))),
                    f"most common, as many as {way}": _most_common(without, spark, size),
                }
                for label, links in guesses.items():
                    came = on_her_board.shown_since({(hidden[0], rel, target) for rel, target in links}, then, seen)
                    if "rank" in came:
                        ranks[label].append(came["rank"])
    return {"seed": seed, "not read": holding.unread, "boards": len(boards),
            "links": sum(len(seen) for seen in boards.values()),
            "ranks": {label: {"tried": len(values), "mean rank": round(statistics.fmean(values), 3),
                              "above the middle": sum(v > 0.5 for v in values)}
                      for label, values in sorted(ranks.items())}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cases", type=int, default=None, help="at most this many cases from each part")
    parser.add_argument("--starts", type=int, default=None, help="measure each way of starting from this many sparks")
    parser.add_argument("--boards", action="store_true", help="try her ideas about kinds on her boards as the board would")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.boards:
        result = measure_boards(args.seed)
        if args.json:
            args.json.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"boards: {result['boards']}, links: {result['links']}; not read: {sorted(result['not read'])}")
        for label, row in result["ranks"].items():
            print(f"{label:40s} {row}")
        return 0
    if args.starts:
        result = measure_starts(args.seed, args.starts)
        if args.json:
            args.json.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
        print(f"named by her acts: {result['named by her acts']}; not read: {sorted(result['not read'])}")
        for way, row in result["starts"].items():
            print(f"{way:18s} {row}")
        return 0
    result = measure(args.seed, args.cases)
    if args.json:
        args.json.write_text(json.dumps(result, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"cases by part: {dict(result['cases'])}; not read: {sorted(result['not read'])}")
    print(f"{'part / way':28s} {'cases':>6s} {'ideas':>6s} {'found':>6s} {'common':>7s} {'random':>7s} {'held':>5s} "
          f"{'size':>5s}")
    for name, row in result["ways"].items():
        print(f"{name:28s} {row['cases']:6d} {row['ideas']:6d} {row['found the hidden link']:6d} "
              f"{row['most common found it']:7d} {row['paired at random found it']:7d} "
              f"{row['said to hold beyond chance']:5d} {row['links proposed, median']:5}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
