#!/usr/bin/env python3
"""Whether a way to an end (core/agency/a_way_to_an_end.py) makes her reach what she is asked for in fewer acts.

Worlds of menus are made at random: screens of labels, each label an act that leads to another screen or back, and
somewhere a few levels in, one act whose screen says the end done ("Report exported" for "Export the report"). Beside
it are lures: the same thing done otherwise ("Report printed"), the same act said not done ("Report not exported"), an
act that failed ("Export failed"). She is put in each world three times, her map kept between, under two ways of
choosing: her map alone (what led on first, then what she has not tried), and the same with the way to the end taken
where there is one. First she goes about each world asked for nothing, the same for both, as a person who has used a
program before has. Then each time she is asked for something else the world does, and each counts the acts until the
screen says it done, within a budget.

The worlds a result is reported on are made from seeds it was not developed on (--seeds), and are not looked at first.

Usage:
    tools/measure_a_way_to_an_end.py --seeds 1000-1199
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: What can be asked for, as (the verb, its past participle, the thing).
DOINGS = [("export", "exported", "report"), ("save", "saved", "document"), ("send", "sent", "message"),
          ("archive", "archived", "email"), ("delete", "deleted", "draft"), ("upload", "uploaded", "photo"),
          ("print", "printed", "invoice"), ("publish", "published", "post"), ("share", "shared", "folder"),
          ("download", "downloaded", "file"), ("rename", "renamed", "project"), ("restore", "restored", "backup")]
MENU_WORDS = ["File", "Edit", "View", "Tools", "Account", "Settings", "Library", "Share", "Help", "Recent", "Options",
              "Advanced", "Display", "Media", "Profile", "Inbox", "Projects", "Storage", "Window", "Format"]
#: How many words of its own a screen's text has, besides its buttons, as a page has: her map knows a screen by its
#: words, and two that share half of them are one screen to it. Each is made at random, so no two pages share one.
OWN_WORDS = 6
BUDGET = 60
#: How many acts she first spends getting to know a world, asked for nothing, as a person who has used a program before
#: has: the same for both ways of choosing.
GETTING_TO_KNOW_IT = 300
EPISODES = 3


@dataclass
class World:
    """Screens of labels; each (screen, label) leads to a screen; one (screen, label) reaches the end."""

    screens: dict[int, list[str]] = field(default_factory=dict)
    #: What each screen says at its head, as a page names the section it is: read, and not a thing to press.
    headings: dict[int, str] = field(default_factory=dict)
    leads_to: dict[tuple[int, str], int] = field(default_factory=dict)
    #: What she is asked for, one each time she is put in the world, and the screen that says each done.
    asks: list[tuple[str, int]] = field(default_factory=list)


def a_world(seed: int) -> World:
    rng = random.Random(seed)

    def a_word() -> str:
        return "".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.choice((5, 6, 7))))
    doings = rng.sample(DOINGS, EPISODES)
    world = World()
    world.screens[0] = []
    world.headings[0] = "Home"
    paths = {0: "Home"}
    count = 1

    def new_screen(labels: list[str], heading: str) -> int:
        nonlocal count
        paths[count] = heading
        world.screens[count] = labels
        world.headings[count] = " ".join([heading, *(a_word() for _ in range(OWN_WORDS))])
        count += 1
        return count - 1

    # A tree of menus two or three deep, three or four labels on each, as a program's menus are.
    depth = rng.choice((2, 3))
    frontier = [0]
    leaves: list[int] = []
    for level in range(depth):
        following = []
        for screen in frontier:
            labels = rng.sample(MENU_WORDS, rng.choice((3, 4)))
            world.screens[screen] = [*world.screens[screen], *labels]
            for label in labels:
                child = new_screen(["Back"], f"{paths[screen]} {label}")
                world.leads_to[(child, "Back")] = screen
                world.leads_to[(screen, label)] = child
                (following if level < depth - 1 else leaves).append(child)
        frontier = following
    # What can be done there, each at a leaf of its own: what she will be asked for, one each time. Lures at others.
    places = rng.sample(leaves, len(leaves))
    for (verb, done, thing), leaf in zip(doings, places, strict=False):
        world.screens[leaf] = [*world.screens[leaf], f"{verb.capitalize()} {thing}"]
        said = new_screen([f"{thing.capitalize()} {done}", "OK"], "Done")
        world.leads_to[(leaf, f"{verb.capitalize()} {thing}")] = said
        world.leads_to[(said, "OK")] = 0
        world.asks.append((f"{verb.capitalize()} the {thing}.", said))
    rest = places[len(doings):]
    verb, done, thing = doings[0]
    others = [d for d in DOINGS if d not in doings]
    lure_screens = [(f"{verb.capitalize()} {thing} now", f"{thing.capitalize()} not {done}"),
                    (f"{verb.capitalize()} all", f"{verb.capitalize()} failed"),
                    *((f"{v.capitalize()} {thing}", f"{thing.capitalize()} {d}") for v, d, _t in rng.sample(others, 2))]
    for leaf, (label, said) in zip(rest, lure_screens, strict=False):
        world.screens[leaf] = [*world.screens[leaf], label]
        shown = new_screen([said, "OK"], "Notice")
        world.leads_to[(leaf, label)] = shown
        world.leads_to[(shown, "OK")] = 0
    return world


def _act(label: str) -> str:
    return f'click "{label}"'


def an_episode(world: World, leads, *, with_a_way: bool, ask: int = 0) -> int | None:
    """Acts until the screen says what she was asked for done, or None past the budget."""
    from core.agency.a_way_to_an_end import a_way_to
    from core.agency.where_things_lead import screen_words

    here = 0
    leads.looked(world.screens[here], world.headings[here])
    for made in range(1, BUDGET + 1):
        acts = [_act(label) for label in world.screens[here]]
        ordered = leads.in_order(acts)
        end, done_screen = world.asks[ask]
        way = a_way_to(end, leads) if with_a_way else None
        act = way[0] if way and way[0] in acts else ordered[0]
        words = screen_words(world.screens[here], world.headings[here])
        leads.took(act, words)
        label = act[len('click "'):-1]
        there = world.leads_to.get((here, label), here)
        leads.looked(world.screens[there], world.headings[there])
        leads.acted(act, there != here, words)
        here = there
        if here == done_screen:
            return made
    return None


def getting_to_know(world: World, leads) -> None:
    """She goes about the world asked for nothing, by her map alone, for GETTING_TO_KNOW_IT acts."""
    from core.agency.where_things_lead import screen_words

    here = 0
    leads.looked(world.screens[here], world.headings[here])
    for _ in range(GETTING_TO_KNOW_IT):
        acts = [_act(label) for label in world.screens[here]]
        act = leads.in_order(acts)[0]
        words = screen_words(world.screens[here], world.headings[here])
        leads.took(act, words)
        there = world.leads_to.get((here, act[len('click "'):-1]), here)
        leads.looked(world.screens[there], world.headings[there])
        leads.acted(act, there != here, words)
        here = there


def run(seed: int) -> dict:
    from core.agency.where_things_lead import WhereThingsLead

    world = a_world(seed)
    out = {"seed": seed, "asks": [end for end, _screen in world.asks]}
    for arm, with_a_way in (("her map alone", False), ("with a way to the end", True)):
        leads = WhereThingsLead()
        getting_to_know(world, leads)
        out[arm] = [an_episode(world, leads, with_a_way=with_a_way, ask=ask) for ask in range(len(world.asks))]
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="1000-1199")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    from core.cognition.evidence_relevance import prewarm_evidence_relevance
    from core.language.english_grammar import prewarm_english_grammar

    prewarm_english_grammar()
    try:
        prewarm_evidence_relevance()
    except RuntimeError as why:  # not a failure: the reader of ends needs the grammar, and her encoder only for ways
        print(f"her encoder is not here ({why}); the ends are read by their grammar")
    first, last = (int(x) for x in args.seeds.split("-"))
    runs = [run(seed) for seed in range(first, last + 1)]
    summary = {}
    for arm in ("her map alone", "with a way to the end"):
        for episode in range(EPISODES):
            acts = [r[arm][episode] for r in runs]
            reached = [a for a in acts if a is not None]
            summary[f"{arm}, time {episode + 1}"] = {
                "reached": f"{len(reached)}/{len(acts)}",
                "median acts": statistics.median(reached) if reached else None}
    if args.json:
        print(json.dumps({"summary": summary, "runs": runs}, indent=2))
    else:
        for name, figures in summary.items():
            print(f"{name:<34} reached {figures['reached']:<9} median acts {figures['median acts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
