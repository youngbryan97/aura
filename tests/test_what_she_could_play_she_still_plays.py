"""Each small world she has once finished is finished again, and in hardly more acts.

LIVE 2026-12-25: a part that learned what a key does to a thing beside her kept her from finding out that she had taken hold of it. A game
she had finished two stages of was finished in none, and every test of the parts passed. So what the parts come to is held here: the act
at which each stage of a world was finished.
"""
from __future__ import annotations

import importlib
import os
import pkgutil
import subprocess
import sys
from pathlib import Path

import pytest

import tests.fixtures
from core.agency.a_world_seen_in_parts import WorldSeenInParts

pytestmark = pytest.mark.unit

#: The act at which she finished each stage, as last measured. A better run may take their place, a worse one not.
FINISHED_AT = {
    "against": [8, 53], "bars": [4, 14], "barter": [17, 30], "belts": [10, 23], "blinks": [36, 53], "boots": [12, 27], "boxfall": [13, 23],
    "bridge": [14, 26, 44], "buttons": [11, 18, 27], "cannon": [19, 59], "cards": [9, 59], "carry": [6, 12, 20], "catch": [13, 24],
    "cellar": [7, 20, 33, 49], "chart": [34, 82], "chosen": [29, 41], "copies": [16, 35], "copy": [3, 9, 14], "counts": [13, 38],
    "cover": [15, 28, 47], "cracks": [13, 28], "crew": [24, 64], "crush": [13, 24], "cursor": [17, 28], "cuts": [22, 44], "dark": [34, 49],
    "dark again": [13, 42], "dial": [26, 37], "differs": [3, 7], "dig": [13, 24], "dipped": [12, 27, 54], "dizzy": [14, 27],
    "door": [15, 32, 49], "drops": [11, 23], "dyed": [20, 41], "dyes": [12, 26], "dyeworks": [25, 47, 55, 78], "eater": [34, 82], "falls": [17, 25, 36],
    "fetch": [24, 66], "fifteen": [7, 10, 11], "fill": [11, 20], "fits": [11, 20], "flees": [9, 54], "flips": [13, 26],
    "flips again": [30, 69], "floats": [18, 28], "folds": [11, 31], "follower": [40, 56], "forms": [12, 40], "fuel": [14, 26],
    "fuel again": [77, 121], "gap": [4, 19], "gather": [14, 30, 44], "gears": [36, 40], "grows": [11, 23], "halves": [4, 14], "handsin": [35, 39],
    "harm": [16, 29, 43], "heights": [3, 13, 18], "hollow": [5, 11], "hops": [7, 11], "house": [10, 23, 43, 64], "hunted": [21, 30, 40],
    "inturn": [15, 39], "joined": [8, 20], "keys": [13, 50], "kicks": [7, 29], "knobs": [11, 18, 33], "lamps": [17, 33], "leaps": [10, 17],
    "levers": [35, 58], "lift": [13, 24], "lights": [13, 14, 16], "lines": [18, 45], "locks": [11, 39, 53], "longer": [15, 32],
    "lowest": [15, 44], "match": [5, 10, 19], "maze": [14, 18, 28], "merge": [3, 8, 22], "mirror": [16, 27], "mirrored": [8, 15],
    "mixes": [15, 27], "nightkeys": [41, 87], "odd": [1, 14, 15], "once": [17, 36], "oneway": [10, 19, 32], "onward": [13, 30],
    "order": [3, 7, 12], "overlay": [10, 23], "pads": [9, 16, 19], "paint": [18, 35, 52], "paints": [33, 42], "plate": [22, 41],
    "pulled": [23, 44], "push": [6, 14, 31], "rack": [11, 30, 41], "rays": [17, 30], "reels": [5, 20], "rises": [16, 21], "road": [28, 47],
    "rolls": [13, 23],
    "rows": [14, 19, 21], "same": [3, 8, 24], "shoots": [12, 37], "sinks": [45, 59], "sizes": [8, 16], "slide": [7, 13, 17],
    "snake": [15, 29], "sprouts": [17, 38, 68, 91], "stamps": [12, 23], "steers": [18, 47], "steps": [21, 51], "sums": [14, 30],
    "swap": [4, 14, 20], "switches": [15, 28, 46], "tally": [10, 14], "tilts": [4, 14], "toggles": [22, 67], "told": [6, 11, 13],
    "toll": [28, 70], "trail": [23, 43], "train": [9, 32], "tumbled": [3, 46], "turned": [19, 28], "turned again": [10, 33],
    "turnstile": [11, 22], "twins": [6, 9], "twists": [5, 8], "upside": [15, 26], "vault": [12, 38], "weights": [37, 39], "wind": [9, 17],
    "works": [10, 30, 41, 85], "wraps": [27, 52],
}
#: Which of two things she tries first may turn on a small matter, and each stage begins anew: so many acts more are no loss of anything known.
MORE_BY = 1.25


def _worlds():
    """Every small world there is, by name; the second of a name is that name "again"."""
    found = {}
    for module in pkgutil.iter_modules(tests.fixtures.__path__):
        if "that_wait" in module.name:
            for name, value in vars(importlib.import_module(f"tests.fixtures.{module.name}")).items():
                if name.isupper() and isinstance(value, dict) and value and all(isinstance(one, type) for one in value.values()):
                    for called, world in value.items():
                        if world not in found.values():
                            found[f"{called} again" if called in found else called] = world
    return found


ALL = _worlds()


def _played(name, most):
    """What she did, act by act, and at which act each stage ended."""
    world = ALL[name]()
    her, ends, did = WorldSeenInParts(keys=world.keys, presses=world.presses), [], []
    her.see(world.draw(), 0)
    while not world.won and world.acts < most:
        if (act := her.next()) is None:
            break
        did.append((act.key, act.at))
        was = world.stage
        world.act(act.key, act.at)
        if world.stage != was or world.won:
            ends.append(world.acts)
        if world.won:
            break
        if act.key == "restart":
            her.see(world.draw(), world.stage)
            continue
        her.acted(act, world.draw(), world.stage, world.over)
        if world.over:
            world.act("restart")
            her.see(world.draw(), world.stage)
    return ends, did, her.why


@pytest.mark.parametrize("name", list(FINISHED_AT))
def test_it_is_finished_as_soon_as_before(name):
    most = int(FINISHED_AT[name][-1] * MORE_BY) + 1
    ends, _did, why = _played(name, most)
    assert len(ends) == len(FINISHED_AT[name]), f"{ends} within {most} acts, before {FINISHED_AT[name]}, last for: {why}"


#: Worlds in which she presses, carries, counts, matches and writes, and which take little time.
IN_EVERY_PROCESS = ("knobs", "sums", "copy", "stamps", "door", "reels")


def test_she_plays_the_same_way_in_every_process():
    """The order of a set of names changes from one process to the next, and a choice that rests on it is made by chance."""
    play = f"from {__name__} import _played\nfor name in {IN_EVERY_PROCESS}: print(name, _played(name, 60))"
    ran = [subprocess.run([sys.executable, "-c", play], env={**os.environ, "PYTHONHASHSEED": seed}, cwd=Path(__file__).parents[1],
                          capture_output=True, text=True, timeout=300, check=True).stdout for seed in ("1", "2", "3")]
    played = [[line for line in one.splitlines() if line.startswith(IN_EVERY_PROCESS)] for one in ran]
    assert len(played[0]) == len(IN_EVERY_PROCESS)
    assert played[0] == played[1] == played[2]
