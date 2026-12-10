#!/usr/bin/env python3
"""How well she plays worlds that do not wait, against a player pressing keys at random.

Each world in tests/fixtures/worlds_that_move is a small canvas game served to
a headless browser. She is given what any player gets: pictures of the canvas,
keys and clicks, and the list of keys a player is usually told about. The
game's own tally (``window.__world``) is read only to say how it went.

    python tools/measure_playing_as_it_happens.py paddle catch --seconds 60
    python tools/measure_playing_as_it_happens.py --held-out --seeds 1 2 3
    python tools/measure_playing_as_it_happens.py --from-the-games --seconds 90

Worlds are split in two. Work on the play stack is done against the first
set; the second is run only once the code is fixed, and a change made for a
failure there is checked against every world before it ships.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

WORLDS = ROOT / "tests" / "fixtures" / "worlds_that_move"
WORKED_ON = ["paddle", "catch"]
HELD_OUT = ["dodge", "shooter", "collect", "gallery"]
#: Worlds made from the 56 games' own words (docs/design-docs/THE_56_GAMES_AND_WHAT_THEY_ASK.md), a mechanic each that
#: no world above had: shots aimed and sent, throws led at a walker, a tower of one colour, a spell of arrows, cards, a
#: floor covered, two of hers switched between, a car steered by its heading, a launch timed with a meter, tops let go,
#: boxes carried to make steps, arrows joined chute to bucket, words typed, a well of falling tiles. The second set is
#: run only after a change made for the first, as above.
FROM_THE_GAMES = ["putt", "foodfight", "tower", "simon", "pairs", "paint", "switch", "steps", "pipes", "ask"]
FROM_THE_GAMES_HELD_OUT = ["tops", "launch", "bump", "tiles"]
TOLD_KEYS = ["up", "down", "left", "right", "space"]
_KEY = {"up": "ArrowUp", "down": "ArrowDown", "left": "ArrowLeft", "right": "ArrowRight", "space": "Space"}


class _Page:
    """Eyes and hands on one canvas in a page."""

    def __init__(self, page, box, *, observations="pixels"):
        self.page, self.box = page, box
        self.clip = {"x": box[0], "y": box[1], "width": box[2], "height": box[3]}
        self.frames = None
        if observations == "drawing":
            from core.perception.frames_as_they_are_drawn import CanvasFrames

            self.frames = CanvasFrames(page)

    async def look(self):
        from core.perception.picture_arithmetic import decode

        if self.frames is not None:
            observed = await self.frames.look(self.clip)
            if observed is not None:
                return observed

        try:
            data = await self.page.screenshot(clip=self.clip, type="jpeg", quality=80)
        except Exception:  # noqa: BLE001 - a closed page ends the run
            return None
        at = time.monotonic()
        picture = decode(data)
        return (picture, at) if picture is not None else None

    async def down(self, key):
        if key == "mouse":
            # As her hands press the mouse button as a key (core/skills/screen_pursuit_as_it_happens.py).
            await self.point(0.5, 0.6)
            await self.page.mouse.down()
            return
        await self.page.keyboard.down(_KEY.get(key, key))

    async def up(self, key):
        if key == "mouse":
            await self.page.mouse.up()
            return
        await self.page.keyboard.up(_KEY.get(key, key))

    async def tap(self, key):
        if key == "mouse":
            await self.click(0.5, 0.6)
            return
        # As her own hands tap (core/skills/keys_tapped_as_a_hand_taps.py): held a moment, let go of while she goes on.
        if getattr(self, "_taps", None) is None:
            from core.skills.keys_tapped_as_a_hand_taps import KeysTapped

            self._taps = KeysTapped(self.page.keyboard.down, self.page.keyboard.up)
        await self._taps.tap(_KEY.get(key, key))

    async def click(self, x, y):
        await self.page.mouse.click(self.box[0] + x * self.box[2], self.box[1] + y * self.box[3])

    async def point(self, x, y):
        await self.page.mouse.move(self.box[0] + x * self.box[2], self.box[1] + y * self.box[3])


async def _random_player(eyes, seconds):
    began = time.monotonic()
    held = ""
    while time.monotonic() - began < seconds:
        if held:
            await eyes.up(held)
        held = random.choice(TOLD_KEYS + [""])
        if held:
            await eyes.down(held)
        if random.random() < 0.3:
            await eyes.click(random.random(), random.random())
        await asyncio.sleep(0.25)
    if held:
        await eyes.up(held)
    return {"ended": "out of time"}


#: A page's clocks run slower by a factor: its frames, its timers and its time all go at a share of the wall's, so a
#: machine slower than the one she is meant for sees the world as that one would. What she does is at her own speed.
_SLOWED = """
(() => {
  const K = %s, realNow = performance.now.bind(performance), began = realNow(), realDate = Date.now.bind(Date);
  const dateBegan = realDate(), slow = () => began + (realNow() - began) / K;
  Object.defineProperty(performance, "now", { value: slow, configurable: true });
  Date.now = () => dateBegan + (realDate() - dateBegan) / K;
  const raf = window.requestAnimationFrame.bind(window);
  window.requestAnimationFrame = (fn) => raf(() => fn(slow()));
  const later = window.setTimeout.bind(window), every = window.setInterval.bind(window);
  window.setTimeout = (fn, ms, ...rest) => later(fn, (ms || 0) * K, ...rest);
  window.setInterval = (fn, ms, ...rest) => every(fn, (ms || 0) * K, ...rest);
})();
"""


async def _one(browser, world, seed, seconds, player, observations="pixels", code=False, slowed=1.0):
    from core.agency.playing_as_it_happens import play_as_it_happens
    from core.perception.what_the_pixels_show import recognize_text

    page = await browser.new_page(viewport={"width": 800, "height": 600})
    if slowed != 1.0:
        await page.add_init_script(_SLOWED % float(slowed))
    # A world may carry its own settings after its name: "jump&click=1".
    name, _, extra = world.partition("&")
    await page.goto(f"file://{WORLDS / (name + '.html')}?start=1&seed={seed}" + (f"&{extra}" if extra else ""))
    await asyncio.sleep(0.3)
    box = await page.evaluate(
        "(() => { const r = document.querySelector('canvas').getBoundingClientRect();"
        " return [r.left, r.top, r.width, r.height]; })()"
    )
    eyes = _Page(page, box, observations=observations)
    # What a player reads on the title screen before playing: the game's rules.
    from core.agency.playing_as_it_happens import controls_named_in

    rules = " ".join(await page.evaluate("__world.game.rules"))
    keys, pointer_first = controls_named_in(rules)
    # And as the guide to the place reads its words (core/skills/screen_pursuit_as_it_happens.py): where the pointer is
    # pressed to act ("click to jump"), its button is one of her keys and what follows the mouse is not her.
    from core.cognition.a_guide_to_a_place import THE_GUIDE, TOLD, Guide, pointer_acts

    guide = Guide(place=world)
    guide.take_in(TOLD, rules)
    if code:
        # What its code says, read as her browser reads a page's programs (core/skills/sovereign_browser_the_program.py).
        from core.skills.sovereign_browser_the_program import read_what_the_page_runs

        guide.take_in_program(await read_what_the_page_runs(page))
    THE_GUIDE.set(guide)
    if pointer_acts(guide):
        keys, pointer_first = [*keys, "mouse"], False
    began = time.monotonic()
    stretches, keep = [], {}
    # As live play finds a world that waits for her, by a key held and the world going (screen_pursuit_as_it_happens).
    waits = False
    while time.monotonic() - began < seconds:
        left = seconds - (time.monotonic() - began)
        if player == "her":
            stretch = await play_as_it_happens(
                eyes.look, eyes, keys=keys, seconds=left, read_words=recognize_text, keep=keep,
                pointer_first=pointer_first, told=rules, waits_for_her=waits,
            )
        else:
            stretch = await _random_player(eyes, left)
        stretches.append(stretch)
        print(f"a stretch ended: {stretch.get('ended')}", flush=True)
        waits = waits or "has moved" in str(stretch.get("ended") or "")
        state = await page.evaluate("__world.state")
        if state != "play" and time.monotonic() - began < seconds:
            from core.skills.screen_pursuit_as_it_happens import begin_run

            begin_run(keep)
            await page.evaluate("__world.begin()")
    tally = await page.evaluate(
        "(() => { const w = __world; return {state: w.state, score: w.score, lives: w.lives,"
        " losses: w.losses || 0, games: w.games, ended: w.ended, mine: w.mine, theirs: w.theirs,"
        " returns: w.returns, caught: w.caught, opened: w.game.opened, painted: w.painted}; })()"
    )
    if eyes.frames is not None:
        await eyes.frames.close()
    await page.close()
    elapsed_s = time.monotonic() - began
    return {"world": world, "seed": seed, "player": player, "observations": observations,
            "tally": tally, "stretches": stretches, "elapsed_s": elapsed_s,
            "run_measurements": _run_measurements(tally, stretches, elapsed_s)}


def _run_measurements(tally, stretches, elapsed_s):
    """Count recorded rounds once and include a partial round only while it is open."""
    completed = sum(round_["score"] for round_ in tally["ended"])
    score = completed + (tally["score"] if tally["state"] == "play" else 0)
    observations = Counter()
    for stretch in stretches:
        observations.update(stretch.get("observations", {}))
    pictures = sum(stretch.get("pictures", 0) for stretch in stretches)
    fps = round(pictures / elapsed_s, 1) if elapsed_s > 0 and any("pictures" in s for s in stretches) else None
    return {"score": score, "completed_score": completed, "fps": fps, "observations": dict(observations)}


async def main(argv):
    from playwright.async_api import async_playwright

    parser = argparse.ArgumentParser()
    parser.add_argument("worlds", nargs="*")
    parser.add_argument("--held-out", action="store_true")
    parser.add_argument("--from-the-games", action="store_true", help="the worlds made from the 56 games' words")
    parser.add_argument("--seeds", nargs="*", type=int, default=[1])
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--players", nargs="*", default=["her", "random"])
    parser.add_argument("--out", default="")
    parser.add_argument("--observations", choices=["pixels", "drawing"], default="pixels")
    parser.add_argument("--code", action="store_true", help="her guide holds what the page's code says, as her browser reads it")
    parser.add_argument("--slowed", type=float, default=1.0,
                        help="the world's clocks run this many times slower than the wall: her machine as that much faster")
    args = parser.parse_args(argv)
    if args.from_the_games:
        worlds = args.worlds or (FROM_THE_GAMES_HELD_OUT if args.held_out else FROM_THE_GAMES)
    else:
        worlds = args.worlds or (HELD_OUT if args.held_out else WORKED_ON)
    results = []
    async with async_playwright() as playwright:
        from core.capabilities.phantom_browser import _chromium_graphics_arguments

        browser = await playwright.chromium.launch(headless=True, args=_chromium_graphics_arguments())
        for world in worlds:
            for seed in args.seeds:
                for player in args.players:
                    result = await _one(browser, world, seed, args.seconds, player, args.observations, args.code,
                                        args.slowed)
                    results.append(result)
                    last = result["stretches"][-1] if result["stretches"] else {}
                    measured = result["run_measurements"]
                    print(json.dumps({
                        "world": world, "seed": seed, "player": player, "code": args.code, "slowed": args.slowed,
                        "tally": result["tally"],
                        "run_measurements": measured,
                        "stretches": len(result["stretches"]),
                        "learned": last.get("learned"), "hers": last.get("hers"),
                        "fires": last.get("fires"), "fps": measured["fps"],
                        "observations": measured["observations"],
                        "said": [line for s in result["stretches"] for line in s.get("said", [])][:8],
                    }), flush=True)
        await browser.close()
    return results


def _write(results, out):
    if out:
        Path(out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    _out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ""
    _write(asyncio.run(main(sys.argv[1:])), _out)
