#!/usr/bin/env python3
"""Draw what she sees before a move: where she and each thing can be and how soon, who is first where, what stands in
whose path (core/cognition/where_each_can_be.py).

Two pictures:

    tools/draw_where_each_can_be.py board --fen "q3r2k/8/8/8/B3N3/8/8/R3K3 w - - 0 1" --out board.png
    tools/draw_where_each_can_be.py world --world stomp --seconds 40 --slowed 3 --out world.png

``board`` draws a chess or draughts position for the side to move: each piece's moves as lines, squares shaded by which
side is there first, squares both can reach in one move ringed, her pieces in their path ringed red, a piece held
where it stands by what it stands in the way of in yellow, and a piece whose leaving opens a way for another of hers
in green. ``world`` plays her in one of the moving worlds (tests/fixtures/worlds_that_move, her eyes off, with no
model loaded) and draws, from what she tracked, the last moment something that costs her could be where she stood:
the cells she could be in over the moment shaded by how soon (green where she is first, red where something that
costs her is), each thing's ways as arrows as long as it could go in the moment, and the way she chose.
"""
from __future__ import annotations

import argparse
import asyncio
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

CELL = 72
HERS, THEIRS, BOTH, HELD, OPENS = (70, 130, 230), (220, 70, 60), (150, 70, 200), (240, 200, 40), (60, 190, 90)


def _board(args: argparse.Namespace) -> None:
    from core.agency.where_pieces_can_meet import what_she_sees_on_a_board
    from tests.fixtures.a_game_of_pieces_to_learn import CHESS, DRAUGHTS, from_fen

    family = DRAUGHTS if args.family == "draughts" else CHESS
    position = from_fen(args.fen)
    side = position.turn if args.side is None else args.side
    worth = {"P": 1.0, "N": 3.0, "B": 3.0, "R": 5.0, "Q": 9.0, "M": 1.0, "K": 3.0}
    seen = what_she_sees_on_a_board(family, position, side, horizon=2, worth=worth)
    rows, columns = family.rows, family.columns
    image = Image.new("RGB", (columns * CELL, rows * CELL + 70), (250, 250, 250))
    draw = ImageDraw.Draw(image, "RGBA")

    def middle(square):
        r, c = square
        return c * CELL + CELL / 2, (rows - 1 - r) * CELL + CELL / 2

    def box(square, grow=0):
        x, y = middle(square)
        return (x - CELL / 2 + grow, y - CELL / 2 + grow, x + CELL / 2 - grow, y + CELL / 2 - grow)

    for r in range(rows):
        for c in range(columns):
            draw.rectangle(box((r, c)), fill=(235, 225, 205) if (r + c) % 2 else (180, 150, 120))
    overlay = seen.seen
    for square, who in overlay.first.items():
        mine = position.cells.get(who, (None,))[0] == side
        soon = min(overlay.hers.get(square, math.inf), *(f.get(square, math.inf) for f in seen.fields.values()))
        alpha = 90 if soon <= 1 else 45
        draw.rectangle(box(square), fill=(*(HERS if mine else THEIRS), alpha))
    # Squares both sides can be on in one move: where an exchange can happen.
    hers_one = {sq for who, f in seen.fields.items() if position.cells[who][0] == side for sq, t in f.items() if t == 1}
    theirs_one = {sq for who, f in seen.fields.items() if position.cells[who][0] != side for sq, t in f.items() if t == 1}
    for square in hers_one & theirs_one:
        draw.rectangle(box(square, 3), outline=(*BOTH, 255), width=4)
    for who, field in seen.fields.items():
        colour = HERS if position.cells[who][0] == side else THEIRS
        for square, t in field.items():
            if t == 1:
                draw.line([middle(who), middle(square)], fill=(*colour, 110), width=2)
    for mine in overlay.in_its_path:
        draw.ellipse(box(mine, 6), outline=(*THEIRS, 255), width=5)
    for held, (by, onto) in seen.held.items():
        draw.ellipse(box(held, 12), outline=(*HELD, 255), width=5)
        draw.line([middle(by), middle(onto)], fill=(*HELD, 200), width=3)
    for own, (lets, onto) in seen.opened.items():
        draw.ellipse(box(own, 18), outline=(*OPENS, 255), width=5)
        for target in onto:
            draw.line([middle(lets), middle(target)], fill=(*OPENS, 200), width=3)
    for square, (owner, letter) in position.cells.items():
        x, y = middle(square)
        fill = (255, 255, 255) if owner == 0 else (20, 20, 20)
        draw.ellipse((x - 20, y - 20, x + 20, y + 20), fill=fill, outline=(90, 90, 90), width=2)
        draw.text((x - 4, y - 7), letter, fill=(20, 20, 20) if owner == 0 else (255, 255, 255))
    y0 = rows * CELL + 6
    lines = [f"side to move: {'white' if side == 0 else 'black'}; shaded: who is there first (blue hers, red theirs; "
             "darker in one move)",
             "purple ring: both sides there in one move; red ring: hers in their path; yellow: held in place (line: "
             "what it shields)", "green: hers whose moving opens a line (line: onto what)"]
    for i, line in enumerate(lines):
        draw.text((6, y0 + 20 * i), line, fill=(30, 30, 30))
    image.save(args.out)
    print(f"held: {seen.held}\nopened: {seen.opened}\nin their path: {dict(overlay.in_its_path)}\n"
          f"clean squares: {len(overlay.clean)}")


async def _play(world: str, seed: int, seconds: float, slowed: float) -> dict:
    from playwright.async_api import async_playwright

    import core.agency.imagining_ahead as imagining
    from core.capabilities.phantom_browser import _chromium_graphics_arguments
    from core.perception.what_things_look_like import LookingAtThings
    from tools.measure_playing_as_it_happens import _one

    # Her eyes are a vision model; none is loaded here.
    LookingAtThings.look = lambda self, *a, **k: False
    import core.perception.her_eyes as eyes

    async def no_look(*_a, **_k):
        return ""

    eyes.look_with_her_eyes = no_look
    kept: dict = {}
    planned = imagining.best_plan

    def watched(choosing, held, goal, **kw):
        best = planned(choosing, held, goal, **kw)
        seen = getattr(best, "seen", None)
        if best is not None and seen is not None and seen.in_its_path.get("her"):
            mine = choosing.mine
            # A moment once her presses are known to lift her shows her ways at their fullest.
            kept["moment" if getattr(choosing, "lifts", None) or "moment" not in kept else "earlier"] = {
                "seen": seen, "path": best.path, "shape": choosing.moves.shape,
                "her": (float(mine.x), float(mine.y), float(mine.w), float(mine.h), tuple(mine.colour)),
                "things": [(int(t.number), float(t.x), float(t.y), float(t.w), float(t.h), tuple(t.colour), int(t.kind),
                            (float(t.vx), float(t.vy))) for t in choosing.others()],
                "physics": choosing.physics, "costly": [n for n, w in zip(_numbers(choosing), _worths(choosing), strict=True)
                                                        if w < 0],
            }
        return best

    imagining.best_plan = watched
    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(headless=True, args=_chromium_graphics_arguments())
        try:
            result = await _one(browser, world, seed, seconds, "her", slowed=slowed)
        finally:
            await browser.close()
    kept["tally"] = result["tally"]
    return kept


def _numbers(choosing):
    return [int(t.number) for t in choosing.others()]


def _worths(choosing):
    from core.agency.what_meeting_things_does import AVOID, SHOOT

    return [-1.0 if choosing.stance(t) in (AVOID, SHOOT) else 0.0 for t in choosing.others()]


def _world(args: argparse.Namespace) -> None:
    import numpy as np

    from core.agency.the_ways_each_can_go import reach_of
    from core.cognition.where_each_can_be import Capability, Ranges

    os.environ.setdefault("AURA_STATE_ROOT", str(Path(args.out).resolve().parent / "state"))
    kept = asyncio.run(_play(args.world, args.seed, args.seconds, args.slowed))
    moment = kept.get("moment")
    if moment is None:
        print("nothing that costs her came near her in that time")
        return
    seen, (tall, wide) = moment["seen"], moment["shape"]
    scale = 4
    image = Image.new("RGB", (wide * scale, tall * scale + 60), (24, 26, 32))
    draw = ImageDraw.Draw(image, "RGBA")
    hx, hy, hw, hh, hcolour = moment["her"]
    most_out = max(seen.ways_out.values(), default=0) or 1
    for (column, row), when in seen.hers.items():
        margin = seen.margin.get((column, row), math.inf)
        colour = (60, 200, 90) if margin > 0 else (230, 60, 50)
        alpha = int(150 * (1.0 - when / max(seen.within, 1e-6))) + 40
        x0, y0 = column * hw * scale, row * hh * scale
        draw.rectangle((x0, y0, x0 + hw * scale, y0 + hh * scale), fill=(*colour, alpha), outline=(0, 0, 0, 60))
        # The ways out a place keeps: a bar along its foot as long as its share of the most any place keeps.
        share = seen.ways_out.get((column, row), 0) / most_out
        draw.line([(x0 + 2, y0 + hh * scale - 3), (x0 + 2 + (hw * scale - 4) * share, y0 + hh * scale - 3)],
                  fill=(250, 250, 250, 200), width=3)
    safest = seen.safest()
    if safest is not None:
        x0, y0 = safest[0] * hw * scale, safest[1] * hh * scale
        draw.rectangle((x0, y0, x0 + hw * scale, y0 + hh * scale), outline=(120, 220, 255, 255), width=3)
    for number, x, y, w, h, colour, kind, going in moment["things"]:
        out = number in seen.out_of_reach
        draw.rectangle(((x - w / 2) * scale, (y - h / 2) * scale, (x + w / 2) * scale, (y + h / 2) * scale),
                       fill=(*colour, 255), outline=(120, 120, 120, 255) if out else (255, 255, 255, 255), width=2)
        reach = reach_of(moment["physics"], kind, going, seen.within)
        if isinstance(reach, Ranges):
            # Where its middle could be at the end of the moment, or at the last it was seen to last.
            lasted = [row for row in reach.support if not np.isnan(row).any()]
            hull = Capability(reach.ways, lasted[-1]) if lasted else None
            stretch = 1.0
        else:
            hull, stretch = reach, seen.within
        if hull is not None and np.abs(hull.support).max(initial=0.0) > 0.0:
            corners = [((x + cx * stretch) * scale, (y + cy * stretch) * scale) for cx, cy in hull.corners()]
            unsure = number in seen.unsure
            draw.polygon(corners, fill=(255, 140, 120, 30) if not unsure else (160, 160, 160, 30),
                         outline=(255, 140, 120, 200) if not unsure else (160, 160, 160, 200))
    xs, ys = moment["path"]
    draw.line([(float(a) * scale, float(b) * scale) for a, b in zip(xs, ys, strict=True)], fill=(255, 255, 255, 230),
              width=3)
    draw.rectangle(((hx - hw / 2) * scale, (hy - hh / 2) * scale, (hx + hw / 2) * scale, (hy + hh / 2) * scale),
                   fill=(*hcolour, 255), outline=(255, 255, 0, 255), width=3)
    threats = seen.in_its_path.get("her", {})
    y0 = tall * scale + 6
    lines = [f"{args.world}: her cells over the next {seen.within:.1f} s (green: hers first; red: something costly is "
             "first; white bar: ways out kept; blue box: safest); outlines: where each thing's kind was seen to get by then "
             "(grey: ways not yet known)",
             f"could be where she stands: {', '.join(f'{n} in {t:.2f} s' for n, t in sorted(threats.items()))}; "
             f"can be nowhere she can: {sorted(seen.out_of_reach)}; cannot get out of the reach of: "
             f"{sorted(seen.unavoidable)}; white: the way she chose; "
             f"tally {kept['tally']['score']} scored, {kept['tally']['losses']} lost"]
    for i, line in enumerate(lines):
        draw.text((6, y0 + 20 * i), line, fill=(230, 230, 230))
    image.save(args.out)
    print("\n".join(lines))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="what", required=True)
    board = sub.add_parser("board")
    board.add_argument("--fen", required=True)
    board.add_argument("--family", default="chess", choices=("chess", "draughts"))
    board.add_argument("--side", type=int, default=None)
    board.add_argument("--out", required=True)
    world = sub.add_parser("world")
    world.add_argument("--world", default="stomp")
    world.add_argument("--seed", type=int, default=1)
    world.add_argument("--seconds", type=float, default=40.0)
    world.add_argument("--slowed", type=float, default=3.0)
    world.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    (_board if args.what == "board" else _world)(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
