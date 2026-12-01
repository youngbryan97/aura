"""Ways a thing moves in a game that she made herself, kept and offered to every game after, as the world engine's own are.

Bryan, 30 November 2026: "we need to generalize. not keep her to only certain apps. the point is the general ability." The
world engine (core/making/pieces/kits.js) moves things in the ways it was built with. Where a game asks for one it has not,
the design says how, in a few words; her model writes it as one function under the engine's contract; the system tries it in
a page; and once it holds, it is kept here and becomes a way any later game can be made with, chosen from by name as the
engine's own are. So what the engine can do grows from her own work, each piece of it checked, and her model decides none of
whether it is kept.
"""
from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Making.HerWays")

__all__ = ["CONTRACT", "BUILT_IN", "Way", "asked_for", "checked", "kept", "keep", "named"]

#: The ways the world engine moves a thing by itself, as it was built.
BUILT_IN = ("stays", "falls", "comes at the player", "wanders", "chases", "flees", "rolls", "walks", "flies to and fro")

#: What her model is told a way of moving is, as the engine calls it.
CONTRACT = """A way a thing moves by itself in the world engine is one JavaScript function, called sixty times a second for each such thing:
  (s, o, k, dt) => { ... }
s is the game: s.player {x, y, vx, vy, size, speed}, s.t seconds since it began, s.seen "side" or "above", s.cam {x, y} the middle of the view,
  W and H the view's width and height (960 and 600), world.floor(s, x) where the ground is under x seen from the side (Infinity where none).
o is the thing: o.x, o.y its middle, o.vx, o.vy, o.size, o.face (1 right, -1 left), o.home the y it began at, o.phase a number of its own,
  o.stride (add to it as it goes, for its steps), o.spin (add to it to turn it). Change o and nothing else.
k is what kind of thing it is: k.speed (0 for none given, so pick a speed in pixels a second), k.size.
dt is the seconds since the last call. Use rnd() for chance. Move it by dt each call; keep it where it can be seen or reached."""

#: How many tries her model has at a way before the thing is made with one the engine has.
TRIES = 2

_LOCK = checked_lock("making.her_ways")


@dataclass(frozen=True)
class Way:
    """A way of moving she made: what it is called, its code, when, and for what game."""

    name: str
    code: str
    made: float
    first_for: str


def _where() -> Path:
    from core.runtime.state_ownership import state_root

    return state_root() / "data" / "making" / "her_ways.json"


def kept(where: Path | None = None) -> list[Way]:
    """Every way of moving she has made and kept, the oldest first."""
    path = where or _where()
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [Way(**row) for row in rows if isinstance(row, dict) and {"name", "code", "made", "first_for"} <= set(row)]


def named(name: str, where: Path | None = None) -> Way | None:
    """The way she made of that name, or None."""
    return next((way for way in kept(where) if way.name == name), None)


def keep(way: Way, where: Path | None = None) -> None:
    """Keep a way of moving she made, once, by its name."""
    from core.rebuilding.her_build_writes import governed

    path = where or _where()
    with _LOCK:
        held = [w for w in kept(path) if w.name != way.name] + [way]
        governed("ensure_directory", path.parent, source="making.her_ways")
        governed("write_text", path, json.dumps([asdict(w) for w in held], indent=1, ensure_ascii=False), source="making.her_ways")


def asked_for(name: str, game: dict[str, Any], why_not: str = "") -> str:
    """What her model is asked, for a way of moving: the contract, the way in its own words, the game it is for, and where an
    earlier try did not hold, why."""
    seen = "from above" if game.get("seen") == "from above" else "from the side"
    return (f"{CONTRACT}\n\nWrite the way a thing moves that is called: {name}. It is for a game seen {seen}, whose player "
            f"{(game.get('player') or {}).get('moves', 'moves')}.\n"
            + (f"\nAn earlier way written for it did not hold: {why_not}\n" if why_not else "")
            + "\nWrite the function alone, in a ```js block.")


def _function_in(text: str) -> str:
    """The function in what her model wrote: the block of code, as an expression."""
    found = re.findall(r"```(?:js|javascript)?\s*\n(.*?)(?:```|$)", text, flags=re.S)
    code = (found[0] if found else text).strip().rstrip(";")
    return code if re.match(r"^(?:\(|function\b|async\b)", code) else ""


#: The game a way is tried in: things moving that way, and nothing else, for long enough to show where they go.
_TRY = """(way, name, seen, thing) => {
  if (typeof way !== "function") return "it is not a function";
  // The thing as the game asks for it, made to harm and not to end anything, so that touching it never takes it away.
  const one = { ...thing, name: "T", moves: name, harms: true, worth: 0, count: Math.max(2, thing.count || 4) };
  const game = seen === "from above"
    ? { seen: "from above", world: { width: 1600, height: 1200 }, player: { moves: "any way" }, things: [one], lives: 0, time: 60 }
    : { world: { length: 0, ground: "flat" }, player: { moves: "left and right", jump: 0 }, things: [one], lives: 0, time: 60 };
  const program = { ways: () => ({ [name]: way }) };
  const s = world.begin(game), first = new Map(s.things.map((o) => [o.id, [o.x, o.y]]));
  let moved = 0, leap = 0, seen_ = 0;
  for (let i = 0; i < 600; i++) {
    const was = new Map(s.things.map((o) => [o.id, [o.x, o.y]]));
    world.step(s, { type: "tick", dt: 1 / 60, held: {}, pointer: { x: -1, y: -1, down: false } }, program);
    for (const o of s.things) { if (!Number.isFinite(o.x) || !Number.isFinite(o.y)) return "a thing it moves goes to where no number is (NaN or Infinity)";
      seen_ += 1; const w = was.get(o.id), f = first.get(o.id) || w; if (w) leap = Math.max(leap, Math.hypot(o.x - w[0], o.y - w[1])); if (f && Math.hypot(o.x - f[0], o.y - f[1]) > 1) moved += 1; }
  }
  let text; try { text = JSON.stringify(s); } catch (e) { return "it puts into the game what is not plain data"; }
  if (JSON.stringify(JSON.parse(text)) !== text) return "it puts into the game what is not plain data";
  if (!seen_) return "nothing it moves was ever in the game";
  if (!moved) return "nothing it moves moved in ten seconds";
  if (leap > Math.max(W, H)) return "it moves a thing across the world in a moment";
  return "";
}"""


async def checked(code: str, name: str, seen: str, browser: Any, thing: dict[str, Any] | None = None) -> str:
    """Why a way of moving does not hold, tried in a page as the world engine runs it, with the frame's own chance and sounds;
    "" where it holds."""
    from core.making.design import Design
    from core.making.trying import page_of
    from core.runtime.page_gateway import get_page_gateway, page_script

    page = await get_page_gateway().new_page(browser, source="making.her_ways")
    try:
        await page.set_content(page_of(Design(name="A way of moving", kind="game", about="", pieces=["world"]),
                                       "({ initial() { return {}; }, update() {}, draw() {} })", tests=""), wait_until="load")
        said = await get_page_gateway().read(page, page_script(f"() => ({_TRY})(({code}), {json.dumps(name)}, {json.dumps(seen)}, {json.dumps(thing or {})})"),
                                             source="making.her_ways")
        return str(said or "")
    except Exception as why:  # noqa: BLE001 - what breaks as it is tried is why it does not hold
        return f"it broke as it ran: {str(why)[:200]}"
    finally:
        await page.close()


def made(name: str, code: str, first_for: str) -> Way:
    """A way of moving, as it is kept."""
    return Way(name=name, code=code, made=time.time(), first_for=first_for)


def function_in(text: str) -> str:
    """The function in what her model wrote, or ""."""
    return _function_in(text)
