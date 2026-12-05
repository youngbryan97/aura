"""Ways a thing moves in a game that she made herself, kept and offered to every game after, as the world engine's own are.

Bryan, 30 November 2026: "we need to generalize. not keep her to only certain apps. the point is the general ability." The
world engine (core/making/pieces/kits.js) moves things in the ways it was built with. Where a game asks for one it has not,
the design says how, in a few words ("zigzags as it falls"). A way of moving is made of what the engine can do: where a
thing goes by itself, how it swings across that, at what rhythm, and whether it turns. Every way those make is said in
words, her encoder finds the one whose words mean most nearly what the design says, the system writes it as one function
under the engine's contract, and tries it in a page; once it holds, it is kept here and becomes a way any later game can be
made with, chosen by name as the engine's own are. So what the engine can do grows from her own work, each piece of it
checked. Her model wrote these functions once; Bryan, 30 November 2026: a model that authors what the system should build
suppresses what she can do, and nothing of a way is her model's now.
"""
from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from core.runtime.lockdep import checked_lock
from core.runtime.page_gateway import page_script

logger = logging.getLogger("Making.HerWays")

__all__ = ["BUILT_IN", "Way", "checked", "code_of", "kept", "keep", "named", "ranked", "ways_made"]

#: The ways the world engine moves a thing by itself, as it was built.
BUILT_IN = ("stays", "falls", "comes at the player", "wanders", "chases", "flees", "rolls", "walks", "flies to and fro")

#: How many of the ways nearest in meaning to what the design says are tried, the nearest first, before the thing is made with
#: one the engine has.
TRIES = 3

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


@dataclass(frozen=True)
class _Part:
    """One thing a way of moving does, in words and as the piece of the engine's function that does it."""

    words: str
    js: str


#: Where a thing goes by itself: (gx, gy), pixels a second, from its kind's speed ``sp``. The view's y grows downward.
_GOES = (
    _Part("stays in place", "let gx = 0, gy = 0;"),
    _Part("falls down", "let gx = 0, gy = sp;"),
    _Part("rises up", "let gx = 0, gy = -sp;"),
    _Part("goes left", "let gx = -sp, gy = 0;"),
    _Part("goes right", "let gx = sp, gy = 0;"),
    _Part("chases the player",
          "const ax = s.player.x - o.x, ay = s.player.y - o.y, ad = Math.hypot(ax, ay) || 1; let gx = ax / ad * sp, gy = ay / ad * sp;"),
    _Part("flees from the player",
          "const ax = o.x - s.player.x, ay = o.y - s.player.y, ad = Math.hypot(ax, ay) || 1; let gx = ax / ad * sp * 0.8, gy = ay / ad * sp * 0.8;"),
    _Part("wanders about",
          "o.aim = (o.aim === undefined ? o.phase : o.aim) + (rnd() - 0.5) * 3 * dt; let gx = Math.cos(o.aim) * sp * 0.6, gy = Math.sin(o.aim) * sp * 0.6;"),
)
#: How it swings across where it goes (px, py the way across it): (sx, sy), pixels a second, from its size ``A`` and the time ``t``.
_SWINGS = (
    _Part("", "const sx = 0, sy = 0;"),
    _Part("swaying from side to side", "const sw = Math.cos(t * 2.5) * A * 2.5, sx = px * sw, sy = py * sw;"),
    _Part("zigzagging", "const sw = (Math.sin(t * 2.5) >= 0 ? 1 : -1) * A * 2, sx = px * sw, sy = py * sw;"),
    _Part("bobbing up and down", "const sx = 0, sy = Math.cos(t * 3) * A * 2;"),
    _Part("bouncing", "const sx = 0, sy = -Math.cos(t * 4) * Math.sign(Math.sin(t * 4)) * A * 4;"),
    _Part("circling", "const sx = -Math.sin(t * 2) * A * 3, sy = Math.cos(t * 2) * A * 3;"),
)
#: At what rhythm: ``pace`` times what it does.
_RHYTHMS = (_Part("", "const pace = 1;"), _Part("in bursts", "const pace = Math.sin(t * 1.7) > 0 ? 1.6 : 0.15;"))
#: Whether it turns as it goes.
_TURNS = (_Part("", ""), _Part("spinning", "o.spin += dt * 4;"))


def code_of(goes: _Part, swing: _Part, rhythm: _Part, turn: _Part) -> str:
    """The engine's function for a way made of these: it moves the thing by what each does, keeps it where it can be seen
    (past the top or the bottom of the view, or the ground below it, it comes in again at the other side; at the left or the
    right it turns back, for coming in at the other side would cross the whole view in a moment), and turns it to face the
    way it goes."""
    return ("(s, o, k, dt) => {\n"
            "  const sp = k.speed || 120, t = s.t + (o.phase || 0), A = Math.max(12, o.size || 0);\n"
            f"  {goes.js}\n"
            "  o.turned = o.turned || 1; gx *= o.turned;\n"
            "  const gl = Math.hypot(gx, gy), px = gl > 0 ? -gy / gl : 1, py = gl > 0 ? gx / gl : 0;\n"
            f"  {swing.js}\n"
            f"  {rhythm.js}\n"
            "  const vx = (gx + sx) * pace, vy = (gy + sy) * pace;\n"
            "  o.x += vx * dt; o.y += vy * dt;\n"
            f"  {turn.js}\n"
            "  const half = (o.size || 0) / 2, cx = s.cam ? s.cam.x : o.x, cy = s.cam ? s.cam.y : o.y;\n"
            "  const ground = (typeof world !== 'undefined' && world.floor && s.seen === 'side') ? world.floor(s, o.x) : Infinity;\n"
            "  const top = cy - H / 2 - half, bottom = Math.min(cy + H / 2 + half, ground - half);\n"
            "  if (o.y > bottom) o.y = top; else if (o.y < top) o.y = bottom;\n"
            "  if (o.x < cx - W / 2 + half) { o.x = cx - W / 2 + half; o.turned = 1; }\n"
            "  else if (o.x > cx + W / 2 - half) { o.x = cx + W / 2 - half; o.turned = -1; }\n"
            "  if (Math.abs(vx) > 1) o.face = vx > 0 ? 1 : -1;\n"
            "  o.stride = (o.stride || 0) + Math.hypot(vx, vy) * dt / Math.max(8, o.size || 0);\n"
            "}")


def ways_made() -> list[tuple[str, str]]:
    """Every way of moving the engine's parts make, in words and as its function: what a thing does by itself and does not
    stand still in."""
    made: list[tuple[str, str]] = []
    for goes in _GOES:
        for swing in _SWINGS:
            if goes.words == "stays in place" and not swing.words:
                continue
            for rhythm in _RHYTHMS:
                for turn in _TURNS:
                    words = ", ".join(w for w in (goes.words, swing.words, rhythm.words, turn.words) if w)
                    made.append((words, code_of(goes, swing, rhythm, turn)))
    return made


def ranked(said: str) -> list[tuple[str, str]]:
    """The ways of moving the engine's parts make, the nearest in meaning to ``said`` first, by her encoder."""
    import numpy as np

    from core.language.learned_matcher import embed_sentences

    made = ways_made()
    vectors = embed_sentences([" ".join(str(said or "").split()), *(words for words, _code in made)])
    if len(vectors) != len(made) + 1:
        return []
    matrix = np.asarray(vectors, dtype=np.float64)
    matrix /= np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-12
    near = matrix[1:] @ matrix[0]
    return [made[i] for i in np.argsort(-near)]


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

#: Before it: what stops the way being read at all, kept to be said.
_HEARD = "window.addEventListener('error', (e) => { window.__wayBroke = window.__wayBroke || String(e.message); });"

#: The way tried. Her way stands in the page as a script of its own (page_of's ``after``), as the programs she writes do, and
#: what it is tried on goes in as values.
_TRIED = page_script(
    "({ name, seen, thing }) => typeof window.__way !== 'function' && window.__wayBroke ? `it broke as it ran: ${window.__wayBroke}`"
    f" : ({_TRY})(window.__way, name, seen, thing)")


async def checked(code: str, name: str, seen: str, browser: Any, thing: dict[str, Any] | None = None) -> str:
    """Why a way of moving does not hold, tried in a page as the world engine runs it, with the frame's own chance and sounds;
    "" where it holds."""
    from core.making.design import Design
    from core.making.trying import page_of
    from core.runtime.page_gateway import get_page_gateway

    page = await get_page_gateway().new_page(browser, source="making.her_ways")
    try:
        await page.set_content(page_of(Design(name="A way of moving", kind="game", about="", pieces=["world"]),
                                       "({ initial() { return {}; }, update() {}, draw() {} })", tests="", before=_HEARD,
                                       after=f"window.__way = ({code});"), wait_until="load")
        said = await get_page_gateway().read(page, _TRIED, {"name": name, "seen": seen, "thing": thing or {}}, source="making.her_ways")
        return str(said or "")
    except Exception as why:  # noqa: BLE001 - what breaks as it is tried is why it does not hold
        return f"it broke as it ran: {str(why)[:200]}"
    finally:
        await page.close()


def made(name: str, code: str, first_for: str) -> Way:
    """A way of moving, as it is kept."""
    return Way(name=name, code=code, made=time.time(), first_for=first_for)
