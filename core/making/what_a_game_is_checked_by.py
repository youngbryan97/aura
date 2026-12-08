"""What a game on the world engine is checked by, written by her system from what it is made of.

Each thing to be had, when taken, adds what it is worth and is counted; each thing that harms takes a life where there are
lives, and harms where there are none; each that is beaten by a shot is beaten by one, and each beaten by landing on it is
beaten so; each that moves of itself moves as it is made to; the last life gone loses it, its goal reached wins it, its time
run out ends it, and its far end reached wins it. Each is put in the world by the engine's own hand (world.spawn), where the
player is, or apart from it to see how it moves, and tried. What every game is checked by besides (core/making/frame.js,
generic) holds it to being played: scored in, lost or won, each control doing something, at the edges of where play goes.
Her model writes none of it.

MEASURED 7 December 2026 on ten games on the world engine (her two fence runs, and a hedgehog's hill, a cat in a garden, a
frog's ledges, a basket catching stars, a bird's flight, a ship shooting meteors, a basket led under apples, and the cat
again with a goal in place of a time): every check held of each, tried in a browser, the slowest game in eight seconds and
most in under two. Each of eight breaks made in the engine failed a check of every game it reached: taking adds nothing (8
of 8), taking is not counted (8 of 8), a harm takes no life (8 of 8), no lives left goes on (7 of 7), its time never ends it
(5 of 5), its far end wins nothing (3 of 3), its goal wins nothing (1 of 1), a shot beats nothing (1 of 1).

Landing on what is beaten so was tried the same evening on three games seen from the side (a frog over walking beetles, a
hedgehog over walking snails, a bird over hawks that come from ahead): it held of each, and where the engine let a landing
take a life and beat nothing it failed in each (3 of 3). What moves of itself was tried on eleven: seven of those ten (not
the fence runs, nor the cat with a goal), the hedgehog and the bird landed on, and two seen from above made to try the rest
(mice that flee, beetles that walk, stones that roll; frogs that wander, bees that fly to and fro, hail that falls). It
found two faults in the engine and one in these checks. What the engine's own hand (world.spawn) put in a world seen from
above to chase, flee or wander had no speed, moved to no place at all, and so touched the player at once; play never puts
one there so, but the checks do. What walks or rolls seen from above stood still. And what flies to and fro, put beside the
player here, went back to where it was first put. With those mended it held of all eleven, and each of five breaks failed it
wherever it reached: nothing falls or comes (9 things of 9), nothing walks (2 of 2), what chases runs away (1 of 1), what
flees comes on (1 of 1), nothing seen from above goes about (3 of 3).

Where it does no better: whether what was read of what was asked is right is not its to say: her fence run was read with
"Game" and "Squirrel" among the things that harm, and the checks hold of that as it was read.
"""
from __future__ import annotations

import json
from typing import Any

__all__ = ["checks_of"]


def _js(value: Any) -> str:
    return json.dumps(value)


#: The player and, beside it, a thing of the name given, as the engine makes one, where it is touched.
_BESIDE = ("const s = t.s, p = s.player, k = world.kind(s, {name}); p.safe = 0; p.hurt = 0; s.streak = 0;\n"
           "  world.spawn(s, k); const o = s.things[s.things.length - 1]; o.grow = 1; o.vx = 0; o.vy = 0;\n"
           "  o.x = p.x; o.y = p.y - (s.seen === \"side\" ? p.size * 0.5 : 0); o.home = o.y; s.things = [o];")


def _how(k: dict[str, Any]) -> str:
    """How a thing moves, as the world engine takes it (world.how): what it is said to do, or where nothing is said, what comes
    from above falls, what comes from elsewhere comes at the player, and what is placed stays."""
    comes = k.get("comes") or "placed"
    return str(k.get("moves") or ("falls" if comes == "from above" else "stays" if comes == "placed" else "comes at the player"))


def checks_of(game: dict[str, Any]) -> list[tuple[str, str]]:
    """Each rule of a game on the world engine, in words, with its test as a program's tests are written
    (core/making/frame.js): ``game`` is what the world engine takes."""
    out: list[tuple[str, str]] = []
    player = game.get("player") or {}
    lives, goal, time = int(game.get("lives") or 0), int(game.get("goal") or 0), int(game.get("time") or 0)

    def test(rule: str, *body: str) -> None:
        out.append((rule, f"test({_js(rule)}, t => {{\n  " + "\n  ".join(body) + "\n});"))

    for k in game.get("things") or []:
        name, worth = k["name"], int(k.get("worth") or 0)
        beside = _BESIDE.format(name=_js(name))
        if not k.get("harms"):
            if worth:
                test(f"Taking one of the {name} adds {worth} to the score, and it is counted", beside,
                     "const was = s.score; t.s = s; t.tick();",
                     f"t.expect(t.s.score === was + {worth}, `the score went from ${{was}} to ${{t.s.score}}`);",
                     f"t.expect((t.s.got[{_js(name)}] || 0) === 1, \"it is not counted as taken\");",
                     f"t.expect(t.sees({_js(name)}), \"what is taken is not shown as counted\");")
            continue
        if lives:
            test(f"Touching one of the {name} takes a life", beside, "s.lives = 2; t.s = s; t.tick();",
                 "t.expect(t.s.lives === 1, `lives went from 2 to ${t.s.lives}`);")
        else:
            test(f"Touching one of the {name} harms the player", beside, "t.s = s; t.tick();",
                 "t.expect(t.s.player.hurt > 0 || t.s.player.speed < p.speed, \"nothing came of touching it\");")
        if k.get("beaten") == "by landing on it" and int(player.get("jump") or 0) > 0:
            # It is let stand where the engine puts it (a thing that walks is set on its ground), away from the player; then
            # the player comes down on it from above, as a jump does: in the air, falling, its middle above the thing's.
            got = worth or 10
            test(f"One of the {name} is beaten by landing on it, adds {got} to the score, and takes no life", beside,
                 "o.x = p.x + p.size * 3; t.s = s; t.tick();",
                 "const was = t.s, q = was.player, it = was.things.find((x) => x.id === o.id);",
                 "if (!it || it.gone) { t.expect(false, \"it was not there to be landed on\"); return; }",
                 "t.expect(was.seen === \"side\", \"it is landed on only where it is seen from the side\");",
                 "q.x = it.x; q.grounded = false; q.vy = 240; q.safe = 0;",
                 "q.y = it.y - (q.size * 0.36 + it.size * 0.36) * 0.8 + q.size * 0.5;",
                 "const score = was.score, lives = was.lives; t.s = was; t.tick();",
                 f"t.expect(t.s.score === score + {got}, `the score went from ${{score}} to ${{t.s.score}}`);",
                 "t.expect(t.s.lives === lives, `lives went from ${lives} to ${t.s.lives}`);",
                 "t.expect(!t.s.things.some((x) => x.id === o.id && !x.gone), \"it is still there\");")
        if k.get("beaten") == "by a shot" and player.get("shoots"):
            got = worth or 10
            test(f"One of the {name} is beaten by a shot, and adds {got} to the score",
                 beside.replace("o.x = p.x; o.y = p.y - (s.seen === \"side\" ? p.size * 0.5 : 0);",
                                "o.x = p.x + p.size * 4; o.y = p.y - p.size * 2; s.shots = [{ x: o.x, y: o.y, vx: 0, vy: 0, life: 1 }];"),
                 "const was = s.score; t.s = s; t.tick();",
                 f"t.expect(t.s.score === was + {got}, `the score went from ${{was}} to ${{t.s.score}}`);",
                 f"t.expect(!t.s.things.some((x) => x.id === o.id && !x.gone), \"it is still there\");")
    for k in game.get("things") or []:
        how = _how(k)
        if how == "stays":
            continue
        # It is set apart from the player (the player beside it, where it is seen from above), and the player can come to no harm;
        # it is let settle a step (what walks is set on its ground), and in half a second more it has moved: toward where the player stood, or away, or down, or anywhere, as it is made to.
        toward = {"chases": "> 0", "comes at the player": "> 0", "flees": "< 0"}.get(how)
        test(f"One of the {k['name']} moves as it is made to: it {how}",
             f"const s = t.s, p = s.player, k = world.kind(s, {_js(k['name'])}); p.safe = 99; p.hurt = 0;",
             "world.spawn(s, k); const o = s.things[s.things.length - 1]; o.grow = 1; s.things = [o];",
             f"t.expect(world.how(k) === {_js(how)}, `the engine moves it as ${{world.how(k)}}`);",
             "if (s.seen === \"above\") { const c = above.cell({ player: { size: p.size } }); const at = [[2, 0], [-2, 0], [0, 2], [0, -2], [2, 2], [-2, -2], [2, -2], [-2, 2]]"
             ".map(([a, b]) => ({ x: o.x + a * c, y: o.y + b * c })).find((q) => above.open(s, q.x, q.y)); if (at) { p.x = at.x; p.y = at.y; } }",
             f"else if ({_js(how)} !== \"comes at the player\") o.x = p.x + p.size * 4;",
             "t.s = s; t.tick(); const now = t.s, set = now.things.find((x) => x.id === o.id);",
             "if (!set) { t.expect(false, \"it was gone at once\"); return; }",
             "const was = { x: set.x, y: set.y, px: now.player.x, py: now.player.y }; t.tick(0.5);",
             "const it = t.s.things.find((x) => x.id === o.id);",
             *(["if (!it || it.gone) return;"] if how == "falls" else ["if (!it) { t.expect(false, \"it was gone\"); return; }"]),
             "const dx = it.x - was.x, dy = it.y - was.y;",
             *([f"t.expect(dx * (was.px - was.x) + dy * (was.py - was.y) {toward}, `it went from ${{Math.round(was.x)}},${{Math.round(was.y)}} to ${{Math.round(it.x)}},${{Math.round(it.y)}}, the player at ${{Math.round(was.px)}},${{Math.round(was.py)}}`);"]
               if toward else ["t.expect(dy > 0, `it went from ${Math.round(was.y)} to ${Math.round(it.y)} down the view`);"] if how == "falls"
               else ["t.expect(Math.hypot(dx, dy) > 1, `it stood at ${Math.round(was.x)},${Math.round(was.y)}`);"]))
    harms = next((k for k in game.get("things") or [] if k.get("harms")), None)
    if lives and harms is not None:
        test("It is lost when its last life is gone", _BESIDE.format(name=_js(harms["name"])), "s.lives = 1; t.s = s; t.tick();",
             "t.expect(t.s.ended && t.s.ended.won === false, \"it goes on with no lives left\");")
    if lives:
        test("Its lives are shown", "t.expect(t.sees(\"Lives\"), \"its lives are not shown\");")
    if goal:
        test(f"It is won at a score of {goal}", f"const s = t.s; s.score = {goal}; t.s = s; t.tick();",
             "t.expect(t.s.ended && t.s.ended.won === true, \"it is not won with its goal reached\");")
    if time:
        test(f"It ends when its {time} seconds are up", f"const s = t.s; s.t = {time}; t.s = s; t.tick();",
             f"t.expect(t.s.ended && t.s.ended.won === {'false' if goal else 'true'}, \"it does not end as its time runs out\");")
    test("It is won at its far end, where it goes onward",
         "const s = t.s; if (s.view !== \"onward\") return; s.player.x = s.length + 1; t.s = s; t.tick();",
         "t.expect(t.s.ended && t.s.ended.won === true, \"it is not won at its far end\");")
    test("Its score is shown", "t.expect(t.sees(\"Score\"), \"its score is not shown\");")
    return out
