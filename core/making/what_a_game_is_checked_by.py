"""What a game on the world engine is checked by, written by her system from what it is made of.

Each thing to be had, when taken, adds what it is worth and is counted; each thing that harms takes a life where there are
lives, and harms where there are none; each that is beaten by a shot is beaten by one; the last life gone loses it, its goal
reached wins it, its time run out ends it, and its far end reached wins it. Each is put where the player is by the engine's
own hand (world.spawn) and tried for one step. What every game is checked by besides (core/making/frame.js, generic) holds
it to being played: scored in, lost or won, each control doing something, at the edges of where play goes. Her model writes
none of it.

MEASURED 7 December 2026 on ten games on the world engine (her two fence runs, and a hedgehog's hill, a cat in a garden,
a frog's ledges, a basket catching stars, a bird's flight, a ship shooting meteors, a basket led under apples, and the cat
again with a goal in place of a time): every check held of each, tried in a browser, the slowest game in eight seconds and most in under two. Each of
eight breaks made in the engine failed a check of every game it reached: taking adds nothing (8 of 8), taking is not
counted (8 of 8), a harm takes no life (8 of 8), no lives left goes on (7 of 7), its time never ends it (5 of 5), its far
end wins nothing (3 of 3), its goal wins nothing (1 of 1), a shot beats nothing (1 of 1). Where it does no better: landing
on a thing that is beaten by it is not tried, nor what moves of itself, and whether what was read of what was asked is
right is not its to say: her fence run was read with "Game" and "Squirrel" among the things that harm, and the checks hold
of that as it was read.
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
           "  o.x = p.x; o.y = p.y - (s.seen === \"side\" ? p.size * 0.5 : 0); s.things = [o];")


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
        if k.get("beaten") == "by a shot" and player.get("shoots"):
            got = worth or 10
            test(f"One of the {name} is beaten by a shot, and adds {got} to the score",
                 beside.replace("o.x = p.x; o.y = p.y - (s.seen === \"side\" ? p.size * 0.5 : 0);",
                                "o.x = p.x + p.size * 4; o.y = p.y - p.size * 2; s.shots = [{ x: o.x, y: o.y, vx: 0, vy: 0, life: 1 }];"),
                 "const was = s.score; t.s = s; t.tick();",
                 f"t.expect(t.s.score === was + {got}, `the score went from ${{was}} to ${{t.s.score}}`);",
                 f"t.expect(!t.s.things.some((x) => x.id === o.id && !x.gone), \"it is still there\");")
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
