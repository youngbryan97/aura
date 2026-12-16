"""Games built on a kit: what the program is made of, said as data, and the kit (core/making/pieces/kits.js) that makes it a whole game.

Bryan, 30 November 2026, of Hillside holding all 31 of its checks and looking like nothing anybody would show: "we need much better
capability. not just tests. but building the actual capability to match the quality we want." Her model wrote every slope, every
place a thing stands and every frame of a game in raw canvas calls, and the checks could only keep it from being broken. A studio
builds on an engine; here a game of a figure going along land is built on the side kit, which holds how it moves, feels, looks and
is placed, and her model says what is in it: how long, how steep, what is to be had and what harms. The program is written from that
by the system, its state is what the kit makes of it, and what more its rules ask is built in as any rule is, and judged by its tests.
"""
from __future__ import annotations

import datetime
import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, create_model, model_validator

from core.runtime.page_gateway import PageScript, page_script

__all__ = ["CATCHING", "FLYING", "WORLD", "WorldGame", "ABOUT", "ABOVE", "BETWEEN", "BOARD", "GAME", "GameCourse", "IN_TURNS", "KEEPING", "KITS", "ON_A_BOARD", "ONWARD", "PLATFORMS", "RECKON", "RECORDS", "SIDE", "WORKING",
           "AboveCourse", "Sums",
           "BoardCourse", "ENGINE", "ENGINE_APP", "EngineApp", "Kit", "ON_ONE_ENGINE", "PlatformsCourse", "RecordPractise", "Records", "SideCourse", "examples_of", "kit_for", "kit_named", "kit_program", "records_program", "side_controls", "side_course", "side_program",
           "engine_taken", "made_of_as_changed", "made_of_function", "what_it_begins_as"]

logger = logging.getLogger("Making.Kits")

#: The name of each kit among the pieces, and how a game built on it is played (Design.played).
SIDE, ONWARD = "side", "onward along land, seen from the side"
ABOVE, ABOUT = "above", "about a space, seen from above"
PLATFORMS, BETWEEN = "platforms", "between platforms, seen from the side"
BOARD, ON_A_BOARD = "board", "on a board, a grid or cards"
#: The game piece of her engine (core/making/pieces/game.js), and how a game on it is played: any game of pieces on squares in turns.
GAME, IN_TURNS = "game", "with pieces on a board of squares, in turns"
CATCHING, FLYING = "catching or dodging what falls or comes, on one screen", "flying onward through gaps"
#: The general engine of games of figures and things, and how such games are played.
WORLD = "world"
#: The name of the kit an app is built on, and how such an app is used (Design.used).
RECORDS, KEEPING = "records", "keeping things and what is so of each"
RECKON, WORKING = "reckon", "working something out from what is put in"
#: The one engine an app is built on whatever it is for (core/making/pieces/engine.js), and how an app on it is used: any way
#: the two kits above are not. Nothing reads a request into it yet, so nothing chooses it; an app is built on it where it is
#: made of it.
ENGINE, ON_ONE_ENGINE = "engine", "something else"


class SideGround(BaseModel):
    tilt: float = Field(0.0, ge=-0.3, le=0.4, description="how far down the land goes for each pixel across: 0 flat, 0.15 a slope to roll down")
    hills: int = Field(50, ge=0, le=160, description="how tall its rolls are, in pixels")
    seed: int = Field(1, ge=1, le=999, description="which land of that kind")


class SideLand(BaseModel):
    top: str = Field("#6dbb4a", description="#rrggbb of what grows or lies on it: grass, sand, snow")
    soil: str = Field("#7a5a3f", description="#rrggbb of what it is made of under that")


class SidePlayer(BaseModel):
    picture: str = Field(description="the name of the picture of who is played, one of its pictures")
    size: int = Field(56, ge=24, le=140, description="how tall it is drawn, in pixels")
    speed: int = Field(220, ge=60, le=900, description="pixels a second it goes at first")
    most: int = Field(520, ge=100, le=1500, description="the fastest it goes")
    gain: float = Field(8, ge=0, le=200, description="how much faster it goes each second")
    jump: int = Field(140, ge=0, le=400, description="how high it jumps, in pixels; 0 where it does not")
    spin: bool = Field(False, description="true only where it is a ball and turns over as it goes")


class SideThing(BaseModel):
    name: str = Field(description="what it is called where it is counted, as a person would say it: Apples, Puddles")
    picture: str = Field("", description="the name of its picture, one of its pictures")
    size: int = Field(32, ge=16, le=120, description="how big it is drawn, in pixels")
    every: int = Field(300, ge=80, le=3000, description="about how many pixels apart they come")
    at: Literal["ground", "air"] = Field("ground", description='"ground" on the land, "air" up where a jump reaches')
    worth: int = Field(0, ge=0, le=1000, description="what taking it adds to the score; 0 where it is not to be taken")
    hurts: bool = Field(False, description="true where touching it harms")
    slows: float = Field(0.5, ge=0, le=1, description="where it harms, how much of its speed is left after")
    lift: float = Field(0.5, ge=0.1, le=0.9, description="for one in the air, how far up a jump it is")
    moves: int = Field(0, ge=0, le=600, description="pixels a second it rolls or runs toward the player; 0 where it stays")


class SideCourse(BaseModel):
    """What a game seen from the side is made of, as the side kit takes it."""

    length: int = Field(6000, ge=1500, le=30000, description="how far it goes before it is won, in pixels")
    ground: SideGround = Field(default_factory=SideGround)
    sky: Literal["day", "dawn", "dusk", "night", "snow", "desert", "storm"] = Field("day", description="the sky over it")
    scenery: Literal["hills", "forest"] = Field("hills", description="what stands between the far hills and the land: open hills, or a forest")
    land: SideLand = Field(default_factory=SideLand)
    player: SidePlayer
    things: list[SideThing] = Field(default_factory=list, max_length=6, description="what comes along the way: what is to be had and what harms")
    lives: int = Field(0, ge=0, le=9, description="how many harms end it; 0 where a harm only slows")


def side_course(course: SideCourse) -> dict[str, Any]:
    """The course as the kit takes it: a picture not painted is drawn by the figure of the name it gives, or of the thing's own name."""
    data = course.model_dump()
    data["backdrop"] = {"sky": data.pop("sky"), "scenery": data.pop("scenery")}
    data["player"]["picture"] = course.player.picture or "player"
    for thing in data["things"]:
        thing["picture"] = thing["picture"] or thing["name"].lower()
    return data


def side_controls(course: dict[str, Any]) -> list[dict[str, str]]:
    """The controls the kit gives a game on it."""
    jump = (course.get("player") or {}).get("jump", 140)
    return [*([{"input": "Space", "does": "jumps (ArrowUp too)"}] if jump else []), {"input": "ArrowLeft", "does": "brakes (ArrowDown too)"}]


def kit_program(kit: str, course: dict[str, Any]) -> dict[str, str]:
    """The program of a game on a kit, written whole from its course: each function a line, but what it is made of."""
    return {
        "initial": f"initial() {{ return {kit}.begin(this.course()); }}",
        "course": "course() {\n    return " + json.dumps(course, indent=2, ensure_ascii=False).replace("\n", "\n    ") + ";\n  }",
        "update": f"update(s, e) {{ {kit}.step(s, e, this); }}",
        "draw": f"draw(s, g) {{ {kit}.draw(s, g, this); }}",
        "score": "score(s) { return s.score; }",
        "over": f"over(s) {{ return {kit}.over(s); }}",
        "hud": f"hud(s) {{ return {kit}.hud(s); }}",
        # Each way it says it ends, as it stands (core/making/frame.js holds every build to what this says).
        "conditions": f"conditions(s) {{ return {kit}.conditions ? {kit}.conditions(s) : []; }}",
        # What its course told it that it could not do, in words.
        "untold": f"untold(s) {{ return {kit}.untold ? {kit}.untold(s) : []; }}",
    }


def side_program(course: dict[str, Any]) -> dict[str, str]:
    """The program of a game on the side kit."""
    return kit_program(SIDE, course)


# ── about a space, seen from above ─────────────────────────────────────────────────────────────────────────────────────────────


class AboveScenery(BaseModel):
    kind: Literal["", "tree", "bush", "rock", "flower", "crate", "barrel"] = Field("", description='what stands about in it and is gone round; "" for open ground')
    many: float = Field(0.12, ge=0, le=0.3, description="how much of the land it stands on: 0.08 a few, 0.25 many")


class AbovePlayer(BaseModel):
    picture: str = Field(description="the name of the picture of who is played, one of its pictures")
    size: int = Field(52, ge=24, le=120, description="how tall it is drawn, in pixels")
    speed: int = Field(260, ge=80, le=700, description="the fastest it goes, in pixels a second")
    steer: bool = Field(False, description="true where it turns and drives forward, as a boat, a car or a ship does; false where it walks the way it is pressed")


class AboveThing(BaseModel):
    name: str = Field(description="what it is called where it is counted, as a person would say it: Fish, Dogs")
    picture: str = Field("", description="the name of its picture, one of its pictures")
    size: int = Field(34, ge=16, le=120, description="how big it is drawn, in pixels")
    count: int = Field(8, ge=1, le=40, description="how many there are at once")
    worth: int = Field(0, ge=0, le=1000, description="what taking it adds to the score; 0 where it is not to be taken")
    hurts: bool = Field(False, description="true where touching it harms")
    moves: Literal["stays", "wanders", "chases", "flees"] = Field("stays", description="whether it stays where it is, wanders, chases the player or runs from it")
    speed: int = Field(0, ge=0, le=600, description="pixels a second it moves at; 0 for the kit's own")
    back: bool = Field(True, description="true where another comes somewhere else as one is taken")


class AboveCourse(BaseModel):
    """What a game seen from above is made of, as the above kit takes it."""

    width: int = Field(2400, ge=960, le=6000, description="how wide the world is, in pixels; the view follows the player across it")
    height: int = Field(1600, ge=600, le=4000, description="how tall the world is, in pixels")
    floor: Literal["grass", "stone", "wood", "sand", "snow", "metal", "tiles", "water", "dirt", "space"] = Field("grass", description="what it is all on")
    scenery: AboveScenery = Field(default_factory=AboveScenery)
    player: AbovePlayer
    things: list[AboveThing] = Field(default_factory=list, max_length=6, description="what is about in it: what is to be had and what harms")
    lives: int = Field(0, ge=0, le=9, description="how many harms end it; 0 where a harm only knocks back")
    time: int = Field(0, ge=0, le=600, description="how many seconds it lasts; 0 where it does not end by time")
    goal: int = Field(0, ge=0, le=100000, description="the score that wins it; 0 for none")

    @model_validator(mode="after")
    def _something_ends_it(self) -> AboveCourse:
        # A game with no lives, no time, no goal, and everything coming back, would never end: it lasts a minute, as a round does.
        if not (self.lives or self.time or self.goal) and all(t.back or t.hurts or not t.worth for t in self.things):
            self.time = 60
        return self


def above_course(course: AboveCourse) -> dict[str, Any]:
    """The course as the above kit takes it."""
    data = course.model_dump()
    data["size"] = {"w": data.pop("width"), "h": data.pop("height")}
    data["player"]["picture"] = course.player.picture or "player"
    for thing in data["things"]:
        thing["picture"] = thing["picture"] or thing["name"].lower()
    return data


def above_controls(course: dict[str, Any]) -> list[dict[str, str]]:
    """The controls the above kit gives a game on it."""
    if (course.get("player") or {}).get("steer"):
        return [{"input": "ArrowLeft", "does": "turns left (A too)"}, {"input": "ArrowRight", "does": "turns right (D too)"},
                {"input": "ArrowUp", "does": "goes forward (W too)"}, {"input": "pointer", "does": "steers toward where it is held"}]
    return [{"input": "ArrowLeft", "does": "goes left (A too)"}, {"input": "ArrowRight", "does": "goes right (D too)"},
            {"input": "ArrowUp", "does": "goes up (W too)"}, {"input": "ArrowDown", "does": "goes down (S too)"},
            {"input": "pointer", "does": "leads it to where it is held"}]


# ── between platforms, seen from the side ──────────────────────────────────────────────────────────────────────────────────────


class PlatformsLedge(BaseModel):
    top: str = Field("#6dbb4a", description="#rrggbb of the top of each platform: grass, stone, snow, wood")
    side: str = Field("#7a5a3f", description="#rrggbb of what each platform is made of under its top")


class PlatformsPlayer(BaseModel):
    picture: str = Field(description="the name of the picture of who is played, one of its pictures")
    size: int = Field(50, ge=24, le=120, description="how tall it is drawn, in pixels")
    speed: int = Field(300, ge=120, le=600, description="how fast it runs, in pixels a second")
    jump: int = Field(150, ge=80, le=320, description="how high its jump goes, in pixels, held down")


class PlatformsThing(BaseModel):
    name: str = Field(description="what it is called where it is counted, as a person would say it: Gems, Beetles")
    picture: str = Field("", description="the name of its picture, one of its pictures")
    size: int = Field(32, ge=16, le=100, description="how big it is drawn, in pixels")
    worth: int = Field(0, ge=0, le=1000, description="what taking it adds; for one that harms, what landing on it adds")
    hurts: bool = Field(False, description="true where touching it harms; landing on it from above beats it")
    moves: Literal["stays", "walks", "flies"] = Field("stays", description="walks along its platform, flies up and down in a gap, or stays")
    every: int = Field(2, ge=1, le=8, description="about how many platforms apart they come")


class PlatformsCourse(BaseModel):
    """What a game of jumping between platforms is made of, as the platforms kit takes it."""

    length: int = Field(6000, ge=1600, le=30000, description="how far it is to the end, in pixels")
    climb: int = Field(0, ge=0, le=6000, description="how far up the end is from the beginning, in pixels; 0 level")
    sky: Literal["day", "dawn", "dusk", "night", "snow", "desert", "storm"] = Field("day", description="the sky over it")
    scenery: Literal["hills", "forest", "town"] = Field("hills", description="what stands far off behind the platforms")
    ledge: PlatformsLedge = Field(default_factory=PlatformsLedge)
    below: Literal["water", "lava", "clouds", "pit"] = Field("water", description="what a fall goes into")
    player: PlatformsPlayer
    things: list[PlatformsThing] = Field(default_factory=list, max_length=6, description="what is to be had along the way, and what harms")
    lives: int = Field(3, ge=0, le=9, description="how many falls and harms end it; 0 where they only send it back")


def platforms_course(course: PlatformsCourse) -> dict[str, Any]:
    """The course as the platforms kit takes it."""
    data = course.model_dump()
    data["player"]["picture"] = course.player.picture or "player"
    for thing in data["things"]:
        thing["picture"] = thing["picture"] or thing["name"].lower()
    return data


def platforms_controls(_course: dict[str, Any]) -> list[dict[str, str]]:
    """The controls the platforms kit gives a game on it."""
    return [{"input": "ArrowRight", "does": "runs right (D too)"}, {"input": "ArrowLeft", "does": "runs left (A too)"},
            {"input": "Space", "does": "jumps, higher held (ArrowUp too)"}]


# ── any game of figures and things ─────────────────────────────────────────────────────────────────────────────────────────────


class WorldLook(BaseModel):
    length: int = Field(6000, ge=0, le=30000, description="seen from the side, how far it is to the far end, in pixels; 0 where it is all on one screen")
    width: int = Field(2400, ge=960, le=6000, description="seen from above, how wide the world is; 960 for one screen")
    height: int = Field(1600, ge=600, le=4000, description="seen from above, how tall the world is; 600 for one screen")
    sky: Literal["day", "dawn", "dusk", "night", "snow", "desert", "storm", "sea", "cave", "neon", "toy", "space"] = Field(
        "day", description="the sky, seen from the side; sea is under the water")
    scenery: Literal["hills", "forest", "town", "none"] = Field("hills", description="what stands far off, seen from the side")
    weather: Literal["none", "rain", "snow", "leaves", "fog", "embers"] = Field("none", description="seen from the side, what falls or drifts across the view")
    passes: bool = Field(True, description="for a run onward, whether the day goes on toward its next part as the player goes")
    land: SideLand | None = Field(None, description="seen from the side, the colours of the land where they are not those of what it is all on")
    ground: Literal["rolling", "flat", "platforms"] = Field("rolling", description="seen from the side, what is stood on: rolling land, flat land, or platforms over a fall")
    tilt: float = Field(0.0, ge=-0.3, le=0.4, description="for rolling land, how far down it goes for each pixel across")
    hills: int = Field(50, ge=0, le=160, description="for rolling land, how tall its rolls are")
    climb: int = Field(0, ge=0, le=6000, description="for platforms, how far up the end is")
    below: Literal["water", "lava", "clouds", "pit"] = Field("water", description="for platforms, what a fall goes into")
    floor: Literal["grass", "stone", "wood", "sand", "snow", "metal", "tiles", "water", "dirt", "space"] = Field("grass", description="what it is all on, seen from above or from the side")
    stands: AboveScenery = Field(default_factory=AboveScenery, description="seen from above, what stands about and is gone round")


class WorldPlayer(BaseModel):
    picture: str = Field(description="the name of the picture of who is played, one of its pictures")
    size: int = Field(52, ge=24, le=140, description="how tall it is drawn, in pixels")
    moves: Literal["runs onward", "runs and jumps", "left and right", "follows the pointer", "any way", "steers", "flies onward"] = Field(description=(
        "how the player moves: runs onward by itself and jumps; runs left and right and jumps; moves left and right along the bottom; "
        "follows the pointer; walks any way (seen from above); turns and drives forward (a boat, a car, a ship); flies onward by itself, "
        "flapping up"))
    speed: int = Field(260, ge=60, le=900, description="how fast it goes, in pixels a second")
    jump: int = Field(140, ge=0, le=400, description="how high it jumps, or how high a flap lifts it; 0 where it does not")
    shoots: bool = Field(False, description="true where it shoots")


_MOVES = ('how it moves by itself; "" as it comes: what comes from above falls, what comes from elsewhere comes at the player, and what is '
          'placed stays; "something else" where it moves in a way none of these is, said in moves_said')


class WorldThing(BaseModel):
    name: str = Field(description="what it is called where it is counted, as a person would say it: Stars, Rocks")
    picture: str = Field("", description="the name of its picture, one of its pictures")
    size: int = Field(34, ge=16, le=140, description="how big it is drawn, in pixels")
    worth: int = Field(0, ge=0, le=1000, description="what taking or beating it adds to the score")
    harms: bool = Field(False, description="true where touching it harms")
    slows: float = Field(0.5, ge=0, le=1, description="for a player who runs onward, how much speed is left after a harm")
    comes: Literal["placed", "from above", "from ahead", "from every side"] = Field("placed", description="whether it is placed in the world, or comes in from above, from ahead, or from every side")
    count: int = Field(8, ge=1, le=40, description="how many there are, or are at once for what comes")
    every: float = Field(1.5, ge=0.2, le=30, description="for what comes, about how many seconds apart")
    moves: Literal["", "stays", "falls", "comes at the player", "wanders", "chases", "flees", "rolls", "walks", "flies to and fro", "something else"] = Field("", description=_MOVES)
    moves_said: str = Field("", max_length=60, description="where it moves some other way, how, in a few words: zigzags as it falls, hops toward the player")
    speed: int = Field(0, ge=0, le=900, description="how fast it moves; 0 for the engine's own")
    beaten: Literal["never", "by landing on it", "by a shot"] = Field("never", description="for what harms, how it can be beaten")
    at: Literal["ground", "air"] = Field("ground", description="for what is placed seen from the side, on the ground or up where a jump reaches")
    back: bool = Field(True, description="seen from above, true where another comes as one is taken")


class WorldGame(BaseModel):
    """What a game of figures and things is made of, as the world engine takes it: how the player moves, where things come from,
    how each moves, and what each is."""

    seen: Literal["from the side", "from above"] = Field("from the side", description="how it is seen")
    world: WorldLook = Field(default_factory=WorldLook)
    player: WorldPlayer
    things: list[WorldThing] = Field(default_factory=list, max_length=8, description="what is in it: what is to be had, what harms, what can be beaten")
    lives: int = Field(3, ge=0, le=9, description="how many harms end it; 0 where a harm does not end it")
    time: int = Field(0, ge=0, le=600, description="how many seconds it lasts; 0 where it does not end by time")
    goal: int = Field(0, ge=0, le=100000, description="the score that wins it; 0 for none")

    @model_validator(mode="after")
    def _something_ends_it(self) -> WorldGame:
        # Where no life, time, goal or far end ends it, it is a round of a minute.
        far = self.seen == "from the side" and self.player.moves in {"runs onward", "flies onward", "runs and jumps"} and self.world.length
        if not (self.lives or self.time or self.goal or far):
            self.time = 60
        return self


def world_shape() -> type[WorldGame]:
    """The shape a game of figures and things is asked in: the engine's own ways of moving, and every way she has made and kept
    (core/making/her_ways.py), each a choice by its name."""
    from core.making.her_ways import BUILT_IN, kept

    hers = [way.name for way in kept() if way.name not in BUILT_IN]
    if not hers:
        return WorldGame
    choices = Literal.__getitem__(("", *BUILT_IN, *hers, "something else"))  # type: ignore[attr-defined]
    thing = create_model("WorldThing", __base__=WorldThing, moves=(choices, Field("", description=_MOVES + "; or one of her own, by its name")))
    return create_model("WorldGame", __base__=WorldGame,
                        things=(list[thing], Field(default_factory=list, max_length=8, description="what is in it: what is to be had, what harms, what can be beaten")))


def world_program(data: dict[str, Any]) -> dict[str, str]:
    """The program of a game on the world engine, with the code of each way of moving of her own that it uses."""
    ways = data.get("ways") or {}
    out = {**kit_program(WORLD, {k: v for k, v in data.items() if k != "ways"}), "targets": "targets(s) { return world.targets(s); }"}
    if ways:
        out["ways"] = "ways() {\n    return {\n" + "".join(f"      {json.dumps(name)}: {code},\n" for name, code in ways.items()) + "    };\n  }"
    return out


def world_taken(game: WorldGame) -> dict[str, Any]:
    """The game as the world engine takes it."""
    data = game.model_dump()
    data["player"]["picture"] = game.player.picture or "player"
    for thing in data["things"]:
        thing["picture"] = thing["picture"] or thing["name"].lower()
    return data


def world_controls(data: dict[str, Any]) -> list[dict[str, str]]:
    """The controls the world engine gives a game on it, for how its player moves."""
    p = data.get("player") or {}
    moves, jumps = p.get("moves"), (p.get("jump") or 0) > 0
    out = {"runs onward": [*([{"input": "Space", "does": "jumps (ArrowUp too)"}] if jumps else []), {"input": "ArrowLeft", "does": "brakes"}],
           "runs and jumps": [{"input": "ArrowRight", "does": "runs right (D too)"}, {"input": "ArrowLeft", "does": "runs left (A too)"},
                              {"input": "Space", "does": "jumps, higher held (ArrowUp too)"}],
           "left and right": [{"input": "ArrowLeft", "does": "goes left (A too)"}, {"input": "ArrowRight", "does": "goes right (D too)"},
                              *([{"input": "Space", "does": "jumps (ArrowUp too)"}] if jumps else [])],
           "follows the pointer": [{"input": "pointer", "does": "leads it where it is held"}],
           "any way": [{"input": "ArrowLeft", "does": "goes left (A too)"}, {"input": "ArrowRight", "does": "goes right (D too)"},
                       {"input": "ArrowUp", "does": "goes up (W too)"}, {"input": "ArrowDown", "does": "goes down (S too)"},
                       {"input": "pointer", "does": "leads it to where it is held"}],
           "steers": [{"input": "ArrowLeft", "does": "turns left (A too)"}, {"input": "ArrowRight", "does": "turns right (D too)"},
                      {"input": "ArrowUp", "does": "goes forward (W too)"}],
           "flies onward": [{"input": "Space", "does": "flaps up (ArrowUp too)"}]}.get(moves or "", [])
    if p.get("shoots"):
        out = [*out, {"input": "f" if jumps and moves in {"runs onward", "runs and jumps", "left and right"} else "Space", "does": "shoots"}]
    return out


def _world_said(data: dict[str, Any]) -> str:
    p = data["player"]
    goes = {"left and right": "moves left and right", "any way": "moves any way"}
    return f"a player who {goes.get(p['moves'], p['moves'])}, seen {data['seen']}" + (", with " + ", ".join(
        f"{t['name']} ({'harms' if t['harms'] else 'to be had'}, {t['comes']})" for t in data["things"]) if data["things"] else "")


# ── on a board, a grid or cards ────────────────────────────────────────────────────────────────────────────────────────────────


class BoardCourse(BaseModel):
    """What a game on a board is made of, as the board kit takes it."""

    game: Literal["pairs", "merge", "three", "line"] = Field(description=(
        '"pairs": cards turned over two at a time to find the pairs; "merge": tiles slid so that two equal join into one; '
        '"three": squares swapped to line up three alike, which go; "line": turns against a rival, to make a line first'))
    columns: int = Field(4, ge=2, le=10, description="how many squares across")
    rows: int = Field(4, ge=2, le=8, description="how many squares down")
    faces: list[str] = Field(default_factory=list, max_length=12, description=(
        "the names of the pictures on the cards or squares, one of its pictures each; for line, the player's first and the rival's second"))
    worth: int = Field(10, ge=0, le=1000, description="what a pair found, a line made or a game won is worth")
    moves: int = Field(0, ge=0, le=500, description="how many moves it may take; 0 where it does not end by moves")
    time: int = Field(0, ge=0, le=600, description="how many seconds it lasts; 0 where it does not end by time")
    goal: int = Field(0, ge=0, le=100000, description="the score that wins it; for merge, the tile that wins it, as 2048")
    line: int = Field(3, ge=3, le=6, description="for line, how many in a row win")
    drop: bool = Field(False, description="for line, true where a counter falls to the lowest free square of its column")
    table: str = Field("#2f6f5e", description="#rrggbb of what the board stands on")

    @model_validator(mode="after")
    def _something_ends_it(self) -> BoardCourse:
        # Swapping to line up three goes on as long as squares fall in from above: with nothing else to end it, it is a round of
        # twenty-five moves.
        if self.game == "three" and not (self.moves or self.time or self.goal):
            self.moves = 25
        return self


def board_course(course: BoardCourse) -> dict[str, Any]:
    """The course as the board kit takes it."""
    return course.model_dump()


def board_controls(course: dict[str, Any]) -> list[dict[str, str]]:
    """The controls the board kit gives a game on it."""
    if course.get("game") == "merge":
        return [{"input": "ArrowLeft", "does": "slides every tile left (A too)"}, {"input": "ArrowRight", "does": "slides every tile right (D too)"},
                {"input": "ArrowUp", "does": "slides every tile up (W too)"}, {"input": "ArrowDown", "does": "slides every tile down (S too)"}]
    does = {"pairs": "turns a card over", "three": "chooses a square, then one beside it to change places with",
            "line": "puts a counter in a square" if not course.get("drop") else "drops a counter down a column"}
    return [{"input": "pointer", "does": does.get(course.get("game", "pairs"), "chooses a square")}]


def _board_said(data: dict[str, Any]) -> str:
    return {"pairs": "pairs to find", "merge": "tiles to slide and join", "three": "squares to swap into lines of three",
            "line": f"{data['line']} in a row against a rival"}[data["game"]] + f" on a board {data['columns']} by {data['rows']}"


# ── pieces on a board of squares, in turns ────────────────────────────────────────────────────────────────────────────────────


class GameCourse(BaseModel):
    """What a game of pieces on a board of squares, played in turns, is made of, as the game piece takes it
    (core/making/pieces/game.js course()). It is read from the game's rules by her own reader
    (core/making/what_a_board_game_is.py); her model fills in none of it."""

    columns: int = Field(ge=2, le=19)
    rows: int = Field(ge=2, le=19)
    sides: int = Field(2, ge=1, le=2)
    depth: int | None = Field(None, ge=1, le=8, description="how many moves the rival looks ahead; where none is said, as many as still lets the player win")
    checkered: bool = False
    kinds: list[dict[str, Any]] = Field(min_length=1)
    start: list[dict[str, Any]] = Field(default_factory=list)
    adds: list[dict[str, Any]] = Field(default_factory=list)
    must_take: bool = False
    ends: list[dict[str, Any]] = Field(min_length=1)
    table: str = "#2f6f5e"

    @model_validator(mode="after")
    def _can_be_played(self) -> GameCourse:
        if not self.adds and not any(kind.get("moves") for kind in self.kinds):
            raise ValueError("nothing can be put on the board and no piece moves")
        return self


def game_course(course: GameCourse | dict[str, Any]) -> dict[str, Any]:
    """The course as the game piece takes it."""
    return (course if isinstance(course, GameCourse) else GameCourse.model_validate(course)).model_dump(exclude_none=True)


def game_controls(course: dict[str, Any]) -> list[dict[str, str]]:
    """The controls the game piece gives a game on it: the pointer puts a piece down, or chooses one of yours and where it goes."""
    does = []
    if any(a.get("drop") for a in course.get("adds") or []):
        does.append("drops a piece down the column pressed")
    elif course.get("adds"):
        does.append("puts a piece on the square pressed")
    if any(k.get("moves") for k in course.get("kinds") or []):
        does.append("chooses a piece of yours, then the square it goes to")
    return [{"input": "pointer", "does": "; or ".join(does)}]


def _game_said(data: dict[str, Any]) -> str:
    moving = [k["name"] for k in data.get("kinds") or [] if k.get("moves")]
    return (f"pieces on a board {data['columns']} by {data['rows']}, " + ("played alone" if data.get("sides") == 1 else "against a rival")
            + (", " + ", ".join(moving) if moving else "") + (", put down in turns" if data.get("adds") else ""))


# ── an app for keeping things ──────────────────────────────────────────────────────────────────────────────────────────────────

ICONS = Literal["list", "leaf", "drop", "book", "star", "heart", "clock", "calendar", "food", "money", "chart", "user", "users", "tag",
                "home", "cart", "pin", "bell", "sun", "moon", "play", "check"]


#: What a field of a thing kept may hold, besides pointing at other things kept.
FIELD_HOLDS = ("words", "long words", "number", "money", "date", "choice", "yes or no", "stars", "link", "many words")
#: A field that points at other things kept: "one Person" or "many People", by what the kind pointed at is called.
_POINTS = re.compile(r"^(one|many) (\S.*)$")


class RecordField(BaseModel):
    name: str = Field(max_length=40, description="what it is called, as a person says it: Name, Last watered, Distance, Rating")
    kind: str = Field(description=(
        "what it holds: words, a few words; long words, a note; number; money, an amount of money; date, a day; choice, one of a few "
        "choices; yes or no; stars, a rating out of five; link, a web address; many words, a list of words; or one Guest or many "
        "Guests, the guest or guests kept elsewhere that it is of"))
    choices: list[str] = Field(default_factory=list, max_length=12, description="for a choice, what can be chosen, as a person says each")
    needed: bool = Field(False, description="true where one cannot be kept without it")
    unit: str = Field("", max_length=12, description="for a number, what it is counted in (km, min, cups); for money, its sign ($, £)")

    @model_validator(mode="after")
    def _holds_what_a_field_can(self) -> RecordField:
        points = _POINTS.match(self.kind)
        if self.kind not in FIELD_HOLDS and not (points and points.group(2) != "words"):
            raise ValueError(f"a field holds one of {', '.join(FIELD_HOLDS)}, or one or many of a kind kept: not {self.kind!r}")
        return self


class RecordAgain(BaseModel):
    field: str = Field(description="the name of the date field it is done on: Last watered")
    every: int | str = Field(7, description=("how many days after that it is due again, 1 to 365; or, where each has its own, "
                                             "the name of the number field that holds its days: How often it needs watering"))
    says: str = Field("Done", max_length=20, description="what doing it is called, as a word on a button: Watered, Fed, Cleaned")
    days_each: float = Field(1, description="where every names a number field, how many days one of what it holds is: 7 where it holds weeks")


class RecordPractise(BaseModel):
    ask: str = Field(description="the name of the field shown when one is practised: Spanish")
    answer: str = Field(description="the name of the field to be given back: English")


class RecordKind(BaseModel):
    name: str = Field(max_length=30, description="one of them, as a person says it: Plant, Film, Run")
    many: str = Field(max_length=30, description="more than one of them: Plants, Films, Runs")
    icon: ICONS = Field("list", description="the mark it is shown with where there are none yet")
    fields: list[RecordField] = Field(min_length=1, max_length=10, description="what is kept of each; the first that is words is what each is called")
    done: str = Field("", description="where each is finished or not, the name of the yes or no field that says so: Watched, Read")
    again: RecordAgain | None = Field(None, description="where each is done again every so many days, as a plant is watered")
    practise: RecordPractise | None = Field(None, description="where each is practised, as a word is learned: which field is asked and which answered")


class RecordFigure(BaseModel):
    label: str = Field(max_length=30, description="what the figure is called above the lists: Plants, Watered this week, Total distance")
    how: Literal["how many", "how many done", "total", "average", "most", "least", "latest", "due"] = Field(description=(
        "how it is worked out: how many there are; how many are done; the total, average, most or least of a number field; the latest day of a date field; how many are due now"))
    of: str = Field(description="the many name of the kind it is of: Plants")
    field: str = Field("", description="for a total, average, most, least or latest, the field it is of")


class Records(BaseModel):
    """What an app that keeps things keeps, as the records kit takes it."""

    kinds: list[RecordKind] = Field(min_length=1, max_length=3, description="each kind of thing it keeps")
    figures: list[RecordFigure] = Field(default_factory=list, max_length=4, description="what is counted and shown above the lists")


def records_taken(kept: Records) -> dict[str, Any]:
    """What is kept, as the records kit takes it: a figure of a kind or a field it does not have is left out."""
    data = kept.model_dump()
    kinds = {k["many"]: k for k in data["kinds"]}
    data["figures"] = [f for f in data["figures"] if f["of"] in kinds and (not f["field"] or f["field"] in {x["name"] for x in kinds[f["of"]]["fields"]})]
    # A field that points at a kind not kept points at nothing, and is left out. "many words" is a list of words, no link.
    called = {k["name"] for k in data["kinds"]} | {k["many"] for k in data["kinds"]}
    for k in data["kinds"]:
        k["fields"] = [f for f in k["fields"] if f["kind"] in FIELD_HOLDS or not (_POINTS.match(f["kind"]) and _POINTS.match(f["kind"]).group(2) not in called)] or k["fields"][:1]
    for k in data["kinds"]:
        names = {f["name"] for f in k["fields"]}
        if k["done"] not in names or next(f for f in k["fields"] if f["name"] == k["done"])["kind"] != "yes or no":
            k["done"] = ""
        if k["again"] and k["again"]["field"] not in {f["name"] for f in k["fields"] if f["kind"] == "date"}:
            k["again"] = None
        # How many days, or the number field that holds each one's own: anything else could only say when it is due wrongly.
        every = k["again"]["every"] if k["again"] else 7
        if k["again"] and not (every in {f["name"] for f in k["fields"] if f["kind"] == "number"} and 1 <= k["again"]["days_each"] <= 365
                               if isinstance(every, str) else 1 <= every <= 365):
            k["again"] = None
        if k["practise"] and not ({k["practise"]["ask"], k["practise"]["answer"]} <= names and k["practise"]["ask"] != k["practise"]["answer"]):
            k["practise"] = None
    return data


def records_controls(kept: dict[str, Any]) -> list[dict[str, str]]:
    """The controls the records kit gives an app on it, by their labels."""
    return [{"input": f"Add {k['name'].lower()}", "does": f"opens the form to add a {k['name'].lower()}"} for k in kept.get("kinds") or []]


def records_program(kept: dict[str, Any]) -> dict[str, str]:
    """The program of an app on the records kit, written whole from what it keeps."""
    return {
        "initial": "initial() { return records.begin(this.kept()); }",
        "looking": "looking() { return records.looking; }",
        "kept": "kept() {\n    return " + json.dumps(kept, indent=2, ensure_ascii=False).replace("\n", "\n    ") + ";\n  }",
        "update": "update(s, e) { records.step(s, e, this); }",
        "view": "view(s, ui) { return records.view(s, ui, this); }",
        "derived": "derived(s) { return records.derived(s, this); }",
    }


def _records_said(data: dict[str, Any]) -> str:
    return "keeping " + " and ".join(f"{k['many'].lower()} ({', '.join(f['name'] for f in k['fields'])})" for k in data["kinds"])


# ── an app that works something out ─────────────────────────────────────────────────────────────────────────────────────────


class GivenChoice(BaseModel):
    name: str = Field(max_length=30, description="what it is called where it is chosen: feet, metres")
    value: float = Field(description="what it stands for in a sum: 0.3048")


class Given(BaseModel):
    name: str = Field(max_length=30, description="what is put in, as a person says it: Bill, Tip, People")
    kind: Literal["number", "money", "percent", "whole number", "choice"] = Field(description="what it is")
    unit: str = Field("", max_length=12, description="what it is counted in: km, cups; for money, its sign")
    least: float | None = Field(None, description="the least it may be, where there is one")
    most: float | None = Field(None, description="the most it may be, where there is one")
    step: float | None = Field(None, description="how much it goes up by, where that matters")
    start: float = Field(0, description="what it begins at")
    choices: list[GivenChoice] = Field(default_factory=list, max_length=12, description="for a choice, what can be chosen and what each stands for")


class Found(BaseModel):
    name: str = Field(max_length=40, description="what is worked out, as a person says it: Each pays")
    sum: str = Field(max_length=200, description=(
        "how it is worked out, from what is put in by its name in lower case with words joined by _ (bill, tip, people), "
        "with + - * / ^ ( ) and round min max if sqrt abs floor ceil: bill * (1 + tip / 100) / people"))
    kind: Literal["number", "money", "percent", "whole number"] = Field("number", description="how it is shown")
    unit: str = Field("", max_length=12, description="what it is counted in; for money, its sign")
    says: str = Field("", max_length=80, description="what it is, in a few words, shown under it")


class Sums(BaseModel):
    """What an app that works something out is given and finds, as the reckon kit takes it."""

    given: list[Given] = Field(min_length=1, max_length=8, description="what is put in")
    found: list[Found] = Field(min_length=1, max_length=6, description="what is worked out from it, the one that matters most first")


#: What a sum may call, as the formula piece (core/making/pieces/apps.js) has them.
_SUM_CALLS = {"sum", "avg", "min", "max", "count", "if", "round", "abs", "sqrt", "sin", "cos", "tan", "ln", "log", "exp", "floor", "ceil", "pi"}


def _key(name: str) -> str:
    return re.sub(r"^_|_$", "", re.sub(r"[^a-z0-9]+", "_", name.strip().lower())) or "it"


def sums_taken(sums: Sums) -> dict[str, Any]:
    """What is put in and found, as the reckon kit takes it: a result whose sum names anything that is not put in, or is no call
    a sum has, is left out, for it could only ever say it cannot be worked out."""
    data = sums.model_dump()
    names = {_key(g["name"]) for g in data["given"]} | _SUM_CALLS
    data["found"] = [f for f in data["found"] if set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", f["sum"].lower())) <= names]
    return data


def _reckon_controls(data: dict[str, Any]) -> list[dict[str, str]]:
    """Its controls, by their labels: what is put in. Starting over is the window's own."""
    return [{"input": g["name"], "does": f"puts in the {g['name'].lower()}"} for g in data.get("given") or []]


def reckon_program(sums: dict[str, Any]) -> dict[str, str]:
    """The program of an app on the reckon kit, written whole from what it is given and finds."""
    return {
        "initial": "initial() { return reckon.begin(this.sums()); }",
        "sums": "sums() {\n    return " + json.dumps(sums, indent=2, ensure_ascii=False).replace("\n", "\n    ") + ";\n  }",
        "update": "update(s, e) { reckon.step(s, e, this); }",
        "view": "view(s, ui) { return reckon.view(s, ui, this); }",
        "derived": "derived(s) { return reckon.derived(s, this); }",
    }


def _reckon_said(data: dict[str, Any]) -> str:
    return "working out " + ", ".join(f["name"].lower() for f in data["found"]) + " from " + ", ".join(g["name"].lower() for g in data["given"])


# ── one engine for apps ─────────────────────────────────────────────────────────────────────────────────────────────────────


class EngineValue(BaseModel):
    name: str = Field(max_length=60, description="what is put in or held, as a person says it: Retry, How much attention you owe the room")
    kind: Literal["number", "money", "percent", "whole number", "words", "long words", "choice", "yes or no", "date"] = Field(description="what it holds")
    start: float | str | bool | None = Field(None, description="what it begins at; nothing for its kind's own")
    least: float | None = Field(None, description="the least it may be, where there is one")
    most: float | None = Field(None, description="the most it may be, where there is one")
    step: float | None = Field(None, description="how much it goes up by, where that matters")
    choices: list[str] = Field(default_factory=list, max_length=12, description="for a choice, what can be chosen")
    unit: str = Field("", max_length=12, description="what it is counted in")
    shown: Literal["", "input", "slider", "toggle", "choice", "kept"] = Field("", description='how it is put in; "kept" where it is only held')
    shown_if: str = Field("", max_length=200, description="a rule: it is shown only where this holds")
    says: str = Field("", max_length=200, description="words under it, with {rule} in them")


class EngineWorked(BaseModel):
    name: str = Field(max_length=86, description="what is worked out, as a person says it: Balance, Settle up")
    of: str = Field("", description="the many name of the kind it is worked out of each of; empty for one of the whole")
    sum: str = Field(max_length=400, description="the rule it is worked out by")
    kind: str = Field("", description="how it is shown: number, money, percent, words, or yes or no")
    unit: str = Field("", max_length=12, description="what it is counted in")
    tone: Literal["", "good", "bad", "warm"] = Field("", description="how it is marked where it is shown on each")
    shown: bool = Field(True, description="whether it is shown, or only used by other rules")


class EngineAdd(BaseModel):
    kind: str = Field(description="the many name of the kind one is added to")
    values: dict[str, str] = Field(default_factory=dict, description="each field of it by its name, and the rule it is set by")


class EngineWhen(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    done: str = Field("", max_length=40, description="the words on the button that does it")
    changed: str = Field("", description="the name of the value whose change does it")
    every: bool = Field(False, description="whether it is done each moment, with dt the seconds since the last")
    if_: str = Field("", alias="if", max_length=300, description="a rule: it is done only where this holds")
    set: dict[str, str] = Field(default_factory=dict, description="what it sets: each name, and the rule worked out from before")
    in_: str = Field("", alias="in", description="the many name of the kind whose things it sets, those where 'where' holds")
    where: str = Field("", max_length=300, description="a rule each thing of 'in' is set where it holds of")
    add: EngineAdd | None = None
    says: str = Field("", max_length=200, description="what it says once done, with {rule} in it")


class EngineWords(BaseModel):
    model_config = ConfigDict(populate_by_name=True)

    if_: str = Field("", alias="if", max_length=300, description="a rule: the words are shown only where this holds")
    says: str = Field(max_length=400, description="the words, with {rule} in them")
    under: str = Field("", max_length=60, description="the heading they are shown under")


class EngineApp(BaseModel):
    """What an app on the engine is made of (core/making/pieces/engine.js): what is put in or held, the things kept, what
    is worked out, what doing something changes, and the words the rules choose."""

    values: list[EngineValue] = Field(default_factory=list, max_length=12)
    kinds: list[RecordKind] = Field(default_factory=list, max_length=3)
    figures: list[RecordFigure] = Field(default_factory=list, max_length=4)
    worked: list[EngineWorked] = Field(default_factory=list, max_length=12)
    when: list[EngineWhen] = Field(default_factory=list, max_length=12)
    words: list[EngineWords] = Field(default_factory=list, max_length=12)

    @model_validator(mode="after")
    def _has_something(self) -> EngineApp:
        if not self.values and not self.kinds:
            raise ValueError("an app on the engine keeps something or takes something in")
        return self


#: What a rule may call, as the rules piece (core/making/pieces/engine.js) has them, and the words it is written with.
_RULE_CALLS = {"if", "round", "abs", "sqrt", "floor", "ceil", "fixed", "money", "min", "max", "sum", "avg", "count", "any", "all", "each", "names",
               "first", "last", "sort", "at", "has", "shares", "common", "without", "unique", "join", "lower", "upper", "contains", "text",
               "number", "today", "now", "days", "add_days", "weekday", "within", "clock", "settle"}
_RULE_WORDS = {"where", "and", "or", "not", "true", "false", "it", "dt", "from", "to", "amount"}


def _named_in(rule: str) -> set[str]:
    """The names a rule reads: what is outside its quoted words and is no number, field after a dot, or call."""
    bare = re.sub(r"'[^']*'|\"[^\"]*\"", " ", rule)
    return {m.group(1).lower() for m in re.finditer(r"(?<![.\w])([A-Za-z_][A-Za-z0-9_]*)\b(?!\s*\()", bare)}


def _calls_in(rule: str) -> set[str]:
    bare = re.sub(r"'[^']*'|\"[^\"]*\"", " ", rule)
    return {m.group(1).lower() for m in re.finditer(r"(?<![.\w])([A-Za-z_][A-Za-z0-9_]*)\s*\(", bare)}


def engine_taken(app: EngineApp) -> dict[str, Any]:
    """What an app on the engine is made of, as the engine takes it. A rule that reads a name the app has nowhere, or calls
    what the rules piece cannot do, is left out with what it was for, for it could only ever say it cannot be worked out."""
    data = app.model_dump(by_alias=True)
    if data["kinds"]:
        data.update(records_taken(Records(kinds=app.kinds, figures=app.figures)))
    names = ({_key(v["name"]) for v in data["values"]} | {_key(k["many"]) for k in data["kinds"]} | {_key(w["name"]) for w in data["worked"]}
             | {_key(f["name"]) for k in data["kinds"] for f in k["fields"]} | _RULE_WORDS)

    def reads(*rules: str) -> bool:
        return all(_named_in(rule) <= names and _calls_in(rule) <= _RULE_CALLS for rule in rules if rule)

    data["worked"] = [w for w in data["worked"] if reads(w["sum"])]
    names |= {_key(w["name"]) for w in data["worked"]}
    data["when"] = [w for w in data["when"] if reads(w["if"], w["where"], *w["set"].values(), *(w["add"] or {}).get("values", {}).values())
                    and all(_key(n) in names for n in w["set"]) and (not w["changed"] or _key(w["changed"]) in names)]
    data["words"] = [w for w in data["words"] if reads(w["if"], *re.findall(r"\{([^{}]*)\}", w["says"]))]
    for v in data["values"]:
        if v["shown_if"] and not reads(v["shown_if"]):
            v["shown_if"] = ""
    return data


def engine_controls(data: dict[str, Any]) -> list[dict[str, str]]:
    """Its controls, by their labels: each value put in, each kind's Add, and each button a rule is done by."""
    put = [{"input": v["name"], "does": f"puts in {v['name'].lower()}"} for v in data.get("values") or [] if v.get("shown") != "kept"]
    added = [{"input": f"Add {k['name'].lower()}", "does": f"opens the form to add a {k['name'].lower()}"} for k in data.get("kinds") or []]
    done = list(dict.fromkeys(w["done"] for w in data.get("when") or [] if w.get("done")))
    return put + added + [{"input": label, "does": "does what its rules say"} for label in done]


def engine_program(data: dict[str, Any]) -> dict[str, str]:
    """The program of an app on the engine, written whole from what it is made of; it ticks where any rule is done each moment."""
    program = {
        "initial": "initial() { return engine.begin(this.made()); }",
        "looking": "looking() { return records.looking; }",
        "made": "made() {\n    return " + json.dumps(data, indent=2, ensure_ascii=False).replace("\n", "\n    ") + ";\n  }",
        "update": "update(s, e) { engine.step(s, e, this); }",
        "view": "view(s, ui) { return engine.view(s, ui, this); }",
        "derived": "derived(s) { return engine.derived(s, this); }",
    }
    if any(w.get("every") for w in data.get("when") or []):
        program["ticks"] = "ticks: 10"
    return program


def _engine_said(data: dict[str, Any]) -> str:
    parts = []
    if data.get("kinds"):
        parts.append(_records_said(data))
    if values := [v["name"].lower() for v in data.get("values") or []]:
        parts.append("holding " + ", ".join(values))
    if worked := [w["name"].lower() for w in data.get("worked") or [] if w.get("shown", True)]:
        parts.append("working out " + ", ".join(worked))
    if done := [w["done"] for w in data.get("when") or [] if w.get("done")]:
        parts.append("done by " + ", ".join(dict.fromkeys(done)))
    return "; ".join(parts)


def _value_in_use(value: dict[str, Any]) -> Any:
    """What a value holds once somebody has put something in: another of its choices, the other side of a yes or no, or a number
    other than its start and within what is allowed."""
    kind, start = value["kind"], value.get("start")
    if kind == "yes or no":
        return not bool(start)
    if kind == "choice":
        choices = value.get("choices") or [""]
        return choices[1] if len(choices) > 1 else choices[0]
    if kind in _COUNTED:
        least, most, begun = value.get("least"), value.get("most"), _begun_at(value)
        for x in (begun * 2, begun + 1, (least or 0) + 1, least, most):
            if x is not None and x != begun and (least is None or x >= least) and (most is None or x <= most):
                return int(x) if kind == "whole number" else x
        return begun
    if kind == "date":
        return datetime.date.today().isoformat()
    return start if isinstance(start, str) and start else f"{value['name']} one"


#: The kinds of value that are counted.
_COUNTED = ("number", "money", "percent", "whole number")


def _begun_at(value: dict[str, Any]) -> Any:
    """What a value begins at, as the engine begins it (engine.start): its start, or its kind's own."""
    start, kind = value.get("start"), value["kind"]
    if kind in _COUNTED:
        return start if isinstance(start, (int, float)) and not isinstance(start, bool) else 0
    if start is not None:
        return start
    return False if kind == "yes or no" else ((value.get("choices") or [""])[0] if kind == "choice" else "")


# ── the kits ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Kit:
    """A kit a program is built on: its name among the pieces, how a program on it is played or used, what her model is told it
    is, the shape of what it is made of, and how that is taken, its controls given, what it is made of said and its program
    written; and what kind of program it is for."""

    name: str
    played: str
    told: str
    shape: type[BaseModel]
    taken: Callable[[Any], dict[str, Any]]
    controls: Callable[[dict[str, Any]], list[dict[str, str]]]
    said: Callable[[dict[str, Any]], str]
    of: str = "game"
    program: Callable[[dict[str, Any]], dict[str, str]] | None = None
    #: The shape it is asked in where that grows with what she has made; its shape where it does not.
    shaped: Callable[[], type[BaseModel]] | None = None
    #: How what is painted for it is seen, said to her painter.
    seen: str = "seen from the side, whole"
    #: What its page proves of what it is made of, as a function of the program run there: what it is made of once mended, where
    #: it moved, and what was proved ({"data", "moved", "proved"}); nothing where it proves nothing. Declared with page_script()
    #: where the kit is, for a page runs no other script.
    proves: PageScript | None = None

    def written(self, data: dict[str, Any]) -> dict[str, str]:
        """Its program, written from what it is made of."""
        return self.program(data) if self.program else kit_program(self.name, data)

    def painted(self, data: dict[str, Any]) -> list[str]:
        """The pictures painted for what is in it: who is played and what comes along, or what is on its cards and squares, for a
        game; none for an app."""
        if self.of != "game":
            return []
        if "faces" in data:
            return list(data["faces"])
        if "kinds" in data:
            return [kind.get("picture") or kind["name"] for kind in data["kinds"] if kind.get("moves")]
        return [data["player"]["picture"], *(thing["picture"] for thing in data.get("things") or [])]


def _side_said(data: dict[str, Any]) -> str:
    return f"{data['length']} pixels of land, " + ", ".join(f"{t['name']} every {t['every']} pixels" for t in data["things"])


def _above_said(data: dict[str, Any]) -> str:
    return f"a {data['floor']} world {data['size']['w']} by {data['size']['h']} pixels, " + ", ".join(f"{t['count']} {t['name']}" for t in data["things"])


def _platforms_said(data: dict[str, Any]) -> str:
    return f"{data['length']} pixels of platforms" + (f", {data['climb']} up" if data["climb"] else "") + (
        ", " + ", ".join(f"{t['name']} every {t['every']} platforms" for t in data["things"]) if data["things"] else "")


#: The general engine, which every game of figures and things is built on, however it is played.
_WORLD_TOLD = ("a game of figures and things, built on the world engine: say how its player moves, where each thing comes from, how each "
               "moves, and whether it is to be had, harms, or can be beaten")


def _on_world(played: str) -> Kit:
    return Kit(WORLD, played, _WORLD_TOLD, WorldGame, world_taken, world_controls, _world_said, program=world_program, shaped=world_shape)


#: The kits the side, above and platforms worlds were first built as: kept for what was made on them, and what the world engine
#: builds its worlds with.
_FIRST = (
    Kit(SIDE, ONWARD, "a game seen from the side, of a figure going along land", SideCourse, side_course, side_controls, _side_said),
    Kit(ABOVE, ABOUT, "a game seen from above, of a figure moving about a space", AboveCourse, above_course, above_controls, _above_said),
    Kit(PLATFORMS, BETWEEN, "a game seen from the side, of a figure jumping from one platform to the next to reach the end", PlatformsCourse,
        platforms_course, platforms_controls, _platforms_said),
    # Four games on a board, held as four cases: what was asked was read as the nearest of them, and a chess explorer was built as
    # tiles to slide (9 December 2026). Kept for what was made on it; a game on a board is built on the game piece.
    Kit(BOARD, ON_A_BOARD, "a game on a board of squares or cards", BoardCourse, board_course, board_controls, _board_said,
        program=lambda data: {**kit_program(BOARD, data), "targets": "targets(s) { return board.targets(s); }"},
        seen="as one bold mark on a card, whole and centred"),
)

KITS: dict[str, Kit] = {kit.played: kit for kit in (
    *(_on_world(played) for played in (ONWARD, BETWEEN, CATCHING, FLYING, ABOUT)),
    Kit(GAME, IN_TURNS, "a game of pieces on a board of squares, played in turns", GameCourse, game_course, game_controls, _game_said,
        program=lambda data: {**kit_program(GAME, data), "targets": "targets(s) { return game.targets(s); }"},
        seen="as one bold mark on a playing piece, whole and centred"),
    Kit(RECORDS, KEEPING, "an app for keeping things and what is so of each", Records, records_taken, records_controls, _records_said,
        of="app", program=records_program),
    Kit(RECKON, WORKING, "an app that works something out from what is put in", Sums, sums_taken, _reckon_controls, _reckon_said,
        of="app", program=reckon_program,
        proves=page_script("() => { const m = reckon.mended(PROGRAM.sums()); return { data: m.sums, moved: m.moved, proved: m.proved }; }")),
)}


#: The app built on one engine. It is no kit of KITS: no reader yet reads a request into it, so it is no choice among them.
ENGINE_APP = Kit(ENGINE, ON_ONE_ENGINE, "an app built on one engine: what is put in or held, the things kept, what is worked out from "
                 "them, what doing something changes, and the words its rules choose", EngineApp, engine_taken, engine_controls,
                 _engine_said, of="app", program=engine_program)


def examples_of(kit: Kit, data: dict[str, Any]) -> dict[str, Any]:
    """One of each thing an app on a kit keeps, as its design's state has an example of everything it can hold: what the checks
    of an app try it with. Nothing for a game, whose kit makes its own."""
    if kit.name == RECKON:
        return {"values": {_key(g["name"]): _some_way_in(g) for g in data.get("given") or []}}
    if kit.name == ENGINE:
        held = {_key(v["name"]): (_value_in_use(v) if v.get("shown") != "kept" else _begun_at(v)) for v in data.get("values") or []}
        return {**examples_of(kit_named(RECORDS), data), "values": held}
    if kit.name != RECORDS:
        return {}
    key = _key

    def one(field: dict[str, Any], kind: dict[str, Any]) -> Any:
        points = _POINTS.match(field["kind"])
        if points:
            return 1 if points.group(1) == "one" else [1]
        return {"words": f"{kind['name']} one", "long words": "A few words of it.", "number": 1, "money": 1, "stars": 3, "yes or no": False,
                "date": datetime.date.today().isoformat(), "link": "https://example.com", "choice": (field["choices"] or [""])[0],
                "many words": [f"{kind['name']} one", f"{kind['name']} two"]}.get(field["kind"], "")

    return {key(k["many"]): [{"id": 1, **{key(f["name"]): one(f, k) for f in k["fields"]}}] for k in data.get("kinds") or []}


def _some_way_in(given: dict[str, Any]) -> Any:
    """What a given holds once somebody has put something in: another of its choices, or a number other than its start and within
    what is allowed. An example is of it in use, and is not where it begins."""
    if given["kind"] == "choice":
        names = [c["name"] for c in given["choices"]]
        return names[1] if len(names) > 1 else (names[0] if names else "")
    start, least, most = given["start"] or 0, given["least"], given["most"]
    for value in (start * 2, start + 1, (least or 0) + 1, least, most):
        if value is not None and value != start and (least is None or value >= least) and (most is None or value <= most):
            return int(value) if given["kind"] == "whole number" else value
    return start


def kit_named(name: str) -> Kit | None:
    """The kit of that name among the pieces, or None."""
    return next((kit for kit in (*KITS.values(), *_FIRST, ENGINE_APP) if kit.name == name), None)


def kit_for(design: Any) -> Kit | None:
    """The kit a program is built on: a game by how it is played and an app by how it is used, each a closed choice in its
    design, or where a kit is one of the pieces it was designed from. None for what is played or used some other way."""
    kind = getattr(design, "kind", "")
    how = getattr(design, "played", "") if kind == "game" else getattr(design, "used", "") if kind == "app" else ""
    kit = KITS.get(how) or next((kit for name in getattr(design, "pieces", []) if (kit := kit_named(name))), None)
    return kit if kit is not None and kit.of == kind else None


#: The state a program begins in, read in its page.
_BEGUN = page_script("() => JSON.parse(JSON.stringify(PROGRAM.initial()))")


async def what_it_begins_as(design: Any, code: str, browser: Any) -> dict[str, Any] | None:
    """The state a program begins in, as it begins in its page: for a game on a kit, what the kit makes of its course. None where
    it could not be begun."""
    return await _read_in_its_page(design, code, browser, _BEGUN)


async def what_its_page_proves(design: Any, kit: Kit, data: dict[str, Any], browser: Any) -> dict[str, Any] | None:
    """What a kit's page proves of what a program on it is made of (``Kit.proves``): {"data", "moved", "proved"}, the data mended
    where the proof moved an edge of it. None where the kit proves nothing or its page could not say."""
    if not kit.proves:
        return None
    from core.making.code_parts import assembled

    got = await _read_in_its_page(design, assembled(kit.written(data)), browser, kit.proves)
    return got if got and isinstance(got.get("data"), dict) else None


# ── What a program on a kit is made of, after her model changed it ─────────────────────────────────────────

#: Where a rule names something: its key, outside quoted words, with no field before it after a dot and no call after it.
_NAME_AT = r"(?<![.\w]){}\b(?!\s*\()"


def made_of_function(kit: Kit, data: dict[str, Any]) -> str | None:
    """The function of a program on a kit that what it is made of is written into ("course", "kept", "sums", "made")."""
    return next((name for name, code in kit.written(data).items() if code.startswith(f"{name}() {{\n    return ")), None)


def _renamed(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> dict[str, str]:
    """Each name in ``before`` that ``after`` has not, where in its place ``after`` has a name ``before`` has not, of the same
    kind: the one thing, called something else. By name as said, not by key."""
    old, new = [str(x.get("name") or "") for x in before], [str(x.get("name") or "") for x in after]
    keys_old, keys_new = {_key(n) for n in old}, {_key(n) for n in new}
    # One may have more than the other: what was added or taken away is called nothing else.
    return {a: b for i, (a, b) in enumerate(zip(old, new, strict=False)) if _key(a) != _key(b) and _key(a) not in keys_new and _key(b) not in keys_old
            and before[i].get("kind") == after[i].get("kind")}


def _renamed_in(data: dict[str, Any], names: dict[str, str]) -> dict[str, Any]:
    """``data`` with every rule, figure and mark that named a thing renamed in it named by its new name."""
    keys = {_key(a): _key(b) for a, b in names.items()}

    def rule(text: Any) -> Any:
        if not isinstance(text, str) or not text:
            return text
        parts = re.split(r"('[^']*'|\"[^\"]*\")", text)
        for old, new in keys.items():
            parts = [p if i % 2 else re.sub(_NAME_AT.format(re.escape(old)), new, p) for i, p in enumerate(parts)]
        return "".join(parts)

    def words(text: Any) -> Any:
        return re.sub(r"\{([^{}]*)\}", lambda m: "{" + rule(m.group(1)) + "}", text) if isinstance(text, str) else text

    out = json.loads(json.dumps(data))
    for w in out.get("worked") or []:
        w["sum"] = rule(w.get("sum"))
    for w in out.get("when") or []:
        for at in ("if", "where"):
            w[at] = rule(w.get(at))
        if w.get("changed"):
            w["changed"] = names.get(w["changed"], w["changed"])
        w["set"] = {keys.get(_key(k), k): rule(v) for k, v in (w.get("set") or {}).items()}
        if isinstance(w.get("add"), dict):
            w["add"]["values"] = {keys.get(_key(k), k): rule(v) for k, v in (w["add"].get("values") or {}).items()}
        w["says"] = words(w.get("says"))
    for w in out.get("words") or []:
        w["if"], w["says"] = rule(w.get("if")), words(w.get("says"))
    for v in out.get("values") or []:
        v["shown_if"] = rule(v.get("shown_if"))
    for f in out.get("figures") or []:
        f["field"] = names.get(f.get("field"), f.get("field"))
    for k in out.get("kinds") or []:
        k["done"] = names.get(k.get("done"), k.get("done"))
        if isinstance(k.get("again"), dict):
            k["again"]["field"] = names.get(k["again"].get("field"), k["again"].get("field"))
            if isinstance(k["again"].get("every"), str):
                k["again"]["every"] = names.get(k["again"]["every"], k["again"]["every"])
        if isinstance(k.get("practise"), dict):
            for at in ("ask", "answer"):
                k["practise"][at] = names.get(k["practise"].get(at), k["practise"].get(at))
    return out


def made_of_as_changed(kit: Kit, before: dict[str, Any], written: str) -> tuple[dict[str, Any], dict[str, str]] | None:
    """What a program on a kit is made of as the function it is written into now says it, taken as the kit takes it, with
    each field or value called something else called so in every rule that read it; and what was called something else.
    None where it says what it was, or what it says cannot be read or taken."""
    got = re.search(r"return\s+(\{.*\})\s*;?\s*\}\s*$", written, re.S)
    if got is None:
        return None
    try:
        after = json.loads(got.group(1))
    except ValueError:
        return None
    if not isinstance(after, dict) or after == before:
        return None
    names: dict[str, str] = {}
    # A kind of record is known by what many of it are called; a kind that has no such name (a kind of piece in a game) is
    # renamed by nothing here. Every changed game crashed here on 11 December 2026: both kinds were known by None.
    was = {k["many"]: k for k in before.get("kinds") or [] if k.get("many") is not None}
    for k in after.get("kinds") or []:
        if k.get("many") is not None and k["many"] in was:
            names.update(_renamed(was[k["many"]].get("fields") or [], k.get("fields") or []))
    names.update(_renamed(before.get("values") or [], after.get("values") or []))
    names.update(_renamed(before.get("given") or [], after.get("given") or []))
    try:
        data = kit.taken(kit.shape.model_validate(_renamed_in(after, names)))
    except (ValueError, TypeError):
        return None
    return data, names


def proof_said(kit: Kit, got: dict[str, Any]) -> str:
    """What a kit's page proved, said: each result worked out for every value that may be put in, or how much of it; and each edge
    that was moved, and why."""
    said = []
    for row in got.get("proved") or []:
        if row.get("holds") is True:
            said.append(f"{row['name']} is proved to be worked out for every value that may be put in")
        else:
            share = float(row.get("share") or 0.0)
            said.append(f"{row['name']} is proved to be worked out for {share:.1%} of what may be put in, and says where it cannot be")
    for row in got.get("moved") or []:
        edge = f"at least {row['least']:g}" if "least" in row else f"at most {row['most']:g}"
        said.append(f"{row['given']} is now {edge}, for past it {row['found'].lower()} cannot be worked out for anything else put in")
    return (f"On the {kit.name} kit, every value at once, none tried one at a time: " + "; ".join(said) + ".") if said else ""


async def _read_in_its_page(design: Any, code: str, browser: Any, script: PageScript) -> dict[str, Any] | None:
    """What ``script``, a function run in the program's page, gives; None where it gives no object or the page could not run it."""
    from core.making.experiment_browser import TRIAL_BROWSER_IO_S, close_trial_resource
    from core.making.trying import page_of
    from core.runtime.page_gateway import await_browser_call, get_page_gateway

    page = None
    try:
        page = await await_browser_call(get_page_gateway().new_page(browser, source="making.kits"),
                                        timeout=TRIAL_BROWSER_IO_S)
        await await_browser_call(page.set_content(page_of(design, code, tests=""), wait_until="load"),
                                 timeout=TRIAL_BROWSER_IO_S)
        got = await await_browser_call(get_page_gateway().read(page, script, source="making.kits"),
                                       timeout=TRIAL_BROWSER_IO_S)
        return got if isinstance(got, dict) else None
    except Exception as why:  # noqa: BLE001 - an unreadable kit cannot supply its initial state
        logger.info("%s could not be read on its kit: %s", getattr(design, "name", "it"), why)
        return None
    finally:
        if page is not None:
            await close_trial_resource(page.close, "trial page")
