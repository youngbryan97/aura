"""Games built on a kit: what the program is made of, said as data, and the kit (core/making/pieces/kits.js) that makes it a whole game.

Bryan, 30 November 2026, of Hillside holding all 31 of its checks and looking like nothing anybody would show: "we need much better
capability. not just tests. but building the actual capability to match the quality we want." Her model wrote every slope, every
place a thing stands and every frame of a game in raw canvas calls, and the checks could only keep it from being broken. A studio
builds on an engine; here a game of a figure going along land is built on the side kit, which holds how it moves, feels, looks and
is placed, and her model says what is in it: how long, how steep, what is to be had and what harms. The program is written from that
by the system, its state is what the kit makes of it, and what more its rules ask is built in as any rule is, and judged by its tests.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Literal

from pydantic import BaseModel, Field

__all__ = ["ONWARD", "SIDE", "SideCourse", "side_controls", "side_course", "side_program", "what_it_begins_as"]

logger = logging.getLogger("Making.Kits")

#: The name of the side kit among the pieces, and how a game built on it is played (Design.played).
SIDE = "side"
ONWARD = "onward along land, seen from the side"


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


def side_program(course: dict[str, Any]) -> dict[str, str]:
    """The program of a game on the side kit, written whole from its course: each function a line, but what it is made of."""
    return {
        "initial": "initial() { return side.begin(this.course()); }",
        "course": "course() {\n    return " + json.dumps(course, indent=2, ensure_ascii=False).replace("\n", "\n    ") + ";\n  }",
        "update": "update(s, e) { side.step(s, e, this); }",
        "draw": "draw(s, g) { side.draw(s, g, this); }",
        "score": "score(s) { return s.score; }",
        "over": "over(s) { return side.over(s); }",
        "hud": "hud(s) { return side.hud(s); }",
    }


async def what_it_begins_as(design: Any, code: str, browser: Any) -> dict[str, Any] | None:
    """The state a program begins in, as it begins in its page: for a game on a kit, what the kit makes of its course. None where
    it could not be begun."""
    from core.making.trying import page_of
    from core.runtime.page_gateway import get_page_gateway, page_script

    begun = page_script("() => JSON.parse(JSON.stringify(PROGRAM.initial()))")
    page = await get_page_gateway().new_page(browser, source="making.kits")
    try:
        await page.set_content(page_of(design, code, tests=""), wait_until="load")
        got = await get_page_gateway().read(page, begun, source="making.kits")
        return got if isinstance(got, dict) else None
    except Exception as why:  # noqa: BLE001 - a course the kit cannot begin is no state, and the game is made without the kit
        logger.info("%s could not be begun on its kit: %s", getattr(design, "name", "it"), why)
        return None
    finally:
        await page.close()
