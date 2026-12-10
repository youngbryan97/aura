"""What a program is to be, before any of it is written: its kind, what has to be so of it, and what it is made from.

Everything asked for is kept in the person's own words beside the rules it became, and a design that leaves any of it out
is asked for again. The rules are what the program is tested by, so they are things that can be seen to be so.
"""
from __future__ import annotations

import json
import math
import re
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic.json_schema import SkipJsonSchema

__all__ = ["APP", "Asked", "Control", "Design", "GAME", "Picture", "Rule", "SITE", "TOOL", "how_it_is_written", "in_proportion", "left_out", "with_an_icon", "with_every_ask"]


class Asked(BaseModel):
    asks: list[str] = Field(default_factory=list, max_length=16, description="each thing the program itself is to be or do, in words copied exactly from what they said")
    put: str = Field("", description="where they want it put, in their words; empty where they say nothing of it")


class Adds(BaseModel):
    adds: list[bool] = Field(default_factory=list, description="for each thing asked, in order, whether it asks for something about "
                             "the program that is not so already when every one of its rules holds")


class Rule(BaseModel):
    says: str = Field(description="one thing that is so when it works, that can be seen to be so")
    of: str = Field("", description="the words of theirs it comes from, copied exactly; empty where it is only what anybody would expect")


class Control(BaseModel):
    input: str = Field(description='for a game, a key ("ArrowLeft", "Space", "Enter", "a") or "pointer"; for an app, the label of a button or a field, exactly as it is shown')
    does: str


class Look(BaseModel):
    accent: str = Field("#4c6ef5", description="#rrggbb")
    palette: list[str] = Field(default_factory=list, max_length=6, description="colours as #rrggbb")
    scene: str = Field("", description="what is seen, and how it is drawn or laid out")
    ground: str = Field("", description="#rrggbb the whole of it is set on, chosen for what it is and who it is for; empty for "
                                        "plain light and dark")
    surface: str = Field("", description="#rrggbb of what stands on the ground: cards, panels and fields; empty to have it follow "
                                         "the ground")
    type: Literal["", "system", "humanist", "serif", "rounded", "mono", "condensed"] = Field(
        "", description="the type it is set in, for what it is and who it is for")
    corners: Literal["", "sharp", "soft", "round"] = Field("", description="how its corners are")
    density: Literal["", "compact", "comfortable", "airy"] = Field("", description="how close together its parts sit")


class Picture(BaseModel):
    """A picture she paints for it."""

    name: str = Field(max_length=40, description="what it is called where it is drawn")
    kind: Literal["icon", "backdrop", "thing"] = Field(description='"icon": what it is known by, seen small. "backdrop": what fills the view behind everything. "thing": something seen in it, by itself')
    shows: str = Field(max_length=200, description="what is seen in it, as a painter would be told")


class Called(BaseModel):
    """What a program is called, for whoever opens it. What it is is what was asked for (core/making/what_it_is.py)."""

    name: str = Field(max_length=60, description="what they call it, or a name of its own where they gave none")


class KnownBy(BaseModel):
    """What a program is known by, seen small."""

    thing: str = Field(max_length=80, description="one object or creature, seen whole and by itself, that stands for what it is; something that can be held or pointed at")


class Design(BaseModel):
    name: str = Field(max_length=60, description="what they call it, or a name of its own where they gave none")
    kind: Literal["game", "app", "site", "tool"] = Field(description=(
        '"game": played in a window, drawn, with time passing. "app": used through controls and lists, or drawn on and worked '
        'with. "site": pages to be read and looked around. "tool": run from a command line or called by other code'))
    language: str = Field("", description="for a tool, what it is written in")
    about: str = Field(max_length=300, description="one sentence, for whoever opens it")
    rules: list[Rule] = Field(default_factory=list, max_length=36, description="what has to be so for it to work, the ones it cannot be without first")
    state: dict[str, Any] = Field(default_factory=dict, description="for a game or an app, its state some way in, as an example: every name it has, with one of everything it can hold")
    means: dict[str, str] = Field(default_factory=dict, description="for each name in the state, and each in what it holds, what it is and in what unit: angles in radians from the right and clockwise, distances in pixels, times in seconds; and for where a thing is, which point of it: its middle, or its top left corner")
    controls: list[Control] = Field(default_factory=list, max_length=12)
    functions: list[str] = Field(default_factory=list, max_length=24, description="for a game or an app, the functions it is written in, each doing one thing, as name(s, ...): what it does")
    ends: str = Field("", description="for a game, how it is won or lost; empty where it goes on")
    scored: str = Field("", description="for a game, what is counted; empty where nothing is")
    moves_by_itself: bool = Field(False, description="for an app, whether time passing changes it (a timer, a simulation)")
    pieces: list[str] = Field(default_factory=list, max_length=14, description="the pieces it is made from, by name")
    played: Literal["", "onward along land, seen from the side", "about a space, seen from above", "between platforms, seen from the side",
                    "catching or dodging what falls or comes, on one screen", "flying onward through gaps", "on a board, a grid or cards",
                    "with pieces on a board of squares, in turns", "something else"] = Field("", description=(
        "for a game, how it is played: a figure going onward along land seen from the side (running, rolling, riding); one moving "
        "about a space seen from above; one jumping between platforms; one catching or dodging what falls or comes in, on one screen; "
        "one flying onward through gaps; a board, grid or cards; pieces on a board of squares, in turns; or something else"))
    used: Literal["", "keeping things and what is so of each", "working something out from what is put in", "something else"] = Field("", description=(
        "for an app, how it is used: keeping things and what is so of each (plants and when each was watered, films and whether "
        "each was seen, runs and how far each went, books and where each is); working something out from what is put in (a tip, "
        "a loan's payment, a recipe for more people, a measure in other units); or something else (a timer, a drawing, a game of words)"))
    look: Look = Field(default_factory=Look)
    pictures: list[Picture] = Field(default_factory=list, max_length=6, description="the pictures to be painted for it: its icon, and for a game what is behind it and what is seen most")
    #: For a game built on a kit (core/making/kits.py), what the kit is given. Worked out after the design and never asked for in it,
    #: so it is no part of the shape her model writes a design in.
    course: SkipJsonSchema[dict[str, Any]] = Field(default_factory=dict)
    #: The day its tests are tried on, YYYY-MM-DD: the day they were first written to, and the same every day after, so that a test
    #: of "this week" means the week it was written in. LIVE 5 December 2026 a run tracker's tests said "today is 2026-11-23" and
    #: were tried on the clock of whatever day it was, and what held on one day failed a week later. Never asked of her model.
    tried_on: SkipJsonSchema[str] = Field("")

    def said(self) -> str:
        """The design as whoever writes it reads it."""
        lines = [f"{self.name}: {self.about}", "Rules:", *(f"  - {rule.says}" for rule in self.rules)]
        if self.state:
            lines.append(f"State, some way in, with every name it has and no other: {json.dumps(self.state, ensure_ascii=False)}")
        if self.means:
            lines += ["where", *(f"  {name}: {what}" for name, what in self.means.items())]
        if self.functions:
            lines += ["Written in these functions, each short, called as this.name(...):", *(f"  {f}" for f in self.functions)]
        if self.controls:
            lines += ["Controls, by the labels they have:" if self.kind == "app" else "Controls:",
                      *(f"  {control.input}: {control.does}" for control in self.controls)]
        for label, text in (("Ends", self.ends), ("Counts", self.scored), ("Looks", self.look.scene)):
            if text:
                lines.append(f"{label}: {text}")
        if self.look.palette:
            lines.append("Colours: " + " ".join(self.look.palette))
        painted = [p for p in self.pictures if p.kind != "icon"]
        if painted and self.kind in {"game", "app"}:
            lines += ["Pictures there are of it, by their names:", *(f"  {p.name} ({p.kind}): {p.shows}" for p in painted)]
        if self.tried_on and self.kind in {"game", "app"}:
            lines.append(f"Its tests are tried as on {on_the_day(self.tried_on)}, at noon: in them new Date(), Date.now() and dates.today() give that day.")
        return "\n".join(lines)


def on_the_day(day: str) -> str:
    """A day, YYYY-MM-DD, as it is said: "Saturday 5 December 2026"."""
    import datetime

    at = datetime.date.fromisoformat(day)
    return f"{at:%A} {at.day} {at:%B %Y}"


def with_an_icon(design: Design) -> Design:
    """The design with something to be known by, where it has nothing. What it is, is for whoever paints it to find out: how it
    looks is a screen, and a screen is no icon."""
    icons = [p for p in design.pictures if p.kind == "icon"]
    if design.kind in {"game", "app"} and not icons:
        icons = [Picture(name="icon", kind="icon", shows="")]
    names: dict[str, Picture] = {}
    for picture in design.pictures:
        if picture.kind != "icon" and picture.name.strip() and design.kind in {"game", "app"}:
            names.setdefault(picture.name.strip(), picture)
    design.pictures = [*icons[:1], *list(names.values())[:5]]
    return design


def left_out(design: Design) -> list[str]:
    """What a design lacks to be one."""
    wrong = []
    if not design.rules:
        wrong.append("it has no rules")
    if design.kind == "game" and not design.controls:
        wrong.append("it has no controls")
    if design.kind in {"game", "app"} and not design.state:
        wrong.append("it has no state")
    return wrong


def with_every_ask(design: Design, asks: list[str]) -> Design:
    """The design with everything they asked for among its rules: what no rule is of is a rule in their own words."""
    from core.understanding.carriers.finding import quoted_in

    for ask in asks:
        if not any(rule.of and (quoted_in(ask, rule.of) or quoted_in(rule.of, ask)) for rule in design.rules):
            design.rules.append(Rule(says=ask, of=ask))
    return design


def in_proportion(design: Design, asks: list[str]) -> list[Rule]:
    """The rules, as many as what was asked bears: a few for each thing asked, and a few of what anybody would expect. A
    small request given forty rules is an hour of somebody's evening."""
    from core.understanding.carriers.finding import quoted_in

    kept: list[Rule] = []
    of_each: dict[str, int] = {}
    for rule in design.rules:
        key = next((ask for ask in asks if rule.of and (quoted_in(ask, rule.of) or quoted_in(rule.of, ask))), "")
        if of_each.get(key, 0) < A_FEW:
            of_each[key] = of_each.get(key, 0) + 1
            kept.append(rule)
    return kept


#: How many rules a design has for each thing they asked, and for all that nobody asked and anybody would expect.
A_FEW = 5

_CHANCE = ("Use rnd() between(a,b) int(a,b) pick(list) shuffle(list) for chance, never Math.random. play(name) makes a sound: blip "
           "pick chime hit win lose step shoot jump bell tick.")

GAME = f"""A game is one JavaScript object. Its state is plain data: numbers, strings, lists and objects, no functions.
  initial()       the state as play begins
  update(s, e)    changes s for one event e. e.type is "tick" (60 a second: e.dt seconds, e.held such as {{ArrowLeft: true}}, e.pointer {{x, y, down}}), "key" (e.key, e.down true or false) or "pointer" (e.x, e.y, e.down, e.moved)
  score(s)        a number, where something is counted
  over(s)         false while it goes on, then {{won: true or false, say: "..."}}
  hud(s)          [{{label, value}}] shown above it
  targets(s)      for a game played with the pointer, where pressing it does something now, as [{{x, y}}]: the cards, squares or buttons that can be pressed. What plays it and tests it presses these
  draw(s, g)      draws s and changes nothing. Anything longer is split into functions beside these, called as this.name(...). The world is W=960 wide and H=600 high with 0,0 at the top left
Keys: "ArrowLeft" "ArrowRight" "ArrowUp" "ArrowDown" "Space" "Enter" or a lower-case letter. {_CHANCE}
The window, the start, pause and end screens, the score and the best score are there already."""

PEN = """g.clear(color) g.sky(top, bottom) g.rect(x,y,w,h,color,{r,stroke,width,alpha,glow}) g.circle(x,y,r,color,{..}) g.ellipse(x,y,rx,ry,color,{turn}) g.line(x1,y1,x2,y2,color,width) g.poly([[x,y],..],color,{..}) g.wedge(x,y,r,fromAngle,toAngle,color,{solid}) fades outward unless solid, g.text(words,x,y,{size,color,align,weight}) g.at(x,y,angle,g => ...) draws turned about a place, g.glow(x,y,r,color,strength) is light added. g.screen(g => ...) draws in the view's own place while the world is moved (a sky, a frame, words). g.t seconds, g.ctx the canvas context. A color of null with {stroke} draws an outline."""

APP = f"""An app is one JavaScript object. Its state is plain data: numbers, strings, lists and objects, no functions. It is kept between openings, and Undo is there already.
  initial()       the state as it begins, before anybody has used it: empty of records
  update(s, e)    changes s for one event e: {{type:"do", name, value}} from a button, {{type:"input", name, value}} from a field, {{type:"key", key, down}}, and {{type:"tick", dt, now}} ten times a second where it moves by itself (now is milliseconds)
  view(s, ui)     what is shown for s, changing nothing: a tree of ui parts. Anything longer is split into functions beside these, called as this.name(...).
  look            {{ accent: "#rrggbb" }}: the colour its main buttons and marks are drawn in, where it is to be other than its design's
  derived(s)      what is worked out from the state (totals, a list sorted, filtered or added up, what clashes with what), as {{name: value}}: view and the tests read it as part of s, and update never keeps or changes it.
ui.column(..) ui.row(..) ui.card(..) ui.grid(..) ui.title(t) ui.heading(t) ui.text(t) ui.note(t) ui.big(t) ui.badge(t,"good|bad|warm") ui.divider() ui.spacer()
ui.stat(label, value, {{sub, trend:"up|down"}}) a figure with what it is and where it is going; ui.chip(label, name, value, on) one of several things picked or not, sends "do"
ui.button(label, name, value, {{tone, icon, disabled, hint}}) icon is one of the icons below; tone is "primary" for the one used most there, "danger" for what takes something away, and none for the rest; ui.toggle(label, name, value, on) sends "do"
ui.input(label, name, value, {{placeholder, enter:"name sent on Enter", type}}) ui.number(label,name,value,{{min,max,step}}) ui.date(label,name,"2026-11-23") ui.area(label,name,value,{{rows}}) ui.check(label,name,on) ui.select(label,name,value,[value or [value,label]]) ui.slider(label,name,value,{{min,max,step}}) send "input"
ui.empty(title, hint, icon) where there is nothing yet; ui.dialog(title, ..parts) over everything while it is in the view, for what is to be decided first: its first button leaves things as they were, and Escape presses it; ui.toast(words, "good|bad") a word that something was done; ui.icon(name)
Icons: plus minus check close trash edit download upload search star heart clock calendar play pause stop refresh settings user users cart list filter sort arrow-right arrow-left chevron info warn copy share print home leaf drop sun moon bell tag book chart money pin food
ui.list(items, (item, i) => part) ui.table(heads, rows of cells) ui.tabs(names, chosen, name) ui.progress(value, of) ui.bars([{{label,value,show}}]) ui.lines([numbers]) ui.canvas(name, w, h, (g, w, h) => ...) sends "do" with {{x, y}} when pressed; g is the pen, with the canvas's own methods and properties too (g.fillRect, g.fillStyle)
Labels of buttons that stand together differ, and so do those of fields shown together, so each can be told from the rest. {_CHANCE}"""

#: How the pictures she painted are drawn.
PICTURES = {"game": 'Its pictures, each by its name: g.picture("name", x, y, {size, turn, flip, alpha}) draws one centred on x, y, its longer side as long as size; g.backdrop("name", {scroll, vertical, alpha}) fills the view with one, however the world is moved, scrolled across by scroll pixels, or down where vertical. Every picture painted for it is drawn, and none that was not.',
            "app": 'Its pictures, each by its name: ui.picture("name", {height, says}).'}

SITE = """A site is one HTML document body, with a <style> of its own and, where needed, one <script>. No address outside the page is used: pictures are drawn as inline SVG, fonts are the system's. Every link goes to a part of the page that is there. It reads well at 400 and at 1200 pixels wide, in light and in dark."""

TOOL = """A tool is one file of {language} that is run as: {run}. It reads its arguments and its standard input, writes its answer to standard output and what went wrong to standard error, and leaves with 0 when it did what was asked and not 0 when it did not. With --help it says how it is used. It uses no network and nothing that has to be installed: {has}."""


def _seen_at(colour: str) -> float:
    """How light a colour is, as the eye takes it (WCAG 2 relative luminance)."""
    parts = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    r, g, b = (c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in parts)
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


#: How far words are to stand out from what is behind them: the standard's 4.5 to 1, and a little over for what is drawn on it.
STANDS_OUT = 4.8


def that_can_be_read_on(accent: str) -> str:
    """An accent white words can be read on: itself where they can, and darkened until they can where they cannot. LIVE 24
    November 2026 an app's own button was at 4.3 to 1 in the accent its design chose, and the mend of that made every
    button of it red."""
    if not re.fullmatch(r"#[0-9a-fA-F]{6}", accent or ""):
        return "#4263eb"
    colour = accent.lower()
    for _step in range(40):
        if 1.05 / (_seen_at(colour) + 0.05) >= STANDS_OUT:
            break
        colour = "#" + "".join(f"{int(int(colour[i:i + 2], 16) * 0.95):02x}" for i in (1, 3, 5))
    return colour


#: How far a control is to stand out from what is behind it (WCAG 2.1, 1.4.11 Non-text Contrast).
A_CONTROL_STANDS_OUT = 3.0
#: How far words are to stand out where they are quiet, and still read (WCAG 2.1, 1.4.3, AA).
QUIET_STANDS_OUT = 4.5
#: The colours what is good, bad, or to be watched is said in, on a light ground and on a dark one (core/making/frame.css).
SIGNALS = {"--good": ("#17803d", "#4ccb7c"), "--bad": ("#c0362c", "#ff8177"), "--warm": ("#9a6700", "#e0a93b")}
#: The type a program may be set in: each a family of faces this machine and most others have, best first.
TYPE = {"system": '-apple-system, "SF Pro Text", system-ui, sans-serif',
        "humanist": '"Avenir Next", "Segoe UI", "Gill Sans", system-ui, sans-serif',
        "serif": '"Iowan Old Style", Charter, Georgia, "Times New Roman", serif',
        "rounded": 'ui-rounded, "SF Pro Rounded", "Arial Rounded MT Bold", system-ui, sans-serif',
        "mono": 'ui-monospace, "SF Mono", Menlo, Consolas, monospace',
        "condensed": '"Avenir Next Condensed", "DIN Condensed", "Arial Narrow", system-ui, sans-serif'}
#: The corners and the spacing a program's parts have, by its look's word for them.
CORNERS = {"sharp": "3px", "soft": "12px", "round": "20px"}
DENSITY = {"compact": "6px", "comfortable": "8px", "airy": "11px"}


def _hex(colour: str) -> str | None:
    return colour.lower() if re.fullmatch(r"#[0-9a-fA-F]{6}", colour or "") else None


def _contrast(a: str, b: str) -> float:
    la, lb = _seen_at(a), _seen_at(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


def _mixed(a: str, b: str, share: float) -> str:
    """``a`` with ``share`` of ``b`` in it, as sRGB channels are mixed."""
    return "#" + "".join(f"{round(int(a[i:i + 2], 16) * (1 - share) + int(b[i:i + 2], 16) * share):02x}" for i in (1, 3, 5))


def _moved_until(colour: str, toward: str, holds: Any) -> str:
    """``colour``, moved toward ``toward`` a step at a time until ``holds(colour)``; ``toward`` itself where no step does."""
    for step in range(21):
        tried = _mixed(colour, toward, step / 20)
        if holds(tried):
            return tried
    return toward


def tokens_of(look: Look) -> dict[str, str]:
    """What a program's look sets of the page it is shown on, as its custom properties: its ground and what stands on it, and
    ink, quiet words and lines worked out from them so that each stands out as far as the standard asks; its type, corners and
    spacing. Nothing for what the look leaves to the page."""
    out: dict[str, str] = {}
    ground = _hex(look.ground)
    if ground:
        dark = _seen_at(ground) < 0.179  # where black and white stand out from it equally
        far = "#ffffff" if dark else "#000000"
        surface = _hex(look.surface) or _mixed(ground, "#ffffff", 0.06 if dark else 0.55)
        # Words are read on what stands on the ground and on the ground itself.
        ink = _moved_until(_mixed(ground, far, 0.85), far,
                           lambda c: _contrast(c, surface) >= STANDS_OUT and _contrast(c, ground) >= QUIET_STANDS_OUT)
        # Quiet words are read on the ground as well as on what stands on it. LIVE 5 December 2026 two dinner planners' quiet words
        # stood out 4.5 to 1 from their surface and 4.48 from the ground they were written on.
        quiet = _moved_until(_mixed(surface, ink, 0.55), ink,
                             lambda c: _contrast(c, surface) >= QUIET_STANDS_OUT and _contrast(c, ground) >= QUIET_STANDS_OUT)
        # Words on the accent are near black on a dark ground and white on a light one, so that moving the accent away from the
        # ground makes it stand out from the ground and its words stand out from it, both at once.
        on_accent = "#111111" if dark else "#ffffff"
        accent = _moved_until(_hex(look.accent) or "#4263eb", far,
                              lambda c: _contrast(c, ground) >= A_CONTROL_STANDS_OUT and _contrast(c, on_accent) >= QUIET_STANDS_OUT)
        out.update({"--ground": ground, "--surface": surface, "--ink": ink, "--quiet": quiet, "--line": _mixed(surface, ink, 0.14),
                    "--accent": accent, "--on-accent": on_accent, "color-scheme": "dark" if dark else "light"})
        # What is good, bad or to be watched is said in its colour, on the ground and on what stands on it, and words are written
        # on it as on the accent. LIVE 5 December 2026 five of her apps with a dark look of their own had the window's Start over
        # at 2.4 to 3.0 to 1, in the red that is read on a light ground: no mend of the program could reach it.
        for name, (light, on_dark) in SIGNALS.items():
            out[name] = _moved_until(on_dark if dark else light, far,
                                     lambda c: _contrast(c, surface) >= STANDS_OUT and _contrast(c, ground) >= STANDS_OUT
                                     and _contrast(c, on_accent) >= QUIET_STANDS_OUT)
    if look.type:
        out["--font"] = TYPE[look.type]
    if look.corners:
        out["--round"] = CORNERS[look.corners]
    if look.density:
        out["--space"] = DENSITY[look.density]
    return out


def _from_hsl(hue: float, saturation: float, lightness: float) -> str:
    import colorsys

    r, g, b = colorsys.hls_to_rgb((hue % 360) / 360.0, lightness, saturation)
    return "#" + "".join(f"{round(c * 255):02x}" for c in (r, g, b))


def described(look: Look) -> str:
    """A look in words: what of it sets how a program is seen."""
    return ", ".join(f"{name} {value}" for name, value in (("ground", look.ground), ("accent", look.accent), ("type", look.type),
                                                            ("corners", look.corners), ("density", look.density)) if value)


def diverse_looks(current: Look, seed: str, many: int, apart_from: Sequence[Look] = ()) -> list[Look]:
    """Looks as unlike each other, the one it has and ``apart_from`` (her other programs' looks) as they can be: grounds around
    the colour wheel, light and dark, each with an accent across the wheel from it, a type, corners and a density. Made, not
    chosen from a list of themes; the farthest from what is already among them taken first (farthest-point sampling), from where
    the program's name begins, so that each program is given its own."""
    import hashlib

    types, corners, densities = list(TYPE), list(CORNERS), list(DENSITY)
    start = int(hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8], 16)
    pool = []
    for step in range(12):
        hue = (start % 360 + step * 30) % 360
        for dark in (False, True):
            ground = _from_hsl(hue, 0.28 if dark else 0.32, 0.11 if dark else 0.955)
            accent = _from_hsl(hue + 165, 0.62, 0.62 if dark else 0.42)
            pool.append(Look(accent=accent, ground=ground, type=types[(start + step) % len(types)],
                             corners=corners[(start // 7 + step) % len(corners)], density=densities[(start // 13 + step) % len(densities)]))

    def where(look: Look) -> tuple[float, ...]:
        import colorsys

        if not _hex(look.ground):
            return (0.5, 0.0, 0.0, -1.0, -1.0, -1.0)
        r, g, b = (int(look.ground[i:i + 2], 16) / 255 for i in (1, 3, 5))
        hue, light, _sat = colorsys.rgb_to_hls(r, g, b)
        return (light, math.cos(2 * math.pi * hue), math.sin(2 * math.pi * hue), float(types.index(look.type)) if look.type in types else -1.0,
                float(corners.index(look.corners)) if look.corners in corners else -1.0, float(densities.index(look.density)) if look.density in densities else -1.0)

    def apart(a: Look, b: Look) -> float:
        pa, pb = where(a), where(b)
        return 3 * abs(pa[0] - pb[0]) + math.dist(pa[1:3], pb[1:3]) + sum(0.5 for x, y in zip(pa[3:], pb[3:], strict=True) if x != y)

    chosen: list[Look] = []
    while pool and len(chosen) < many:
        best = max(pool, key=lambda look: min(apart(look, other) for other in [current, *apart_from, *chosen]))
        chosen.append(best)
        pool.remove(best)
    return chosen


#: The pieces a game is drawn with, which are told to whoever writes one: what is drawn with them is drawn well. And what tells
#: whether two things touch: written by hand it is wrong in a way of its own each time (LIVE 29 November 2026 a hedgehog took
#: every apple within its own height of it, the moment each came into view).
DRAWN_WITH = ("scene", "figures", "light", "weather", "meters", "trails", "cloth", "hits")


def how_it_is_written(design: Design) -> str:
    return {"game": GAME, "app": APP, "site": SITE}.get(design.kind, "")
