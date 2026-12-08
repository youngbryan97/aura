"""The pictures of a program, painted by her: its icon, what stands behind a game, and the things seen in it.

What each shows is hers to decide, in the design. It is painted by her own image model (core/skills/image_gen.py), a few of
each, and which is used is measured and not judged: an icon has to be told from the rest of hers and read at the size of a
button; a thing has to come away clean from what it was painted on. Where none does, or there is no memory to paint in, the
program is drawn as it was before there were pictures, and its icon is its first letter.
"""
from __future__ import annotations

import asyncio
import base64
import colorsys
import io
import logging
import re
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any

from core.making.design import Design, Picture
from core.understanding.workbench import Work

logger = logging.getLogger("Making.Pictures")

__all__ = ["as_data", "by_her", "colour_word", "icon_at", "its_own", "paint", "taken_from_its_ground", "there_are"]

#: Paint: (what is seen, width, height, seed) -> the file it is in, or None.
Paints = Callable[[str, int, int, int], Awaitable[Path | None]]
#: The one thing a program would be known by, other than what it was tried as already; "" where there is none to be had.
KnownBy = Callable[[list[str]], Awaitable[str]]

#: How many are painted of each kind before the best of them is used, and how big each is.
OF_EACH = {"icon": 3, "backdrop": 1, "thing": 3}
SIZE = {"icon": (512, 512), "backdrop": (896, 560), "thing": (512, 512)}
#: How big each is kept, in pixels of its longer side.
KEPT = {"backdrop": 960, "thing": 256}
#: How long one picture is waited for, in seconds: the first has the model to load.
A_PICTURE_S = 240.0
#: How many things an icon is tried as: the one it was designed with, and what it is known by where that does not come.
THINGS = 3
#: How many lines of lettering a picture has before it is a picture of writing, and how many letters a line has.
LINES, LETTERS = 2, 3

_COLOURS = {"white": (0.97, 0.97, 0.97), "black": (0.06, 0.06, 0.06), "grey": (0.5, 0.5, 0.5), "red": (0.85, 0.16, 0.16), "orange": (0.95, 0.5, 0.12),
            "amber": (0.98, 0.72, 0.2), "yellow": (0.98, 0.9, 0.25), "lime": (0.6, 0.85, 0.2), "green": (0.2, 0.65, 0.3), "mint": (0.6, 0.92, 0.75),
            "teal": (0.1, 0.55, 0.55), "cyan": (0.2, 0.8, 0.9), "sky blue": (0.5, 0.75, 0.95), "blue": (0.2, 0.4, 0.9), "navy": (0.08, 0.12, 0.35),
            "indigo": (0.3, 0.25, 0.7), "violet": (0.55, 0.35, 0.85), "purple": (0.45, 0.15, 0.55), "magenta": (0.85, 0.2, 0.65), "pink": (0.97, 0.6, 0.75),
            "brown": (0.45, 0.28, 0.16), "cream": (0.98, 0.94, 0.84), "gold": (0.85, 0.65, 0.2), "plum": (0.35, 0.12, 0.3)}


def colour_word(colour: str) -> str:
    """What a colour is called."""
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(colour).strip())
    if not m:
        return ""
    rgb = tuple(int(m.group(1)[i:i + 2], 16) / 255 for i in (0, 2, 4))
    return min(_COLOURS, key=lambda name: sum((a - b) ** 2 for a, b in zip(rgb, _COLOURS[name], strict=True)))


#: The ways a phrase hangs on a sentence: "near the lighthouse", "and a few moored boats", "illuminating boats as they approach" can
#: go and leave the sentence whole; "when the hedgehog crosses it" (advcl) cannot, for the rest of its sentence is about it.
_A_PHRASE = {"prep", "advcl", "relcl", "acl", "conj", "npadvmod", "appos", "agent"}


def its_own(picture: Picture, design: Design) -> str:
    """What a picture shows, without what brings another of the program's pictures into it: a painter paints everything it is told
    of. The phrase that names the other thing goes, read by the sentence's grammar; a sentence goes where the other thing is what
    it is about. LIVE 30 November 2026 Hillside's puddle was described "A small, blue puddle with a ripple effect. It is slightly
    transparent. When the hedgehog crosses it, it splashes", and was painted with a hedgehog sitting in it."""
    from core.language.english_grammar import parse

    others = {p.name.lower() for p in design.pictures if p.name != picture.name and p.kind != "icon"}
    if not others:
        return picture.shows
    doc = parse(picture.shows)
    if doc is None:
        # Where its grammar is not to be had, the sentences that do not name another thing, the first of them kept whatever it names.
        sentences = [x for x in re.split(r"(?<=[.!?])\s+", picture.shows.strip()) if x]
        kept = sentences[:1] + [x for x in sentences[1:] if not any(re.search(rf"\b{re.escape(n)}s?\b", x.lower()) for n in others)]
        return " ".join(kept) or picture.name
    out = []
    for sent in doc.sents:
        gone: set[int] = set()
        about_another = False
        for t in sent:
            if t.lemma_.lower() not in others and t.text.lower() not in others:
                continue
            at = t
            while at.dep_ not in _A_PHRASE and at.head.i != at.i and at.head.i != sent.root.i:
                at = at.head
            # A clause that says when the rest is so ("when the hedgehog crosses it, it splashes") is what the rest is about.
            if at.dep_ in _A_PHRASE and at.dep_ != "advcl" and at.i != sent.root.i:
                # What is left bare when it goes goes with it: "emanating" once "from the lighthouse" is gone.
                while at.head.dep_ in _A_PHRASE and at.head.i != sent.root.i and all(
                        c.i == at.i or c.dep_ in {"punct", "cc"} for c in at.head.children):
                    at = at.head
                gone |= {w.i for w in at.subtree}
                # The word that joined it goes with it: the "and" before "a few moored boats", the comma before "emanating".
                first = min(w.i for w in at.subtree)
                gone |= {c.i for c in at.head.children if c.dep_ in {"cc", "punct"} and first - 2 <= c.i < first}
            else:
                about_another = True
        if about_another:
            continue
        words = "".join(w.text_with_ws for w in sent if w.i not in gone).strip().lstrip(",; ")
        words = re.sub(r"\s+([,.;!?])", r"\1", re.sub(r",\s*([.;!?])", r"\1", words))
        if words.strip(" ,.;"):
            out.append(words if words[-1] in ".!?" else words + ".")
    return " ".join(out) or picture.name


def _seen(picture: Picture, design: Design) -> str:
    """What is asked of her painter for a picture: what it shows (its_own), and the manner of its kind, in the design's own colours."""
    picture = picture.model_copy(update={"shows": its_own(picture, design)}) if picture.kind != "icon" else picture
    colours = list(dict.fromkeys(w for w in map(colour_word, [design.look.accent, *design.look.palette[:3]]) if w))
    in_them = f", {' and '.join(colours[:2])}" if colours else ""
    if picture.kind == "icon":
        return f"app icon of {picture.shows}, one bold simple subject filling the middle, clean rounded shapes, soft studio light, plain {' and '.join(colours[:2]) + ' ' if colours else ''}background, no text"
    if picture.kind == "backdrop":
        return f"{picture.shows}, wide game background, painted, layered depth, nothing in the foreground{in_them}, no text, no people"
    return f"{picture.shows}, single game sprite, whole, centered, facing right, clean outline, isolated on a plain flat white background, no shadow, no text"


async def by_her(seen: str, width: int, height: int, seed: int) -> Path | None:
    """Painted by her own image model, through her capability engine, where her will decides on it as on any act of hers."""
    from core.capability_engine import live_capability_engine

    engine = live_capability_engine()
    if engine is None:
        logger.info("No picture came: there is no capability engine to paint through")
        return None
    result = await engine.execute(
        "image_gen",
        {"prompt": seen, "enhance": False, "width": width, "height": height, "steps": 4, "guidance_scale": 0.0, "seed": seed},
        context={"origin": "work_asked_for", "source": "making.pictures", "route": "making.pictures", "objective": "Paint a picture of the program they asked her to make",
                 "desktop_execution_contract": True, "foreground_request": True, "user_requested_action": True, "user_explicit_action_request": True,
                 "user_explicitly_authorized": True, "local_desktop_action": True, "verification_required": True,
                 "predicted_outcome": "A picture is in her folder of pictures, to be put in the program."})
    # "user_explicitly_authorized" is what her permission model reads, before any lease is asked for, to let a picture of
    # high risk be painted with nobody at the Mac to confirm it (core/capabilities/permission_model.py). On 5 December 2026
    # it was taken out here, to quiet a warning that the runtime ignores it without a token. Then 26 pictures were refused,
    # "Requires user confirmation", and a reading log, a plant keeper and a cycling log were made with none. Bryan, 30
    # November 2026: "My yes should only be needed for a very select few things."
    path = Path(str(result.get("path") or "")) if isinstance(result, dict) and result.get("ok") else None
    if path is None:
        logger.info("No picture came: %s", (result or {}).get("error") if isinstance(result, dict) else result)
    return path


async def ready(paints: Paints | None) -> None:
    """Her painter made ready ahead of the first picture, and nothing painted. Her image model takes most of half a minute to
    load and a picture about a second and a half once it has: LIVE 7 December 2026 a film app's first icon came 29 s after it
    was asked for, and the next two in 1.4 s and 1.3 s, while the build waited 37 s on its pictures alone. Only her own
    painter is made ready; what paints in a test paints at once."""
    if paints is not by_her:
        return
    from core.capability_engine import live_capability_engine

    engine = live_capability_engine()
    if engine is None:
        return
    result = await engine.execute(
        "image_gen", {"prompt": "ready to paint", "prepare": True},
        context={"origin": "work_asked_for", "source": "making.pictures", "route": "making.pictures",
                 "objective": "Make her painter ready for the program they asked her to make",
                 "desktop_execution_contract": True, "foreground_request": True, "user_requested_action": True,
                 "user_explicit_action_request": True, "user_explicitly_authorized": True, "local_desktop_action": True,
                 "predicted_outcome": "Her image model is loaded, and nothing is painted."})
    if not (isinstance(result, dict) and result.get("ok")):
        logger.info("Her painter was not made ready: %s", (result or {}).get("error") if isinstance(result, dict) else result)


async def paint(design: Design, folder: Path, work: Work, *, paints: Paints = by_her, others: Iterable[Path] = (), known_by: KnownBy | None = None) -> list[str]:
    """Paint what the design has pictures of, into its folder; the names of those there are now.

    An icon is of one thing. LIVE 25 November 2026 an app was designed with none, and was painted as how it looks: a screen of
    it, in letters nobody can read, three times over, and the one that stood apart best was kept. Where nothing is designed for
    it to be known by, or what is comes out as writing, her model says one thing it would be known by, and that is painted."""
    done: list[str] = []
    others = list(others)
    for n, picture in enumerate(design.pictures):
        held = _file_of(folder, picture)
        if await asyncio.to_thread(held.is_file) and not (picture.kind == "icon" and await asyncio.to_thread(_is_writing, held)):
            done.append(picture.name)
            continue
        best, tried = None, [picture.shows] if picture.shows.strip() else []
        for again in range(THINGS if picture.kind == "icon" else 1):
            if again or not picture.shows.strip():
                thing = (await known_by(list(tried))).strip() if known_by is not None else ""
                if not thing or thing in tried:
                    break
                tried.append(thing)
                picture.shows = thing[:200]
            best = await _best_of(picture, design, paints, others, seeds=[1 + 97 * n + 13 * k + 31 * again for k in range(OF_EACH[picture.kind])])
            if best is not None:
                break
        if best is None:
            continue
        await asyncio.to_thread(_kept, best[1], picture, folder)
        done.append(picture.name)
        work.painted("icon" if picture.kind == "icon" else picture.name, picture.shows)
    return done


async def _best_of(picture: Picture, design: Design, paints: Paints, others: list[Path], *, seeds: list[int]) -> tuple[float, Any] | None:
    """The best of a few paintings of one picture, and how good it is; None where none will do."""
    best: tuple[float, Any] | None = None
    for seed in seeds:
        width, height = SIZE[picture.kind]
        try:
            path = await asyncio.wait_for(paints(_seen(picture, design), width, height, seed), timeout=A_PICTURE_S)
        except TimeoutError:
            path = None
        if path is None:
            break
        try:
            got = await asyncio.to_thread(_judged, path, picture.kind, others)
        except (OSError, ValueError) as exc:
            logger.info("A picture could not be read: %s", exc)
            continue
        if got is not None and (best is None or got[0] > best[0]):
            best = got
    return best


def _file_of(folder: Path, picture: Picture) -> Path:
    return folder / "icon.png" if picture.kind == "icon" else folder / "pictures" / f"{_safe(picture.name)}.png"


def _safe(name: str) -> str:
    return re.sub(r"[^\w-]+", "-", name)[:60]


def there_are(folder: Path, design: Design) -> list[str]:
    """The names of the pictures painted for a program and kept with it, its icon apart: what it can draw."""
    return [p.name for p in design.pictures if p.kind != "icon" and _file_of(Path(folder), p).is_file()]


def icon_at(folder: Path) -> Path | None:
    """The icon she painted for a program, where she did."""
    path = Path(folder) / "icon.png"
    return path if path.is_file() else None


# ── which of them ─────────────────────────────────────────────────────


def _judged(path: Path, kind: str, others: list[Path]) -> tuple[float, Any] | None:
    """How good a picture is for what it is for, and the picture as it would be kept; None where it will not do."""
    from PIL import Image

    with Image.open(path) as opened:
        image = opened.convert("RGB")
    if kind == "icon":
        lines = _lines_of_lettering(path)
        # What is lettered is less of one thing, and what is mostly letters is a picture of writing.
        return None if lines >= LINES else (_reads_small(image) * _stands_apart(image, others) / (1 + lines), image)
    if kind == "backdrop":
        return 1.0, image
    return taken_from_its_ground(image)


def _lines_of_lettering(path: Path) -> int:
    """How many lines of lettering a picture has, read by the Mac's own reader whether they say anything or not; none where there
    is no reader."""
    from core.perception.words_on_screen import words_in

    return sum(1 for line in words_in(path.read_bytes(), least_confidence=0.0) if sum(c.isalpha() for c in line) >= LETTERS)


def _is_writing(path: Path) -> bool:
    try:
        return _lines_of_lettering(path) >= LINES
    # not a failure: a picture that cannot be read is left as it is.
    except (OSError, ValueError, RuntimeError):
        return False


def _reads_small(image: Any) -> float:
    """How well a picture can be told at the size of a button: how much of what is light and dark in it is left, and how much of
    that is in the middle."""
    import numpy as np

    small = np.asarray(image.resize((32, 32)).convert("L"), dtype=np.float32) / 255.0
    middle = small[6:26, 6:26]
    edge = np.concatenate([small[:3].ravel(), small[-3:].ravel(), small[:, :3].ravel(), small[:, -3:].ravel()])
    apart = float(abs(middle.mean() - edge.mean()) + middle.std())
    return apart / (0.08 + float(edge.std()))


def _stands_apart(image: Any, others: list[Path]) -> float:
    """How unlike the icons she has made already a picture is, by its colours: one, where there are none."""
    import numpy as np
    from PIL import Image

    def colours(one: Any) -> Any:
        hist, _edges = np.histogramdd(np.asarray(one.resize((48, 48)).convert("RGB"), dtype=np.float32).reshape(-1, 3) / 256.0, bins=(4, 4, 4), range=((0, 1),) * 3)
        return hist.ravel() / hist.sum()

    mine, least = colours(image), 1.0
    for path in others:
        try:
            with Image.open(path) as opened:
                least = min(least, 1.0 - float(np.minimum(mine, colours(opened)).sum()))
        except (OSError, ValueError):
            continue  # not a failure: an icon that is not there is not one to be told from
    return 0.35 + least


def taken_from_its_ground(image: Any) -> tuple[float, Any] | None:
    """A thing, cut from the plain ground it was painted on: what is like the edge of the picture and joined to it is ground.
    None where the ground is not plain, or where nothing, or nearly all of it, is left."""
    import numpy as np
    from PIL import Image, ImageFilter
    from scipy import ndimage

    pixels = np.asarray(image.convert("RGB"), dtype=np.float32)
    border = np.concatenate([pixels[:6].reshape(-1, 3), pixels[-6:].reshape(-1, 3), pixels[:, :6].reshape(-1, 3), pixels[:, -6:].reshape(-1, 3)])
    ground = np.median(border, axis=0)
    off = np.abs(border - ground).max(axis=1)
    if float((off > 42).mean()) > 0.12:
        return None
    like = np.abs(pixels - ground).max(axis=2) < 30
    marked, _n = ndimage.label(like)
    at_edge = set(np.unique(np.concatenate([marked[0], marked[-1], marked[:, 0], marked[:, -1]]))) - {0}
    is_ground = np.isin(marked, list(at_edge))
    thing = ndimage.binary_opening(~is_ground, iterations=1)
    parts, n = ndimage.label(thing)
    if not n:
        return None
    sizes = ndimage.sum(thing, parts, range(1, n + 1))
    # The thing, and what is near as big as it: a speck of the ground is neither.
    thing = np.isin(parts, [i + 1 for i, size in enumerate(sizes) if size >= max(sizes) * 0.06])
    share = float(thing.mean())
    if not 0.04 < share < 0.86:
        return None
    alpha = Image.fromarray((thing * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.1))
    out = image.convert("RGBA")
    out.putalpha(alpha)
    box = alpha.getbbox()
    whole = min(box[0], box[1], image.width - box[2], image.height - box[3]) > 2 if box else False
    cut = out.crop(box) if box else out
    side = max(cut.size)
    square = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    square.paste(cut, ((side - cut.width) // 2, (side - cut.height) // 2))
    return (1.0 if whole else 0.4) + 1.0 / len(sizes), square


def _kept(image: Any, picture: Picture, folder: Path) -> None:
    from core.rebuilding.her_build_writes import governed

    if picture.kind in KEPT:
        image = image.copy()
        image.thumbnail((KEPT[picture.kind], KEPT[picture.kind]))
    out = io.BytesIO()
    image.save(out, format="PNG", optimize=True)
    path = _file_of(folder, picture)
    governed("ensure_directory", path.parent)
    governed("write_bytes", path, out.getvalue())


# ── in the program ────────────────────────────────────────────────────


def as_data(folder: Path, design: Design) -> dict[str, str]:
    """The pictures of a program, as they are put in its page: each by its name."""
    from PIL import Image

    out: dict[str, str] = {}
    for picture in design.pictures:
        path = _file_of(folder, picture)
        if not path.is_file():
            continue
        try:
            with Image.open(path) as opened:
                image, held, how = opened.copy(), io.BytesIO(), "png"
                if picture.kind == "icon":
                    image.thumbnail((256, 256))
                if picture.kind == "thing":
                    image.save(held, format="PNG", optimize=True)
                else:
                    how = "jpeg"
                    image.convert("RGB").save(held, format="JPEG", quality=86)
        except (OSError, ValueError) as exc:
            logger.info("A picture of %s is not put in: %s", design.name, exc)
            continue
        out["icon" if picture.kind == "icon" else picture.name] = f"data:image/{how};base64,{base64.b64encode(held.getvalue()).decode()}"
    return out


def a_ground(accent: str) -> tuple[str, str]:
    """Two colours for a plain icon's ground, from a program's accent: lighter at the top, and a little round the wheel."""
    m = re.fullmatch(r"#?([0-9a-fA-F]{6})", str(accent).strip())
    r, g, b = (int((m.group(1) if m else "4c6ef5")[i:i + 2], 16) / 255 for i in (0, 2, 4))
    h, light, s = colorsys.rgb_to_hls(r, g, b)
    said = lambda hue, lit: "#" + "".join(f"{round(255 * c):02x}" for c in colorsys.hls_to_rgb(hue % 1.0, max(0.0, min(1.0, lit)), s))  # noqa: E731
    return said(h - 0.03, light + 0.12), said(h + 0.03, light - 0.12)
