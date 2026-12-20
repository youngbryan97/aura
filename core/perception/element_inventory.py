"""A screen as a list of things you can act on, each with a name you can cite.

Clean-room adoption of the structured-screen-parsing idea (the OmniParser line
of work): stop handing a model a picture or a wall of OCR text and asking it to
aim, and instead give it an INVENTORY — every interactable element, each with a
stable id, a box, where the knowledge came from, and what the thing does. The
model then says "press e7", not "click at (812, 344)", and the id either exists
in the current parse or the action does not happen.

None of their code was read; this is built on Aura's own accessibility read in her own idiom: the window's whole tree
as its application gives it (core/perception/what_a_window_offers.py), and where that cannot be had, the System Events
read of the controls directly in the window (``screen_blueprint.read_window_elements``). The second sees only what
sits directly in the window: in an application drawn as a web page (En Croissant) every control is inside a group and
it saw none. The first gives each control with what it holds, what it could be set to, the words read before it, and
whether it is in view.

WHY THIS PARTICULAR SHAPE MATTERS HERE. Measured live on 2026-08-04: asked to
quote the text visible in two windows, she produced two plausible strings while
the display was showing nothing at all — an independent capture came back
all-black. The turn before, asked what was BEHIND her window, she was exactly
right, because that answer came from a structured window read instead of from
generation.

The difference was never the difficulty of the question. It was whether the
answer had a structure behind it or was composed. So this module's contract is
not "describe the screen" but:

  * every element carries the SOURCE that produced it;
  * an inventory knows when it was taken and goes stale;
  * an action must cite an id present in a fresh inventory, and
    ``resolve_action_target`` refuses rather than guessing.

That last rule is the same rule as "a quotation needs a capture", applied to
clicking instead of speaking.
"""

from __future__ import annotations

import hashlib
import logging
import re
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.ElementInventory")

#: How long a parse describes the screen. Screens change; an inventory older
#: than this is a memory of a screen, not a reading of one.
INVENTORY_FRESHNESS_S = 8.0
#: The time a reading of the window's tree is given: a quarter of the time it stays true, so that most of that time is
#: left for acting on it.
TREE_READ_S = INVENTORY_FRESHNESS_S / 4
#: The runs of words read before a control that are kept with it, nearest first: a card's heading and its line, over
#: its button. Further back is the page, not the control.
SAID_BEFORE_AT_MOST = 2

#: Two boxes overlapping by more than this are the same thing seen twice — the
#: accessibility tree and an OCR pass both find a button and report it once
#: each. Intersection over the smaller box, so a label inside a button counts
#: as contained rather than merely adjacent.
OVERLAP_MERGE_THRESHOLD = 0.65

#: Roles that can be acted on. A static label is worth knowing about and is not
#: a click target, and conflating the two is how an agent "clicks" a caption.
INTERACTABLE_ROLES = frozenset(
    {
        "button",
        "checkbox",
        "combo box",
        "link",
        "menu button",
        "menu item",
        "pop up button",
        "radio button",
        "slider",
        "tab",
        "text area",
        "text field",
    }
)

#: What acting on a control of each kind does, for controls whose kind the window's tree gives
#: (core/perception/what_a_window_offers.py).
_DOES = {"press": "press", "type": "type into", "choose": "choose", "toggle": "toggle", "slide": "adjust"}

_WORD = re.compile(r"[a-z0-9]+")


@dataclass(frozen=True)
class ScreenElement:
    """One thing on screen, and where the knowledge of it came from."""

    element_id: str
    role: str
    name: str
    x: float
    y: float
    width: float
    height: float
    #: "accessibility" | "ocr" | "window" — never blank. An element with no
    #: provenance is a guess wearing a box.
    source: str
    app: str = ""
    window: str = ""
    #: Where the window's tree gives the control: the act it takes (press, type, choose, toggle, slide), what it
    #: holds, the words read before it, whether it is in view and enabled, and where it is in the tree.
    kind: str = ""
    value: str = ""
    before: tuple[str, ...] = ()
    in_view: bool | None = None
    enabled: bool = True
    at: tuple[int, ...] = ()

    @property
    def interactable(self) -> bool:
        if self.kind:
            return self.enabled
        return self.role.strip().lower() in INTERACTABLE_ROLES

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def function(self) -> str:
        """What acting on this would DO, in a sentence a person would use.

        Not a caption of how it looks. "press Send", "type into Search" —
        the useful description of a control is its effect, and a model choosing
        between controls is choosing between effects.
        """
        role = self.role.strip().lower()
        label = self.name.strip() or "an unlabelled control"
        if self.kind in _DOES:
            return f"{_DOES[self.kind]} {label}"
        if role in {"text field", "text area", "combo box"}:
            return f"type into {label}"
        if role in {"button", "menu button", "pop up button"}:
            return f"press {label}"
        if role in {"checkbox", "radio button"}:
            return f"toggle {label}"
        if role in {"link", "menu item", "tab"}:
            return f"open {label}"
        if role == "slider":
            return f"adjust {label}"
        return f"read {label}"

    def as_line(self) -> str:
        """One line for a model to read and refer back to: what acting on it does, the words over it, what it holds,
        and whether it can be seen."""
        said = f" under {' / '.join(repr(words) for words in self.before)}" if self.before else ""
        holds = f", holding {self.value!r}" if self.value else ""
        seen = ", out of view" if self.in_view is False else ""
        able = ", not enabled" if not self.enabled else ""
        return (
            f"[{self.element_id}] {self.function()}{said} "
            f"({self.role} at {int(self.x)},{int(self.y)} "
            f"{int(self.width)}x{int(self.height)}{holds}{seen}{able}, via {self.source})"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "element_id": self.element_id,
            "role": self.role,
            "name": self.name,
            "box": [self.x, self.y, self.width, self.height],
            "source": self.source,
            "app": self.app,
            "window": self.window,
            "interactable": self.interactable,
            "function": self.function(),
            "kind": self.kind,
            "value": self.value,
            "before": list(self.before),
            "in_view": self.in_view,
            "enabled": self.enabled,
            "at": list(self.at),
        }


@dataclass(frozen=True)
class ElementInventory:
    """Everything actionable on screen at one moment, with an expiry."""

    elements: tuple[ScreenElement, ...] = ()
    captured_at: float = field(default_factory=lambda: time.time())
    app: str = ""
    window: str = ""
    unavailable_reason: str = ""

    @property
    def available(self) -> bool:
        return not self.unavailable_reason

    @property
    def age_s(self) -> float:
        return max(0.0, time.time() - self.captured_at)

    def is_fresh(self, *, max_age_s: float = INVENTORY_FRESHNESS_S) -> bool:
        return self.available and self.age_s <= max_age_s

    @property
    def interactable(self) -> tuple[ScreenElement, ...]:
        return tuple(e for e in self.elements if e.interactable)

    def by_id(self, element_id: str) -> ScreenElement | None:
        wanted = str(element_id or "").strip().lower()
        for element in self.elements:
            if element.element_id.lower() == wanted:
                return element
        return None

    def render(self, *, limit: int = 40) -> str:
        """The inventory as the model should see it: ids it can cite."""
        if not self.available:
            return f"I cannot read the screen's controls right now ({self.unavailable_reason})."
        live = self.interactable[:limit]
        if not live:
            return "I can read the screen, and there is nothing interactable on it."
        header = f"{len(self.interactable)} interactable element(s)"
        if self.app:
            header += f" in {self.app}"
        return header + ":\n" + "\n".join(f"· {e.as_line()}" for e in live)

    def to_dict(self) -> dict[str, Any]:
        return {
            "captured_at": self.captured_at,
            "age_s": round(self.age_s, 3),
            "app": self.app,
            "window": self.window,
            "available": self.available,
            "unavailable_reason": self.unavailable_reason,
            "element_count": len(self.elements),
            "interactable_count": len(self.interactable),
            "elements": [e.to_dict() for e in self.elements],
        }


def _element_id(role: str, name: str, x: float, y: float) -> str:
    """Stable within a screen state, and derived from what the element IS.

    A positional counter would renumber every control whenever one appeared
    above it, so "press e7" would mean a different button between the parse and
    the click.
    """
    seed = f"{role.strip().lower()}|{name.strip().lower()}|{int(x)}|{int(y)}"
    return "e" + hashlib.sha256(seed.encode("utf-8")).hexdigest()[:6]


def _overlap_fraction(a: ScreenElement, b: ScreenElement) -> float:
    left = max(a.x, b.x)
    top = max(a.y, b.y)
    right = min(a.x + a.width, b.x + b.width)
    bottom = min(a.y + a.height, b.y + b.height)
    if right <= left or bottom <= top:
        return 0.0
    intersection = (right - left) * (bottom - top)
    smaller = min(a.area, b.area)
    return intersection / smaller if smaller > 0 else 0.0


def merge_overlapping(elements: Sequence[ScreenElement]) -> list[ScreenElement]:
    """Collapse the same control seen by two sources into one entry.

    Accessibility wins over OCR when they collide: one reports what a control
    IS, the other reports what it looks like, and a model choosing an action
    needs the first.
    """
    ranked = sorted(
        elements,
        key=lambda e: (e.in_view is False, e.source != "accessibility", -e.area),
    )
    kept: list[ScreenElement] = []
    for candidate in ranked:
        if any(
            _overlap_fraction(candidate, existing) >= OVERLAP_MERGE_THRESHOLD
            and candidate.in_view is not False and existing.in_view is not False
            and not (candidate.source == existing.source == "accessibility"
                     and candidate.at and existing.at and candidate.at != existing.at)
            for existing in kept
        ):
            continue
        kept.append(candidate)
    return kept


def elements_from_accessibility(payload: dict[str, Any]) -> list[ScreenElement]:
    """Turn one ``read_window_elements`` result into typed elements."""
    if not isinstance(payload, dict) or not payload.get("ok"):
        return []
    app = str(payload.get("app") or "")
    window = str(payload.get("window") or "")
    out: list[ScreenElement] = []
    for raw in payload.get("elements") or []:
        if not isinstance(raw, dict):
            continue
        try:
            x = float(raw.get("x", raw.get("left", 0)) or 0)
            y = float(raw.get("y", raw.get("top", 0)) or 0)
            width = float(raw.get("w", raw.get("width", 0)) or 0)
            height = float(raw.get("h", raw.get("height", 0)) or 0)
        except (TypeError, ValueError):
            continue
        role = str(raw.get("role") or raw.get("kind") or "").strip()
        name = str(raw.get("name") or raw.get("title") or raw.get("value") or "").strip()
        if not role:
            continue
        out.append(
            ScreenElement(
                element_id=_element_id(role, name, x, y),
                role=role,
                name=name,
                x=x,
                y=y,
                width=width,
                height=height,
                source="accessibility",
                app=app,
                window=window,
            )
        )
    return out


def elements_from_offered(offered: Iterable[Any], window: tuple[float, float, float, float], *, app: str = "",
                          title: str = "") -> list[ScreenElement]:
    """Each control a window's tree gives (core/perception/what_a_window_offers.py) as an element in screen points;
    each option of a choice (a radio button, a row of a list) as one of its own, said under the choice's label."""
    left, top, width, height = window

    def element(role: str, name: str, box: Any, **given: Any) -> ScreenElement | None:
        if box is None or len(box) != 4 or box == (0.0, 0.0, 0.0, 0.0):
            return None
        x, y = left + float(box[0]) * width, top + float(box[1]) * height
        w, h = (float(box[2]) - float(box[0])) * width, (float(box[3]) - float(box[1])) * height
        return ScreenElement(element_id=_element_id(role, name, x, y), role=role, name=name, x=x, y=y, width=w,
                             height=h, source="accessibility", app=app, window=title, **given)

    out: list[ScreenElement] = []
    for one in offered:
        before = tuple(one.before[-SAID_BEFORE_AT_MOST:])
        rows = getattr(one, "rows", ())
        if one.kind == "choose" and rows:
            label = (*before, one.name) if one.name else before
            for row in rows:
                if row.shown is False and not row.at:
                    continue
                made = element(row.described, row.name, row.box, kind="choose",
                               value="chosen" if row.selected else "", before=tuple(dict.fromkeys((*label, *row.before))),
                               in_view=row.shown if one.shown is not False else False,
                               enabled=one.enabled and row.enabled, at=row.at)
                if made is not None:
                    out.append(made)
            continue
        if one.kind == "choose" and one.options:
            label = tuple(dict.fromkeys(words for words in (*before, one.name) if words))[-SAID_BEFORE_AT_MOST:]
            for index, option in enumerate(one.options):
                under = one.option_before[index] if index < len(one.option_before) else ()
                kind = one.option_described[index] if index < len(one.option_described) else ""
                made = element(kind or one.described or "option", option,
                               one.option_boxes[index] if index < len(one.option_boxes) else None,
                               kind="choose", value="chosen" if option == one.value else "",
                               before=tuple(dict.fromkeys((*label, *under))), in_view=one.shown,
                               enabled=one.enabled, at=one.option_at[index] if index < len(one.option_at) else ())
                if made is not None:
                    out.append(made)
            continue
        made = element(one.described or one.role.removeprefix("AX").lower(), one.name, one.box, kind=one.kind,
                       value=one.value, before=before, in_view=one.shown, enabled=one.enabled, at=one.at)
        if made is not None:
            out.append(made)
    return out


def inventory_from_window(window: Any, *, within_s: float = TREE_READ_S, exact_window: bool = False) -> ElementInventory | None:
    """Read the tree of one already identified window."""
    from core.perception.what_a_window_offers import offered_in

    offered = offered_in(window, within_s=within_s, exact_window=True) if exact_window else offered_in(window, within_s=within_s)
    if offered is None:
        return None
    bounds = (float(window.left), float(window.top), float(window.width), float(window.height))
    title = str(getattr(window, "title", "") or "")
    return ElementInventory(elements=tuple(elements_from_offered(offered, bounds, app=window.owner, title=title)),
                            app=str(window.owner), window=title)


def _from_the_tree(app: str) -> ElementInventory | None:
    """The inventory of ``app``'s main window from its whole tree."""
    from core.capabilities import window_server

    window = window_server.window_of(app)
    return inventory_from_window(window) if window is not None else None


@dataclass(frozen=True, slots=True)
class ForegroundInventory:
    status: str
    reason: str = ""
    inventory: ElementInventory | None = None
    window_identity: tuple[int, int, float] | None = None


def read_foreground_inventory(
    application: str, *, within_s: float,
    admit_window: Callable[[tuple[int, int, float], str, str], bool] | None = None,
) -> ForegroundInventory:
    """Read the named foreground window under the one-window capture policy."""
    from core.capabilities import window_server
    from core.runtime.process_identity import capture_identity, identity_still_current
    from core.security.screen_capture_policy import evaluate_window_capture_admission

    def foreground() -> window_server.Window | None:
        return next((window for window in window_server.windows(on_screen_only=True)
                     if window.layer == 0 and window.owner and window.width >= 50 and window.height >= 50), None)

    window = foreground()
    if window is None or window.owner.casefold() != application.strip().casefold():
        return ForegroundInventory("window_not_in_front", "The requested application is outside the foreground.")
    admission = evaluate_window_capture_admission(window.owner, window.title)
    if not admission.allowed:
        return ForegroundInventory("capture_refused", admission.public_error)
    identity = capture_identity(window)
    if identity is None or identity.create_time is None:
        return ForegroundInventory("window_identity_unavailable", "I could not establish which process owns the window.")
    window_identity = (identity.pid, window.number, identity.create_time)
    if admit_window is not None and not admit_window(window_identity, window.owner, str(window.title or "")):
        return ForegroundInventory("window_changed", "The current window does not match the earlier reading.")
    inventory = inventory_from_window(window, exact_window=True, within_s=within_s)
    if inventory is None:
        return ForegroundInventory("inventory_unavailable", "I could not establish the accessibility tree of the requested window.")
    if foreground() != window or not identity_still_current(identity, window):
        return ForegroundInventory("window_changed", "The foreground window changed while I was reading it.")
    admission = evaluate_window_capture_admission(window.owner, window.title)
    if not admission.allowed:
        return ForegroundInventory("capture_refused", admission.public_error)
    return ForegroundInventory(
        "observed", inventory=inventory, window_identity=window_identity,
    )


def build_inventory(app: str, *, reader: Any = None) -> ElementInventory:
    """Read an application's main window's controls into a citable inventory: from the window's whole tree, and
    where that cannot be read, from the controls directly in the window."""
    if not str(app or "").strip():
        return ElementInventory(unavailable_reason="no app named")
    if reader is None:
        try:
            whole = _from_the_tree(app)
        # not a failure: the controls directly in the window are read instead, below
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("the window's tree could not be read for %s: %s", app, type(exc).__name__)
            whole = None
        if whole is not None:
            return whole
    try:
        if reader is None:
            from core.perception.screen_blueprint import read_window_elements as reader
        payload = reader(app)
    except (ImportError, OSError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("element_inventory", exc, severity="warning")
        return ElementInventory(unavailable_reason=f"accessibility read failed ({exc})")

    if not isinstance(payload, dict) or not payload.get("ok"):
        reason = str((payload or {}).get("error") or "no accessibility data")
        return ElementInventory(unavailable_reason=reason)

    elements = merge_overlapping(elements_from_accessibility(payload))
    return ElementInventory(
        elements=tuple(elements),
        app=str(payload.get("app") or app),
        window=str(payload.get("window") or ""),
    )


@dataclass(frozen=True)
class TargetResolution:
    """Whether an action may proceed, and against which element."""

    resolved: bool
    element: ScreenElement | None = None
    reason: str = ""

    def as_metrics(self) -> dict[str, Any]:
        return {
            "resolved": self.resolved,
            "element_id": self.element.element_id if self.element else None,
            "reason": self.reason,
        }


def resolve_action_target(
    inventory: ElementInventory,
    reference: str,
    *,
    max_age_s: float = INVENTORY_FRESHNESS_S,
) -> TargetResolution:
    """Map a reference to an element, or refuse.

    Refusing is the point. An agent that always produces a target will click
    something when it recognised nothing, and a wrong click is not a smaller
    version of the right one — it is a different action taken on the person's
    machine. Three ways to succeed: cite an id, name a control exactly, or name
    one whose words uniquely identify it. Anything ambiguous is refused WITH the
    candidates, so the next turn can disambiguate instead of guessing.
    """
    if not inventory.available:
        return TargetResolution(False, reason=f"no inventory ({inventory.unavailable_reason})")
    if not inventory.is_fresh(max_age_s=max_age_s):
        return TargetResolution(
            False,
            reason=f"inventory is {inventory.age_s:.1f}s old; re-read the screen before acting",
        )

    wanted = str(reference or "").strip()
    if not wanted:
        return TargetResolution(False, reason="no target named")

    direct = inventory.by_id(wanted)
    if direct is not None:
        return TargetResolution(True, direct, "cited by id")

    candidates = inventory.interactable
    lowered = wanted.lower()
    exact = [e for e in candidates if e.name.strip().lower() == lowered]
    if len(exact) == 1:
        return TargetResolution(True, exact[0], "exact name")
    if len(exact) > 1:
        return TargetResolution(
            False,
            reason=f"{len(exact)} controls are named {wanted!r}; cite an id: "
            + ", ".join(e.element_id for e in exact[:5]),
        )

    words = set(_WORD.findall(lowered))
    if not words:
        return TargetResolution(False, reason=f"nothing on screen matches {wanted!r}")
    scored = [
        (len(words & set(_WORD.findall(e.name.lower()))), e)
        for e in candidates
        if words & set(_WORD.findall(e.name.lower()))
    ]
    if not scored:
        return TargetResolution(False, reason=f"nothing on screen matches {wanted!r}")
    best = max(score for score, _ in scored)
    winners = [e for score, e in scored if score == best]
    if len(winners) == 1:
        return TargetResolution(True, winners[0], "unique word match")
    return TargetResolution(
        False,
        reason=f"{len(winners)} controls match {wanted!r}; cite an id: "
        + ", ".join(e.element_id for e in winners[:5]),
    )


#: How long a window is given to finish scrolling a control into view before it is read again.
SCROLLED_IN_S = 0.5


def resolved_in_view(app: str, reference: str, *, inventory: ElementInventory | None = None) -> tuple[
        ElementInventory, TargetResolution]:
    """The element ``reference`` names in ``app``'s window, brought into view where the window holds it out of view:
    its application is asked to scroll to it, and the window read again, so that a press aimed at it lands on it and
    not on what is drawn where it was. Refused where it does not come into view. Not on the event loop."""
    inventory = inventory if inventory is not None else build_inventory(app)
    resolution = resolve_action_target(inventory, reference)
    element = resolution.element
    if not resolution.resolved or element is None or element.in_view is not False:
        return inventory, resolution
    from core.capabilities import window_server
    from core.perception.what_a_window_offers import scroll_into_view

    window = window_server.window_of(app)
    if not element.at or window is None or not scroll_into_view(window, element.at):
        return inventory, TargetResolution(False, reason=f"{element.name or element.element_id} is out of view, and "
                                                         "its window did not scroll to it")
    for _look in range(2):
        time.sleep(SCROLLED_IN_S)
        inventory = build_inventory(app)
        matches = [candidate for candidate in inventory.elements
                   if candidate.at == element.at and candidate.app == element.app
                   and candidate.window == element.window and candidate.role == element.role
                   and candidate.name == element.name and candidate.in_view is True and candidate.interactable]
        if len(matches) == 1:
            return inventory, TargetResolution(True, matches[0], "same control after scrolling")
    return inventory, TargetResolution(False, reason=f"{element.name or element.element_id} is still out of view "
                                                     "after its window scrolled to it")


def inventory_from_elements(
    elements: Iterable[ScreenElement], *, app: str = "", window: str = ""
) -> ElementInventory:
    """Build an inventory directly — for tests and for non-AX sources."""
    return ElementInventory(
        elements=tuple(merge_overlapping(list(elements))), app=app, window=window
    )


__all__ = [
    "INVENTORY_FRESHNESS_S",
    "INTERACTABLE_ROLES",
    "OVERLAP_MERGE_THRESHOLD",
    "ElementInventory",
    "ScreenElement",
    "TargetResolution",
    "build_inventory",
    "elements_from_accessibility",
    "elements_from_offered",
    "inventory_from_elements",
    "merge_overlapping",
    "resolve_action_target",
    "resolved_in_view",
]
