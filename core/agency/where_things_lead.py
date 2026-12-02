"""A map of the screens of a thing she uses, and where each act on each of them led.

A person who has been through a game's menus once goes through them the second
time without reading them: Start, then the first level, then play. Lost, they
press Play Again, not Main Menu. What they remember is not the game's rules but
its screens and what each control on them did: this one led on, that one led
back, this one did nothing. The same memory takes a person through any program
or site they have used before.

Each screen is known by the words on it, so a screen read a little differently
the next time is the same screen (two readings sharing most of their words).
After every act she records where it led from where she was: further in, by
the order she first came to the screens this sitting, or to where she has
played (on); back to a screen she came to earlier (back); the same screen
changed (moved); or nothing at all. Kept with the rest of what
she learns about a place, it is there the next time, and it orders what she
tries on a screen she knows: what led on first, what did nothing last.

It is also how she explores a place she does not know, as the explorers that do best at games no one has seen before
do it (state-graph exploration, ARC-AGI-3, 2025): each screen a node, each act on it an edge to the screen it led
to. On a screen she tries what she has not tried there before what she has, and what did nothing there last. Where
everything on a screen has been tried, she takes the act that leads, by the edges she knows, nearest to a screen
that still has something untried. LIVE 2026-10-10 she clicked and carried on one game's screens "to see what it
does", the same acts again and again, while a tab of its device library was never opened.

It is also what she has found each thing does, as the agents that learn an app by using it write down what each of
its controls did (AppAgent, 2023: a picture before and after each act, the change kept as that control's entry): after
every act that answered, what came up on the screen that was not there and what went (``did``). And it is how she
reaches what she needs, as a planner chains an act's effects back to what a goal wants (goal-oriented action planning,
F.E.A.R., 2005; means-ends analysis, Newell and Simon): a step needs a thing that is not on the screen, so she takes the
act she has found brings it up, or the one that leads, by the screens she knows, toward where it was (``toward``).
LIVE 2026-10-10 her plan said to use a roller from the device library, and the rollers were behind a tab she had opened
once: she clicked the shapes on the page instead.

Nothing here knows what a menu, a level or a game is.
"""
from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from core.cognition.selector_view import SelectorSignature, SelectorView, UnknownSelectorView
from core.verify.invariants import invariant

__all__ = ["WhereThingsLead", "screen_words"]

#: How much two readings must share, of the words either has, to be one screen.
SAME_SCREEN = 0.5

#: The fewest words a screen is told apart by. Fewer, and it is "a screen with
#: nothing to read", one place however many such screens there are.
FEWEST_WORDS = 2

#: The screens kept for one place, the most visited first.
MOST_SCREENS = 60
MOST_SELECTOR_VARIANTS = 8

#: Where a screen with nothing to read is kept.
WORDLESS = -1

#: The most of what one act brought up or took away that is kept, and how far a way to what is needed is looked for.
MOST_SHOWN = 12
FURTHEST = 6
_A_CLICK = re.compile(r'^click "(.*)"$')
_PLAIN = frozenset("the and you your for with from that this into onto any each other another one all its".split())


def _label(act: str) -> str:
    found = _A_CLICK.match(str(act or ""))
    return found.group(1) if found else str(act or "")


def _named(text: str) -> set[str]:
    """The words a thing is named by, for telling whether a label names it ("ROLLERS" and "a roller")."""
    if str(text or "").startswith(("the object at", "the shape at", "the one that stands out at")):
        return set()
    return {w.rstrip("s") for w in re.findall(r"[a-z]{3,}", str(text or "").lower()) if w not in _PLAIN}


def screen_words(labels: Sequence[str], says: str = "") -> frozenset[str]:
    """The words a screen is known by: those of its labels and of what it says, without numbers or readouts. A screen
    with too few words to tell it by is known by where the shapes on it stand ("at 90 across 90 down"), as the explorers
    of wordless games tell one state from another by how it looks."""
    words: set[str] = set()
    places: set[str] = set()
    for text in [*labels, says]:
        text = str(text or "")
        if text.startswith(('click "the object at', 'the object at')):
            # Anonymous dispatch names are measured geometry, not OCR words.
            continue
        if text.startswith(('click "the shape at', 'click "the one that stands out at')):
            # Named by where it is, which is not a word on the screen; kept, to the nearest tenth, for a wordless one.
            at = re.findall(r"(\d+)% (?:across|down)", text)
            if len(at) == 2:
                places.add(f"at {round(int(at[0]), -1)} across {round(int(at[1]), -1)} down")
            continue
        words.update(w for w in re.findall(r"[a-z]+", text.lower()) if len(w) >= 3 and w != "click")
    return frozenset(words) if len(words) >= FEWEST_WORDS or len(places) < FEWEST_WORDS else frozenset(places)


@dataclass
class WhereThingsLead:
    """The screens of one place and where each act on them led, across sittings."""

    #: The words of each screen, by its number.
    screens: list[frozenset[str]] = field(default_factory=list)
    #: "screen|act" -> counts of how the act went from that screen: on, back, moved, nothing.
    went: dict[str, dict[str, int]] = field(default_factory=dict)
    #: Screens where her keys moved things: where the playing is.
    played: set[int] = field(default_factory=set)
    #: "screen|act" -> the screen it last led to; and what each screen offered to be done on it.
    to: dict[str, int] = field(default_factory=dict)
    offered: dict[int, frozenset[str]] = field(default_factory=dict)
    #: "screen|act" -> what the act last brought up on the screen ("shows") and took away ("hides"), by their labels.
    did: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    #: A confirmed selector variant's retained geometry; no capture epoch is a state identity.
    selector_signatures: dict[int, SelectorSignature] = field(default_factory=dict)
    #: Nodes with the same OCR state share a family, including its selector variants.
    families: dict[int, int] = field(default_factory=dict)
    #: This sitting: the screens in the order she first came to them, and where she is.
    _been: list[int] = field(default_factory=list)
    _here: int | None = None
    _before: int | None = None
    _labels_before: frozenset[str] = frozenset()
    _labels_now: frozenset[str] = frozenset()
    #: This sitting: "screen|act" -> how many times the act was taken on the screen, whatever came of it.
    _taken: dict[str, int] = field(default_factory=dict)

    def which(self, words: frozenset[str], selector_view: SelectorView | UnknownSelectorView | None = None) -> int | None:
        """Resolve OCR identity and confirmed selector contents within bounded memory."""
        if isinstance(selector_view, UnknownSelectorView):
            return None
        if len(words) < FEWEST_WORDS and selector_view is None:
            return WORDLESS
        best, share = None, 0.0
        for number, known in enumerate(self.screens):
            shared = len(words & known) / max(1, len(words | known)) if words or known else 1.0
            if shared > share:
                best, share = number, shared
        family = self.families.get(best, best) if best is not None and share >= SAME_SCREEN else None
        signature = selector_view.signature if selector_view is not None else None
        if best is not None and share >= SAME_SCREEN:
            for number, known in enumerate(self.screens):
                if self.families.get(number, number) == family and self.selector_signatures.get(number) == signature:
                    self.screens[number] = frozenset(known | words) if len(known) < 40 else known
                    return number
            if signature is not None and sum(self.families.get(number, number) == family
                                              for number in self.selector_signatures) >= MOST_SELECTOR_VARIANTS:
                return None
        if len(self.screens) >= MOST_SCREENS:
            return None
        self.screens.append(words)
        number = len(self.screens) - 1
        self.families[number] = family if family is not None else number
        if signature is not None:
            self.selector_signatures[number] = signature
        return number

    def looked(self, labels: Sequence[str], says: str = "",
               selector_view: SelectorView | UnknownSelectorView | None = None) -> None:
        """She looked at a screen: where she is now, and where she was before it."""
        here = self.which(screen_words(labels, says), selector_view)
        self._before, self._here = self._here, here
        self._labels_before, self._labels_now = self._labels_now, frozenset(_label(label) for label in labels)
        if here is not None and here not in self._been:
            self._been.append(here)

    def took(self, act: str, words: frozenset[str] | None = None) -> None:
        """She took ``act`` on the screen it was chosen on (known by its ``words``, where given), whether or not she
        could make out what came of it. Not the screen before this look: a screen looked at twice since the act is
        that screen. Offline 2026-10-13 a "next" clicked on one page was kept as taken on the page it led to, and the
        next page's own "next" lost the worth of a first try."""
        screen = self._known_as(words) if words is not None else None
        screen = screen if screen is not None else self._before
        if screen is not None and act:
            key = f"{screen}|{act}"
            self._taken[key] = self._taken.get(key, 0) + 1

    def _known_as(self, words: frozenset[str]) -> int | None:
        """The screen these words are of, as ``which`` would find it, without changing what is kept of any."""
        if len(words) < FEWEST_WORDS:
            return WORDLESS
        best, share = None, 0.0
        for number, known in enumerate(self.screens):
            shared = len(words & known) / max(1, len(words | known))
            if shared > share:
                best, share = number, shared
        return best if share >= SAME_SCREEN else None

    def knows_this_screen(self) -> bool:
        """Whether the screen she is on is one told apart by its words."""
        return self._here is not None and self._here != WORDLESS

    def taken_here(self, act: str) -> bool:
        """Whether ``act`` has been taken on this screen: this sitting, whatever came of it, or before, by what it did.
        What came of an act can be past making out (a picture that changed only a little, a look that came too soon);
        that she took it is not. LIVE-like 2026-10-12 a panel's arrow whose effect could not be told was "never tried"
        after thirty presses, and kept the worth of a first try over every other thing on the screen."""
        # Screens with nothing to read are one place however many there are: what was taken on one is not known taken
        # on the next.
        if self._here is None or self._here == WORDLESS or not act:
            return False
        key = f"{self._here}|{act}"
        return bool(self._taken.get(key)) or key in self.went

    def acted(self, act: str, changed: bool, words: frozenset[str] | None = None) -> None:
        """The act she took on the screen it was chosen on (known by its ``words``, where given; else the screen before
        this look), and whether anything answered it."""
        chosen_on = self._known_as(words) if words is not None else None
        before = chosen_on if chosen_on is not None else self._before
        if before is None or self._here is None or not act:
            return
        after = self._here
        counts = self.went.setdefault(f"{before}|{act}", {})
        if changed and after != before:
            self.to[f"{before}|{act}"] = after
        if changed:
            shows, hides = self._labels_now - self._labels_before, self._labels_before - self._labels_now
            if shows or hides:
                self.did.pop(f"{before}|{act}", None)              # the latest last: what_things_do reads the newest
                self.did[f"{before}|{act}"] = {"shows": sorted(shows)[:MOST_SHOWN], "hides": sorted(hides)[:MOST_SHOWN]}
                while len(self.did) > MOST_SCREENS * 8:
                    del self.did[next(iter(self.did))]
        if not changed:
            how = "nothing"
        elif after == before:
            how = "moved"
            if not str(act).startswith("click "):
                self.played.add(before)
        elif after in self.played or (before in self._been and after in self._been
                                       and self._been.index(after) > self._been.index(before)):
            # Further in than where she was, by the order she first came to them.
            how = "on"
        else:
            how = "back"
        counts[how] = counts.get(how, 0) + 1
        self._before = None  # one act per look: a second report of the same act is not a second act

    def how_it_led(self, act: str) -> float:
        """How much more ``act`` is worth trying on this screen for where it led before: above one led on, below one did nothing."""
        if self._here is None:
            return 1.0
        counts = self.went.get(f"{self._here}|{act}")
        toward = self._toward_the_untried(act)
        if counts is None:
            # Not done on this screen yet: what it did on the others. The arrow
            # in a comic's corner that turned the first page turns the second
            # (LIVE-like 2026-10-05 it was taken for tried and never pressed
            # again, and she pressed keys at the last page for six minutes).
            elsewhere = [c for key, c in self.went.items() if key.split("|", 1)[1] == act]
            on = sum(c.get("on", 0) for c in elsewhere)
            back = sum(c.get("back", 0) for c in elsewhere)
            return 1.0 + 0.75 * on / (on + back + 1) if on > back else 1.0
        on, back, nothing, moved = (counts.get(k, 0) for k in ("on", "back", "nothing", "moved"))
        if on > back and self._leads_to_play(self.to.get(f"{self._here}|{act}")):
            return 1.0 + 1.5 * on / (on + back + nothing + 1)
        if toward:
            # Everything here has been tried: the way to where something has not been is worth taking.
            return toward
        if on > back:
            # It led on, but not to where she has played: below what has not been tried, here or nearest. "What led on
            # first" is how she goes straight through a game's menus to its play; where nothing leads to play it held
            # her to one way. On 1 December 2026, in worlds of menus, she took "Help" to a page with only "Back" on it
            # and took it again for all forty acts she had; and went home, "Library", "Projects", "Export project",
            # "OK" and home again for three hundred, the rest never tried.
            return 0.95
        if back > on:
            # What took her back the way she came is not the way on: LIVE 2026-10-07 a level select's corner
            # icon took her to the title three times, and the level beside it was never clicked.
            return 0.6 ** (back - on)
        if nothing >= 2 and not (on or moved):
            return 0.5
        # Tried here and nothing came of it, or only this screen changed: below what has not been tried here.
        return 0.8 if nothing and not (on or moved) else 0.9

    def taken_here_to_no_end(self, act: str) -> int:
        """How many times ``act`` has been taken on this screen and led nowhere: nothing answered, or the screen stayed itself."""
        if self._here is None:
            return 0
        counts = self.went.get(f"{self._here}|{act}") or {}
        return 0 if counts.get("on", 0) > counts.get("back", 0) else counts.get("nothing", 0) + counts.get("moved", 0)

    def in_order(self, acts: Sequence[str]) -> tuple[str, ...]:
        """``acts``, what led on from this screen first, then what has not been tried here, and what did nothing here
        last, otherwise as they were (the order they were offered in says which stand out)."""
        if self._here is not None and acts:
            self.offered[self._here] = frozenset(acts) | self.offered.get(self._here, frozenset())
        return tuple(sorted(acts, key=lambda act: -self.how_it_led(act)))

    def untried_on(self, screen: int) -> set[str]:
        """What a screen offered that has not been done there."""
        return {act for act in self.offered.get(screen, ()) if f"{screen}|{act}" not in self.went}

    def _leads_to_play(self, screen: int | None) -> bool:
        """Whether ``screen`` is where she has played, or leads there by the screens she knows (not back through this
        one)."""
        here = self._here
        if screen is None:
            return False
        seen, frontier = {here, screen}, [screen]
        for _ in range(FURTHEST):
            if any(one in self.played for one in frontier):
                return True
            frontier = [nxt for one in frontier for key, nxt in self.to.items()
                        if key.split("|", 1)[0] == str(one) and nxt not in seen and not seen.add(nxt)]
            if not frontier:
                return False
        return False

    def _toward_the_untried(self, act: str) -> float:
        """Where nothing on this screen is left untried, how much ``act`` leads toward a screen with something untried
        on it, by the screens it is known to lead to: above one the nearer that is; 0 where it leads nowhere such."""
        here = self._here
        if here is None or here == WORDLESS or self.untried_on(here):
            return 0.0
        first = self.to.get(f"{here}|{act}")
        if first is None or first == here:
            return 0.0
        seen, frontier, steps = {here, first}, [first], 0
        while frontier and steps < 6:
            if any(self.untried_on(screen) for screen in frontier):
                return 1.0 + 0.6 / (1 + steps)
            steps += 1
            frontier = [nxt for screen in frontier for key, nxt in self.to.items()
                        if key.split("|", 1)[0] == str(screen) and nxt not in seen and not seen.add(nxt)]
        return 0.0

    def toward(self, needed: str) -> dict[str, float]:
        """For a thing a step needs that is not on the screen: the acts here worth taking to get it, above one the more,
        as she has found them: an act that brings it up here; else one that leads, by the screens she knows, toward a
        screen where it was offered or an act brings it up, the nearer the more. Empty where it is here, or where she
        has never come across it (finding it is exploring's)."""
        want, here = _named(needed), self._here
        if not want or here is None or any(want & _named(label) for label in self._labels_now):
            return {}

        def names(labels: Sequence[str]) -> bool:
            return any(want & _named(_label(label)) for label in labels)

        out: dict[str, float] = {}
        targets = {screen for screen, acts in self.offered.items() if names(sorted(acts))}
        for key, done in self.did.items():
            screen, act = key.split("|", 1)
            if names(done.get("shows") or ()):
                targets.add(int(screen))
                if int(screen) == here:
                    out[act] = 2.0                                     # this brings it up, here
        if out:
            return out
        for key, first in self.to.items():
            screen, act = key.split("|", 1)
            steps = self._steps_to(first, targets - {here}) if int(screen) == here else None
            if steps is not None:
                out[act] = 1.0 + 0.8 / (1 + steps)
        return out

    def _steps_to(self, start: int, targets: set[int]) -> int | None:
        """How many acts from ``start`` to the nearest of ``targets`` by the screens she knows; None where none is."""
        seen, frontier, steps = {start}, [start], 0
        while frontier and steps <= FURTHEST:
            if targets & set(frontier):
                return steps
            steps += 1
            frontier = [nxt for screen in frontier for key, nxt in self.to.items()
                        if key.split("|", 1)[0] == str(screen) and nxt not in seen and not seen.add(nxt)]
        return None

    def way_to(self, ends: set[str]) -> list[str] | None:
        """The acts, in order, from the screen she is on to one of ``ends`` ("screen|act": an act on a screen), by the
        shortest way the screens she knows allow, that act last; None where none is reached within FURTHEST acts."""
        here = self._here
        if here is None:
            return None
        paths: dict[int, list[str]] = {here: []}
        frontier = [here]
        for _ in range(FURTHEST + 1):
            for screen in frontier:
                done = sorted(key for key in ends if key.split("|", 1)[0] == str(screen))
                if done:
                    return [*paths[screen], done[0].split("|", 1)[1]]
            following = []
            for screen in frontier:
                for key, nxt in self.to.items():
                    on, act = key.split("|", 1)
                    if on == str(screen) and nxt not in paths:
                        paths[nxt] = [*paths[screen], act]
                        following.append(nxt)
            frontier = following
        return None

    def what_things_do(self, most: int = 12) -> list[str]:
        """What she has found the things here do, a line each: what an act brought up, took away, or where it led."""
        lines: list[str] = []
        for key, done in list(self.did.items())[-most:]:
            act = _label(key.split("|", 1)[1])
            shows = [s for s in done.get("shows") or () if not s.startswith(("the shape at", "the object at", "the one that stands out"))]
            drawn = len(done.get("shows") or ()) - len(shows)
            parts = [("brings up " + ", ".join(shows[:6])) if shows else "", f"{drawn} drawn things appear" if drawn else "",
                     ("takes away " + ", ".join(done.get("hides", [])[:4])) if done.get("hides") else ""]
            said = "; ".join(p for p in parts if p)
            if said:
                lines.append(f"{act}: {said}")
        return lines

    def says(self) -> str:
        """What the map holds, for whoever has to answer for it."""
        led_on = sum(1 for counts in self.went.values() if counts.get("on", 0) > counts.get("back", 0))
        return f"{len(self.screens)} screens known here, {led_on} ways on found"

    def as_memory(self) -> dict[str, Any]:
        kept = sorted(range(len(self.screens)), key=lambda n: -sum(
            sum(c.values()) for key, c in self.went.items() if key.startswith(f"{n}|")))[:MOST_SCREENS]
        renumber = {old: new for new, old in enumerate(kept)}
        renumber[WORDLESS] = WORDLESS
        kept_families = {}
        for old in kept:
            kept_families.setdefault(self.families.get(old, old), renumber[old])
        went = {}
        for key, counts in self.went.items():
            screen, act = key.split("|", 1)
            if int(screen) in renumber:
                went[f"{renumber[int(screen)]}|{act}"] = dict(counts)
        to = {f"{renumber[int(key.split('|', 1)[0])]}|{key.split('|', 1)[1]}": renumber[n] for key, n in self.to.items()
              if int(key.split("|", 1)[0]) in renumber and n in renumber}
        return {
            "screens": [sorted(self.screens[n]) for n in kept],
            "went": went,
            "played": sorted(renumber[n] for n in self.played if n in renumber),
            "to": to,
            "offered": {str(renumber[n]): sorted(acts)[:40] for n, acts in self.offered.items() if n in renumber},
            "did": {f"{renumber[int(key.split('|', 1)[0])]}|{key.split('|', 1)[1]}": done for key, done in self.did.items()
                    if int(key.split("|", 1)[0]) in renumber},
            "selector_signatures": {str(renumber[n]): signature.as_memory()
                                    for n, signature in self.selector_signatures.items() if n in renumber},
            "families": {str(renumber[n]): kept_families[self.families.get(n, n)] for n in kept},
        }

    @classmethod
    def from_memory(cls, held: Any) -> WhereThingsLead:
        if not isinstance(held, dict):
            return cls()
        try:
            screens = [frozenset(str(w) for w in words) for words in held.get("screens") or []]
            if len(screens) > MOST_SCREENS:
                return cls()
            raw_signatures = held.get("selector_signatures", {})
            raw_families = held.get("families", {})
            if not isinstance(raw_signatures, dict) or not isinstance(raw_families, dict):
                return cls()
            if (any(not isinstance(n, str) or str(int(n)) != n for n in (*raw_signatures, *raw_families))
                    or any(type(family) is not int for family in raw_families.values())):
                return cls()
            signatures = {int(n): SelectorSignature.from_memory(value) for n, value in raw_signatures.items()}
            families = {int(n): int(family) for n, family in raw_families.items()}
            if ((signatures or families) and set(families) != set(range(len(screens)))
                    or any(signature is None or not 0 <= n < len(screens) for n, signature in signatures.items())
                    or any(not 0 <= n < len(screens) or not 0 <= family < len(screens) for n, family in families.items())
                    or any(families.get(family, family) != family for family in families.values())
                    or len({(families[n], signature) for n, signature in signatures.items()}) != len(signatures)
                    or any(sum(families.get(n, n) == family for n in signatures) > MOST_SELECTOR_VARIANTS
                           for family in set(families.values()))):
                # A damaged visual record must not return as a lexical node.
                return cls()
            return cls(
                screens=screens,
                went={str(k): {str(h): int(n) for h, n in v.items()} for k, v in (held.get("went") or {}).items()},
                played={int(n) for n in held.get("played") or []},
                to={str(k): int(v) for k, v in (held.get("to") or {}).items()},
                offered={int(k): frozenset(str(a) for a in v) for k, v in (held.get("offered") or {}).items()},
                did={str(k): {h: [str(x) for x in v.get(h) or []] for h in ("shows", "hides")}
                     for k, v in (held.get("did") or {}).items() if isinstance(v, dict)},
                selector_signatures=signatures,
                families=families,
            )
        except (TypeError, ValueError, AttributeError):
            return cls()


@invariant("agency.unknown_selector_views_do_not_create_navigation_identity", scope="agency",
           owner="core/agency/where_things_lead.py", observational=False)
def _unknown_selector_invariant() -> tuple:
    from core.cognition.selector_view import UNKNOWN_SELECTOR_VIEW

    leads = WhereThingsLead()
    labels = ('click "Library"', 'click "Category"')
    leads.looked(labels)
    before = leads.as_memory()
    leads.looked(labels, selector_view=UNKNOWN_SELECTOR_VIEW)
    leads.acted('click "Category"', True)
    assert leads._here is None and leads.as_memory() == before
    return ()
