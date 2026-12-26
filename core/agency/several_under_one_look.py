"""Two moments that look alike and are not the same.

Lamps are dark before they have shown their order and dark after it, and only after it does a press on one light it. What she sees is
then not all there is. She finds that out when the same act, with everything looking the same, comes to something else than it did. From
then on she tells such moments apart by what she had before her just before, and of an act there that shows nothing she reckons that it
may have changed what does not show.

Nothing here knows a game.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from hashlib import blake2b

__all__ = ["SeveralUnderOneLook"]

#: What is added to a look to tell it from the same look at another moment, in bytes: whole numbers of any kind of picture.
ADDED = 16


def _after(look: bytes, before: bytes | None) -> bytes:
    return look + blake2b(b"" if before is None else before, digest_size=ADDED, person=b"begun" if before is None else b"after").digest()


@dataclass
class SeveralUnderOneLook[Act]:
    """The looks that stand for more than one thing, and which of them she stands in."""

    looks: set[bytes] = field(default_factory=set)
    #: Whether this world has been found to keep something that does not show. Then a look she comes to from elsewhere than before is
    #: taken for another moment at once.
    hides: bool = False
    #: By look: what she last had before her before it. Nothing, where she had it before her when she began.
    came_from: dict[bytes, bytes | None] = field(default_factory=dict)

    def begin(self, look: bytes) -> None:
        """A stage begins, or is begun again. What looks were found to stand for more than one thing is kept for the second."""
        self.came_from[look] = None

    def forget(self) -> None:
        self.looks.clear()
        self.came_from.clear()

    def name(self, look: bytes) -> bytes:
        """What the moment is kept by that last looked so."""
        return _after(look, self.came_from.get(look)) if look in self.looks else look

    @staticmethod
    def look(name: bytes, size: int) -> bytes:
        return name[:size]

    def came_to(self, was: bytes, act: Act, now: bytes, tried: dict[bytes, dict[Act, bytes]], left: dict[bytes, list[tuple[int, Act]]],
                to_do: Callable[[bytes], list[tuple[int, Act]]]) -> bytes:
        """Told of an act by the looks before and after it. Gives what the moment before it is kept by, and ``name`` that of the one after."""
        came = tried.get(self.name(was), {}).get(act)
        if came is not None and was not in self.looks and self.look(came, len(was)) != now:
            self.hides = True
            self._tell_apart(was, tried, left, lambda: to_do(was))
        name = self.name(was)
        if now != was or was in self.looks:
            if self.hides and now not in self.looks and self.came_from.get(now, was) != was:
                self._tell_apart(now, tried, left, lambda: to_do(now))
            self.came_from[now] = was
        return name

    def _tell_apart(self, look: bytes, tried: dict[bytes, dict[Act, bytes]], left: dict[bytes, list[tuple[int, Act]]], to_do: Callable[[], list[tuple[int, Act]]]) -> None:
        """What was kept under one look is kept by what came before it. What was tried there is not known to have been tried in any of them."""
        self.looks.add(look)
        tried.pop(look, None)
        left.pop(look, None)
        names = {self.name(look)}
        for state, acts in tried.items():
            for act in [act for act, to in acts.items() if to == look]:
                acts[act] = _after(look, self.look(state, len(look)))
                names.add(acts[act])
        for name in names:
            left[name] = to_do()
