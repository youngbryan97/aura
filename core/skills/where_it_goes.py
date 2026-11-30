"""Where a use of one of her skills goes: the devices and networks it goes into, and whether she has been let into them.

Bryan, 30 November 2026: "My yes should only be needed for a very select few things. Aura should otherwise have autonomy,
be able to reach beyond mac, use any part of her capabilities or mind etc. The yes is really for like... Network
jumping. 'Can I connect to [blank] device' or something (again. General)". And the day before, of networks: "i want her
to be able to connect and work on mine and access my devices. for anything else, ask permission".

So what is asked about is a place, whichever skill would go there:

- A skill that can go into a device or a network says which, from what a use of it is given (``goes_into``). Where it
  cannot say, where it goes is not known. Reading a public page goes into nothing. Probing what serves it does.
- A network is known by its router's hardware address, and a device by what its connection knows it by. He is asked
  once about each, and it is kept. The same addresses on another network are another place.
- What nothing tells from everywhere else is asked about each time. This Mac is hers already.

Until then two tools were left out of his yes by name, where they were ones nobody used any more. One of the two reads
only this Mac's own name and addresses. The one that does scan networks was not named, and neither was her own word that
a new device may be connected to, so his yes was for both.
"""
from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import socket
from collections.abc import Iterable, Iterator, Mapping
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.runtime.errors import record_degradation
from core.runtime.lockdep import checked_lock

logger = logging.getLogger("Aura.Skills.WhereItGoes")

__all__ = ["SOMEWHERE", "Address", "Place", "as_found", "being_done_by_his_word", "by_his_word", "goes_into", "let_into",
           "may_go_into", "new_to_her", "places_of"]


@dataclass(frozen=True)
class Place:
    """A device or a network a use of a skill would go into."""

    #: What it is called, where he is asked about it.
    called: str
    #: What tells it from every other place, wherever it is met; "" where nothing does.
    known_by: str = ""


@dataclass(frozen=True)
class Address:
    """An address, a range of them, or a host's name. Which place that is turns on the network this Mac is on."""

    at: str


#: Where a skill cannot say where a use of it goes.
SOMEWHERE = Place("a device or network that can't be told from what it is given")
#: How long a name may take to be looked up, in seconds. The rest is held by the system.
_LOOK_S = 5.0


def goes_into(skill: Any, params: Any) -> tuple[Place | Address, ...]:
    """The devices and networks a use of a skill, by its class, goes into with what it is given; () where none."""
    says = getattr(skill, "goes_into", None)
    if not callable(says):
        return ()
    try:
        return tuple(says(dict(params or {})))
    except Exception as why:  # noqa: BLE001 - however it fails, where it goes is not known, and that is what is answered
        logger.info("where a use of a skill goes could not be told: %s", type(why).__name__)
        return (SOMEWHERE,)


# ── which place an address is in ────────────────────────────────────────────


def _here() -> tuple[ipaddress.IPv4Network, str, str] | None:
    """The network this Mac reaches everything else by, as the system holds it: its addresses, this Mac's address there,
    and its router's hardware address, "" where that is not known. None where this Mac is on none, or one that is only a
    line to somewhere else, as a private network is."""
    try:
        import SystemConfiguration as system

        store = system.SCDynamicStoreCreate(None, "Aura", None, None)
        by = system.SCDynamicStoreCopyValue(store, "State:/Network/Global/IPv4")["PrimaryService"]
        held = system.SCDynamicStoreCopyValue(store, f"State:/Network/Service/{by}/IPv4")
        own, mask = str(held["Addresses"][0]), str(held["SubnetMasks"][0])
        told = str(held.get("ARPResolvedHardwareAddress") or "") if held.get("ARPResolvedIPAddress") == held.get("Router") else ""
        return ipaddress.IPv4Network(f"{own}/{mask}", strict=False), own, _whole(told)
    except (ImportError, AttributeError, IndexError, KeyError, TypeError, ValueError, RuntimeError) as why:
        logger.info("the network this Mac is on could not be read: %s", type(why).__name__)
        return None


def _whole(told: str) -> str:
    """A hardware address written one way, whichever way it was, or "" where it is not a whole one."""
    parts = told.lower().split(":")
    if len(parts) != 6 or not all(part and len(part) <= 2 and set(part) <= set("0123456789abcdef") for part in parts):
        return ""
    return ":".join(part.rjust(2, "0") for part in parts)


def _reached_from(at: str) -> str:
    """Which of its addresses this Mac would reach ``at`` from, as it would go now; "" where it would not. Nothing is
    sent. It tells what the addresses of a network do not: where a line to another network takes in the same ones, that
    is where it would go."""
    try:
        with socket.socket(socket.AF_INET6 if ":" in at else socket.AF_INET, socket.SOCK_DGRAM) as way:
            way.connect((at, 9))
            return str(way.getsockname()[0])
    except (OSError, TypeError, ValueError, OverflowError):
        return ""


def _addresses(at: str) -> tuple[list[Any], Any]:
    """The addresses that show where ``at`` is, the first and last of a range or each a name has, and the range it is.
    Nothing where that is not known."""
    if not at.strip():
        return [], None  # the system takes no name at all for this Mac
    try:
        network = ipaddress.ip_network(at, strict=False)
    except ValueError:
        try:
            found = socket.getaddrinfo(at, None, socket.AF_UNSPEC, socket.SOCK_STREAM)
            return list(dict.fromkeys(ipaddress.ip_address(str(one[4][0]).partition("%")[0]) for one in found)), None
        except (OSError, UnicodeError, ValueError):
            return [], None
    # The first and last addresses of a range are not a machine's.
    ends = (network[1], network[-2]) if network.num_addresses > 2 else (network[0], network[-1])
    return list(dict.fromkeys(ends)), network


def _place_of(at: str) -> Place | None:
    addresses, network = _addresses(at)
    if not addresses:
        return Place(f"{at}, which this Mac can't place")
    ways = {one: _reached_from(str(one)) for one in addresses}
    if all(one.is_loopback or way == str(one) for one, way in ways.items()):
        return None
    here = _here()
    if here is not None:
        around, own, router = here
        within = network.version == 4 and network.subnet_of(around) if network is not None else all(
            one.version == 4 and one in around for one in addresses)
        if within and all(way == own for way in ways.values()):
            return Place(f"the network this Mac is on, whose router is {router}", f"network:{router}") if router \
                else Place("the network this Mac is on, whose router can't be told")
    return Place(f"{at}, which is beyond the network this Mac is on")


async def _the_place(at: str) -> Place | None:
    """The place an address is in; None where it is this Mac."""
    try:
        return await asyncio.wait_for(asyncio.to_thread(_place_of, at), _LOOK_S)
    except TimeoutError:
        return Place(f"{at}, which this Mac can't place")


async def places_of(skill: Any, params: Any) -> tuple[Place, ...]:
    """Each place a use of a skill goes into, as things are now. This Mac is not one."""
    found: list[Place] = []
    for one in goes_into(skill, params):
        place = one if isinstance(one, Place) else await _the_place(one.at)
        if place is not None and place not in found:
            found.append(place)
    return tuple(found)


# ── the places she has been let into ────────────────────────────────────────

_KEPT: dict[Path, dict[str, str]] = {}
_LOCK = checked_lock("skills.where_it_goes")


def _where() -> Path:
    from core.runtime.state_ownership import state_root

    return Path(state_root()) / "data" / "skills" / "places_she_was_let_into.json"


def _held() -> dict[str, str]:
    """What each is known by, and what it is called. Held with the lock."""
    path = _where()
    if path not in _KEPT:
        try:
            held = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
            _KEPT[path] = {str(by): str(called) for by, called in held["places"].items()} if held else {}
        except (OSError, TypeError, ValueError, KeyError, AttributeError) as why:
            record_degradation("where_it_goes", why, severity="warning", action="she asks again about each place she was let into")
            _KEPT[path] = {}
    return _KEPT[path]


def _new(places: Iterable[Place]) -> tuple[Place, ...]:
    with _LOCK:
        held = _held()
        return tuple(place for place in places if not place.known_by or place.known_by not in held)


async def new_to_her(places: Iterable[Place]) -> tuple[Place, ...]:
    """Those she has not been let into, or that nothing tells from others."""
    return await asyncio.to_thread(_new, tuple(places))


def _let(places: Iterable[Place]) -> None:
    from core.runtime.her_writes import governed

    with _LOCK:
        held = _held()
        more = {place.known_by: place.called for place in places if place.known_by and place.known_by not in held}
        if not more:
            return
        path, now = _where(), {**held, **more}
        governed("ensure_directory", path.parent, source="skills.where_it_goes")
        governed("write_text", path, json.dumps({"places": now}, ensure_ascii=False), source="skills.where_it_goes")
        _KEPT[path] = now


async def let_into(places: Iterable[Place]) -> None:
    """Keep that she has been let into these. What nothing tells from others is not kept, and is asked about again."""
    await asyncio.to_thread(_let, tuple(places))


# ── what a grant is held to ─────────────────────────────────────────────────

#: Where the use being made now goes, once each place in it was found to be one she may go into.
_FOUND: ContextVar[frozenset[tuple[str, Place | Address]]] = ContextVar("aura_where_this_use_goes", default=frozenset())


@contextlib.contextmanager
def as_found(name: str, into: Iterable[Place | Address]) -> Iterator[None]:
    """For a use of the skill of this name, where it goes, which is where she may."""
    token = _FOUND.set(frozenset((name, one) for one in into))
    try:
        yield
    finally:
        _FOUND.reset(token)


def may_go_into(name: str, params: Mapping[str, Any] | None) -> bool:
    """Whether a call goes into nothing, or only where the use being made now was found to. It looks at nothing else,
    since a grant is checked on her event loop."""
    from core.skills.action_scope import skill_class_named

    return {(name, one) for one in goes_into(skill_class_named(name), params)} <= _FOUND.get()


#: The skill whose act he confirmed, while that act is done.
_BY_HIS_WORD: ContextVar[str] = ContextVar("aura_done_by_his_word", default="")


@contextlib.contextmanager
def by_his_word(name: str) -> Iterator[None]:
    """For the one act of this skill that he confirmed."""
    token = _BY_HIS_WORD.set(name)
    try:
        yield
    finally:
        _BY_HIS_WORD.reset(token)


def being_done_by_his_word() -> str:
    """The skill whose act he confirmed and is being done here; "" where none is."""
    return _BY_HIS_WORD.get()
