"""She asks Bryan before she goes into a device or network she has not been let into, and of little else.

Bryan, 30 November 2026: "My yes should only be needed for a very select few things. ... The yes is really for like...
Network jumping. 'Can I connect to [blank] device' or something (again. General)". Nothing here looks at a network:
what the system says of one is made up, and every address is one kept for examples.
"""
from __future__ import annotations

import ast
import asyncio
import dataclasses
import json
import logging
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, Field

import core.executive.her_own_passes as passes
from core.cognition import invoking_herself as invoking
from core.cognition.invoking_herself import Concern, Invoked
from core.executive.standing_authority import get_standing_authority_manager
from core.skills import where_it_goes as goes
from core.skills.embodiment_skill import EmbodimentSkill
from core.skills.sovereign_network import SovereignNetworkSkill
from core.skills.where_it_goes import SOMEWHERE, Address, Place
from core.understanding import acts_held, asking_him
from core.understanding import doing_what_he_said_yes_to as doing
from core.understanding.acts_held import ActsHeld
from core.understanding.requests_of_her import (
    HERSELF,
    MET,
    PARTLY,
    SET_ASIDE,
    UNMET,
    Request,
    RequestsOfHer,
    Step,
)
from core.understanding.what_she_says_she_does import HERS

pytestmark = pytest.mark.unit

ROOT = Path(__file__).resolve().parents[1]
HOME, CAFE = "00:1a:2b:3c:4d:5e", "00:1a:2b:ff:ff:ff"
AT_HOME = Place(f"the network this Mac is on, whose router is {HOME}", f"network:{HOME}")


class _Mac:
    """This Mac on 192.0.2.0/24, behind its router, with a private line to 198.51.100.0/24."""

    def __init__(self, router=HOME):
        self.router, self.line_to = router, "198.51.100."
        self.service = {"Router": "192.0.2.1", "Addresses": ["192.0.2.7"], "SubnetMasks": ["255.255.255.0"]}

    # What the system holds, as SystemConfiguration gives it.
    def SCDynamicStoreCreate(self, *_how):  # noqa: N802
        return "the store"

    def SCDynamicStoreCopyValue(self, _store, key):  # noqa: N802
        if key == "State:/Network/Global/IPv4":
            return {"PrimaryService": "one", "Router": "192.0.2.1"} if self.service is not None else None
        assert key == "State:/Network/Service/one/IPv4"
        return {"ARPResolvedIPAddress": "192.0.2.1", "ARPResolvedHardwareAddress": self.router, **self.service}

    def reached_from(self, at):
        if at in ("127.0.0.1", "::1", "192.0.2.7"):
            return at
        if ":" in at:
            return ""
        return "198.51.100.2" if at.startswith(self.line_to) else "127.0.0.1" if at.startswith("127.") else "192.0.2.7"


@pytest.fixture
def mac(monkeypatch, tmp_path):
    import sys

    made = _Mac()
    made.kept = tmp_path / "places.json"
    monkeypatch.setitem(sys.modules, "SystemConfiguration", made)
    monkeypatch.setattr(goes, "_reached_from", made.reached_from)
    monkeypatch.setattr(goes, "_where", lambda: made.kept)
    monkeypatch.setattr(goes, "_KEPT", {})
    monkeypatch.setattr(goes.socket, "getaddrinfo", lambda name, *_how: {
        # As the system does, it takes no name at all for this Mac.
        "": [(0, 0, 0, "", ("127.0.0.1", 0))], " ": [(0, 0, 0, "", ("127.0.0.1", 0))],
        "localhost": [(0, 0, 0, "", ("127.0.0.1", 0)), (0, 0, 0, "", ("::1", 0))], "nas.example": [(0, 0, 0, "", ("192.0.2.40", 0))],
        "far.example": [(0, 0, 0, "", ("fe80::1%en0", 0))],
        "both.example": [(0, 0, 0, "", ("192.0.2.40", 0)), (0, 0, 0, "", ("203.0.113.9", 0))],
        "half.example": [(0, 0, 0, "", ("127.0.0.1", 0)), (0, 0, 0, "", ("203.0.113.9", 0))]}.get(name) or _no_such(name))
    return made


def _no_such(name):
    raise OSError(f"no such name: {name}")


def _placed(at):
    return asyncio.run(goes._the_place(at))


# ── which place an address is in ────────────────────────────────────────────


@pytest.mark.parametrize("at", ["127.0.0.1", "127.0.0.9", "127.0.0.0/8", "localhost", "192.0.2.7", "::1"])
def test_this_mac_is_hers_already(mac, at):
    assert _placed(at) is None


@pytest.mark.parametrize("at", ["192.0.2.40", "192.0.2.0/24", "192.0.2.128/25", "nas.example", "192.0.2.8/31", "192.0.2.9/32", "192.0.2.6/31"])
def test_what_is_on_this_network_is_known_by_its_router(mac, at):
    assert _placed(at) == AT_HOME


@pytest.mark.parametrize("at", [
    "192.0.2.0/23",         # more than this network
    "192.0.0.0/8", "0.0.0.0/0", "203.0.113.9", "both.example", "half.example",
    "198.51.100.4",         # reached by another line, which is another network
    "far.example", "2001:db8::/64", "2001:db8::9",
    "192.0.2.1-50", "no-such-name", "", " ", "--script=all", "192.0.2.4 203.0.113.9",
])
def test_anywhere_else_is_known_by_nothing_and_asked_about_each_time(mac, at):
    place = _placed(at)
    assert place.known_by == "" and at in place.called
    asyncio.run(goes.let_into([place]))
    assert asyncio.run(goes.new_to_her([place])) == (place,) and not mac.kept.exists()


@pytest.mark.parametrize("line_to", ["192.0.2.", "192.0.2.4"])
def test_where_another_line_takes_in_the_same_addresses_it_is_another_network(mac, line_to):
    """At home, with a line to a workplace that numbers its machines as home does, the same address is one of theirs."""
    assert _placed("192.0.2.40") == AT_HOME
    mac.line_to = line_to
    assert _placed("192.0.2.40").known_by == ""
    assert _placed("192.0.2.7") is None, "this Mac is still this Mac"


def test_a_range_that_is_part_by_another_line_is_not_this_network(mac):
    mac.line_to = "192.0.2.25"
    assert _placed("192.0.2.40") == _placed("192.0.2.0/25") == AT_HOME
    assert _placed("192.0.2.0/24").known_by == _placed("192.0.2.128/25").known_by == ""


@pytest.mark.parametrize(("told", "known"), [("0:1a:2b:3c:4d:5e", HOME), ("00:1A:2B:3C:4D:5E", HOME), ("(incomplete)", ""), ("", ""), (None, ""),
                                             ("1a:2b:3c:4d:5e", ""), ("zz:1a:2b:3c:4d:5e", ""), ("001:1a:2b:3c:4d:5e", ""), (":1a:2b:3c:4d:5e", "")])
def test_a_router_is_known_by_its_whole_address_or_not_at_all(mac, told, known):
    mac.router = told
    place = _placed("192.0.2.40")
    assert place.known_by == (f"network:{known}" if known else "") and "the network this Mac is on" in place.called


def test_an_address_of_something_other_than_its_router_is_not_what_a_network_is_known_by(mac):
    mac.service["ARPResolvedIPAddress"] = "192.0.2.99"
    assert _placed("192.0.2.40").known_by == ""


@pytest.mark.parametrize("broken", ["none", "a line alone", "no address", "odd mask", "gone"])
def test_where_the_system_holds_no_network_for_it_it_is_asked_about_each_time(mac, monkeypatch, broken):
    import sys

    if broken == "none":
        mac.service = None
    elif broken == "a line alone":
        del mac.service["SubnetMasks"]
    elif broken == "no address":
        mac.service["Addresses"] = []
    elif broken == "odd mask":
        mac.service["SubnetMasks"] = ["nothing"]
    else:
        monkeypatch.setitem(sys.modules, "SystemConfiguration", None)
    assert goes._here() is None
    place = _placed("192.0.2.40")
    assert place is not None and place.known_by == "" and _placed("127.0.0.1") is None


def test_a_name_that_takes_too_long_is_one_this_mac_cannot_place(mac, monkeypatch):
    import threading

    over = threading.Event()
    monkeypatch.setattr(goes, "_LOOK_S", 0.05)
    monkeypatch.setattr(goes.socket, "getaddrinfo", lambda *_how: over.wait(5.0) and [])

    async def look():
        try:
            return await goes._the_place("slow.example")
        finally:
            over.set()

    place = asyncio.run(look())
    assert place.known_by == "" and "slow.example" in place.called


def test_which_way_it_would_go_is_asked_of_the_system_and_nothing_is_sent():
    """On this machine itself, with addresses of its own alone."""
    assert goes._reached_from("127.0.0.1") == "127.0.0.1"
    for at in ("not an address", "::zz", "192.0.2.1\x00"):
        assert goes._reached_from(at) == ""


# ── the places she has been let into ────────────────────────────────────────


def test_once_let_into_a_place_she_is_not_asked_about_it_again_after_a_restart_too(mac, monkeypatch):
    assert asyncio.run(goes.new_to_her([AT_HOME])) == (AT_HOME,)
    asyncio.run(goes.let_into([AT_HOME, SOMEWHERE]))
    assert json.loads(mac.kept.read_text(encoding="utf-8")) == {"places": {AT_HOME.known_by: AT_HOME.called}}
    monkeypatch.setattr(goes, "_KEPT", {})
    assert asyncio.run(goes.new_to_her([AT_HOME, SOMEWHERE])) == (SOMEWHERE,)
    # The same addresses behind another router are another place.
    mac.router = CAFE
    elsewhere = _placed("192.0.2.40")
    assert elsewhere.known_by == f"network:{CAFE}" and asyncio.run(goes.new_to_her([elsewhere])) == (elsewhere,)
    # Let into that one as well, she is still let into the first.
    asyncio.run(goes.let_into([elsewhere]))
    monkeypatch.setattr(goes, "_KEPT", {})
    assert asyncio.run(goes.new_to_her([AT_HOME, elsewhere])) == ()


def test_what_nothing_tells_from_others_is_never_known_whatever_is_kept(mac):
    mac.kept.write_text(json.dumps({"places": {"": "somewhere"}}), encoding="utf-8")
    assert asyncio.run(goes.new_to_her([SOMEWHERE])) == (SOMEWHERE,)


@pytest.mark.parametrize("held", ["not json", "[]", '{"places": 3}', '{"other": {}}'])
def test_where_what_was_kept_cannot_be_read_she_asks_again(mac, held):
    mac.kept.write_text(held, encoding="utf-8")
    assert asyncio.run(goes.new_to_her([AT_HOME])) == (AT_HOME,)


def test_what_could_not_be_kept_is_not_taken_as_kept(mac, monkeypatch):
    from core.runtime import her_writes

    def no_room(*_how, **_more):
        raise OSError("no room")

    monkeypatch.setattr(her_writes, "governed", no_room)
    with pytest.raises(OSError):
        asyncio.run(goes.let_into([AT_HOME]))
    assert asyncio.run(goes.new_to_her([AT_HOME])) == (AT_HOME,)


# ── what says where it goes ─────────────────────────────────────────────────


@pytest.mark.parametrize(("params", "into"), [
    ({}, ()), ({"mode": "status"}, ()), ({"mode": "recon"}, ()), ({"mode": "scan"}, (Address("localhost"),)),
    ({"mode": "scan", "target": "192.0.2.0/24"}, (Address("192.0.2.0/24"),)), ({"mode": "audit", "target": "nas.example"}, (Address("nas.example"),)),
    ({"mode": "discovery"}, (Address("192.168.1.0/24"),)), ({"mode": "no such mode"}, ()),
])
def test_probing_goes_into_what_it_probes_and_reading_what_this_mac_holds_into_nothing(params, into):
    assert goes.goes_into(SovereignNetworkSkill, params) == into


@pytest.mark.parametrize("given", [{"target": "--script=all"}, {"target": " -iL/etc/hosts"}, {"target": "192.0.2.9", "ports": "-sV"}])
def test_a_target_is_never_an_option_of_the_scanner(given, monkeypatch):
    async def never(*_how, **_more):
        raise AssertionError("it was run")

    skill = SovereignNetworkSkill()
    for name in ("_perform_scan", "_perform_audit", "_perform_discovery"):
        monkeypatch.setattr(skill, name, never)
    for mode in SovereignNetworkSkill.PROBES:
        came = asyncio.run(skill.execute({"mode": mode, **given}, {"origin": "user"}))
        assert came["ok"] is False and "hyphen" in came["error"]


def _broker(**device):
    made = SimpleNamespace(candidate_id="c1", display_name="the desk lamp", identity_fingerprint="f1", persistent_identity=True, **device)
    return SimpleNamespace(requests=lambda: (SimpleNamespace(request_id="r1", candidate_id="c1"), SimpleNamespace(request_id="r2", candidate_id="gone")),
                           candidates=lambda: (made,), made=made)


def test_letting_a_device_be_connected_to_goes_into_that_device_and_asking_to_does_not(monkeypatch):
    from core.skills import embodiment_skill

    broker = _broker()
    monkeypatch.setattr(embodiment_skill, "_service", lambda _name: broker)

    def into(**params):
        return goes.goes_into(EmbodimentSkill, params)

    for action in ("inventory", "discover", "request_connection", "latest_observations", ""):
        assert into(action=action, request_id="r1", candidate_id="c1") == ()
    lamp = Place("the device the desk lamp", "device:f1")
    assert into(action="authorize_connection", request_id="r1") == into(params={"action": " Authorize_Connection", "request_id": "r1"}) == (lamp,)
    broker.made.persistent_identity = False
    assert into(action="authorize_connection", request_id="r1") == (Place("the device the desk lamp"),), "it can't be told from another"
    for request in ("r2", "none", "", None):
        assert into(action="authorize_connection", request_id=request) == (SOMEWHERE,)
    monkeypatch.setattr(embodiment_skill, "_service", lambda _name: None)
    assert into(action="authorize_connection", request_id="r1") == (SOMEWHERE,)


def test_one_that_cannot_say_goes_somewhere_that_is_not_known(mac):
    class Breaks:
        @staticmethod
        def goes_into(_params):
            raise RuntimeError("it broke")

    assert goes.goes_into(Breaks, {}) == asyncio.run(goes.places_of(Breaks, {})) == (SOMEWHERE,)
    assert goes.goes_into(object(), {}) == goes.goes_into(None, None) == ()


#: What reaches into a device or network, where a skill's code has it: what is run, and what the network gateway is asked.
REACHES = {"nmap", "ssh", "scp", "sftp", "telnet", "nc", "arp-scan", "masscan"}


def _reaches_in(tree):
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg == "allow_private_target" and not (
                isinstance(node.value, ast.Constant) and node.value.value is False):
            return True
        if isinstance(node, (ast.List, ast.Tuple)) and node.elts and isinstance(node.elts[0], ast.Constant) and node.elts[0].value in REACHES \
                and len(node.elts) > 1:
            return True
    return False


def test_every_skill_that_reaches_into_a_device_or_network_says_where_it_goes():
    """Named by its tools, what was left out was two skills nobody used, and the one that scans was not."""
    assert _reaches_in(ast.parse("run(['nmap', '-sn', target])")) and _reaches_in(ast.parse("connect(allow_private_target=True)"))
    assert not _reaches_in(ast.parse("connect(allow_private_target=False)"))
    found, says = set(), set()
    for path in sorted((ROOT / "core" / "skills").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        if _reaches_in(tree):
            found.add(path.name)
        if any(isinstance(node, ast.FunctionDef) and node.name == "goes_into" for cls in ast.walk(tree) if isinstance(cls, ast.ClassDef) for node in cls.body):
            says.add(path.name)
    assert "sovereign_network.py" in found and found <= says, f"these do not say where they go: {sorted(found - says)}"


# ── she asks before she goes there, and only then ───────────────────────────


class _Probe:
    ACTION_EFFECT_SCOPES = {"probe": "external_io"}

    @staticmethod
    def goes_into(params):
        return (Address(params["at"]),) if params.get("at") else ()


def _engine(monkeypatch, at="192.0.2.40"):
    from core.skills import action_scope

    used = []

    class Form(BaseModel):
        at: str

    class Engine:
        skills = {"probes": SimpleNamespace(description="Probe an address.", enabled=True, effect_scope="external_io", input_model=Form,
                                            instance=None, skill_class=_Probe, module_path="", class_name="")}

        async def execute(self, name, params, context):
            used.append((name, params, context["origin"], goes.may_go_into(name, params), goes.may_go_into(name, {"at": "203.0.113.9"})))
            return {"ok": True, "summary": "it came back done"}

    async def ask(_prompt, schema, _tokens):
        return schema(at=at)

    engine = Engine()
    monkeypatch.setattr(invoking, "_engine", lambda: engine)
    monkeypatch.setattr(invoking, "_surely_for", lambda *_of: True)
    monkeypatch.setattr(action_scope, "skill_class_named", lambda name: _Probe if name == "probes" else None)
    return engine, used, ask


def test_she_asks_before_she_goes_into_a_network_once_and_goes_there_after(mac, monkeypatch):
    _engine_, used, ask = _engine(monkeypatch)
    asked = []

    async def hold(*act):
        asked.append(act)
        return "held"

    def probes(**how):
        return asyncio.run(invoking._a_skill("probes")(Concern("what is at 192.0.2.40?", "a kind", ask=ask, **how)))

    assert probes() is None and probes(hold=hold) == "held" and used == []
    assert asked == [("probes", {"at": "192.0.2.40"}, "Probe an address.", "external_io", (AT_HOME,))]
    asyncio.run(goes.let_into([AT_HOME]))
    assert probes(hold=hold)["ok"] and probes()["ok"] and len(asked) == 1
    assert used[0] == ("probes", {"at": "192.0.2.40"}, invoking.WITH_HIS_YES, True, False), "his yes is for where this use goes alone"
    assert not goes.may_go_into("probes", {"at": "192.0.2.40"}) and goes.may_go_into("probes", {}), "and only while it is made"
    mac.router = CAFE
    assert probes(hold=hold) == "held" and len(asked) == 2 and len(used) == 2


def test_his_yes_reaches_a_network_only_for_the_use_found_to_go_where_she_may():
    def grant(params):
        return get_standing_authority_manager().grant_that_would_lease("sovereign_network", params, origin=passes.HIS_YES_ORIGIN)

    scan = {"mode": "scan", "target": "192.0.2.0/24"}
    assert grant(scan) != passes.HIS_YES_GRANT
    with goes.as_found("sovereign_network", goes.goes_into(SovereignNetworkSkill, scan)):
        assert grant(scan) == passes.HIS_YES_GRANT
        for other in ({"mode": "scan", "target": "203.0.113.0/24"}, {"mode": "discovery"}, {"mode": "audit"}):
            assert grant(other) != passes.HIS_YES_GRANT
    assert grant(scan) != passes.HIS_YES_GRANT, "the use is over"
    with goes.as_found("another", goes.goes_into(SovereignNetworkSkill, scan)):
        assert grant(scan) != passes.HIS_YES_GRANT
    assert grant(scan) != passes.HIS_YES_GRANT


# ── her mind chooses, and nothing she is given to reach out with is made up ──


class _Note(BaseModel):
    words: str = ""
    to: str = ""


BEYOND = ["external_io", "foreground_desktop_control", "state_mutation", "privileged_mutation", ""]


@pytest.mark.parametrize("to", ["Sam", "Robin"])
@pytest.mark.parametrize("surely", [True, False])
@pytest.mark.parametrize("form", [_Note, None])
@pytest.mark.parametrize("scope", [*BEYOND, "read_only", "read_write_artifacts"])
def test_what_reaches_beyond_her_own_is_used_only_where_it_is_plain_and_nothing_is_made_up(monkeypatch, caplog, scope, form, surely, to):
    """Where nothing of hers fitted, her mind still took one 21 times in 100, and it can be a message to somebody. Her
    model puts what she is thinking about into the form. It is never asked whether the skill is used."""
    ran, held, prompts, begun = [], [], [], []

    class Engine:
        skills = {"does": SimpleNamespace(description="Does a thing.", enabled=True, effect_scope=scope, input_model=form,
                                          instance=None, skill_class=None, module_path="", class_name="",
                                          own_words=frozenset({"words"}))}

        async def execute(self, *how):
            ran.append(how[:2])
            return {"ok": True, "summary": "done"}

    async def ask(prompt, schema, _tokens):
        prompts.append(prompt)
        assert schema is form
        return schema(words="Come and look.", to=to)

    async def hold(*act):
        held.append(act)

    async def begins(*how):
        begun.append(how)

    monkeypatch.setattr(invoking, "_engine", lambda: Engine())
    monkeypatch.setattr(invoking, "_surely_for", lambda name, concern: surely and name == "does")
    thought = "Sam's geese are loose"
    with caplog.at_level(logging.DEBUG):
        asyncio.run(invoking._a_skill("does")(Concern(thought, "a surprise", private=True, hold=hold, ask=ask, begins=begins)))
    goes = scope not in BEYOND or (surely and (to == "Sam" or form is None))
    assert len(prompts) == int(form is not None) and all(thought in prompt and "Does a thing." in prompt for prompt in prompts)
    assert not any("called for" in prompt for prompt in prompts)
    if scope:
        assert bool(ran) is bool(begun) is goes and held == []
        assert not ran or ran == [("does", {"words": "Come and look.", "to": to} if form else {})]
    else:
        assert not ran and not begun and bool(held) is goes, "he is asked of nothing that is not plain, or that is made up"
    assert not any(words in caplog.text for words in ("geese", "Robin", "Come and look"))


def test_where_what_it_is_given_cannot_be_put_into_its_form_it_is_not_used(monkeypatch):
    _engine_, used, _ask = _engine(monkeypatch)

    async def cannot(*_how):
        return None

    assert asyncio.run(invoking._a_skill("probes")(Concern("what is at 192.0.2.40?", "a kind", ask=cannot))) is None and used == []


class _Colour(Enum):
    RED = "red"


class _Given(BaseModel):
    to: str = ""
    mode: str = "read"
    at: float = 0.0
    much: int = 3
    really: bool = False
    colour: _Colour | None = None
    names: list[str] = Field(default_factory=lambda: ["all"])
    more: dict[str, Any] = Field(default_factory=dict)


HEARD = "Please  send Sam Reed (sam@example.test) 12 red   tulips by 7, and open https://example.test/a?b=1."


@pytest.mark.parametrize(("given", "invented"), [
    ({}, []),
    ({"to": "sam@example.test", "mode": "send", "much": 12, "at": 7.0}, []),
    ({"to": "sam reed"}, []), ({"to": "Send  Sam\nReed"}, []), ({"to": "https://example.test/a?b=1"}, []),
    ({"to": "robin@example.test"}, ["to"]), ({"to": "Sam Reeve"}, ["to"]), ({"to": "am"}, ["to"]), ({"to": "Re"}, ["to"]),
    ({"mode": "delete"}, ["mode"]), ({"mode": "read"}, []),
    ({"much": 4}, ["much"]), ({"much": 3}, []), ({"much": 2}, ["much"]), ({"at": 7.5}, ["at"]), ({"at": 5.0}, ["at"]),
    ({"really": True}, ["really"]), ({"really": False}, []),
    ({"colour": _Colour.RED}, []),
    ({"names": ["Sam", "tulips"]}, []), ({"names": ["Sam", "roses"]}, ["names"]), ({"names": ["all"]}, []), ({"names": []}, []),
    ({"more": {"Sam": ["red", 12]}}, []), ({"more": {"Sam": "blue"}}, ["more"]), ({"more": {"Robin": "red"}}, ["more"]),
    ({"to": "Robin", "more": {"Robin": 1}}, ["to", "more"]),
    ({"words": "A poem about tulips"}, []), ({"unknown": "a poem"}, ["unknown"]), ({"to": None, "words": None}, []),
])
def test_what_is_made_up_is_what_is_neither_there_word_for_word_nor_its_own_nor_for_her_to_say(given, invented):
    assert invoking.made_up(HEARD, given, _Given, frozenset({"words"})) == invented


def test_with_no_form_or_nothing_heard_all_that_is_given_has_to_be_there():
    assert invoking.made_up(HEARD, {"mode": "read", "to": "Sam"}, None) == ["mode"]
    assert invoking.made_up("", {"mode": "read", "to": "Sam"}, _Given) == ["to"]

    class Asked(BaseModel):
        to: str

    assert invoking.made_up("", {"to": "Sam"}, Asked) == ["to"], "one it must be given has nothing of its own"


def test_it_is_surely_what_a_skill_is_for_only_where_it_is_as_far_ahead_as_that_takes(monkeypatch):
    from core.cognition import what_fits as fits

    asked, says = [], []

    def what_fits(what, purposes, *, ahead):
        asked.append((what, purposes, ahead))
        return says[0]

    monkeypatch.setattr(fits, "what_fits", what_fits)
    monkeypatch.setattr(invoking, "her_ways", lambda concern: [SimpleNamespace(name="a", what_for="for a"), SimpleNamespace(name="b", what_for="for b")])
    for found, sure in ((("a", 9.0), True), (("b", 9.0), False), (None, False)):
        says[:] = [found]
        assert invoking._surely_for("a", Concern("all of it", "a kind", to_do="what is to be done")) is sure
    assert invoking._surely_for("a", Concern("all of it", "a kind")) is False
    assert asked[0] == ("what is to be done", {"a": "for a", "b": "for b"}, fits.SURELY_AHEAD) and asked[-1][0] == "all of it"
    assert fits.SURELY_AHEAD > fits.AHEAD


def test_only_words_somebody_hears_or_is_shown_are_for_her_to_say():
    """Who or where something goes to, what is run and what is done are never hers to make up."""
    from core.skills.action_scope import _declared_classes, _import_class

    found = {name: set(cls.own_words) for name, where in _declared_classes().items()
             if (cls := _import_class(*where)) is not None and getattr(cls, "own_words", None)}
    assert found == {"notify_user": {"title", "message"}, "messages": {"body"}, "email_adapter": {"subject", "body"},
                     "speak": {"text"}, "reddit_adapter": {"title", "body"}, "web_interlocutor": {"opening_message"},
                     "search_the_web": {"query"}}
    for name, words in found.items():
        form = getattr(_import_class(*_declared_classes()[name]), "input_model", None)
        assert form is None or words <= set(form.model_fields), name


def test_where_no_form_comes_with_a_skill_one_that_is_not_a_form_is_not_taken_for_one(monkeypatch):
    ran = []

    class Engine:
        skills = {"reads": SimpleNamespace(description="Reads.", enabled=True, effect_scope="read_only", input_model={"words": "text"},
                                           instance=SimpleNamespace(input_model="a form"), skill_class=None, module_path="", class_name="")}

        async def execute(self, *how):
            ran.append(how[:2])
            return {"ok": True}

    monkeypatch.setattr(invoking, "_engine", lambda: Engine())
    asyncio.run(invoking._a_skill("reads")(Concern("a thought", "a kind")))
    assert ran == [("reads", {})]


# ── asking from anywhere in her, and what comes of it ───────────────────────


@pytest.fixture
def her(mac, monkeypatch, tmp_path):
    made = SimpleNamespace(acts=ActsHeld(tmp_path / "acts.json"), ledger=RequestsOfHer(tmp_path / "requests.json"), mac=mac)
    for where in (acts_held, asking_him, doing):
        monkeypatch.setattr(where, "get_acts_held", lambda: made.acts)
    for where in (asking_him, doing):
        monkeypatch.setattr(where, "get_requests_of_her", lambda: made.ledger)
    made.engine, made.used, made.ask = _engine(monkeypatch)
    return made


THOUGHT = "is the lamp at 192.0.2.40, or at 203.0.113.9?"


def _in_a_pause(monkeypatch, her, **how):
    """A thought in the middle of something, for which her mind turns to the probe."""
    from core.agency.in_the_middle_of_something import Pause, _turned_to_herself

    async def invoked(concern, **_how):
        return Invoked(concern, "probes", await invoking._a_skill("probes")(dataclasses.replace(concern, ask=her.ask)), 0.1, None)

    monkeypatch.setattr(invoking, "invoked", invoked)
    pause = Pause("something of hers", "how it stands", 5.0, concern=Concern(THOUGHT, "a surprise", **how))
    return asyncio.run(_turned_to_herself(pause, 5.0, None)).found


def test_from_a_pause_in_anything_she_can_ask_and_it_is_done_and_told_once_he_says_yes(her, monkeypatch):
    held = _in_a_pause(monkeypatch, her)
    (act,), (request,) = her.acts.waiting(), her.ledger.all()
    assert held is act and "waits for their word" in str(held) and her.used == []
    assert act.params == {"at": "192.0.2.40"} and act.into == [{"called": AT_HOME.called, "known_by": AT_HOME.known_by}]
    assert act.request_id == request.id and request.conversation == HERSELF and request.his
    assert request.account()[0].startswith("Of her own, from ") and request.account()[0].endswith(THOUGHT)
    assert act.code in request.parts[0].shown_by
    # Thought of again while it waits, it is the same act, and nothing is asked twice.
    assert _in_a_pause(monkeypatch, her) is act and len(her.ledger.all()) == 1 and her.acts.waiting() == [act]

    told = []

    async def tell(one):
        told.append((one.id, one.stands))

    taken = asyncio.run(her.acts.take(act.id, act.digest))
    assert asyncio.run(doing.he_said_yes(taken, tell)) is True
    assert told == [(request.id, MET)] and [use[2] for use in her.used] == [invoking.BY_HIS_WORD]
    # She has been let in, so it is done without asking from then on.
    assert _in_a_pause(monkeypatch, her)["ok"] and her.acts.waiting() == [] and len(her.ledger.all()) == 1
    assert her.used[-1][2] == invoking.WITH_HIS_YES


def test_into_a_place_nothing_tells_from_others_his_yes_is_for_the_once(her, monkeypatch):
    """There it cannot be kept that she was let in, so the act is done for where it was shown to go."""
    async def ask(_prompt, schema, _tokens):
        return schema(at="203.0.113.9")

    async def tell(_request):
        return None

    her.ask = ask
    for times in (1, 2):
        act = _in_a_pause(monkeypatch, her)
        assert act.into == [{"called": "203.0.113.9, which is beyond the network this Mac is on", "known_by": ""}]
        taken = asyncio.run(her.acts.take(act.id, act.digest))
        assert asyncio.run(doing.he_said_yes(taken, tell)) is True and len(her.used) == times


def test_where_he_said_no_she_does_not_ask_again_and_after_a_restart_too(her, monkeypatch):
    act = _in_a_pause(monkeypatch, her)
    asyncio.run(her.acts.deny(act.id, act.digest))
    asyncio.run(doing.he_said_no(act))
    her.acts = ActsHeld(her.acts._path)
    assert _in_a_pause(monkeypatch, her) is None and her.acts.waiting() == [] and len(her.ledger.all()) == 1 and her.used == []


def test_what_cannot_be_shown_whole_is_not_asked_and_leaves_nothing(her):
    hold = asking_him.asks_him(Concern("a thought", "a kind"))
    assert asyncio.run(hold("probes", {"at": float("nan")}, "", "external_io", ())) is None and her.ledger.all() == []


def test_one_with_a_way_to_ask_of_its_own_keeps_it(her, monkeypatch):
    async def hold(*_act):
        return "its own"

    assert _in_a_pause(monkeypatch, her, hold=hold) == "its own" and her.ledger.all() == []


def test_an_act_is_for_where_it_was_shown_to_go_and_nowhere_else(her, monkeypatch):
    act = _in_a_pause(monkeypatch, her)
    assert act.digest != acts_held.digest_of("probes", act.params) and act.digest == acts_held.digest_of("probes", act.params, act.into)
    her.mac.router = CAFE  # since it was shown, this Mac is on another network, where the same address is another machine

    async def tell(_request):
        return None

    taken = asyncio.run(her.acts.take(act.id, act.digest))
    assert asyncio.run(doing.he_said_yes(taken, tell)) is False and her.used == []


def test_one_whose_place_was_changed_where_it_is_kept_is_not_the_act_he_is_shown(her, monkeypatch):
    act = _in_a_pause(monkeypatch, her)
    kept = json.loads(her.acts._path.read_text(encoding="utf-8"))
    kept["acts"][0]["into"][0]["known_by"] = f"network:{CAFE}"
    her.acts._path.write_text(json.dumps(kept), encoding="utf-8")
    assert ActsHeld(her.acts._path).waiting() == []
    act.into[0]["called"] = "somewhere else"
    assert asyncio.run(her.acts.take(act.id, act.digest)) is None


# ── between her steps ───────────────────────────────────────────────────────


@pytest.mark.parametrize(("surface", "person", "waits", "theirs"), [
    ("owner", "the owner", True, False),
    ("", "", False, False),                   # something of her own
    ("owner", "the owner", False, False),
    ("", "", True, True),                     # somebody waits, and it is not known who
    ("paired_device", "a device", True, True),
    ("paired_device", "a device", False, True),
    ("owner", "", True, True),
])
def test_whose_a_loop_of_hers_is_is_told_where_it_is_begun(surface, person, waits, theirs):
    from core.brain.llm.pausing_between_steps import in_steps
    from core.memory.what_she_was_asked_to_keep import THE_PERSON, THEIR_SURFACE

    on, who = THEIR_SURFACE.set(surface), THE_PERSON.set(person)
    try:
        assert in_steps("x", {"a_person_is_waiting": waits}).for_somebody_else is theirs
    finally:
        THEIR_SURFACE.reset(on)
        THE_PERSON.reset(who)


def test_between_her_steps_any_part_of_her_is_hers_to_turn_to_but_for_somebody_else(monkeypatch):
    from core.agency import between_her_steps as between
    from core.agency import in_the_middle_of_something as middle

    seen = []

    async def at_a_pause(pause, **_how):
        seen.append((pause.about.for_somebody_else, pause.about.no_more_than))
        return SimpleNamespace(invoked=None, found=None)

    async def came_of_it(*_how):
        return None

    monkeypatch.setattr(middle, "at_a_pause", at_a_pause)
    monkeypatch.setattr(middle, "came_of_it", came_of_it)
    for how in ({"for_somebody_else": False}, {"for_somebody_else": True}, {}):
        for held in ("", "read_only"):
            asyncio.run(between.InSteps("x", no_more_than=held, **how).after("a step", True, "", has_s=5.0))
    assert seen == [(False, "")] * 2 + [(True, between.NO_MORE_THAN), (True, "read_only")] * 2, "where nobody says, it is for somebody else"


# ── on her own time, with any part of her ───────────────────────────────────


@pytest.fixture
def own(monkeypatch, tmp_path):
    """Her goals, what each is read to ask for, and her requests; what does one is stood in for."""
    from core.agency import her_goal_at_work as goals
    from core.agency import what_she_could_do as could
    from core.container import ServiceContainer
    from core.understanding import requests_of_her

    made = SimpleNamespace(acts=ActsHeld(tmp_path / "acts.json"), ledger=RequestsOfHer(tmp_path / "requests.json"), told=[], asks={}, could=could, does=None, ran=0)
    monkeypatch.setattr(requests_of_her, "get_requests_of_her", lambda: made.ledger)
    monkeypatch.setattr(acts_held, "get_acts_held", lambda: made.acts)
    monkeypatch.setattr(goals, "all_records", list)

    class Goals:
        async def get_active_goals_async(self, **_how):
            return [{"id": f"id of {goal}", "objective": goal, "source": "executive_authority"} for goal in made.asks]

        async def update_goal_status(self, goal_id, **how):
            made.told.append((goal_id, how["status"], how["progress"], how["evidence"]))

    monkeypatch.setattr(ServiceContainer, "get", staticmethod(lambda name, default=None: Goals() if name == "goal_engine" else default))

    async def make(request):
        made.ran += 1
        await made.does(request)
        await made.ledger.keep()  # as what carries a request out does (core/understanding/carrying_out.py)

    async def asks(goal):
        return made.asks[goal]

    async def looks(*_how):
        return None

    made.make = make
    made.hers = SimpleNamespace(inquiries={})
    made.options = lambda: asyncio.run(could.goals_of_hers(made.hers, asks, looks, make))
    return made


def _stands(stands, *steps):
    from core.understanding.steps_of_a_promise import as_parts

    async def does(request):
        request.steps, request.stands = [Step(f"step {at}", stands=one) for at, one in enumerate(steps)], stands
        request.parts = as_parts(request.steps)

    return does


def test_a_goal_nothing_else_of_hers_does_is_done_by_any_part_of_her(own):
    """Until 30 November 2026 nothing did a goal to write, work out, read, do, send or keep something."""
    from core.understanding.effects import ABOUT_WORK_ASKED_FOR, BY_NAME, TALK

    taken = {"written", "computed", "document_read", "on_machine", "sent", "kept"}
    others = {TALK, "", *ABOUT_WORK_ASKED_FOR, *own.could.LOOKED_UP, *own.could.IN_HER_SOURCE}
    assert taken | others >= set(BY_NAME), "a kind of thing that can be asked for has nothing that does it"
    for asked in (*taken, *others):
        assert own.could._asks_for_an_act(asked) is (asked in taken), asked
    assert own.could.way_of("act"), "what is learned of it is learned of how it is done now"

    own.asks = {"Tell the others the gate is open": "sent"}
    (option,) = own.options()
    assert (option.kind, option.id) == ("act", "act:" + option.id.split(":", 1)[1]) and own.ledger.all() == []
    own.does = _stands(PARTLY, "done", "open")
    came = asyncio.run(option.does())
    (request,) = own.ledger.all()
    assert request.conversation == HERSELF and request.his and request.effect == HERS and request.said == "Tell the others the gate is open"
    assert came.got == 0.5 and own.told == [("id of Tell the others the gate is open", "in_progress", 0.5, [f"request {request.id}"])]

    # The rest of it is gone on with as the same request, after a restart too, and what was done of it is not done again.
    own.ledger = RequestsOfHer(own.ledger._path)
    (option,) = own.options()
    assert option.known["met"] == 0.5
    found = []

    async def the_rest(one):
        found.extend(step.stands for step in one.steps)
        await _stands(MET, "done", "done")(one)

    own.does = the_rest
    assert asyncio.run(option.does()).got == 1.0 and found == ["done", "open"]
    assert [one.id for one in own.ledger.all()] == [request.id] and own.told[-1][1:3] == ("completed", 1.0)
    # Done, it is not offered again; and where she was closed before her goal was told, it is told now.
    own.told.clear()
    assert own.options() == [] and own.told[-1][1:3] == ("completed", 1.0) and own.ran == 2


@pytest.mark.parametrize("stands", ["may be done", "waits", "set aside", "no step can be taken"])
def test_what_no_more_can_be_done_of_is_not_offered(own, stands):
    own.asks = {"Put the kettle on": "on_machine"}
    (option,) = own.options()
    own.does = {"may be done": _stands(UNMET, "may be done"), "waits": _stands(UNMET, "open"), "set aside": _stands(SET_ASIDE, "open"),
                "no step can be taken": _stands(PARTLY, "done", "may be done")}[stands]
    if stands == "waits":
        asyncio.run(own.acts.hold("joins", {}, request_id=option.id.replace("act:", "goal-")))
    came = asyncio.run(option.does())
    assert came.put_down is (stands in ("waits", "set aside")) and own.options() == []


def test_what_is_done_or_set_aside_is_not_gone_on_with_whatever_its_steps_say(own):
    for stands, goes_on in ((MET, False), (SET_ASIDE, False), (UNMET, True), (PARTLY, True)):
        for steps in ([], [Step("a")]):
            assert own.could._can_be_gone_on_with(Request(id="r", conversation=HERSELF, said="x", effect=HERS, stands=stands, steps=steps)) is goes_on


def test_one_begun_is_gone_on_with_while_her_model_is_away_and_one_not_begun_is_not(own):
    own.asks = {"Put the kettle on": ""}
    assert own.options() == []
    own.asks = {"Put the kettle on": "on_machine"}
    (option,) = own.options()
    own.does = _stands(UNMET, "open")
    asyncio.run(option.does())
    own.asks = {"Put the kettle on": ""}
    assert [one.id for one in own.options()] == [option.id]


def test_a_step_of_an_objective_can_be_anything_she_can_do(own, monkeypatch):
    from core.agency import her_objectives as objectives

    assert objectives.AStep(kind="act", what="I will tell them.").kind in objectives.KINDS and "act" in objectives.SORTS
    doers = own.could.doers_of_her_objectives(own.hers, None, own.make)
    assert set(doers.does) == set(objectives.KINDS) == set(doers.cost_s) - {"objective"}
    assert "act" not in own.could.doers_of_her_objectives(own.hers, None, None).does

    own.does = _stands(PARTLY, "done", "open")
    key, came = asyncio.run(doers.does["act"]("", "I will tell them.", ["what was found"]))
    request = own.ledger.get(key)
    assert came.got == 0.5 and request.his and request.conversation == HERSELF and request.added == ["what was found"]
    assert doers.stands("act", key) == (objectives.GOING, "") and doers.stands("act", "none") == (objectives.GOING, "")
    # Nothing more can be done of it: passes at it come to nothing, so what she set out to do is thought over.
    own.does = _stands(PARTLY, "done", "may be done")
    assert asyncio.run(doers.does["act"](key, "I will tell them.", []))[1].got == 0.0 and doers.stands("act", key)[0] == objectives.GOING
    # It waits for Bryan's word, and that is not having come to nothing.
    act = asyncio.run(own.acts.hold("joins", {}, request_id=key))
    assert asyncio.run(doers.does["act"](key, "I will tell them.", []))[1].put_down and doers.stands("act", key)[0] == objectives.WAITS
    asyncio.run(own.acts.deny(act.id, act.digest))
    own.does = _stands(MET, "done", "done")
    assert asyncio.run(doers.does["act"](key, "I will tell them.", []))[1].got == 1.0
    request.made["what came back"] = "they know"
    assert doers.stands("act", key) == (objectives.DONE, "they know") and len(own.ledger.all()) == 1


def test_what_she_set_herself_is_read_and_thought_of_as_hers_and_not_as_something_said():
    from core.understanding.carriers import turning_to_herself as word
    from core.understanding.steps_of_a_promise import steps_of

    hers = Request(id="r1", conversation=HERSELF, said="Put the kettle on.", effect=HERS, added=["It is in the shed."])
    theirs = Request(id="r2", conversation="c", said="Is there tea?", effect=HERS, told="I'll put the kettle on.")
    for request in (hers, theirs):
        (step,) = asyncio.run(steps_of(request))
        assert step.do == "" and word._to_be_done(request, step) == "Put the kettle on"
    assert word._not_hers(theirs, Step("")) == "Is there tea?" and "kettle" in word._not_hers(hers, Step(""))
    assert word._of(hers, Step("")) == "Put the kettle on.\nIt is in the shed." and word._of(theirs, Step("")).startswith("They said: ")
