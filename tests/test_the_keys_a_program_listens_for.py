"""The keys a program's key handlers listen for, and what each does, are read from its statements as parsed."""
from __future__ import annotations

import pytest

from core.perception.the_keys_a_program_listens_for import keys_listened_for

pytestmark = pytest.mark.unit


def read(source: str, page: bool = False) -> dict[str, str]:
    return keys_listened_for(source.encode(), page=page)


def test_a_table_looked_up_by_the_key_s_code_gives_each_key_what_the_table_holds_for_it():
    keys = read("""
    function Input() { this.handlers = {}; }
    Input.prototype.listen = function () {
      var self = this;
      var ways = { 37: "west", 39: "east", 65: "west", 68: "east" };
      document.addEventListener("keydown", function (event) {
        var way = ways[event.keyCode];
        if (way !== undefined) { event.preventDefault(); self.signal("walk", way); }
        if (event.keyCode === 32) self.leap.call(self, event);
      });
    };""")
    assert keys == {"left": "signal walk west", "right": "signal walk east", "a": "signal walk west",
                    "d": "signal walk east", "space": "leap"}


def test_a_switch_on_the_code_gives_each_case_its_statements_falling_through():
    keys = read("""
    window.onkeydown = function (e) {
      switch (e.which) {
        case 38:
        case 87: climb(); break;
        case 40: descend(); break;
        default: idle();
      }
    };""")
    assert keys == {"up": "climb", "w": "climb", "down": "descend"}


def test_what_follows_a_return_runs_only_for_the_keys_that_did_not_reach_it():
    keys = read("""
    document.addEventListener("keyup", (e) => {
      if (e.key !== "z" && e.key !== "x") return;
      e.key === "z" ? rewind() : fastForward();
    });""")
    assert keys == {"z": "rewind", "x": "fast forward"}


def test_a_handler_named_as_a_bound_method_is_read_where_its_class_defines_it():
    keys = read("""
    class Board {
      constructor() { window.addEventListener("keydown", this.onKey.bind(this)); }
      onKey(event) {
        const { key } = event;
        if (key === "ArrowLeft" || key === "KeyA") this.shift(-1);
        else if (key === "Enter") this.drop();
      }
    }""")
    assert keys == {"left": "shift -1", "a": "shift -1", "return": "drop"}


def test_a_jsx_handler_and_a_function_that_returns_the_key_named_another_way():
    keys = read("""
    function keyOf(e) { return e.key === " " ? "Space" : e.key; }
    const View = () => <div onKeyDown={(e) => { const k = keyOf(e); if (k === "Space") toggle(); }} />;""")
    assert keys == {"space": "toggle"}


def test_a_key_named_by_how_its_name_begins_is_each_key_so_named():
    keys = read("""
    addEventListener("keydown", (e) => { if (e.key.startsWith("Arrow")) steer(e.key); });""")
    assert set(keys) == {"left", "right", "up", "down"}
    assert keys["left"] == "steer left"


def test_what_works_something_out_on_the_way_is_not_what_the_key_does():
    keys = read("""
    document.addEventListener("keydown", (e) => {
      if (e.key === "Tab") { const all = [...document.querySelectorAll("button")]; const i = all.indexOf(document.activeElement);
        e.preventDefault(); all[(i + 1) % all.length].focus(); }
    });""")
    assert keys == {"tab": "focus"}


def test_state_kept_outside_the_handler_is_what_a_key_sets():
    keys = read("""
    let muted = false;
    document.addEventListener("keydown", (e) => { if (e.key === "m") { muted = !muted; return; } const local = 1; });""")
    assert keys == {"m": "set muted"}


def test_a_function_a_table_holds_for_a_key_is_read_as_that_key_s():
    keys = read("""
    const actions = { ArrowLeft: () => turn(-1), ArrowRight: () => turn(1), p: pause };
    function pause() { halt(); }
    document.addEventListener("keydown", (e) => { const act = actions[e.key]; if (act) act(); });""")
    assert keys == {"left": "turn -1", "right": "turn 1", "p": "pause"}


def test_a_key_tested_by_a_list_including_it():
    keys = read("""
    document.addEventListener("keydown", (e) => { if ([37, 39].includes(e.keyCode)) e.preventDefault(); });""")
    assert keys == {"left": "", "right": ""}


def test_a_page_s_own_scripts_are_read_and_its_templates_are_not():
    page = """<html><script type="text/template">document.addEventListener("keydown", e => { if (e.key === "q") quit(); });
    </script><script>document.addEventListener("keydown", e => { if (e.key === "r") reset(); });</script></html>"""
    assert read(page, page=True) == {"r": "reset"}


def test_a_script_with_no_key_event_is_not_parsed():
    assert read("function f() { return 1; }") == {}


def test_her_program_reader_keeps_its_purposes_and_its_cheats_out():
    from core.perception.reading_a_program import read_program

    source = b"""
    document.addEventListener("keydown", function (event) {
      var ways = {38: 0, 40: 2};
      var way = ways[event.which];
      if (way !== undefined) self.emit("move", way);
      if (event.which === 32) { player.jump(); }
      if (event.which === 75) { debugSkipLevel(); }
    });"""
    keys = read_program(source, "input.js").keys
    assert keys["up"] == "emit move 0" and keys["down"] == "emit move 2"
    assert keys["space"] == "jump"
    assert "k" not in keys
