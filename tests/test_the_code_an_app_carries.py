"""The code an app on this Mac carries is found wherever it sits in the bundle and read as a page's program is, and
what it says of how the app is worked reaches her guide to the app."""
from __future__ import annotations

import asyncio
import json
import plistlib
import struct
from pathlib import Path

import pytest

from core.perception import the_code_an_app_carries as carries
from core.runtime.app_target_resolution import InstalledApp

pytestmark = pytest.mark.unit

MACH_O = struct.pack("<I", 0xFEEDFACF) + b"\0" * 60
KEYS = b"""document.addEventListener("keydown", function (event) {
  if (event.key === "ArrowLeft") { player.turn(-1); }
  if (event.key === " ") { player.jump(); }
});"""


def _bundle(root: Path, name: str, files: dict[str, bytes], **plist) -> Path:
    bundle = root / f"{name}.app"
    for where, data in {"Contents/MacOS/" + name: MACH_O, **files}.items():
        (bundle / where).parent.mkdir(parents=True, exist_ok=True)
        (bundle / where).write_bytes(data)
    (bundle / "Contents/Info.plist").write_bytes(plistlib.dumps({"CFBundleIdentifier": f"test.{name}", **plist}))
    return bundle


def _asar(files: dict[str, bytes]) -> bytes:
    """An archive as electron/asar writes one: two pickles, the second the JSON index, then the files' bytes."""
    tree: dict = {"files": {}}
    payload, at = b"", 0
    for where, data in files.items():
        node = tree
        *folders, name = where.split("/")
        for folder in folders:
            node = node["files"].setdefault(folder, {"files": {}})
        node["files"][name] = {"size": len(data), "offset": str(at)}
        payload, at = payload + data, at + len(data)
    index = json.dumps(tree).encode()
    padded = index + b"\0" * (-len(index) % 4)
    header = struct.pack("<II", 4 + len(padded), len(index)) + padded
    return struct.pack("<II", 4, len(header)) + header + payload


def test_a_page_app_s_programs_are_found_in_the_order_it_runs_them(tmp_path):
    bundle = _bundle(tmp_path, "Turnabout", {
        "Contents/Resources/game/index.html": b'<html><script src="js/input.js"></script>'
                                              b'<script src="js/board.js"></script>'
                                              b'<script src="https://example.com/x.js"></script></html>',
        "Contents/Resources/game/js/board.js": b"var board = [];",
        "Contents/Resources/game/js/input.js": KEYS,
        "Contents/Resources/game/js/unused.js": b"var spare = 1;",
        "Contents/Resources/help/about.html": b"<html><p>Help, and nothing that runs.</p></html>",
        "Contents/Resources/node_modules/dep/index.js": b"module.exports = 1;",
    })
    carried = carries.the_code_it_carries(bundle)
    assert [p.where.split("/")[-1] for p in carried.programs] == ["index.html", "input.js", "board.js", "unused.js"]
    assert carried.programs[0].loads == ("Contents/Resources/game/js/input.js", "Contents/Resources/game/js/board.js")
    assert (carried.documents, carried.packages) == (1, 1)
    assert carried.compiled == ["Contents/MacOS/Turnabout"]
    assert carried.identifier == "test.Turnabout"
    assert not carried.opens_the_web


def test_an_electron_app_s_archive_is_read_as_its_format_is_written(tmp_path):
    archive = _asar({
        "index.html": b'<html><script src="main.js"></script></html>',
        "main.js": KEYS,
        "node_modules/dep/index.js": b"module.exports = 2;",
    })
    bundle = _bundle(tmp_path, "Shell", {"Contents/Resources/app.asar": archive})
    carried = carries.the_code_it_carries(bundle)
    assert [p.where for p in carried.programs] == ["Contents/Resources/app.asar!index.html",
                                                   "Contents/Resources/app.asar!main.js"]
    assert carried.packages == 1
    assert carried.bytes_of(carried.programs[1]) == KEYS


def test_an_archive_that_cannot_be_read_is_passed_over(tmp_path):
    bundle = _bundle(tmp_path, "Broken", {"Contents/Resources/app.asar": b"\x04\0\0\0 not an index"})
    assert carries.the_code_it_carries(bundle).programs == []


def test_an_app_all_compiled_says_it_keeps_no_statement_as_written(tmp_path):
    carried = carries.the_code_it_carries(_bundle(tmp_path, "Compiled", {}))
    assert carried.programs == [] and carried.compiled
    assert "compiled" in carried.says()


def test_a_bundle_is_read_once_until_it_is_replaced(tmp_path):
    bundle = _bundle(tmp_path, "Kept", {"Contents/Resources/index.html": b"<html><script>go()</script></html>"})
    first = carries.the_code_it_carries(bundle)
    assert carries.the_code_it_carries(bundle) is first


def _installed(monkeypatch, *bundles: Path) -> None:
    import core.runtime.app_target_resolution as resolution

    monkeypatch.setattr(resolution, "installed_app_inventory",
                        lambda **_: tuple(InstalledApp(b.stem, str(b)) for b in bundles))
    monkeypatch.setattr(resolution, "installed_app_is_running", lambda app: False)


def test_what_an_app_runs_says_how_it_is_worked(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, "Turnabout", {
        "Contents/Resources/index.html": b'<html><p>Use the arrow keys to turn.</p><script src="input.js"></script></html>',
        "Contents/Resources/input.js": KEYS,
    })
    _installed(monkeypatch, bundle)
    read = carries.read_what_the_app_runs("Turnabout")
    assert read.keys.get("space") == "jump" and "left" in read.keys
    assert "Use the arrow keys to turn." in read.words


def test_a_browser_s_own_program_is_not_read_for_the_pages_it_shows(tmp_path, monkeypatch):
    bundle = _bundle(tmp_path, "Browser", {"Contents/Resources/start.html": b"<html><script>go()</script></html>"},
                     CFBundleURLTypes=[{"CFBundleURLSchemes": ["http", "https"]}])
    _installed(monkeypatch, bundle)
    assert carries.the_code_it_carries(bundle).opens_the_web
    assert not carries.read_what_the_app_runs("Browser")


def test_a_name_two_apps_share_is_read_for_neither_while_neither_runs(tmp_path, monkeypatch):
    one = _bundle(tmp_path / "a", "Twin", {})
    other = _bundle(tmp_path / "b", "Twin", {})
    _installed(monkeypatch, one, other)
    assert carries.the_bundle_of("Twin") is None


class _Guide:
    def __init__(self) -> None:
        self.taken: list = []

    def take_in_program(self, read) -> None:
        self.taken.append(read)


def test_what_the_app_runs_reaches_her_guide_once(tmp_path, monkeypatch):
    import time

    from core.skills import screen_pursuit_looking as looking

    bundle = _bundle(tmp_path, "Turnabout", {"Contents/Resources/input.js": KEYS})
    _installed(monkeypatch, bundle)

    async def run_it():
        run: dict = {}
        assert looking.read_what_the_app_runs_beside(run, "Turnabout", time.monotonic() + 30)
        await asyncio.wait_for(asyncio.shield(run["what the app runs"]), 30)
        guide = _Guide()
        assert looking._take_in_what_the_app_runs(guide, run)
        assert not looking._take_in_what_the_app_runs(guide, run)
        return guide

    guide = asyncio.run(run_it())
    assert len(guide.taken) == 1 and guide.taken[0].keys.get("space") == "jump"


def test_nothing_is_set_going_without_a_run_or_time_left():
    from core.skills import screen_pursuit_looking as looking

    assert not looking.read_what_the_app_runs_beside(None, "Turnabout", 1e12)
    assert not looking.read_what_the_app_runs_beside({}, "Turnabout", 0.0)
    assert not looking.read_what_the_app_runs_beside({}, "", 1e12)


def test_a_pursuit_in_an_app_sets_the_read_going():
    import inspect

    from core.skills import screen_pursuit

    source = inspect.getsource(screen_pursuit)
    assert "read_what_the_app_runs_beside(MOVES_SAID.get(), target_app, ends_at)" in source
