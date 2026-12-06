"""While her hand is on the desktop her neuron is the pointer, and a reboot from the shell leaves her launcher running.

Bryan, 4 December 2026, after a game against Stockfish: "she lost her pointer and screen highlight overlay while
playing (also her icon was behind the mouse instead of being it?)". The launcher draws her hand on the desktop, and a
`--reboot` from the shell ended it and started only the runtime, so a whole game went by with no mark on the screen.
Where the launcher did run, her neuron was a window under the system's arrow, which is always drawn on top.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

LAUNCHER = Path("scripts/AuraLauncher.swift")
LAUNCH_SCRIPT = Path("launch_aura.sh")


def _body(source: str, name: str) -> str:
    """The body of the Swift function ``name``, up to the next function at the same depth."""
    start = source.index(f"private func {name}(")
    following = re.search(r"\n    (private )?func |\n    @objc", source[start + 1:])
    return source[start:start + 1 + following.start()] if following else source[start:]


def test_each_action_of_hers_hides_the_systems_arrow_under_her_neuron():
    source = LAUNCHER.read_text(encoding="utf-8")
    noted = _body(source, "noteDesktopAction")
    assert "moveDesktopPointer(to: pointer, glide: glide)" in noted and "hideSystemPointerUnderHers()" in noted
    assert "watchForThePersonsHand()" in noted
    hide = _body(source, "hideSystemPointerUnderHers")
    # An app not in front can hide the pointer only with this property set on its connection.
    assert '"SetsCursorInBackground"' in hide and "CGDisplayHideCursor" in hide


def test_the_arrow_is_shown_again_when_her_stretch_ends_and_when_the_launcher_quits():
    source = LAUNCHER.read_text(encoding="utf-8")
    ended = _body(source, "endDesktopStretch")
    assert "showSystemPointer()" in ended and "NSEvent.removeMonitor" in ended
    quitting = source[source.index("func applicationWillTerminate("):]
    quitting = quitting[:quitting.index("\n    }\n")]
    assert "showSystemPointer()" in quitting
    shown = _body(source, "showSystemPointer")
    assert "CGDisplayShowCursor" in shown and "systemPointerHiddenForHer = false" in shown


def test_a_persons_own_hand_ends_her_mark_at_once_and_her_own_posted_input_does_not():
    """Measured 4 December 2026: an event her runtime posts carries its process id and source state 0. The hardware's
    carry no process, or the hardware's own state."""
    watching = _body(LAUNCHER.read_text(encoding="utf-8"), "watchForThePersonsHand")
    assert "addGlobalMonitorForEvents" in watching
    assert ".eventSourceUnixProcessID" in watching and ".eventSourceStateID" in watching
    assert "poster == 0 || state == Int64(CGEventSourceStateID.hidSystemState.rawValue)" in watching
    assert "endDesktopStretch()" in watching
    for kind in (".mouseMoved", ".leftMouseDown", ".keyDown", ".scrollWheel"):
        assert kind in watching


def test_a_reboot_from_the_shell_opens_again_the_launcher_it_ended_once_the_runtime_holds_its_lock():
    script = LAUNCH_SCRIPT.read_text(encoding="utf-8")
    noted = script.index('LAUNCHER_TO_REOPEN=""')
    cleanup = script.index('"$PYTHON_CMD" aura_cleanup.py')
    started = script.index("tools/exec_detached.py")
    reopened = script.index('open -g "$LAUNCHER_TO_REOPEN"')
    # Which launcher ran is noted before the cleanup ends it, and it is opened again after the runtime is started.
    assert noted < cleanup < started < reopened
    # Not where the launcher itself started this script: it is running, and is the caller.
    assert 'if [ "${AURA_LAUNCHED_FROM_APP:-0}" != "1" ]; then' in script[noted:cleanup]
    # Opened only once the runtime's lock names a live process: a launcher that finds none starts a runtime of its own.
    waiting = script[script.index("LOCK_FILE="):reopened]
    assert "orchestrator.lock" in waiting and 'kill -0 "$HOLDER"' in waiting
