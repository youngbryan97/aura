"""The four published orjson flaws, each tried in a process of its own against whichever orjson the interpreter imports.

Run as: python -I attacks.py  -> one line per attack: "held", "BROKEN: why", or "not reached" where this Python cannot
make the attack at all. A crash is reported as BROKEN by the parent. PYSEC-2026-4403 (key cache), -4405 (released or resized buffer), -4404 and -4406 (serializer room).
"""
from __future__ import annotations

import json
import subprocess
import sys

ATTACKS: dict[str, str] = {}


def attack(fn):
    ATTACKS[fn.__name__] = fn
    return fn


@attack
def key_cache_collision():
    """Trail of Bits' pair: "group:tkim2bobgfja6gmln7n" has the 64-bit hash of "admin"."""
    import orjson

    orjson.loads(b'{"admin":false}')
    got = orjson.loads(b'{"group:tkim2bobgfja6gmln7n":true}')
    want = {"group:tkim2bobgfja6gmln7n": True}
    return None if got == want else f"decoded as {got!r}"


@attack
def released_memoryview():
    """A view released, its bytearray freed, and the same size allocated again with other JSON: a reader of the stale
    address decodes the new bytes."""
    import orjson

    size = 1 << 16
    first = b'{"who": "first"' + b" " * (size - 17) + b"}"
    later = b'{"who": "later"' + b" " * (size - 17) + b"}"
    for _ in range(50):
        data = bytearray(first)
        view = memoryview(data)
        view.release()
        del data
        again = bytearray(later)
        try:
            got = orjson.loads(view)
        except (orjson.JSONDecodeError, ValueError):
            del again
            continue
        return f"a released memoryview was read: {got.get('who')!r}"
    return None


@attack
def bytearray_resized_while_read():
    """A finalizer, which runs whenever the collector frees an object, grows the input while it is read. Only what is
    done while orjson reads counts."""
    import gc

    import orjson

    if sys.version_info >= (3, 12):  # noqa: UP036 - this file is run by any Python orjson builds for, not only hers
        return "not reached: from Python 3.12 the collector runs only between bytecodes, never inside loads()"
    data = bytearray(json.dumps([{"k": i, "v": [i, i + 1], "s": "x" * 40} for i in range(40000)]).encode())
    want = json.loads(bytes(data))
    reading = [False]
    blocked: list[int] = []
    grown: list[int] = []

    def grow(phase, _info):
        if phase == "start" and reading[0] and not grown and not blocked:
            try:
                data.extend(b" " * (1 << 22))
                grown.append(1)
            except BufferError:
                blocked.append(1)

    gc.collect()
    gc.set_threshold(10)
    gc.callbacks.append(grow)
    try:
        reading[0] = True
        got = orjson.loads(data)
        reading[0] = False
    finally:
        reading[0] = False
        gc.callbacks.remove(grow)
        gc.set_threshold(700)
    if blocked and got == want:
        return None
    if not blocked and not grown:
        return "not reached: the collector never ran while it was read"
    return "the input was resized while it was read" + ("" if got == want else ", and it decoded wrong")


def _room_cases():
    """Shapes where strings use up the room a list reserved at its start for the numbers that follow, and where nested
    lists close after them: PYSEC-2026-4404 and -4406. A control character is written as six bytes ("\u0001"), and a
    string's own check leaves only about two bytes of room a character after it. Every case is checked against the
    standard library; the number of strings is scanned so the room left after them falls in every place it can."""
    big = 1.2345678901234567e-300
    for length in (20, 50, 100, 400):
        for strings in range(1, 400):
            yield ["\x01" * length] * strings + [big] * 60
    for length in (20, 50, 100):
        for strings in range(1, 120):
            x: object = ["\x01" * length] * strings
            for _ in range(250):
                x = [x]
            yield x


@attack
def serializer_room():
    import orjson

    bad = 0
    first = ""
    for case in _room_cases():
        got = orjson.dumps(case)
        want = json.dumps(case, separators=(",", ":"), ensure_ascii=False).encode()
        if got != want:
            try:
                same = json.loads(got) == case
            except ValueError:
                same = False
            if not same:
                bad += 1
            first = first or f"{len(want)} bytes expected, {len(got)} written"
    return None if not bad else f"{bad} cases wrote other than the standard library ({first})"


@attack
def serializer_room_pretty():
    import orjson

    bad = 0
    for case in _room_cases():
        got = orjson.dumps(case, option=orjson.OPT_INDENT_2)
        try:
            same = json.loads(got) == case
        except ValueError:
            same = False
        if not same:
            bad += 1
    return None if not bad else f"{bad} indented cases decoded other than they were"


def main() -> int:
    if len(sys.argv) == 3 and sys.argv[1] == "--one":
        why = ATTACKS[sys.argv[2]]()
        print("held" if why is None else why if why.startswith("not reached") else f"BROKEN: {why}")
        return 0
    import orjson

    print(f"orjson {orjson.__version__} at {orjson.__file__}")
    broken = 0
    for name in ATTACKS:
        run = subprocess.run([sys.executable, __file__, "--one", name], capture_output=True, text=True, timeout=1200)
        said = run.stdout.strip().splitlines()[-1] if run.stdout.strip() else ""
        if run.returncode != 0:
            said = f"BROKEN: the process died (exit {run.returncode}) {run.stderr.strip()[-160:]}"
        broken += said.startswith("BROKEN")
        print(f"{name:32s} {said}")
    return 1 if broken else 0


if __name__ == "__main__":
    raise SystemExit(main())
