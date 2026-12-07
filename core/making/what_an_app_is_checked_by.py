"""What an app built on the records kit or the engine is checked by, written by her system from what it keeps.

Her model wrote the tests of every app she made, and on a kit they fought the kit. LIVE 6 December 2026 her plant keeper's
tests called a plant's name "Name", the kit's reading called it something else, and the field was renamed four times in an
hour; on 7 December a houseplant tracker's tests held that the list in its state be sorted, where it was sorted as it was
shown, and her model mended it to that seven times, none kept. What a kit app keeps is read by her own readers, and what it
does with it is the kit's. So what it is checked by follows from what it keeps: each kind added with all it keeps and then
shown, changed, removed, and not added without what it is called; each thing done again said to be late by its own pace
until it is done today; each figure and each sum shown, and never as NaN or undefined. Her model writes none of it.

MEASURED 7 December 2026 on her four apps on kits (a plant keeper and a cycling log on the engine, a reading log and a
watchlist on the records kit): every check held of each, tried in a browser in under half a second an app. Each of five
breaks made in the kit (doing again does nothing, removing does nothing, adding keeps nothing, a change is not kept, nothing
is needed) failed at least one check of every app it reached. Where it does no better: a field that points at another
thing kept is not filled in; whether a sum is the right sum is not checked here, only that it is shown as a number.
"""
from __future__ import annotations

import datetime
import json
import re
from typing import Any

__all__ = ["checks_of"]

#: How late a thing done again is made, in days, to be seen late and then not.
_LATE = 7


def _key(name: str) -> str:
    """A name as the records kit keeps it in the state ("Houseplants" is kept as houseplants)."""
    return re.sub(r"^_|_$", "", re.sub(r"[^a-z0-9]+", "_", name.strip().lower())) or "it"


def _js(value: Any) -> str:
    return json.dumps(value)


def _day(today: str, back: int) -> str:
    return (datetime.date.fromisoformat(today) - datetime.timedelta(days=back)).isoformat()


def checks_of(data: dict[str, Any], today: str) -> list[tuple[str, str]]:
    """Each rule of an app that keeps things, in words, with its test as the app's tests are written (core/making/frame.js):
    ``data`` is what the kit takes, and ``today`` the day its tests are tried on."""
    kinds = data.get("kinds") or []
    names = {k["name"] for k in kinds} | {k["many"] for k in kinds}
    out: list[tuple[str, str]] = []
    for k in kinds:
        name, many, fields = k["name"], k["many"], k.get("fields") or []
        lower, none_yet = name.lower(), f"No {many.lower()} yet"
        title = next((f for f in fields if f["kind"] == "words"), fields[0] if fields else {"name": "Name", "kind": "words"})
        again = k.get("again") or None

        def label(f: dict[str, Any], title: dict[str, Any] = title) -> str:
            # As the kit labels it in its form: what is needed by its name, the rest "if you like", a box by its name.
            said = f["name"] if f.get("needed") or f is title or f["kind"] == "yes or no" else f"{f['name']} (if you like)"
            return f"{said}, in {f['unit']}" if f["kind"] in {"number", "money"} and f.get("unit") else said

        def puts(called: str, last: str | None = None, pace: int | None = None, fields: list[dict[str, Any]] = fields,
                 title: dict[str, Any] = title, again: dict[str, Any] | None = again) -> list[str]:
            lines = []
            for f in fields:
                kind, points = f["kind"], re.match(r"^(one|many) (.+)$", f["kind"])
                if points and points.group(2) in names:
                    continue
                value: Any
                if f is title:
                    value = called
                elif again and f["name"] == again["field"] and last is not None:
                    value = last
                elif again and f["name"] == again.get("every") and pace is not None:
                    value = pace
                elif kind in {"words", "link"}:
                    value = f"{f['name']} one" if kind == "words" else "https://example.org/"
                elif kind in {"long words", "many words"}:
                    value = "A note" if kind == "long words" else "first, second"
                elif kind in {"number", "money", "stars"}:
                    value = {"number": 3, "money": 4.5, "stars": "4"}[kind]
                elif kind == "date":
                    value = _day(today, 2)
                elif kind == "choice" and f.get("choices"):
                    value = f["choices"][0]
                elif kind == "yes or no":
                    value = True
                else:
                    continue
                lines.append(f"t.type({_js(label(f))}, {_js(value)});")
            return lines

        # Where it keeps more than one kind, each is under a tab of its own.
        tab = f" t.click({_js(many)});" if len(kinds) > 1 else ""
        begin = f"t.s = {{ {_key(many)}: [] }};{tab} t.click({_js(f'Add {lower}')});"
        called, enter = f"{name} A", f"t.enter({_js(label(title))});"
        added = "\n  ".join([begin, *puts(called), enter])

        def test(rule: str, *body: str) -> tuple[str, str]:
            return rule, f"test({_js(rule)}, t => {{\n  " + "\n  ".join(body) + "\n});"

        out.append(test(f"A {lower} can be added with all it keeps, and is then shown", added,
                        f"t.expect(t.sees({_js(called)}), {_js(f'{called} is not shown once added')});",
                        f"t.expect(!t.sees({_js(none_yet)}), \"it still says there are none\");"))
        out.append(test(f"A {lower} can be changed", added,
                        f"t.click(\"Edit\"); t.type({_js(label(title))}, {_js(f'{name} B')}); t.click(\"Save changes\");",
                        f"t.expect(t.sees({_js(f'{name} B')}), \"what it was changed to is not shown\");",
                        f"t.expect(t.unseen({_js(called)}), \"what it was is still shown\");"))
        out.append(test(f"A {lower} can be removed", added, "t.click(\"Remove\");",
                        f"t.expect(t.sees({_js(none_yet)}), \"it is still there once removed\");"))
        out.append(test(f"A {lower} is not added without what it is called", begin, enter,
                        f"t.expect(t.sees({_js(title['name'] + ' is needed.')}), \"nothing says what it is called is needed\");",
                        f"t.expect(t.sees({_js(none_yet)}), \"one was added with nothing it is called by\");"))
        if again:
            pace = 1 if isinstance(again.get("every"), str) else None
            every = round(float(again.get("days_each") or 1)) if pace else int(again.get("every") or 7)
            says = again.get("says") or "Done"
            late = "\n  ".join([begin, *puts(called, _day(today, every + _LATE), pace), enter])
            out.append(test(f"A {lower} is said to be late by when it was last {says.lower()}, and {says.lower()} today it is not", late,
                            f"t.expect(t.sees(\"{_LATE} days late\"), \"it is not said to be {_LATE} days late\");",
                            f"t.click({_js(f'{says} today')});",
                            f"t.expect(t.unseen(\"{_LATE} days late\"), \"it is still late once {says.lower()} today\");"))
        for w in data.get("worked") or []:
            if w.get("of") in {name, many} and w.get("shown", True):
                out.append(test(f"Each {lower} shows its {w['name'].lower()}", added,
                                f"t.expect(t.sees({_js(w['name'])}), {_js(w['name'] + ' is not shown')});",
                                "t.expect(t.unseen(\"NaN\") && t.unseen(\"undefined\"), \"a sum is shown as no number\");"))
    for f in data.get("figures") or []:
        out.append((f"It shows {f['label']}", f"test({_js('It shows ' + f['label'])}, t => {{\n  t.expect(t.sees({_js(f['label'])}), "
                                              f"{_js(f['label'] + ' is not shown')});\n}});"))
    return out
