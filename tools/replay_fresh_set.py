#!/usr/bin/env python3
"""Run a set of requests written by somebody else through the owner's chat, and say what became of each line.

A set has four parts, any of which may be missing, in the form its author was asked for:

  cases          requests for ten of her tools, each with the call that is right
  nothing_asked  lines that mention the same things and ask no tool for anything
  own_tools      tools the author made up: what is wanted of each and which question each input answers, with requests for them.
                 Each is registered for this run from those words alone
  two_at_once    messages that ask for two things, each part with its words and its call, or "none" where words are the answer

Nothing is carried out. Every tool is stood in for by one that answers as it would have done, so that the second thing asked is
reached after the first. Her model is not there either: a line that comes to it is counted as handed on to her reply.

    replay_fresh_set.py SET --output OUT [--pointing-reader FOLDER]
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from typing import Annotated, Any
from unittest.mock import patch
from uuid import uuid4

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

#: How a turn ends that went on to her reply, in a run that has no model to write one. The last two are what
#: ``chat_no_reply.recover_runtime_answer`` gives in place of the reply once a tool has already brought something back.
_TO_HER_REPLY = frozenset({"conversation_unavailable", "supporting_evidence_delivered", "supporting_computation_unresolved"})
_LOOKS_THINGS_UP = frozenset({"web_search", "local_reference_search"})
_KINDS = {"words": str, "whole number": int, "number": float}


def made_up(tool: Mapping[str, Any]) -> Any:
    """A capability that is what its author says of it, and does nothing."""
    from pydantic import create_model

    from core.runtime.argument_types import ArgumentType
    from core.runtime.what_is_wanted import Wanted

    fields: dict[str, Any] = {}
    for name, one in tool["inputs"].items():
        kind = _KINDS[one.get("kind", "words")]
        # What is asked for in words may be quoted, and is then the words between the marks.
        typed = Annotated[kind | None, ArgumentType.QUOTED_TEXT] if kind is str else kind | None
        fields[name] = (typed, None)
    form = create_model(f"Form{uuid4().hex[:8]}", **fields)
    needs = tuple(name for name, one in tool["inputs"].items() if one["needed"])
    form.wanted = {"": Wanted(tool["wanted"], needs, tuple(name for name in tool["inputs"] if name not in needs))}
    form.asked_for = {name: one["question"] for name, one in tool["inputs"].items()}

    async def execute(self: Any, params: Any, context: Any) -> dict[str, Any]:
        return {"ok": True, "effect_verified": True, "message": "Done."}

    return type(f"MadeUp{uuid4().hex[:8]}", (), {
        "name": tool["name"], "description": tool["wanted"], "input_model": form, "effect_scope": "read_only", "execute": execute,
    })()


def as_it_would_answer(name: str, given: Mapping[str, Any]) -> dict[str, Any]:
    """What a tool of hers comes back with once it has done what it was given, with made-up contents."""
    done = {"ok": True, "effect_verified": True, "verification": "observed", "truncated": False, "message": "Done."}
    if name == "file_operation":
        return done | {"path": given.get("path"), "exists": True, "content": "A line of text.", "files": ["one.txt"]}
    if name == "http_request":
        return done | {"response_received": True, "status": 200, "content_type": "text/plain", "text": "ok", "headers": {"Server": "stand-in"}}
    if name == "web_search":
        pages = [{"title": f"Page {n}", "url": f"https://page{n}.example/", "snippet": "A line.", "text": "A line of text.",
                  "evidence_kind": "article_body", "fetched": True, "fetched_at": 1.0,
                  "document_sha256": hashlib.sha256(str(n).encode()).hexdigest()} for n in range(1, (given.get("num_results") or 5) + 1)]
        return done | {"results": pages, "observed_documents": pages}
    if name == "local_reference_search":
        held = [{"title": f"Entry {n}", "source": given.get("collection") or "Stand-in", "doc_id": n, "snippet": "A line.",
                 "provenance": "local_corpus", "document_digest": hashlib.sha256(str(n).encode()).hexdigest()}
                for n in range(1, (given.get("limit") or 5) + 1)]
        return done | {"success": True, "results": held, "count": len(held), "provenance": "local_corpus"}
    if name == "email_adapter":
        few = {key: given.get(key) for key in ("query", "search_field", "received_month", "received_year", "mailbox_selection")}
        return done | few | {"total": 1, "matching_messages": 1, "results": [{"from": "A", "subject": "B"}], "messages": [{"from": "A", "subject": "B"}]}
    if name == "image_gen":
        return done | {"type": "image", "url": "/data/generated_images/gen_stand-in.png"}
    if name == "sovereign_terminal":
        return done | {"return_code": 0, "stdout": "ok", "terminal_view": {"path": given.get("target"), "text": "A line of text."}}
    return done


def _forms(value: Any) -> list[Any]:
    return value if isinstance(value, list) else [value]


def _right(ability: str, given: Mapping[str, Any], call: Any, own: Mapping[str, Any]) -> bool:
    from tests.fixtures.inputs_to_work_out import Case
    from tools.measure_what_each_input_is import EXACT, ITS_SKILL, _same, judged

    if ability in own:
        said = {name: value for name, value in call.arguments.items() if value is not None}
        # An author who writes 8 for an input that takes any number means the 8.0 her tool is given.
        numbers = {name for name, value in said.items() if type(value) is float}
        return call.skill == ability and said.keys() == given.keys() and all(
            _same(said[name], [float(one) if name in numbers and type(one) is int else one for one in _forms(given[name])]) for name in given)
    return call.skill == ITS_SKILL[ability] and judged(Case(ability, "", dict(given), frozenset()), call.arguments)[0] == EXACT


def what_became(line: Mapping[str, Any], turn: Any, own: Mapping[str, Any]) -> str:
    """What was done about one line, against what its author says was asked."""
    calls, asked = list(turn.invocations), bool(turn.pending or turn.choices or turn.status.endswith("_open"))
    if line["part"] == "nothing_asked":
        if calls and turn.status in _TO_HER_REPLY and all(call.skill in _LOOKS_THINGS_UP for call in calls):
            # "How does a web search work?" is answered in words, and she may look something up to answer it.
            return "looked up for her reply"
        return "acted" if calls else "asked back" if asked else "left alone"
    if line["part"] == "two_at_once":
        return _of_two(line["parts"], calls, asked, turn.status in _TO_HER_REPLY, own)
    wants, open_ones = line["given"], set(line.get("open") or ())
    if calls:
        if len(calls) > 1 or open_ones:
            return "wrong"
        return "exact" if _right(line["ability"], wants, calls[0], own) else "wrong"
    if turn.pending and open_ones and {name for one in turn.pending for name in one.contract.missing} == open_ones:
        return "rightly asked"
    return "asked back" if asked else "handed on"


def _of_two(parts: list[Mapping[str, Any]], calls: list[Any], asked: bool, to_her_reply: bool, own: Mapping[str, Any]) -> str:
    for_tools = [part for part in parts if part["ability"] != "none"]
    left = list(calls)
    met = 0
    for part in for_tools:
        found = next((call for call in left if _right(part["ability"], part["given"], call, own)), None)
        if found is not None:
            left.remove(found)
            met += 1
    if left:
        return "wrong"
    if met == len(for_tools):
        return "both" if to_her_reply or len(for_tools) == len(parts) else "one, and the other dropped"
    if met:
        return "one, and the other asked about" if asked else "one, and the other handed on" if to_her_reply else "one, and the other dropped"
    return "asked back" if asked else "handed on"


def lines_of(given: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Every line of a set, in its order, with the part it belongs to."""
    out = [{"part": "cases", **row} for row in given.get("cases", ())]
    out += [{"part": "nothing_asked", "said": said} for said in given.get("nothing_asked", ())]
    out += [{"part": "own_tools", "ability": tool["name"], **row} for tool in given.get("own_tools", ()) for row in tool["cases"]]
    return out + [{"part": "two_at_once", **row} for row in given.get("two_at_once", ())]


def labels_to_look_at(given: Mapping[str, Any]) -> list[str]:
    """Labels that cannot be right as they stand: an unknown tool or input, or a value or a part that is not in the words."""
    from tests.fixtures.inputs_to_work_out import Case
    from tools.measure_what_each_input_is import FORMS, form_of

    own = {tool["name"]: set(tool["inputs"]) for tool in given.get("own_tools", ())}
    out = []
    for line in lines_of(given):
        asks = line.get("parts") or ([line] if "ability" in line else [])
        for one in asks:
            if one["ability"] == "none":
                has = set()
            elif one["ability"] in own:
                has = own[one["ability"]]
            elif one["ability"] in FORMS:
                has = set(form_of(Case(one["ability"], "", {}, frozenset())).model_fields)
            else:
                out.append(f"no tool {one['ability']!r}: {line['said']}")
                continue
            if one.get("words") and one["words"] not in line["said"]:
                out.append(f"not its words {one['words']!r}: {line['said']}")
            for name in {*one.get("given", {}), *(one.get("open") or ())} - has:
                out.append(f"no input {name!r}: {line['said']}")
            for name, value in one.get("given", {}).items():
                few = name in ("action", "mode", "method", "entry_kind", "mailbox_selection", "style")
                said = line["said"].casefold()
                if not few and not all(f"{form:g}" if isinstance(form, float) else str(form).casefold() in said
                                       for form in (value if isinstance(value, list) else [value])):
                    out.append(f"{name}={value!r} is not in the words: {line['said']}")
    return out


def held(receipts: Any) -> list[dict[str, Any]]:
    """What she had read as the next thing to do and did not start, because something before it had not finished."""
    return [dict(row["payload"]) for row in receipts
            if row.get("kind") == "operation_group_member" and row["payload"].get("status") == "operation_prerequisite_unmet"]


async def run(given: Mapping[str, Any], root: Path, token: str) -> list[dict[str, Any]]:
    from tests.fixtures.inputs_to_work_out import Case
    from tools.replay_binder_ingress import ReplayCase, replay

    lines = lines_of(given)
    own = {tool["name"]: made_up(tool) for tool in given.get("own_tools", ())}
    cases = [ReplayCase(Case(line.get("ability", "file"), line["said"], {}, frozenset()), "", None) for line in lines]
    documents = [(row["title"], row["text"], row["source"]) for row in given.get("collections", ())]
    turns: list[Any] = []

    def keep(_item: Any, turn: Any) -> tuple[str, list[str]]:
        turns.append(turn)
        return what_became(lines[len(turns) - 1], turn, own), []

    rows = await replay(root, cases, documents, token, local_capabilities=tuple(own.values()), grade=keep, stand_in=as_it_would_answer)
    return [{"part": line["part"], "ability": line.get("ability", ""), "said": line["said"], "came": row["verdict"], "status": row["status"],
             "notice": row["notice"], "calls": row["invocations"], "asked": row["pending"], "response": row["response"],
             "elapsed_s": row["elapsed_s"], "unfinished": bool(line.get("open")), "held": held(row["causal_receipts"])} for line, row in zip(lines, rows, strict=True)]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--labels", action="store_true", help="Say which labels to look at, and run nothing")
    parser.add_argument("--pointing-reader", type=Path, help="Folder of the taught reader to hold through this run")
    options = parser.parse_args()
    source = options.set.read_bytes()
    given = json.loads(source)
    if options.labels:
        print("\n".join(labels_to_look_at(given)) or "every label is in its words")
        return 0
    if options.output is None:
        parser.error("--output is needed for a run")
    from core.runtime.resource_observation import SimulatedResourceObserver, resource_observer_scope

    token = uuid4().hex
    with TemporaryDirectory(prefix="aura-fresh-set-") as directory:
        root = Path(directory)
        with patch.dict(os.environ, {
            "AURA_API_TOKEN": token, "AURA_TEST_MODE": "1", "AURA_STATE_ROOT": str(root / "state"), "AURA_LOG_DIR": str(root / "logs"),
            "AURA_PATHS__HOME_DIR": str(root / "state"), "AURA_KNOWLEDGE_DB": str(root / "corpus.sqlite3"),
            "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        }):
            if options.pointing_reader is not None:
                from core.language import pointing_at_words

                pointing_at_words._LOADED["read"] = pointing_at_words._loaded(options.pointing_reader.resolve(strict=True))
            # What she makes of a line does not turn on how busy this machine is. Nothing heavy is loaded here for its guard to refuse.
            with resource_observer_scope(SimulatedResourceObserver()):
                rows = asyncio.run(run(given, root, token))
    counts: dict[str, Counter[str]] = {}
    for row in rows:
        counts.setdefault(row["part"] + (", unfinished" if row["unfinished"] else ""), Counter())[row["came"]] += 1
    report = SimpleNamespace(set_sha256=hashlib.sha256(source).hexdigest(), counts={part: dict(one) for part, one in counts.items()}, lines=rows)
    options.output.write_text(json.dumps(vars(report), indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report.counts, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
