#!/usr/bin/env python3
"""Teach the reader that points at words (core/language/pointing_at_words.py) from solved requests.

It learns three questions and no tool by name: which part of what was said asks for what a sentence describes, if any does; which
words of a request answer a question; and what a request waits for. Its lessons, in training/pointing_at_words, are

  requests.jsonl  requests with the place of each input marked, and what was chosen where an input is one of a few,
                  for her own tools and for others that nobody has
  nothing.jsonl   lines that ask for nothing: telling, forbidding, wondering, talking
  beside.jsonl    what is said beside a request: something asked of her and not of a tool, after it or before it; or, round it, no
                  more than how things are, which is part of the request
  waits.jsonl     what has to be so, or what time has to come, before a request is done, and what is said the same way and is neither.
                  Each is put to requests of every kind
  frames.jsonl    words to put round a request that leave it asked ("don't forget to ...") or leave nothing asked ("don't ...", "how
                  do people ..."), so that she meets the same words both ways
  (and FILMS)     lines of films, drawn afresh each round: people talking to each other ask nothing of her tools
  others.json     what those other tools say is wanted and which question each of their inputs answers

Her own tools' sentences and questions are read off their forms, so a form that changes is taught as it now stands. None of it was
taken from a set of requests she is scored on.

    teach_her_to_point.py OUT                       teach, and keep the reader in OUT
    teach_her_to_point.py OUT --leave-out speak     with no lesson about a tool, or several, to see whether it reads one it never met
    teach_her_to_point.py --count                   say what the lessons come to, and teach nothing
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import zlib
from collections.abc import Collection, Iterator, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LESSONS = ROOT / "training" / "pointing_at_words"
#: One line of a film and who says it, between marks. One in ten is never taught, so that there are some to be tried on.
FILMS = ROOT / "training" / "raw_data" / "movie_lines.txt"
FILM_LINES_A_ROUND = 1000
#: How many lines are put together in a round from requests that were written singly, so that she meets several things asked at once.
TOGETHER_A_ROUND = 1100
#: How many requests are given something to wait for in a round, or something that only sounds like it.
WAITING_A_ROUND = 600
#: How many requests are put in other words round about in a round, half of them so that nothing is asked.
FRAMED_A_ROUND = 800
#: What goes between two things that are asked in one breath. After a full stop it is a space.
BETWEEN = (" and ", ", and ", ", then ", " and then ", ". ", ". Also, ", "; ", " - oh and ", ", and also ", " plus ", "\n", ". After that, ",
           ", and once you've done that ", ". When that's done, ")
#: How many times a request written for this is met in a round; one of an older set, all made from few sentences, is met once.
TIMES_MET = 2
A_BATCH = 16
#: What it takes to teach, in gigabytes: the reader, how it is to change, what the optimizer keeps, and one batch.
TAUGHT_IN_GB = 9.0


@dataclass(frozen=True)
class Taught:
    """One thing one tool does: what is wanted, the question each input answers, and the sentence for each thing an input may be."""

    tool: str
    sentence: str
    asked_for: Mapping[str, str]
    one_of: Mapping[str, Mapping[Any, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class Lesson:
    """One question about one line, and where the answer is; None where the line does not answer it."""

    question: str
    said: str
    at: tuple[int, int] | None


def her_forms() -> dict[str, type]:
    """The form of each of her tools that says what is wanted of it, without starting her."""
    from core.skills.discovery import build_skill_catalog

    forms = {}
    for one in build_skill_catalog().accepted:
        form = getattr(getattr(import_module(one.module_path), one.class_name), "input_model", None) if _says(one.module_path) else None
        if getattr(form, "wanted", None):
            forms[one.name] = form
    return forms


def _says(module: str) -> bool:
    """Whether a tool's source has such a declaration, read before it is imported: some tools take long to import."""
    return "what_is_wanted" in (ROOT / Path(*module.split("."))).with_suffix(".py").read_text(encoding="utf-8")


def what_is_taught(leave_out: Collection[str] = ()) -> dict[tuple[str, str], Taught]:
    """Everything each tool does, hers from their forms and the others from others.json."""
    from core.runtime.what_is_wanted import one_of_few, wants_of

    taught = {}
    for tool, form in her_forms().items():
        _, wanted, asked = wants_of(form)
        few = one_of_few(form)
        for action, one in wanted.items():
            taught[tool, action] = Taught(tool, one.sentence, {name: asked[name] for name in one.takes if name not in few},
                                          {name: few[name] for name in one.takes if name in few})
    for tool, actions in json.loads((LESSONS / "others.json").read_text(encoding="utf-8")).items():
        taught |= {(tool, action): Taught(tool, one["wanted"], one["asked_for"]) for action, one in actions.items()}
    return {key: one for key, one in taught.items() if one.tool not in leave_out}


def lines_of(name: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (LESSONS / name).read_text(encoding="utf-8").splitlines() if line.strip()]


def lessons(taught: Mapping[tuple[str, str], Taught], requests: list[dict[str, Any]], nothing: list[dict[str, Any]],
            beside: list[dict[str, str]], waits: list[dict[str, Any]], frames: list[dict[str, Any]], films: list[str],
            chance: random.Random) -> list[Lesson]:
    """One round. What a line is not asking for is drawn afresh each time, half of it from what the same tool also does."""
    from core.cognition.reading_a_request import ASKED, WAITS

    out: list[Lesson] = []
    for row in requests:
        key = (row["tool"], row["action"])
        one, said = taught[key], row["said"]
        others = [other for other in taught if other != key]
        near = [other for other in others if other[0] == key[0]]
        times = 1 if row.get("older") else TIMES_MET
        for time_met in range(times):
            out.append(Lesson(ASKED + one.sentence, said, (0, len(said))))
            wrong = chance.sample(others, times) + chance.sample(near, min(times, len(near)))
            out += [Lesson(ASKED + taught[other].sentence, said, None) for other in dict.fromkeys(wrong)]
            if time_met == 0:
                out.append(Lesson(WAITS, said, None))
                out += [Lesson(question, said, tuple(row["given"][name]) if name in row["given"] else None)
                        for name, question in one.asked_for.items()]
                chosen = row.get("chosen", {})
                out += [Lesson(ASKED + sentence, said, (0, len(said)) if chosen.get(name) == value else None)
                        for name, ways in one.one_of.items() for value, sentence in ways.items()]
    for said, places in _put_together(requests, beside, chance):
        there = {(row["tool"], row["action"]): at for row, at in reversed(places)}
        out.append(Lesson(WAITS, said, None))
        out += [Lesson(ASKED + taught[key].sentence, said, at) for key, at in there.items()]
        out += [Lesson(ASKED + taught[other].sentence, said, None) for other in chance.sample(list(taught), 2) if other not in there]
    for row, said, moved, held in _made_to_wait(requests, waits, chance):
        key = (row["tool"], row["action"])
        out += [Lesson(WAITS, said, held), Lesson(ASKED + taught[key].sentence, said, (0, len(said)))]
        out += [Lesson(ASKED + taught[other].sentence, said, None) for other in chance.sample(list(taught), 1) if other != key]
        for name, question in chance.sample(sorted(taught[key].asked_for.items()), min(1, len(taught[key].asked_for))):
            at = row["given"].get(name)
            out.append(Lesson(question, said, (at[0] + moved, at[1] + moved) if at else None))
    for row, said, moved, asks in _put_round(requests, frames, chance):
        key = (row["tool"], row["action"])
        out.append(Lesson(ASKED + taught[key].sentence, said, (0, len(said)) if asks else None))
        # "I'd rather you didn't open it" asks nobody to close it.
        near = [other for other in taught if other[0] == key[0] and other != key]
        out += [Lesson(ASKED + taught[other].sentence, said, None) for other in chance.sample(near, min(1 if asks else 3, len(near)))]
        for name, question in chance.sample(sorted(taught[key].asked_for.items()), min(1, len(taught[key].asked_for))) if asks else ():
            at = row["given"].get(name)
            out.append(Lesson(question, said, (at[0] + moved, at[1] + moved) if at else None))
        out += [Lesson(WAITS, said, None)] if asks else []
    asked_of_her = [row for row in beside if row["where"] != "round"]
    talk = [{"said": said, "older": True} for said in chance.sample(films, min(FILM_LINES_A_ROUND, len(films)))]
    for row in (*nothing, *asked_of_her, *talk):
        about = [(row["tool"], row["action"])] if row.get("tool") else []
        for _ in range(1 if row.get("older") else TIMES_MET):
            wrong = about + chance.sample(list(taught), 2)
            out += [Lesson(ASKED + taught[other].sentence, row["said"], None) for other in dict.fromkeys(wrong)]
    chance.shuffle(out)
    return out


def _put_together(requests: list[dict[str, Any]], beside: list[dict[str, str]], chance: random.Random,
                  ) -> Iterator[tuple[str, list[tuple[dict[str, Any], tuple[int, int]]]]]:
    """Lines that ask for several things, each request in one with the place of the part that asks for it."""
    said_when: dict[str, list[str]] = {"after": [], "before": [], "round": []}
    for row in beside:
        said_when[row["where"]].append(row["said"])
    for _ in range(TOGETHER_A_ROUND):
        rows = chance.sample(requests, chance.choice((1, 1, 2, 2, 2, 3)))
        if len(rows) > 1 and chance.random() < 0.5:
            # "Close this one. Open that one." Two things for one tool are the easiest to take for one.
            near = [row for row in requests if row["tool"] == rows[0]["tool"]]
            rows[1] = chance.choice([row for row in near if row["action"] != rows[0]["action"]] or near)
        parts: list[tuple[dict[str, Any] | None, str]] = [(row, row["said"]) for row in rows]
        if chance.random() < 0.3:
            # How things are goes with the request it is said to, before it or after it.
            row, asks = parts[0]
            parts[0] = row, chance.choice(((said := chance.choice(said_when["round"])) + " " + asks, _ended(asks) + " " + said))
        if len(parts) == 1:
            parts = [*parts, (None, chance.choice(said_when["after"]))] if chance.random() < 0.7 else [
                (None, chance.choice(said_when["before"])), *parts]
        elif chance.random() < 0.25:
            parts.append((None, chance.choice(said_when["after"])))
        line, places = "", []
        for row, asks in parts:
            if line:
                between = chance.choice(BETWEEN)
                if between[0] == "." or line[-1] in "?!":
                    line, asks = _ended(line) + between.lstrip("."), asks[0].upper() + asks[1:]
                else:
                    line = line.rstrip(".")
                    places = [(earlier, (start, min(end, len(line)))) for earlier, (start, end) in places]
                    line, asks = line + between, asks[0].lower() + asks[1:] if asks[1:2].islower() else asks
            if row is not None:
                places.append((row, (len(line), len(line) + len(asks))))
            line += asks
        yield line, places


def _made_to_wait(requests: list[dict[str, Any]], waits: list[dict[str, Any]], chance: random.Random,
                  ) -> Iterator[tuple[dict[str, Any], str, int, tuple[int, int] | None]]:
    """Requests that say what they wait for: the line, how far the request was moved in it, and where that is said; or None there
    where what is said only sounds like it."""
    for row in chance.sample(requests, min(WAITING_A_ROUND, len(requests))) if waits else ():
        one, asks = chance.choice(waits), row["said"]
        # Words that end a request may be part of what it is given: "say supper is ready" and "say supper is ready at six". A name
        # takes in no more of them ("open Safari at six"), and what is said to her ("if you don't mind") is part of nothing.
        open_ended = not one.get("to_her") and any(
            end >= len(asks.rstrip(".?!")) and _takes_in_more(asks[start:end]) for start, end in row["given"].values())
        # "Any new mail tonight?" waits for nothing, and after two sentences it is not plain what is to wait. A thing that has a
        # time of its own ("put lunch in for Friday") is wanted now, whatever time is said.
        before_only = open_ended or asks[-1] == "?" or any(mark + " " in asks for mark in ".?!")
        if "when" in row["given"] or (one["where"] == "after" and before_only):
            continue
        if one["where"] == "before" or before_only or chance.random() < 0.5:
            words = one["said"][0].upper() + one["said"][1:] if chance.random() < 0.7 else one["said"]
            # "Give it an hour, then ..." goes on in its own way.
            between = one["then"] + " " if "then" in one else " " if one["said"].endswith("so") else chance.choice((", ", ", ", " "))
            told = words + between + (asks[0].lower() + asks[1:] if asks[1:2].islower() else asks)
            yield row, told, len(words + between), (0, len(words)) if one["waits"] else None
        else:
            body = asks.rstrip(".?!")
            join = "" if one["said"][0] == "," else " "
            start = len(body + join)
            yield row, body + join + one["said"] + asks[len(body):], 0, (start, start + len(one["said"])) if one["waits"] else None


def _takes_in_more(words: str) -> bool:
    """Whether words said straight after these could be more of the same thing. One word, a name and data are whole as they stand."""
    return " " in words and words[-1].isalnum() and any(word[0].islower() for word in words.split())


def _put_round(requests: list[dict[str, Any]], frames: list[dict[str, Any]], chance: random.Random,
               ) -> Iterator[tuple[dict[str, Any], str, int, bool]]:
    """Requests that begin with their verb, each inside other words: the line, how far the request was moved in it, and whether it
    is still asked."""
    plain = [row for row in requests if row.get("bare")]
    either = [[one for one in frames if one["asks"] is asks] for asks in (True, False)]
    for row in chance.choices(plain, k=FRAMED_A_ROUND) if plain and all(either) else ():
        frame = chance.choice(chance.choice(either))
        before, _, after = frame["said"].partition("{}")
        asks = row["said"].rstrip(".!")
        yield row, before + asks[0].lower() + asks[1:] + after, len(before), frame["asks"]


def _ended(said: str) -> str:
    return said if said[-1] in ".?!" else said + "."


def said_in_films(kept_back: bool = False) -> list[str]:
    """What people say to each other in films, a sentence or two long; or the tenth of it that is never taught."""
    said = []
    for line in FILMS.read_text(encoding="utf-8", errors="replace").splitlines():
        words = " ".join(line.rpartition("+++$+++")[2].split())
        if 3 <= len(words.split()) <= 30 and (zlib.crc32(words.encode()) % 10 == 0) is kept_back:
            said.append(words)
    return said


def _from_films(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``rows`` with the words of each line that is only named by its number in FILMS. They are lines a reader taught earlier took for a
    request to the tool they are given with, each read by somebody since: what people say to each other asks nothing of a tool."""
    if not any("film" in row for row in rows):
        return rows
    lines = FILMS.read_text(encoding="utf-8", errors="replace").splitlines()
    said = {line.partition(" ")[0]: " ".join(line.rpartition("+++$+++")[2].split()) for line in lines}
    return [{"said": said[row["film"]], "tool": row["tool"], "action": row["action"]} if "film" in row else row for row in rows]


def _batches(round_of: list[Lesson], chance: random.Random) -> Iterator[list[Lesson]]:
    # Lines of about one length are read together, or most of a batch is padding.
    ranked = sorted(round_of, key=lambda one: len(one.question) + len(one.said) + chance.random() * 30)
    batches = [ranked[at:at + A_BATCH] for at in range(0, len(ranked) - A_BATCH + 1, A_BATCH)]
    chance.shuffle(batches)
    yield from batches


def _pieces_of(pair: Any, offsets: Any, batch: list[Lesson]) -> tuple[list[int], list[int]]:
    """The first and last piece of each answer. The first piece of all stands for its not being there."""
    starts, ends = [], []
    for row, one in enumerate(batch):
        inside = [] if one.at is None else [
            piece for piece, part in enumerate(pair.sequence_ids(row))
            if part == 1 and offsets[row, piece, 0] < one.at[1] and offsets[row, piece, 1] > one.at[0]]
        starts.append(inside[0] if inside else 0)
        ends.append(inside[-1] if inside else 0)
    return starts, ends


def teach(out: Path, leave_out: Collection[str], rounds: float, threads: int, seed: int) -> None:
    from core.language.pointing_at_words import BEGAN_AS
    from core.runtime.model_lane_control import standalone_model_lane

    # It waits its turn: nothing is put out to make room for it.
    with standalone_model_lane(owner_id="teach_her_to_point", model_path=BEGAN_AS, purpose="training", request_gb=TAUGHT_IN_GB,
                               priority=10, allow_owner_eviction=False):
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(BEGAN_AS, local_files_only=True)
        model = AutoModelForQuestionAnswering.from_pretrained(BEGAN_AS, local_files_only=True)
        _teach(model, tokenizer, out, leave_out, rounds, threads, seed)


def _teach(model: Any, tokenizer: Any, out: Path, leave_out: Collection[str], rounds: float, threads: int, seed: int) -> None:
    import torch

    from core.utils.lengths_on_metal import padding_for

    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    chance = random.Random(seed)
    taught, *said = _material(leave_out)
    films = said_in_films()
    # MEASURED 22 December 2026 on six batches: the graphics chip gives the processor's loss and gradient to four decimals, in a
    # quarter of the time.
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = model.to(torch.float32).to(device).train()
    steps = int(rounds * (len(lessons(taught, *said, films, chance)) // A_BATCH))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.5e-5, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: min(1.0, (step + 1) / 50) * max(0.02, 1 - step / steps))
    began, step, lately = time.monotonic(), 0, 0.0
    while step < steps:
        for batch in _batches(lessons(taught, *said, films, chance), chance):
            if step == steps:
                break
            pair = tokenizer([one.question for one in batch], [one.said for one in batch], return_tensors="pt", padding=True,
                             truncation="only_second", return_offsets_mapping=True, **padding_for(device))
            starts, ends = _pieces_of(pair, pair.pop("offset_mapping"), batch)
            loss = model(**pair.to(device), start_positions=torch.tensor(starts, device=device),
                         end_positions=torch.tensor(ends, device=device)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
            step += 1
            lately = float(loss.detach()) if step == 1 else 0.97 * lately + 0.03 * float(loss.detach())
            if step % 25 == 0:
                print(f"{step} of {steps}, loss {lately:.3f}, {time.monotonic() - began:.0f} s", flush=True)
    model.eval().to("cpu").save_pretrained(out)
    tokenizer.save_pretrained(out)
    print(f"kept {out} after {time.monotonic() - began:.0f} s", flush=True)


def _material(leave_out: Collection[str] = (),
              ) -> tuple[dict[tuple[str, str], Taught], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, str]], list[dict[str, Any]],
                         list[dict[str, Any]]]:
    taught = what_is_taught(leave_out)
    known = {tool for tool, _ in what_is_taught()}
    if strange := set(leave_out) - known:
        raise ValueError(f"there is no such tool to leave out: {', '.join(sorted(strange))}")
    requests, nothing = lines_of("requests.jsonl"), _from_films(lines_of("nothing.jsonl"))
    if strange := {row["tool"] for row in (*requests, *nothing) if row.get("tool")} - known:
        raise ValueError(f"a lesson is about a tool nothing declares: {', '.join(sorted(strange))}")
    return (taught, [row for row in requests if row["tool"] not in leave_out],
            [row for row in nothing if row.get("tool") not in leave_out], lines_of("beside.jsonl"), lines_of("waits.jsonl"),
            lines_of("frames.jsonl"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--leave-out", nargs="*", default=[], help="Tools there are to be no lessons about")
    parser.add_argument("--rounds", type=float, default=1.3)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--count", action="store_true")
    options = parser.parse_args()
    if options.count:
        taught, requests, nothing, *more = _material(options.leave_out)
        films = said_in_films()
        print(f"{len(taught)} things {len({tool for tool, _ in taught})} tools do; {len(requests)} requests; {len(nothing)} lines that ask "
              f"for nothing; {len(lessons(taught, requests, nothing, *more, films, random.Random(options.seed)))} questions a round")
        return 0
    if options.out is None:
        parser.error("say where the reader is to be kept")
    teach(options.out, options.leave_out, options.rounds, options.threads, options.seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
