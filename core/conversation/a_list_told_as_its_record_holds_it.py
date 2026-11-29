"""A numbered list her record holds is told as the record holds it.

Her account of work is her own turn, written from the record of it. Where the record holds a numbered list (the moves
of a game a pair to each number, the steps of a task), a numbered list in her account that tells it otherwise is not
hers to tell otherwise: it is the record's list, retold, and a retelling that differs from it says what did not happen.
LIVE 29 November 2026 her record of a game held "1. d2-d4 d7-d5 2. c2-c4 d5xc4 ...", and her account of it began
"1. e5" and had her promote twice in a game with no promotion in it.

The list is put back as the record has it, and the rest of her account stands. Nothing here knows what a list is of:
an item is the text after its number.
"""
from __future__ import annotations

import re

__all__ = ["held_to_the_lists_it_holds", "numbered_runs"]

#: A number and its item, inline: "12. a b" up to the next number.
_INLINE = re.compile(r"(?<![\w.])(\d+)\.\s+(.+?)(?=\s+\d+\.\s|[.;]?\s*$)", re.S)
#: A line that begins with a number and a dot.
_A_NUMBERED_LINE = re.compile(r"^\s*(\d+)\.\s+(\S.*)$")


def numbered_runs(text: str) -> list[list[tuple[int, str]]]:
    """Each run of numbered items in ``text`` that counts on from 1, by 1: an inline run on one line, or one item a
    line. An item is the text after its number, its spacing made single."""
    runs: list[list[tuple[int, str]]] = []
    for line in str(text or "").splitlines():
        items = [(int(m.group(1)), " ".join(m.group(2).split())) for m in _INLINE.finditer(line)]
        if len(items) >= 2 and [n for n, _ in items] == list(range(items[0][0], items[0][0] + len(items))):
            runs.append(items)
    return runs


def _the_record_s_list(record: str) -> list[tuple[int, str]]:
    runs = [run for run in numbered_runs(record) if run[0][0] == 1]
    return max(runs, key=len) if runs else []


def held_to_the_lists_it_holds(told: str, record: str) -> str:
    """``told`` with each run of numbered lines that retells the record's numbered list otherwise put back as the
    record holds it; ``told`` as it was where the record holds no list, or her account tells it as it is."""
    held = _the_record_s_list(record)
    if not held or not told:
        return told
    by_number = dict(held)
    lines = str(told).splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        match = _A_NUMBERED_LINE.match(lines[index])
        if match is None or int(match.group(1)) not in by_number:
            out.append(lines[index])
            index += 1
            continue
        run_end = index
        while run_end < len(lines):
            line_match = _A_NUMBERED_LINE.match(lines[run_end])
            if line_match is None or int(line_match.group(1)) not in by_number:
                break
            run_end += 1
        run = [_A_NUMBERED_LINE.match(line) for line in lines[index:run_end]]
        told_so = [(int(m.group(1)), " ".join(m.group(2).split())) for m in run if m is not None]
        if len(told_so) >= 2 and any(by_number.get(number) != item for number, item in told_so):
            out.extend(f"{number}. {item}" for number, item in held)
        else:
            out.extend(lines[index:run_end])
        index = run_end
    return "\n".join(out)
