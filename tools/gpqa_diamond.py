"""GPQA Diamond as OpenAI's simple-evals asks it and marks it.

The wording, the order of each question's four options, and the rule that reads the letter out of a reply are the published ones.
The order is ``random.Random(0)`` over the 198 rows, once through. The file is OpenAI's public copy. Its authors ask that the
questions are kept off the open web, so nothing here holds one, and the published answers name them by their numbers only.
"""

from __future__ import annotations

import csv
import random
import re
from pathlib import Path
from typing import Any

SHA256 = "41d1213cd7a4998605a26c2798500652572007161b3a92817ba46b35befcd305"
#: Where the file is looked for, under the folder of the benchmarks.
WHERE = "gpqa/gpqa_diamond.csv"
WORDING = """Answer the following multiple choice question. The last line of your response should be of the following format: \
'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before answering.

{question}

A) {A}
B) {B}
C) {C}
D) {D}"""
_ANSWER = re.compile(r"(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?")


def tasks(benchmarks: Path) -> list[dict[str, Any]]:
    """Every question with its request, its key and its field, in the order of the file."""
    longest = csv.field_size_limit(10**9)
    try:
        with (benchmarks / WHERE).open(encoding="utf-8", newline="") as lines:
            rows = list(csv.DictReader(lines))
    finally:
        csv.field_size_limit(longest)
    draw, asked = random.Random(0), []  # noqa: S311 - the published order of the options, and no secret
    for row in rows:
        four = [row["Correct Answer"], *(row[f"Incorrect Answer {number}"] for number in (1, 2, 3))]
        options = [four[at] for at in draw.sample(range(4), 4)]
        asked.append({"id": f"gpqa:{row['Record ID']}", "truth": "ABCD"[options.index(four[0])], "group": row["High-level domain"],
                      "request": WORDING.format(question=row["Question"], **dict(zip("ABCD", options, strict=True)))})
    return asked


def right(reply: str, truth: str) -> dict[str, bool]:
    """The published mark, and beside it one that also reads a letter in bold, as MMLU-Pro and MuSR have."""
    def reads(text: str) -> bool:
        found = _ANSWER.search(text)
        return found is not None and found.group(1).upper() == truth

    return {"right": reads(reply), "right_on_a_second_reading": reads(reply.replace("*", ""))}
