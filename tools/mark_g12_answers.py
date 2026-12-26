#!/usr/bin/env python3
"""Mark the published answers of G12 again, on files anyone can fetch from the benchmarks' own authors.

    mark_g12_answers.py whole_of_aura.jsonl [--ifbench-python PYTHON]

Every question file is checked against the SHA-256 it had when the scores were taken, and one that differs stops the run. Each
answer is then marked by the rules the scores use, and the marks are compared with the published ones. The files are looked for under
``~/.aura/benchmarks``, by the names in ``FILES``. IFBench is marked by its authors' own program, which needs an environment of its
own, and is left out where ``--ifbench-python`` is not given. A plan is marked by carrying it out. The planning puzzles made new for
the run come from ``tools/new_planning_puzzles.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools import gpqa_diamond  # noqa: E402 - the folder above has to be on the path first

#: The question files and their keys, by where the runners look for them.
FILES: dict[str, dict[str, str]] = {
    "math500": {"math500/test.jsonl": "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132"},
    "ifbench": {"ifbench-src/data/IFBench_test.jsonl": "d2ada7da94a38cfe406351614c4e686846ed2da6d1b339db95fa5ead19554a4a"},
    "bbeh": {"g09/bbeh/mini/data.json": "14e77b3d6be68faa008d268abf53b1f8d2420ffdd762504a304dafc3f8d43026"},
    "simpleqa": {"gr/simpleqa/simple_qa_test_set.csv": "feee3f7e7db3617e94e8fcf1977b756ec420ef8568f4e0fcbbe0e92e9d5fc032"},
    "mmlu_pro": {"gr/mmlu-pro/data/test-00000-of-00001.parquet": "0e24a191921c2f453518a537a8b2117bd137e7714d4ef1565e9ba06c1ecb9ad8"},
    "musr": {"gr/musr/murder_mystery.csv": "ce19b6dc0b953f698e79528c72705804bc97e772a4303734808971f63ce233a7",
             "gr/musr/object_placements.csv": "98cd17d2c9ea53664e274365e901c90dfcaa40d17547dfbd369f1cd26fd2a81c",
             "gr/musr/team_allocation.csv": "ddbef3bb61857a7cc3b73db62fac4605679e1b7ff4357d57fdfcf91f7caaa1f8"},
    "blocksworld": {"g09/planbench/src/plan-bench/prompts/blocksworld/task_1_plan_generation.json":
                    "8dd4ce10bf082b580720a91001ae77b4cdc611e79122760fa6673186b28a3e21"},
    "mystery_blocksworld": {"g09/planbench/src/plan-bench/prompts/mystery_blocksworld/task_1_plan_generation.json":
                            "11fc76918332cce89be6211475bc4afd100334f3777f66ca7b2c60c7b34825ed"},
    "gpqa": {gpqa_diamond.WHERE: gpqa_diamond.SHA256},
}


def not_the_same(benchmarks: Path, names: Iterable[str]) -> list[str]:
    """The files of ``names`` that are missing or differ from the ones the scores were taken on."""
    wanted = {path: digest for name in names for path, digest in FILES.get(name, {}).items()}
    return [path for path, digest in sorted(wanted.items())
            if not (benchmarks / path).is_file() or hashlib.sha256((benchmarks / path).read_bytes()).hexdigest() != digest]


def _as_written(text: str) -> str:
    return "".join(text.split())


def marks_for(benchmark: str, reply: str, truth: Any, grade_answer: Any = None) -> dict[str, bool]:
    """``right`` is the headline's mark, and what stands beside it is the stricter or the looser one.

    A strict mark takes the answer the headline's rule reads out of the reply and asks that it is the key itself: spaces aside
    for MATH-500, and capitals and the space after a comma aside for BBEH, whose authors take those away before they compare.
    """
    from tools import run_g12_whole as asked

    if benchmark == "math500":
        said = asked.last_boxed(reply)
        return {"right": bool(asked.grade(grade_answer, said, truth, seconds=30)[0]),
                "right_strict": said is not None and _as_written(said) == _as_written(str(truth))}
    if benchmark == "bbeh":
        from tools.run_g09_organ import _bbeh_answer, grade_bbeh

        return {"right": bool(grade_bbeh(reply, str(truth))[0]),
                "right_strict": _bbeh_answer(reply) == str(truth).strip().lower().replace(", ", ",")}
    if benchmark == "gpqa":
        return gpqa_diamond.right(reply, str(truth))
    return asked.earlier_right(benchmark, reply, truth)


def ifbench_marks(replies: Mapping[str, str], benchmarks: Path, python: Path) -> dict[str, dict[str, bool]]:
    """AllenAI's own two counts, by the id of the question."""
    source = benchmarks / "ifbench-src"
    lines = [json.loads(line) for line in (source / "data/IFBench_test.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    given = {str(line["key"]): line for line in lines if str(line["key"]) in replies}
    if len({line["prompt"] for line in given.values()}) != len(replies):
        raise SystemExit("a reply has no question of its own in IFBench's file")
    marks: dict[str, dict[str, bool]] = {key: {} for key in given}
    with tempfile.TemporaryDirectory() as folder:
        here = Path(folder)
        (here / "requests.jsonl").write_text("".join(json.dumps(line) + "\n" for line in given.values()), encoding="utf-8")
        (here / "replies.jsonl").write_text("".join(json.dumps({"prompt": line["prompt"], "response": replies[key]}) + "\n"
                                                    for key, line in given.items()), encoding="utf-8")
        subprocess.run([str(python), "run_eval.py", f"--input_data={here / 'requests.jsonl'}",
                        f"--input_response_data={here / 'replies.jsonl'}", f"--output_dir={here / 'out'}"],
                       cwd=source, check=True, capture_output=True, timeout=900)
        for count, name in (("loose", "right"), ("strict", "right_strict")):
            told = (here / "out" / f"replies-eval_results_{count}.jsonl").read_text(encoding="utf-8").splitlines()
            by_prompt = {line["prompt"]: bool(line["follow_all_instructions"]) for line in map(json.loads, told)}
            for key, line in given.items():
                marks[key][name] = by_prompt[line["prompt"]]
    return marks


def keys_of(names: Iterable[str]) -> dict[tuple[str, str], Any]:
    """The key of each question of ``names``, by its benchmark and its id."""
    from tools import run_g12_whole as asked

    names = set(names)
    keys = {}
    if names & {"math500", "ifbench", "bbeh"}:
        keys = {(case["benchmark"], case["id"]): case["truth"] for case in asked.every_request()}
    for name in names & set(asked.EARLIER):
        for part in ("test", "development"):
            keys.update({(name, case["id"]): case["truth"] for case in asked.earlier_requests([name], part)})
    if "gpqa" in names:
        keys.update({("gpqa", case["id"]): case["truth"] for case in gpqa_diamond.tasks(asked.BENCHMARKS)})
    return keys


def main() -> int:
    from tools import run_g12_whole as asked

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--ifbench-python", type=Path)
    args = parser.parse_args()
    lines = [json.loads(line) for line in args.answers.read_text(encoding="utf-8").splitlines() if line.strip()]
    lines = [line for line in lines if not line.get("broke")]
    names = {line["benchmark"] for line in lines}
    if others := not_the_same(asked.BENCHMARKS, names):
        raise SystemExit("not the files the scores were taken on: " + ", ".join(others))
    if "math500" in names:
        sys.path.insert(0, str(asked.BENCHMARKS / "math500"))
        from grading.grader import grade_answer
    else:
        grade_answer = None
    keys = keys_of(names)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    differ = []
    ifbench: dict[Any, dict[str, dict[str, bool]]] = {}
    if "ifbench" in names and args.ifbench_python:
        for why in {line.get("question") for line in lines if line["benchmark"] == "ifbench"}:
            some = {line["id"]: line["reply"] for line in lines if line["benchmark"] == "ifbench" and line.get("question") == why}
            ifbench[why] = ifbench_marks(some, asked.BENCHMARKS, args.ifbench_python.expanduser().absolute())
    for line in lines:
        name, why = line["benchmark"], line.get("question")
        if name == "ifbench":
            if not args.ifbench_python:
                continue
            marks = ifbench[why][line["id"]]
        else:
            marks = marks_for(name, line["reply"], keys[name, line["id"]], grade_answer)
        counts[f"{name}, {why}"].update(answers=1, **{key: int(mark) for key, mark in marks.items()})
        differ += [f"{name} {line['id']}: {key}" for key, mark in marks.items() if key in line and line[key] != mark]
    print(json.dumps({"counts": {name: dict(count) for name, count in sorted(counts.items())},
                      "marks_that_differ_from_the_published_ones": differ}, indent=1))
    return 1 if differ else 0


if __name__ == "__main__":
    raise SystemExit(main())
