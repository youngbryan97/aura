"""ask.py PART OF FILE : each question of FILE (kind, question, what a right answer holds) through her whole path, with no language model."""
import asyncio
import collections
import os
import re
import runpy
import sys

PART, OF, FILE = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
sys.argv = ["again.py"]
sys.path[:0] = [os.getcwd(), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import again  # noqa: E402 - it is found by the path above

from core.language.english_grammar import prewarm_binding_grammars  # noqa: E402


def judged(said: str, found: list, right: str) -> str:
    if said:
        return "right" if re.search(right, said) else "WRONG"
    if found:
        return "part right" if re.search(right, str(found)) else "part WRONG"
    return "blank"


async def main() -> None:
    questions = runpy.run_path(FILE)["Q"]
    again.lend()
    await asyncio.to_thread(prewarm_binding_grammars)
    counts: collections.Counter = collections.Counter()
    for kind, question, right in questions[PART::OF]:
        try:
            _, reply, found = await asyncio.wait_for(again.one(question), 30)
        except (OSError, RuntimeError, ValueError, TimeoutError) as why:
            print("error", type(why).__name__, "|", kind, flush=True)
            continue
        said = str(reply or "")
        counts[judged(said, found, right)] += 1
        shown = (said or str(found))[:150].replace("\n", " / ")
        print(judged(said, found, right), "|", kind, "|", shown, "|", question[-90:].replace("\n", " / "), flush=True)
    print(dict(counts))


if __name__ == "__main__":
    asyncio.run(main())
