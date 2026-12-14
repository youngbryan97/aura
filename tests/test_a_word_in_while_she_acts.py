"""What somebody says to work of hers reaches what is acting for it at its next step, and it can be held, let go on and
stopped there (core/runtime/a_word_in.py). Nothing here touches a real screen or page."""
import asyncio
import time

import pytest

from core.runtime import a_word_in as word_in
from core.runtime import still_getting_somewhere
from core.runtime.a_word_in import AWord, a_word_in
from core.skills.fluid_executor import STOPPED_BY_THEM, WAITING, FluidExecutor
from core.understanding.workbench import Work, working_on


def _work() -> Work:
    return Work("w", "post the notice")


def test_what_is_said_is_heard_once_at_the_next_step():
    async def go():
        with working_on(work := _work()):
            assert await a_word_in() == AWord()
            work.say("use  the\nblue one")
            work.say("   ")
            first, then = await a_word_in(), await a_word_in()
        return first, then, await a_word_in()

    first, then, after = asyncio.run(go())
    assert first == AWord(("use the blue one",)) and then == after == AWord()
    assert first.with_it("Post the notice") == "Post the notice\nThey have said since: use the blue one"
    assert AWord().with_it("Post the notice") == "Post the notice"


def test_what_cannot_use_words_leaves_them():
    async def go():
        with working_on(work := _work()):
            work.say("use the blue one")
            return await a_word_in(hears=False), await a_word_in()

    assert asyncio.run(go()) == (AWord(), AWord(("use the blue one",)))


def test_what_acts_for_nothing_goes_on():
    assert asyncio.run(a_word_in()) == AWord()


def test_held_it_waits_and_says_that_it_is_held(monkeypatch):
    monkeypatch.setattr(word_in, "SAYS_IT_IS_HELD_S", 0.02)
    moves = []
    monkeypatch.setattr(word_in, "it_got_somewhere", moves.append)

    async def go():
        with working_on(work := _work()):
            work.hold()
            waiting = asyncio.create_task(a_word_in())
            await asyncio.sleep(0.15)
            assert not waiting.done() and len(moves) >= 2
            work.say("now the blue one")
            work.go_on()
            return await asyncio.wait_for(waiting, 2)

    assert asyncio.run(go()) == AWord(("now the blue one",))


@pytest.mark.parametrize("held", [True, False])
def test_stopped_it_is_told_so_at_once_and_what_was_said_is_left(held):
    async def go():
        with working_on(work := _work()):
            if held:
                work.hold()
            waiting = asyncio.create_task(a_word_in())
            await asyncio.sleep(0.02)
            work.say("that's enough")
            work.stop()
            came = await asyncio.wait_for(waiting, 2) if held else await a_word_in()
            return came, work.heard()

    came, left = asyncio.run(go())
    assert came.stopped and came.said == () and left == ["that's enough"]


def test_one_that_is_let_go_of_leaves_nothing_waiting():
    async def go():
        with working_on(work := _work()):
            work.hold()
            waiting = asyncio.create_task(a_word_in())
            await asyncio.sleep(0.02)
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            await asyncio.sleep(0)
            return [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]

    assert asyncio.run(go()) == []


def _pursuing(work: Work, looks: list, *, max_seconds: float = 30.0, each=lambda n: None):
    async def observe():
        looks.append(time.monotonic())
        each(len(looks))
        return len(looks)

    async def decide(_seen):
        return WAITING

    async def go():
        with working_on(work):
            return await FluidExecutor().pursue("post the notice", observe=observe, decide=decide,
                                                is_satisfied=lambda seen: seen >= 4, max_cycles=20, max_seconds=max_seconds)

    return asyncio.run(go())


def test_the_loop_her_screen_work_runs_on_stops_when_it_is_told_to():
    work, looks = _work(), []
    receipt = _pursuing(work, looks, each=lambda n: work.stop() if n == 2 else None)
    assert receipt.outcome == STOPPED_BY_THEM and not receipt.completed and len(looks) == 2


def test_the_loop_waits_while_it_is_held_and_the_wait_is_no_time_it_took(monkeypatch):
    work, looks = _work(), []

    def each(n):
        if n == 2:
            work.hold()
            asyncio.get_running_loop().call_later(0.6, work.go_on)

    receipt = _pursuing(work, looks, max_seconds=0.5, each=each)
    assert receipt.completed and len(looks) == 4 and looks[2] - looks[1] > 0.5


def test_the_loop_leaves_what_was_said_for_what_comes_after_it():
    work, looks = _work(), []
    _pursuing(work, looks, each=lambda n: work.say("and the blue one") if n == 1 else None)
    assert work.heard() == ["and the blue one"]


def test_steps_written_beforehand_stop_where_they_are_told_to(monkeypatch):
    from core.skills.fluid_executor import Step

    work, taken = _work(), []
    executor = FluidExecutor()

    async def run_step(step, **_how):
        taken.append(step.name)
        work.stop()
        return type("Result", (), {"ok": True, "verified": True})()

    monkeypatch.setattr(executor, "run_step", run_step)

    async def act():
        return True

    async def go():
        with working_on(work):
            return await executor.run("post the notice", [Step(name=name, action=act) for name in ("open it", "post it")])

    receipt = asyncio.run(go())
    assert taken == ["open it"] and receipt.outcome == STOPPED_BY_THEM and not receipt.completed


def test_what_she_is_told_between_steps_is_a_part_of_the_steps_after_it(tmp_path, monkeypatch):
    from core.understanding.carriers import turning_to_herself as hers
    from core.understanding.requests_of_her import RequestsOfHer, Step
    from core.understanding.workbench import PutDown

    ledger, work, seen = RequestsOfHer(tmp_path / "r.json"), _work(), []
    request = ledger.asked("Do it.", effect="sent", conversation="c")
    request.steps = [Step("Open the board"), Step("Post the notice", [0])]
    monkeypatch.setattr(hers, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(hers, "get_acts_held", lambda: type("Held", (), {"for_request": lambda _self, _id: None})())

    async def take(one, step):
        seen.append((step.do, list(one.added)))
        step.stands, step.says, step.way = hers.DONE, "done", "a way"
        if step.do == "Open the board":
            work.say("from all of us")

    monkeypatch.setattr(hers, "_take", take)

    async def go():
        with working_on(work):
            return await hers.do_what_she_said(request, lambda _words: None)

    came = asyncio.run(go())
    assert seen == [("Open the board", []), ("Post the notice", ["from all of us"])] and all(part.stands == "met" for part in came.parts)
    assert "from all of us" in hers._of(request, request.steps[1])

    again = ledger.asked("Do it.", effect="sent", conversation="c")
    again.steps = [Step("Open the board"), Step("Post the notice", [0])]
    work.stop()

    async def stopped():
        with working_on(work):
            await hers.do_what_she_said(again, lambda _words: None)

    with pytest.raises(PutDown):
        asyncio.run(stopped())
    assert len(seen) == 2 and again.steps[0].stands == hers.OPEN


def test_work_on_a_page_takes_a_word_in_each_round_and_goes_on_with_it():
    import ast
    import inspect

    from core.skills.sovereign_browser import SovereignBrowserSkill

    body = ast.parse("if True:\n" + inspect.getsource(SovereignBrowserSkill._handle_pursue)).body[0].body[0]
    loop = next(node for node in ast.walk(body) if isinstance(node, ast.For) and "max_steps" in ast.unparse(node.iter))
    first, stops, with_it = loop.body[:3]
    assert ast.unparse(first) == "word = await a_word_in()"
    assert isinstance(stops, ast.If) and ast.unparse(stops.test) == "word.stopped" and isinstance(stops.body[-1], ast.Break)
    assert ast.unparse(with_it) == "goal = word.with_it(goal)"


def test_that_it_is_held_reaches_the_clock_that_ends_what_is_stuck(monkeypatch):
    monkeypatch.setattr(word_in, "SAYS_IT_IS_HELD_S", 0.02)

    async def go():
        with still_getting_somewhere.a_place_to_report_it() as place:
            before = place.last
            with working_on(work := _work()):
                work.hold()
                waiting = asyncio.create_task(a_word_in())
                await asyncio.sleep(0.1)
                work.go_on()
                await waiting
            return before, place.last

    before, after = asyncio.run(go())
    assert before != after


def test_it_is_held_and_let_go_on_from_another_loop_than_the_one_it_acts_on():
    """The window holds it on one loop, and what acts for it can be on another. LIVE 29 November 2026 every lane of her
    model was refused for 22 minutes by a wait on one loop that was let go from another."""
    import threading

    work, came, acting = _work(), [], threading.Event()
    work.hold()

    def on_a_loop_of_its_own():
        async def go():
            with working_on(work):
                acting.set()
                came.append(await asyncio.wait_for(a_word_in(), 5))

        asyncio.run(go())

    async def window():
        # Waited for here first, as the work's own carrier waits for it between steps.
        carrier = asyncio.create_task(work.until_let_go())
        await asyncio.sleep(0.05)
        thread = threading.Thread(target=on_a_loop_of_its_own, daemon=True)
        thread.start()
        await asyncio.to_thread(acting.wait, 5)
        await asyncio.sleep(0.2)
        assert not came
        work.go_on()
        await asyncio.wait_for(carrier, 2)
        await asyncio.to_thread(thread.join, 5)

    asyncio.run(window())
    assert came == [AWord()]
