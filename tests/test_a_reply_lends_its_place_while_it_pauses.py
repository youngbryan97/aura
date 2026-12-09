"""While her reply pauses, what she turns to can have her model, and there is never more than one generation.

LIVE 29 November 2026 she turned to her exact counting three times in one reply, the right thing each time. Her reply
held the generation gate all through its pauses, so each ask of her model waited five seconds behind it, was refused
with nothing logged, and was read as her model being away. No test of the pauses had gone through the gate. These do:
the router's own admission, with only what comes after it stood in for.
"""
from __future__ import annotations

import asyncio
import logging
import random
import threading
import time

import pytest

import core.brain.llm_health_router as router_module
import core.brain.llm_health_router_gate_owners as owners

pytestmark = pytest.mark.unit


class _Gate:
    """The gate's semaphore, counting how often it was let go, and more often than it was taken being an error."""

    def __init__(self):
        self.real, self.let_go, self.taken = threading.BoundedSemaphore(1), 0, 0

    def acquire(self, blocking=True, timeout=None):
        got = self.real.acquire(blocking, timeout) if blocking else self.real.acquire(False)
        self.taken += bool(got)
        return got

    def release(self):
        self.real.release()
        self.let_go += 1

    @property
    def free(self) -> bool:
        if not self.real.acquire(False):
            return False
        self.real.release()
        return True


@pytest.fixture
def her(monkeypatch):
    """Her router, its own admission with a gate of its own, and every generation it lets through."""
    gate = _Gate()
    for name, value in (("_GENERATION_GATE", gate), ("_GENERATION_GATE_ACTIVE_LEASES", {}), ("_GENERATION_GATE_LEASE_DEADLINES", {}),
                        ("_GENERATION_GATE_FOREGROUND_LEASES", set()), ("_GENERATION_GATE_FORCED_LEASES", set()),
                        ("_FOREGROUND_GATE_GRACE_S", 0.05)):
        monkeypatch.setattr(router_module, name, value)
    monkeypatch.setattr(owners, "_LOANS", {})
    router = object.__new__(next(one for one in vars(router_module).values()
                                 if isinstance(one, type) and "_generate_with_metadata_gated" in vars(one)))
    router.gate, router.now, router.most, router.ran = gate, 0, 0, []
    monkeypatch.setattr(type(router), "_background_suppression_result", lambda self, **_how: None)
    monkeypatch.setattr(type(router), "_soft_cancel_local_generations", lambda self, **_how: False)

    async def gated(self, prompt, **how):
        does = how.get("does")
        if does is not None:
            return await does()
        with _generating(self):
            self.ran.append(prompt)
            await asyncio.sleep(how.get("takes", 0.01))
        return {"ok": True, "text": f"answered {prompt}"}

    monkeypatch.setattr(type(router), "_generate_with_metadata_gated", gated)
    return router


class _generating:  # noqa: N801 - read as what it is
    def __init__(self, router):
        self.router = router

    def __enter__(self):
        self.router.now += 1
        self.router.most = max(self.router.most, self.router.now)

    def __exit__(self, *_why):
        self.router.now -= 1


def _ask(router, what: str, **how):
    return router.generate_with_metadata(what, None, 30.0, origin="a_test", purpose="a_test", foreground_request=True, **how)


def _reply(router, pause):
    """A reply of hers: it generates, pauses, and generates again, holding its place for all of it."""

    async def does():
        with _generating(router):
            await asyncio.sleep(0.01)
        came = await pause()
        with _generating(router):
            await asyncio.sleep(0.01)
        return {"ok": True, "text": "the reply", "came": came}

    return _ask(router, "the reply", does=does)


def test_without_its_place_lent_what_it_turns_to_is_refused_and_now_says_by_what(her, caplog):
    async def pause():
        return await _ask(her, "a form")

    with caplog.at_level(logging.INFO):
        came = asyncio.run(_reply(her, pause))["came"]
    assert came["text"] == "" and came["endpoint"] == "generation_gate_busy_foreground" and her.ran == []
    assert "a generation was refused: the gate is held by a_test:a_test" in caplog.text
    assert her.gate.free and her.gate.let_go == 1


def test_with_it_lent_what_it_turns_to_has_her_model_and_the_reply_goes_on(her):
    async def pause():
        async with owners.lending_the_gate():
            return [await _ask(her, "a form"), await _ask(her, "another")]

    reply = asyncio.run(_reply(her, pause))
    assert [one["text"] for one in reply["came"]] == ["answered a form", "answered another"] and reply["text"] == "the reply"
    assert her.most == 1 and her.gate.free and (her.gate.taken, her.gate.let_go) == (1, 1) and owners._LOANS == {}


def test_several_asked_for_at_once_are_one_at_a_time(her):
    async def pause():
        async with owners.lending_the_gate():
            return await asyncio.gather(*(_ask(her, f"form {i}") for i in range(6)))

    came = asyncio.run(_reply(her, pause))["came"]
    assert all(one["ok"] for one in came) and len(her.ran) == 6 and her.most == 1 and her.gate.let_go == 1


def test_nobody_else_is_let_in_while_it_is_lent(her):
    async def main():
        lent = asyncio.Event()

        async def pause():
            async with owners.lending_the_gate():
                lent.set()
                return await _ask(her, "a form", takes=0.3)

        reply = asyncio.create_task(_reply(her, pause))
        # Another person's turn, begun apart from the reply, has nothing lent to it.
        await lent.wait()
        return await asyncio.create_task(_ask(her, "somebody else"), context=__import__("contextvars").Context()), await reply

    somebody, reply = asyncio.run(main())
    assert somebody["endpoint"] == "generation_gate_busy_foreground" and reply["came"]["ok"]
    assert her.ran == ["a form"] and her.most == 1 and her.gate.free


def _behind(router, what: str, **how):
    return router.generate_with_metadata(what, None, 30.0, origin="a_test", purpose="a_test", is_background=True, **how)


def test_background_work_does_not_borrow_a_persons_reply(her):
    async def pause():
        async with owners.lending_the_gate():
            return await _behind(her, "behind it")

    came = asyncio.run(_reply(her, pause))["came"]
    assert not came["ok"] and her.ran == [] and her.gate.let_go == 1


def test_work_of_her_own_lends_its_place_to_what_it_turns_to(her, monkeypatch):
    monkeypatch.setattr(router_module, "a_live_turn_is_under_way", lambda: False)

    async def does():
        async with owners.lending_the_gate():
            return await _behind(her, "a form")

    assert asyncio.run(_behind(her, "her own work", does=does))["text"] == "answered a form"
    assert her.most == 1 and her.gate.free and (her.gate.taken, her.gate.let_go) == (1, 1)


def test_what_was_begun_in_the_pause_has_nothing_lent_to_it_after(her):
    async def main():
        left = []

        async def later(go):
            await go.wait()
            return await _ask(her, "after the pause")

        async def pause():
            go = asyncio.Event()
            async with owners.lending_the_gate():
                left.append(asyncio.create_task(later(go)))
            go.set()
            return await left[0]

        return (await _reply(her, pause))["came"]

    came = asyncio.run(main())
    assert came["endpoint"] == "generation_gate_busy_foreground" and her.ran == [] and her.gate.free


def test_the_reply_goes_on_only_once_what_it_was_lent_to_has_ended(her):
    async def pause():
        async with owners.lending_the_gate():
            left = asyncio.create_task(_ask(her, "a slow form", takes=0.2))
            await asyncio.sleep(0.05)
        return left.done()

    assert asyncio.run(_reply(her, pause))["came"] is True and her.most == 1


def test_where_the_reply_is_cancelled_its_place_is_let_go_only_when_what_borrowed_it_ends(her):
    """Let go at once, another generation could begin beside the one still going."""

    async def main():
        left = []

        async def pause():
            async with owners.lending_the_gate():
                left.append(asyncio.create_task(_ask(her, "a slow form", takes=0.3)))
                await asyncio.sleep(30.0)

        reply = asyncio.create_task(_reply(her, pause))
        await asyncio.sleep(0.08)
        reply.cancel()
        await asyncio.sleep(0.02)
        reply.cancel()  # and again, as it waits for what borrowed it
        with pytest.raises(asyncio.CancelledError):
            await reply
        held = (her.gate.free, her.gate.let_go, her.now)
        assert (await left[0])["ok"]
        return held

    assert asyncio.run(main()) == (False, 0, 1), "still held, and still generating"
    assert her.gate.free and her.gate.let_go == 1 and owners._LOANS == {} and router_module._GENERATION_GATE_ACTIVE_LEASES == {}


@pytest.mark.parametrize("then", ["the reply ends first", "what borrowed it ends first"])
def test_forced_open_by_the_watchdog_it_is_never_let_go_twice(her, then):
    async def main():
        async def pause():
            async with owners.lending_the_gate():
                left = asyncio.create_task(_ask(her, "a form", takes=0.1))
                await asyncio.sleep(0.03)
                assert router_module.force_release_generation_gate("a test")
                if then == "what borrowed it ends first":
                    await left

        await _reply(her, pause)

    asyncio.run(main())
    assert her.gate.let_go == 1 and her.gate.free and router_module._GENERATION_GATE_FORCED_LEASES == set() and owners._LOANS == {}


def test_once_it_is_forced_open_nothing_more_borrows_it_beside_whoever_has_it_now(her):
    import contextvars

    async def main():
        async def pause():
            async with owners.lending_the_gate():
                assert router_module.force_release_generation_gate("a test")
                somebody = asyncio.create_task(_ask(her, "somebody else", takes=0.3), context=contextvars.Context())
                await asyncio.sleep(0.05)
                came = await _ask(her, "a form")
                return came, await somebody

        return (await _reply(her, pause))["came"]

    form, somebody = asyncio.run(main())
    assert somebody["ok"] and form["endpoint"] == "generation_gate_busy_foreground"
    assert her.ran == ["somebody else"] and her.most == 1


def test_one_too_late_to_borrow_it_does_not_hold_up_the_reply(her, monkeypatch):
    monkeypatch.setattr(router_module, "_FOREGROUND_GATE_GRACE_S", 1.5)
    took = []

    async def pause():
        left = []
        async with owners.lending_the_gate():
            left = [asyncio.create_task(_ask(her, "first", takes=0.1)), asyncio.create_task(_ask(her, "too late"))]
            await asyncio.sleep(0.03)
            began = time.monotonic()
        took.append(time.monotonic() - began)
        return (await left[1])["endpoint"]

    # What is too late waits its turn at the gate, as anything does, while the reply goes on.
    assert asyncio.run(_reply(her, pause))["came"] == "generation_gate_busy_foreground"
    assert took[0] < 0.8 and her.ran == ["first"] and her.most == 1


def test_one_that_is_not_lent_it_holds_nothing_of_the_loan_while_it_waits(her):
    async def pause():
        async with owners.lending_the_gate():
            loan = owners._LENT.get()
            loan.open = False
            async with owners.borrowing_the_gate() as lent:
                return lent, loan.one_at_a_time.locked()

    assert asyncio.run(_reply(her, pause))["came"] == (None, False)


def test_a_borrower_leaves_on_its_own_deadline_while_the_holder_is_still_running(her):
    async def pause():
        started, release = asyncio.Event(), asyncio.Event()

        async def first():
            with _generating(her):
                started.set()
                await release.wait()
            return {"ok": True}

        async with owners.lending_the_gate():
            task = asyncio.create_task(_ask(her, "first", does=first))
            try:
                await asyncio.wait_for(started.wait(), timeout=1.0)
                second = await asyncio.wait_for(her.generate_with_metadata(
                    "second", None, 0.03, origin="a_test", purpose="a_test", foreground_request=True,
                ), timeout=1.0)
                assert second["reason"] == "borrowed_gate_wait_timeout" and second["retryable"] is True
                assert not task.done() and her.now == 1
            finally:
                release.set()
                await task
            return await _ask(her, "third")

    assert asyncio.run(_reply(her, pause))["came"]["ok"]
    assert her.ran == ["third"] and her.most == 1 and her.gate.free and not owners._LOANS


def test_what_borrows_it_lends_nothing_on_and_does_not_wait_for_itself(her):
    async def pause():
        async def borrows():
            async with owners.lending_the_gate():
                return await _ask(her, "asked for by what borrowed it")

        async with owners.lending_the_gate():
            return await asyncio.wait_for(_ask(her, "it", does=borrows), timeout=5.0)

    came = asyncio.run(_reply(her, pause))["came"]
    assert came["endpoint"] == "generation_gate_busy_foreground" and her.gate.let_go == 1


def test_on_another_event_loop_nothing_is_borrowed(her):
    async def pause():
        async with owners.lending_the_gate():
            return await asyncio.to_thread(lambda: asyncio.run(_ask(her, "on a loop of its own")))

    came = asyncio.run(_reply(her, pause))["came"]
    assert came["endpoint"] == "generation_gate_busy_foreground" and her.ran == [] and her.gate.free


def test_where_it_holds_no_place_nothing_is_lent_and_the_gate_is_as_it_was(her):
    async def main():
        async with owners.lending_the_gate():
            assert owners._LOANS == {}
            return await _ask(her, "as ever")

    assert asyncio.run(main())["ok"] and (her.gate.taken, her.gate.let_go) == (1, 1) and her.gate.free


@pytest.mark.parametrize("seed", range(12))
def test_whatever_is_asked_cancelled_and_forced_there_is_one_generation_and_it_is_let_go_once(her, seed):
    pick, forced = random.Random(seed), []

    async def pause():
        async with owners.lending_the_gate():
            asked = [asyncio.create_task(_ask(her, f"{i}", takes=pick.uniform(0.0, 0.02))) for i in range(pick.randrange(4))]
            await asyncio.sleep(pick.uniform(0.0, 0.03))
            for one in asked:
                if pick.random() < 0.4:
                    one.cancel()
            if pick.random() < 0.5:
                await asyncio.gather(*asked, return_exceptions=True)

    async def main():
        for _ in range(12):
            replies = [asyncio.create_task(_reply(her, pause)) for _ in range(pick.randrange(1, 4))]
            await asyncio.sleep(pick.uniform(0.0, 0.05))
            for reply in replies:
                if pick.random() < 0.4:
                    reply.cancel()
            await asyncio.gather(*replies, return_exceptions=True)
            await asyncio.gather(*(one for one in asyncio.all_tasks() if one is not asyncio.current_task()), return_exceptions=True)
            assert her.now == 0 and her.gate.free and her.gate.let_go == her.gate.taken
            assert owners._LOANS == {} and router_module._GENERATION_GATE_ACTIVE_LEASES == {} and not forced

    asyncio.run(asyncio.wait_for(main(), timeout=60.0))
    assert her.most == 1 and her.gate.taken > 0


def test_the_pause_between_her_steps_lends_it(her, monkeypatch):
    """The pause itself, as her tool loop makes it, with the part of her she turns to asking her model."""
    from core.brain.llm import pausing_between_steps as pausing

    class Course:
        async def after(self, step, done, brought_back, *, has_s):
            came = await _ask(her, "the engine's form")
            return ("counting", {"ok": True, "summary": came["text"]})

    async def pause():
        return await pausing.what_came_between(Course(), "a step", True, "it", write_by=time.monotonic() + 100.0,
                                               longest_pass_s=10.0, serialize=lambda _name, what: str(what))

    aside = asyncio.run(_reply(her, pause))["came"]
    assert aside is not None and "answered the engine's form" in aside.call["result"]
    assert her.ran == ["the engine's form"] and her.most == 1 and her.gate.free
