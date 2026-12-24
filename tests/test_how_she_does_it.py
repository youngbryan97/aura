"""What she says of how she does something is from what does it, and her language model gets no credit for what it has no part in."""
from __future__ import annotations

import ast
import asyncio
from pathlib import Path

import numpy as np
import pytest

from core.self import how_she_does_it as how
from core.understanding import fitted_on_her_model
from core.understanding.what_of_hers import NONE, WhatOfHers

ROOT = Path(__file__).resolve().parents[1]
#: The ways into a language model.
HER_MODEL = ("core.brain.llm", "core.brain.inference_gate", "core.brain.llm_health_router", "core.brain.her_unprompted_turn", "core.rebuilding.her_model",
             "core.understanding.her_model_between_turns", "core.local_chat_brain")


@pytest.mark.parametrize("way", how.WAYS, ids=lambda way: way.key)
def test_what_decides_is_there_and_her_language_model_has_the_part_it_is_said_to(way):
    for module in way.by:
        path = ROOT / module
        assert path.is_file(), f"{module} is not there"
        if way.language_model != how.NO_PART:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            assert not any(name == model or name.startswith(model + ".") for name in names for model in HER_MODEL), f"{module} reaches a language model"
    assert (way.language_model == how.NO_PART) == (not way.its_part)


@pytest.fixture
def about(monkeypatch):
    monkeypatch.setattr(how, "credits_her_model", lambda sentence: "pattern-match" in sentence)
    monkeypatch.setattr(how, "WAYS", tuple(how.Way(**{**way.__dict__, "on_record": (lambda: "3 of them")}) for way in how.WAYS))
    yield how.hold_ways
    how.hold_ways(None)


REPLY = "I was in over my head. I pattern-match from training data, and it shows its limits fast. What pulled you to ask?"


def test_a_sentence_that_credits_her_model_is_refuted_by_how_it_is_done(about):
    """LIVE 24 November 2026, after eight games she chose every move of by search."""
    assert how.wrong_about_how(REPLY) == [], "a turn that was not read to be about it is left alone"
    about(["play"])
    wrong = how.wrong_about_how(REPLY)
    assert [w.sentence for w in wrong] == ["I pattern-match from training data, and it shows its limits fast."]
    assert "takes no part in it and is not asked" in wrong[0].said() and "3 of them" in wrong[0].said()
    about(["make"])
    assert how.wrong_about_how(REPLY) == [], "her language model has a part in making a program"


def test_it_is_taken_out_where_her_reply_is_held_against_her_record(about, monkeypatch):
    from core.epistemics.what_her_record_refutes import sentences_her_record_refutes

    about(["play"])
    assert [c.sentence for c in sentences_her_record_refutes(REPLY, "I liked watching")] == ["I pattern-match from training data, and it shows its limits fast."]


def test_a_turn_about_it_is_given_how_it_is_done(about):
    from core.brain.what_she_brings_to_a_turn import grounding_she_brings

    assert not any("HOW IT IS DONE" in block for block in grounding_she_brings({}, "good morning"))
    about(["play"])
    block = next(block for block in grounding_she_brings({}, "I liked watching you") if "HOW IT IS DONE" in block)
    assert "searching ahead in the rules she has learned" in block and "On record: 3 of them." in block


def test_what_a_turn_is_about_is_read_by_her_models_states_once(tmp_path, monkeypatch):
    """The same states are read for what a turn asks and for what it is about."""
    asked: list[list[str]] = []
    kinds = {key: i for i, key in enumerate(dict.fromkeys([NONE, *(key or NONE for key, _, _ in how.examples())]))}
    where = {}

    class Client:
        model_path = str(tmp_path / "model")

        async def states_at_turn(self, texts, in_a_turn=False):
            asked.append(list(texts))
            rng, out = np.random.default_rng(3), []
            for text in texts:
                row = rng.normal(0, 0.05, (2, len(kinds) + 5))
                row[:, where.get(text, 0)] += 3.0
                out.append(row.astype(np.float32))
            return out

    reads = WhatOfHers(root=tmp_path)
    for kind, text in reads.examples():
        where[text] = kinds[kind]

    async def saved(self, model, states):
        return None

    monkeypatch.setattr(fitted_on_her_model.FittedOnHerModel, "_save", saved)
    from core.understanding.examples import transcript

    where[transcript("you got mated in twelve")] = kinds["play"]

    async def go():
        client = Client()
        assert await reads.learn(client)
        before = len(asked)
        said = "you got mated in twelve"
        from core.runtime.evidence_ancestry import MODEL_ROOT, observe_evidence

        with fitted_on_her_model.share_transcript_observations():
            with observe_evidence() as sampled:
                first = await reads.read(said, client=client)
                assert sampled.snapshot() == {MODEL_ROOT}
            with observe_evidence() as reused:
                again = await reads.read(said, client=client, observed_only=True)
                assert reused.snapshot() == {MODEL_ROOT}
            assert await reads.read(said, client=Client(), observed_only=True) is None
        assert await reads.read(said, client=client, observed_only=True) is None
        assert await reads.read(said, client=client) == first
        return first, again, len(asked) - before

    first, again, passes = asyncio.run(go())
    assert first == again == ["play"] and passes == 2


def test_what_she_can_do_is_fitted_apart_and_leaves_the_rest_as_it_was():
    """Whether a turn asks if she is able to is a second question of it. Fitted in with the first, it took from what was told there."""
    kinds = [key or NONE for key, _, _ in how.examples()]
    where = {key: i for i, key in enumerate(dict.fromkeys(kinds))}
    rng = np.random.default_rng(5)

    def state(kind):
        row = rng.normal(0, 0.3, (2, len(where) + 5))
        row[:, where[kind]] += 3.0
        return row

    states = np.stack([state(kind) for kind in kinds])
    older = [i for i, kind in enumerate(kinds) if not kind.startswith(how.CAN)]
    both = WhatOfHers().fit_over(states, kinds)
    alone = fitted_on_her_model.fit(states[older], [kinds[i] for i in older], kind_of_nothing=NONE)
    for probe in ("play", how.CAN + "web_search", how.CAN, NONE):
        said = both.probabilities(state(probe))
        assert {how.CAN + "web_search", "play", NONE} <= set(said) and how.CAN not in said
        assert (said[how.CAN + "web_search"] > 0.5) is (probe == how.CAN + "web_search")
        seen = state(probe)
        first = alone.probabilities(seen)
        assert {key: both.probabilities(seen)[key] for key in first} == first


def test_the_reading_is_taken_with_the_turn():
    import inspect

    from interface.routes import chat_what_is_asked

    source = inspect.getsource(chat_what_is_asked.read_what_this_turn_asks)
    assert "get_what_of_hers().read(" in source and "hold_ways(None)" in source


def test_a_turn_about_how_she_is_is_one_of_the_kinds_and_is_no_way_of_hers():
    kinds = {key for key, _said, _before in how.examples()}
    assert how.HER_STATE in kinds and how.HER_STATE not in {way.key for way in how.WAYS}
    assert how.about_her_state() is None
    try:
        how.hold_ways([how.HER_STATE])
        assert how.about_her_state() is True and how.ways_about() == [] and how.how_she_does_it_block() == ""
        how.hold_ways([])
        assert how.about_her_state() is False
    finally:
        how.hold_ways(None)


def test_the_same_words_are_about_her_or_not_by_what_came_before_them():
    by_said: dict[str, set[str]] = {}
    for key, said, _before in how.examples():
        by_said.setdefault(said, set()).add(key)
    assert by_said["and you?"] == {how.HER_STATE, ""}


@pytest.mark.asyncio
@pytest.mark.parametrize("unavailable", [TimeoutError, RuntimeError])
async def test_optional_self_context_leaves_the_completed_request_reading_intact(monkeypatch, unavailable):
    from core.runtime.what_this_turn_asks import Asked, in_request_reading, this_turn, was_not_read
    from core.understanding import what_is_asked, what_of_hers
    from interface.routes import chat_reply_as_it_forms, chat_what_is_asked, her_own_time

    said = "Tell me how the program is coming along."
    expected = Asked(said, "status", "act")
    client = object()

    class RequestReader:
        def ready(self, chosen):
            return chosen is client

        async def read(self, words, history, *, client):
            return expected

    class OptionalReader:
        async def read(self, words, history, *, client, observed_only):
            assert observed_only
            raise unavailable("self-context absent")

    async def history(*args):
        return []

    monkeypatch.setattr(chat_what_is_asked, "her_client", lambda: client)
    monkeypatch.setattr(chat_what_is_asked, "_beside", history)
    monkeypatch.setattr(her_own_time, "somebody_spoke", lambda: None)
    monkeypatch.setattr(what_is_asked, "get_what_is_asked", RequestReader)
    monkeypatch.setattr(what_of_hers, "get_what_of_hers", OptionalReader)
    monkeypatch.setattr(chat_reply_as_it_forms, "tell_the_window", lambda **kwargs: None)
    monkeypatch.setattr(chat_what_is_asked, "record_degradation", lambda *args, **kwargs: None)

    with in_request_reading():
        result = await chat_what_is_asked.read_what_this_turn_asks(said, session_id="session")
        assert result == expected == this_turn()
        assert not was_not_read(said)
        assert how.about_her_state() is None


def test_work_reading_needs_the_exact_admitted_request_to_own_reply_coverage():
    from dataclasses import replace

    from core.runtime.what_this_turn_asks import Asked, hold, in_request_reading, is_done_and_not_said

    said = "Make me an inventory app."
    proposed = Asked(said, "program", "act")
    with in_request_reading():
        hold(proposed)
        assert not is_done_and_not_said(said)
        hold(replace(proposed, request_id="owned-work"))
        assert is_done_and_not_said(said)
        assert not is_done_and_not_said(said + " Tell me the answer to a different question.")
        assert not is_done_and_not_said("inventory app")
