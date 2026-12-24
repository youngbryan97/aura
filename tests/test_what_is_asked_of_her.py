"""What a turn asks for is read from states, decided by cost, held for every door, and carried out until a check says so."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import re
import time

import numpy as np
import pytest

from core.brain.llm import her_states_at_a_turn as states
from core.runtime import what_this_turn_asks as held
from core.runtime.what_this_turn_asks import Asked, asked_by, hold, in_request_reading, licensed, this_turn
from core.understanding import carrying_out, fitted_on_her_model, what_is_asked
from core.understanding.effects import BY_NAME, EFFECTS
from core.understanding.examples import Turn, attached, examples, transcript
from core.understanding.fitted_on_her_model import FittedOnHerModel, fit
from core.understanding.requests_of_her import (
    ASKED,
    CUT_SHORT,
    MET,
    PARTLY,
    SET_ASIDE,
    UNMET,
    WORKING,
    Part,
    Request,
    RequestsOfHer,
)
from core.understanding.taking_up import left_since, settle
from core.understanding.what_is_asked import WhatIsAsked, decide
from core.understanding.what_she_says_she_does import (
    reply_transcript,
    she_says,
    she_undertakes,
)


@pytest.fixture(autouse=True)
def _nothing_held():
    held.clear()
    yield
    held.clear()


def _read(said: str, effect: str, decision: str = "act", **p: float) -> Asked:
    return Asked(said=said, effect=effect, decision=decision, sure=0.9, asking=0.9, by_effect=p or {effect: 0.9, "talk": 0.1},
                 at=time.time())


# ── the examples ─────────────────────────────────────────────────────

def test_every_example_is_of_a_known_kind_and_none_contradicts_another():
    seen: dict[tuple, str] = {}
    for example in examples():
        assert example.effect in BY_NAME
        key = (example.said, example.before)
        assert seen.setdefault(key, example.effect) == example.effect, key
    by_kind = {effect.name: sum(1 for e in examples() if e.effect == effect.name) for effect in EFFECTS}
    assert min(by_kind.values()) >= 15, by_kind


def test_no_example_holds_anything_that_could_be_a_persons():
    text = "\n".join([e.said for e in examples()] + [t.said for e in examples() for t in e.before])
    assert not re.search(r"[\w.]+@[\w.]+\.\w+", text)
    assert not re.search(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", text)


def test_the_same_words_are_both_kinds_by_what_came_before():
    kinds = {}
    for example in examples():
        if example.before:
            kinds.setdefault(example.said, set()).add(example.effect)
    both = [said for said, k in kinds.items() if "talk" in k and len(k) > 1]
    assert "Could you build a chess clock?" in both
    assert len(both) >= 5


def test_a_transcript_is_the_exchange_and_nothing_else():
    text = transcript("Could you?", [Turn("user", "I drew a map."), Turn("assistant", "Show me!")])
    assert text == ("<|im_start|>user\nI drew a map.<|im_end|>\n<|im_start|>assistant\nShow me!<|im_end|>\n"
                    "<|im_start|>user\nCould you?<|im_end|>\n<|im_start|>assistant\n")
    assert "system" not in text
    long = transcript("start " + "word " * 2000 + "end")
    assert "start" in long and "end<|im_end|>" in long and re.search(r"\[pasted text, \d+ words\]", long)
    assert attached("Find me work.", ["cv.pdf"]) == "Find me work. [attached: cv.pdf]"


# ── the states ───────────────────────────────────────────────────────

class _Layer:
    is_linear = True

    def __call__(self, x):
        return x + 1.0


class _Model:
    def __init__(self, layers):
        self.layers = layers
        self.model = self

    def __call__(self, ids):
        import mlx.core as mx

        x = mx.broadcast_to(ids.astype(mx.float32)[..., None], (*ids.shape, 64))
        for layer in self.layers:
            assert layer.is_linear
            x = layer(x)
        return x


class _Tokens:
    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 97 for c in text]


def test_states_are_read_at_the_last_position_and_the_layers_are_put_back(monkeypatch):
    pytest.importorskip("mlx.core")
    layers = [_Layer() for _ in range(8)]
    model = _Model(layers)
    monkeypatch.setattr(states, "_layers", lambda m: m.layers)
    text = json.dumps(states.states_where_she_answers(model, _Tokens(), ["abc", "abd"]))
    assert model.layers is layers and all(isinstance(layer, _Layer) for layer in layers)
    read = states.states_from_text(text, 2)
    assert len(read) == 2 and read[0].shape == (len(states.DEPTHS), states.SKETCH)
    again = states.states_from_text(json.dumps(states.states_where_she_answers(model, _Tokens(), ["abc"])), 1)
    assert np.allclose(read[0], again[0])
    assert not np.allclose(read[0], read[1])


def test_the_layers_are_put_back_when_the_pass_breaks(monkeypatch):
    pytest.importorskip("mlx.core")

    class Breaks(_Model):
        def __call__(self, ids):
            raise RuntimeError("no room")

    layers = [_Layer() for _ in range(8)]
    model = Breaks(layers)
    monkeypatch.setattr(states, "_layers", lambda m: m.layers)
    response = states.as_a_job_of_the_worker({"id": "x", "states_at_turn": ["abc"]}, model, _Tokens(), None, _Nothing())
    assert response["status"] == "error" and "no room" in response["message"]
    assert all(isinstance(layer, _Layer) for layer in layers)


class _Nothing:
    def __enter__(self):
        return self

    def __exit__(self, *_a):
        return False


@pytest.mark.asyncio
async def test_a_turn_state_batch_is_bound_to_the_worker_representation(monkeypatch):
    from types import SimpleNamespace

    from core.runtime.observation_pass import in_observation_pass

    def observe(_model, _tokenizer, transcripts):
        assert in_observation_pass()
        packed = states._sketched(np.ones(30))
        return [[packed] * len(states.DEPTHS) for _ in transcripts]

    monkeypatch.setattr(states, "states_where_she_answers", observe)

    class Client(states._ReadsHerStatesAtATurn):
        runtime_assignment = SimpleNamespace(artifact_identity_exact=True, artifact_identity="a" * 64)
        identity = {
            "worker_boot_id": "first",
            "worker_adapter_stack_sha256": "b" * 64,
            "worker_runtime_tokenizer": {"type": "fixture"},
        }
        response_identity = None

        def get_worker_identity_snapshot(self):
            return dict(self.identity)

        async def generate_text_async(self, _prompt, **kwargs):
            assert kwargs["is_background"] and not kwargs["foreground_request"]
            receipt = states.as_a_job_of_the_worker(
                kwargs, None, None, None, _Nothing(),
                worker_identity=self.response_identity or self.identity,
            )
            return receipt["text"]

    client = Client()
    basis = client.turn_state_basis()
    assert basis and len(await client.states_at_turn(["one"], in_a_turn=False)) == 1
    assert not in_observation_pass()
    client.identity = {**client.identity, "worker_boot_id": "second"}
    assert client.turn_state_basis() == basis

    client.response_identity = {**client.identity, "worker_adapter_stack_sha256": "c" * 64}
    assert not await client.states_at_turn(["one"], in_a_turn=False)
    client.identity = client.response_identity
    assert client.turn_state_basis() != basis
    assert len(await client.states_at_turn(["one"], in_a_turn=False)) == 1

    client._expert_adapter_state_unknown = True
    assert not client.turn_state_basis()
    assert not await client.states_at_turn(["one"], in_a_turn=False)


def test_a_sketch_keeps_which_states_are_near():
    rng = np.random.default_rng(3)
    a = rng.normal(size=5000)
    near, far = a + 0.1 * rng.normal(size=5000), rng.normal(size=5000)

    def sketched(v):
        return states.states_from_text(json.dumps([[states._sketched(v)] * len(states.DEPTHS)]), 1)[0][0]

    sa, sn, sf = sketched(a), sketched(near), sketched(far)
    cos = lambda x, y: float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))  # noqa: E731
    assert cos(sa, sn) > 0.95 and abs(cos(sa, sf)) < 0.2


@pytest.mark.parametrize("text", ["", "not json", "[]", '[["AA=="]]', '{"a":1}'])
def test_what_is_not_states_reads_as_nothing(text):
    assert states.states_from_text(text, 1) == []


# ── the fit, and what is done about it ───────────────────────────────

def _blobs(kinds: list[str], per: int, seed: int = 0) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    centres = {kind: rng.normal(size=(2, 40)) * 3 for kind in kinds}
    X, y = [], []
    for kind in kinds:
        for _ in range(per):
            X.append(centres[kind] + rng.normal(size=(2, 40)))
            y.append(kind)
    return np.stack(X).astype(np.float32), y


def test_the_fit_says_how_it_did_on_what_it_was_not_fitted_on():
    X, y = _blobs(["talk", "program", "found"], 20)
    fitted = fit(X, y)
    assert fitted.over == 60 and fitted.told > 0.9 and fitted.told_asking > 0.9
    p = fitted.probabilities(X[0])
    assert abs(sum(p.values()) - 1.0) < 1e-6 and max(p, key=p.get) == "talk"


def test_a_reading_that_is_not_ready_answers_nothing(tmp_path):
    class Client:
        model_path = str(tmp_path)

        async def states_at_turn(self, transcripts, *, in_a_turn):
            raise AssertionError("not asked")

    assert asyncio.run(WhatIsAsked(root=tmp_path).read("Make me a clock.", client=Client())) is None


def test_it_is_fitted_once_for_a_model_and_kept(tmp_path):
    kinds = ["talk", "program"]
    given = [what_is_asked.Example(kind, f"{kind} {n}") for kind in kinds for n in range(12)]
    asked: list[int] = []

    class Client:
        model_path = str(tmp_path / "model")

        async def states_at_turn(self, transcripts, *, in_a_turn):
            asked.append(len(transcripts))
            out = []
            for text in transcripts:
                v = np.zeros((len(states.DEPTHS), 16), np.float32)
                v[:, 0 if "talk" in text else 1] = 4.0
                v[:, 2:] = np.random.default_rng(len(text)).normal(size=(len(states.DEPTHS), 14))
                out.append(v)
            return out

    reads = WhatIsAsked(root=tmp_path, given=given)
    assert asyncio.run(reads.learn(Client())) and reads.ready(Client())
    assert sum(asked) == 24
    second = WhatIsAsked(root=tmp_path, given=given)
    assert asyncio.run(second.learn(Client()))
    assert sum(asked) == 24, "what was read once is not read again"
    got = asyncio.run(second.read("program 99", client=Client()))
    assert got is not None and got.effect == "program" and got.acts


@pytest.mark.asyncio
async def test_an_adapter_change_invalidates_fits_at_the_same_model_path(tmp_path):
    declared = [(kind, f"{kind} {i}") for kind in ("talk", "program") for i in range(3)]
    encoded = []

    class Client:
        model_path = str(tmp_path / "model")
        basis = "artifact:base"
        swap_on_read = False

        def turn_state_basis(self):
            return self.basis

        async def states_at_turn(self, transcripts, *, in_a_turn):
            encoded.append((self.basis, len(transcripts)))
            if self.swap_on_read:
                self.basis = "artifact:changed-during-read"
            return [np.full((2, 4), 1.0 if text.startswith("program") else -1.0, np.float32)
                    for text in transcripts]

    client = Client()
    reader = FittedOnHerModel("basis", lambda: declared, kind_of_nothing="talk", root=tmp_path)
    assert await reader.learn(client)
    assert reader.ready(client)
    client.basis = "artifact:with-adapter"
    assert not reader.ready(client)
    assert await reader.read_one("program 12", client=client) is None
    assert await reader.learn(client)
    assert encoded == [("artifact:base", 6), ("artifact:with-adapter", 6)]

    client.swap_on_read = True
    assert await reader.read_one("program 12", client=client) is None
    client.basis = "attempted-training"
    assert not await reader.learn(client)
    assert not reader._where("attempted-training").exists()

    client.swap_on_read = False
    client.basis = "boot:another-worker"
    assert await reader.learn(client)
    assert reader.ready(client)
    assert not reader._where(client.basis).exists()


@pytest.mark.parametrize(("changed", "read_again"), [
    (lambda state, text: state, 8),  # the code that serves her changed, and what she reads did not
    (lambda state, text: state * 1.01, 20),
    (lambda state, text: state * 1.01 if len(text) > 100 else state, 20),  # only a long transcript is read otherwise
])
def test_kept_readings_stand_where_a_few_read_again_are_the_same_to_the_bit(tmp_path, changed, read_again):
    """23 December 2026: every change to the code that serves her model cost minutes in which no request was read."""
    declared = [(kind, f"{kind} {i}") for kind in ("talk", "program") for i in range(10)]
    declared[7] = ("talk", "talk " + "of this and that " * 10)
    encoded = []

    class Client:
        basis, now = "artifact:before", staticmethod(lambda state, text: state)

        def turn_state_basis(self):
            return self.basis

        async def states_at_turn(self, transcripts, *, in_a_turn):
            encoded.extend(transcripts)
            return [np.asarray(self.now(np.full((2, 4), (1.0 if text.startswith("program") else -1.0) + len(text) / 512, np.float32),
                                        text), np.float32) for text in transcripts]

    client = Client()
    assert asyncio.run(FittedOnHerModel("kept", lambda: declared, kind_of_nothing="talk", root=tmp_path).learn(client))
    assert len(encoded) == 20
    encoded.clear()
    client.basis, client.now = "artifact:after", changed
    after = FittedOnHerModel("kept", lambda: declared, kind_of_nothing="talk", root=tmp_path)
    assert asyncio.run(after.learn(client)) and after.ready(client)
    assert len(encoded) == len(set(encoded)) == read_again
    held = after._load("artifact:after")
    assert len(held) == 20
    for _kind, text in declared:
        truth = asyncio.run(client.states_at_turn([text], in_a_turn=False))[0]
        assert np.array_equal(held[after._key(text)], truth.astype(np.float16)), "what is kept is what she reads now"


def test_duplicate_and_conflicting_transcripts_cannot_cross_calibration_folds(tmp_path):
    declared = [(kind, f"{kind} {i}") for kind in ("talk", "program") for i in range(3)]
    declared += [declared[0], ("talk", "ambiguous"), ("program", "ambiguous")]
    encoded = []

    class Client:
        model_path = str(tmp_path / "model")

        async def states_at_turn(self, transcripts, *, in_a_turn):
            encoded.extend(transcripts)
            return [
                np.full((2, 4), 1.0 if text.startswith("program") else -1.0, dtype=np.float32)
                for text in transcripts
            ]

    reader = FittedOnHerModel("cohort", lambda: declared, kind_of_nothing="talk", root=tmp_path)
    assert asyncio.run(reader.learn(Client()))
    assert len(encoded) == len(set(encoded)) == 6 and "ambiguous" not in encoded
    assert reader._held.fitted.over == 6
    status = reader.status()
    assert (status["of"], status["declared_examples"], status["conflicting_transcripts"]) == (6, 9, 1)

    declared.append(("talk", "talk 3"))
    assert asyncio.run(reader.learn(Client()))
    assert encoded[-1] == "talk 3" and len(encoded) == 7
    assert reader._held.fitted.over == 7


def test_example_cache_rejects_truncated_and_nonfinite_states(tmp_path):
    reader = FittedOnHerModel("cohort", lambda: [], kind_of_nothing="talk", root=tmp_path)
    path = reader._where("model")
    keys = np.asarray([reader._key("one"), reader._key("two")])
    np.savez(path, keys=keys, states=np.ones((1, 2, 4), dtype=np.float16))
    assert reader._load("model") == {}
    rows = np.ones((2, 2, 4), dtype=np.float16)
    rows[1, 0, 0] = np.nan
    np.savez(path, keys=keys, states=rows)
    assert list(reader._load("model")) == [keys[0]]


def test_a_batch_waits_for_room_and_for_whoever_is_talking(monkeypatch):
    slept: list[float] = []

    async def sleep(seconds):
        slept.append(seconds)

    monkeypatch.setattr(fitted_on_her_model.asyncio, "sleep", sleep)
    answers = iter([[], ["state"]])
    talking = iter([True, False, False])

    async def ask(texts, *, in_a_turn):
        assert not in_a_turn
        return next(answers)

    got = asyncio.run(FittedOnHerModel._read_when_it_can(["x"], ask, lambda: next(talking)))
    assert got == ["state"] and slept == [1.0, 2.0]

    async def never(texts, *, in_a_turn):
        return []

    assert asyncio.run(FittedOnHerModel._read_when_it_can(["x"], never, None)) == []


@pytest.mark.parametrize(("p", "decision", "effect"), [
    ({"talk": 0.97, "program": 0.03}, "talk", "talk"),
    ({"talk": 0.02, "program": 0.98}, "act", "program"),
    # As likely a question about her as a request: one question settles it.
    ({"talk": 0.40, "program": 0.60}, "ask_first", "program"),
    # Reading what they gave her costs nothing, so it is done where building would be asked about.
    ({"talk": 0.40, "document_read": 0.60}, "act", "document_read"),
    # What reaches somebody else wants more certainty than what does not.
    ({"talk": 0.15, "sent": 0.85}, "ask_first", "sent"),
    ({"talk": 0.15, "found": 0.85}, "act", "found"),
    # A question about the world is answered from what she knows, and looked up where it is asked to be. LIVE 25 November
    # 2026 "Would a dobsonian be too heavy for her?" was read as this and set her browser to work for four minutes.
    ({"talk": 0.30, "known": 0.36, "found": 0.12, "computed": 0.08, "written": 0.05, "program": 0.05, "resume": 0.04}, "talk", "talk"),
    ({"talk": 0.10, "known": 0.90}, "act", "known"),
    # A little of everything is nothing in particular.
    ({"talk": 0.64, "found": 0.08, "known": 0.08, "program": 0.07, "written": 0.07, "status": 0.06}, "talk", "talk"),
])
def test_what_is_done_is_what_costs_least(p, decision, effect):
    kind, what, asking = decide(p)
    assert (what, kind) == (decision, effect)
    assert asking == pytest.approx(1 - p["talk"])


# ── every door sees the reading ──────────────────────────────────────

def test_a_reading_is_found_by_its_words_and_by_parts_of_them():
    asked = _read("Make me a tide clock. Put it in Applications.", "program")
    hold(asked)
    assert asked_by("Make me a tide clock.") is asked
    assert asked_by("[context]\nUser message: Make me a tide clock. Put it in Applications.") is asked
    assert asked_by("Something else entirely") is None
    assert licensed(asked.said, "program") is True and licensed(asked.said, "found") is False
    held.clear()
    assert asked_by(asked.said) is None
    assert licensed("never read") is None


def test_a_word_is_not_found_by_accident():
    hold(_read("yes", "resume"))
    assert asked_by("no, yesterday I said yes to them both") is None
    assert asked_by("User message: yes") is not None


def test_the_desktop_lane_takes_what_was_read_and_not_what_was_worded():
    from core.runtime.desktop_objective_intent import (
        asks_to_build_software,
        looks_like_desktop_objective,
    )

    said = "Could you build me Lanternfall for my desktop? Just for fun."
    hold(_read(said, "program"))
    assert asks_to_build_software(said) and not looks_like_desktop_objective(said)
    said = "Pop the calculator up."
    hold(_read(said, "on_machine"))
    assert looks_like_desktop_objective(said) and not asks_to_build_software(said)
    said = "I opened an app company with my brother and we built a game."
    hold(_read(said, "talk", "talk"))
    assert not looks_like_desktop_objective(said) and not asks_to_build_software(said)


def test_work_on_the_machine_read_but_unsure_of_its_kind_is_settled_by_a_second_reading_by_meaning(monkeypatch):
    """LIVE 24 November 2026: read as on_machine at 0.81 and sure at 0.97 it asked for something, "ask_first", the
    request went to no lane that asks and none that acts. Whether it names a program on this machine, read by meaning,
    settles it; no list of words does (Bryan: "Need a better design than keywords")."""
    import core.runtime.desktop_objective_intent as lane

    named: list[str] = []

    def reads(said):
        named.append(said)
        return said.startswith("Open En Croissant")

    monkeypatch.setattr(lane, "_names_a_program_here", reads)
    said = "Open En Croissant and play a game of chess against Stockfish. Tell me each move as you go."
    hold(_read(said, "on_machine", "ask_first"))
    assert lane.looks_like_desktop_objective(said) and named == [said]
    # Unsure, and naming no program here: the reading's own decision stands, and the words decide nothing.
    said = "Open the pod bay doors and play me something."
    hold(_read(said, "on_machine", "ask_first"))
    assert not lane.looks_like_desktop_objective(said)
    said = "I play a game of chess now and then."
    hold(_read(said, "on_machine", "ask_first"))
    assert not lane.looks_like_desktop_objective(said), "talk about a game is still not a request to play one"


def test_no_page_is_worked_for_a_turn_that_asks_for_no_page():
    from core.conversation.page_interaction import page_interaction_target

    said = "Find me openings I could get and link me to them. Sign in is not needed. me at example.org"
    hold(_read(said, "found"))
    assert page_interaction_target(said) == ""


def test_the_reconstruction_lane_is_not_taken_by_a_quoted_title():
    from interface.routes.chat_capability_inventory import _looks_like_program_dna_execution_request

    said = 'Find me work. I wrote "The Rebuilt Clock" and reconstructed a research software tool for a clean-room lab.'
    hold(_read(said, "found"))
    assert not _looks_like_program_dna_execution_request(said)


# ── what she was asked, and how it stands ────────────────────────────

def test_requests_are_kept_and_work_under_way_is_read_back_as_cut_short(tmp_path):
    ledger = RequestsOfHer(tmp_path / "requests.json")
    one = ledger.asked("Make a tide clock.", effect="program", conversation="c")
    asyncio.run(ledger.changed(one, stands=WORKING, now="writing it"))
    again = RequestsOfHer(tmp_path / "requests.json")
    read = again.get(one.id)
    assert read is not None and read.stands == CUT_SHORT
    assert again.unfinished("c") is read and again.unfinished("other") is None


def test_an_account_names_every_part_that_is_missing_and_why():
    request = Request(id="a", conversation="c", said="Make it.", effect="program", stands=PARTLY, opened_at=time.time(),
                      parts=[Part("it moves", "met", "3 of 3 checks hold"), Part("it scores", "unmet", "no version passed")])
    account = "\n".join(request.account())
    assert "partly done" in account and "it moves: done (3 of 3 checks hold)" in account
    assert "it scores: not done (no version passed)" in account


def _p(**p: float) -> dict[str, float]:
    return p


def test_status_needs_a_work_record_even_when_the_other_labels_would_act(tmp_path):
    ledger = RequestsOfHer(tmp_path / "r.json")
    asked = Asked(said="How are the games going?", effect="status", decision="act", by_effect=_p(status=0.55, talk=0.01, found=0.44))
    settled = settle(asked, ledger, conversation="c")
    assert settled.asked.decision == "talk" and settled.request is None


def test_where_is_it_and_try_again_are_about_what_was_asked(tmp_path):
    ledger = RequestsOfHer(tmp_path / "r.json")
    request = ledger.asked("Make a tide clock.", effect="program", conversation="c")
    request.stands = UNMET
    asked = Asked(said="where is it?", effect="status", decision="act", by_effect=_p(status=0.97, talk=0.03))
    assert settle(asked, ledger, conversation="c").request is request
    asked = Asked(said="try again", effect="resume", decision="act", by_effect=_p(resume=0.96, talk=0.04))
    settled = settle(asked, ledger, conversation="c")
    assert settled.request is request and settled.what == "on_with" and settled.asked.effect == "program"
    request.stands = WORKING
    assert settle(asked, ledger, conversation="c").what == "told_more"


def test_going_on_with_what_was_asked_is_not_asked_about(tmp_path):
    ledger = RequestsOfHer(tmp_path / "r.json")
    asked = Asked(said="Continue on", effect="resume", decision="ask_first", by_effect=_p(resume=0.45, talk=0.49, program=0.06))
    assert settle(asked, ledger, conversation="c").asked.decision == "talk"
    request = ledger.asked("Make a tide clock.", effect="program", conversation="c")
    request.stands = CUT_SHORT
    settled = settle(asked, ledger, conversation="c")
    assert settled.request is request and settled.what == "on_with"


def test_going_on_means_the_work_that_stopped_last(tmp_path):
    """LIVE 3 December 2026: Bryan touched the mouse in a game of hers, she stopped, and his "continue" took up a films
    app asked for four days before and still standing as worked on."""
    ledger = RequestsOfHer(tmp_path / "r.json")
    request = ledger.asked("Make me an app for a list of films.", effect="program", conversation="c")
    request.stands = WORKING
    asked = Asked(said="continue", effect="resume", decision="act", by_effect=_p(resume=0.97, talk=0.03))
    # Her own game stopped for him after the request was last touched: going on is the game's, not the request's.
    settled = settle(asked, ledger, conversation="c", hers_stopped_at=request.changed_at + 60.0)
    assert settled.request is None and settled.what == "hers_goes_on"
    # Stopped before the request was last touched: the request is what goes on.
    settled = settle(asked, ledger, conversation="c", hers_stopped_at=request.changed_at - 60.0)
    assert settled.request is request and settled.what == "told_more"
    # With nothing asked for at all, her stopped work still gives going on a meaning.
    empty = RequestsOfHer(tmp_path / "empty.json")
    settled = settle(asked, empty, conversation="c", hers_stopped_at=time.time())
    assert settled.what == "hers_goes_on" and settled.asked.effect == "resume"


def test_what_somebody_else_began_in_a_program_here_is_gone_on_with_there(tmp_path):
    """LIVE 18 December 2026: "I've set up a position against Stockfish in En Croissant. Can you play the game from there?"
    was read as going on (0.79); nothing of hers was there to go on with, and it was answered as talk."""
    ledger = RequestsOfHer(tmp_path / "r.json")
    said = "There's a letter open in TextEdit. Can you carry on from there?"
    for decision in ("act", "ask_first"):
        asked = Asked(said=said, effect="resume", decision=decision, by_effect=_p(resume=0.79, talk=0.02, program=0.19))
        settled = settle(asked, ledger, conversation="c", in_a_program_here=True)
        assert (settled.what, settled.request, settled.asked.effect, settled.asked.decision) == (
            "theirs_goes_on", None, "on_machine", decision)
    # An unfinished request of the conversation that the turn does not name is not what it goes on with.
    asked = Asked(said=said, effect="resume", decision="act", by_effect=_p(resume=0.79, talk=0.02, program=0.19))
    request = ledger.asked("Make a tide clock.", effect="program", conversation="c")
    request.stands = UNMET
    assert settle(asked, ledger, conversation="c", in_a_program_here=True).request is None
    # One it names is, and so is one where no program here is named.
    assert settle(asked, ledger, conversation="c", about=[request], in_a_program_here=True).request is request
    assert settle(asked, ledger, conversation="c").request is request
    # And what was read as asking for nothing asks for nothing.
    talk = Asked(said=said, effect="talk", decision="talk", by_effect=_p(resume=0.2, talk=0.8))
    assert settle(talk, ledger, conversation="c", in_a_program_here=True).asked.decision == "talk"


@pytest.mark.parametrize(("effect", "waits_on_an_answer", "goes"), (
    ("resume", False, True), ("resume", True, False), ("talk", False, False)))
def test_going_on_in_a_program_here_goes_to_the_screen(monkeypatch, tmp_path, effect, waits_on_an_answer, goes):
    from core.epistemics import where_a_request_is_done
    from core.runtime.desktop_objective_intent import looks_like_desktop_objective
    from core.state.stopping_and_starting_again import AnInterruption, WhyItStopped
    from interface.routes import chat_carrying_out as chat
    from interface.routes import chat_desktop_objective as desktop

    monkeypatch.setattr(where_a_request_is_done, "program_it_names",
                        lambda said, *_names: "Paper Desk" if "Paper Desk" in said else "")
    waiting = AnInterruption(desktop.WAITS_ON_THEM + "fill in the form", WhyItStopped.SOMEONE_CAME, at=1.0) if (
        waits_on_an_answer) else None
    monkeypatch.setattr(desktop, "_desktop_question_waiting", lambda: waiting)
    monkeypatch.setattr(chat, "get_requests_of_her", lambda: RequestsOfHer(tmp_path / "r.json"))
    monkeypatch.setattr(chat, "_hers_stopped_at", lambda: 1.0 if waits_on_an_answer else 0.0)
    said = "I've begun a letter in Paper Desk. Can you go on from there?"
    with in_request_reading():
        hold(_read(said, effect, "act" if effect == "resume" else "talk"))
        assert not asyncio.run(chat.take_up_what_is_asked(said, session_id="c", typed=said))
        assert looks_like_desktop_objective(said) is goes


def test_a_turn_that_likeliest_asks_for_nothing_takes_up_no_work(tmp_path):
    """LIVE 30 November 2026: a turn read at 0.26 as going on and 0.69 as talk took up an unfinished program."""
    ledger = RequestsOfHer(tmp_path / "r.json")
    request = ledger.asked("Make a tide clock.", effect="program", conversation="c")
    request.stands = CUT_SHORT
    asked = Asked(said="You could take the boat out yourself.", effect="resume", decision="ask_first",
                  by_effect=_p(resume=0.26, talk=0.69, program=0.05))
    settled = settle(asked, ledger, conversation="c")
    assert settled.request is None and settled.what == "nothing" and not settled.asked.acts


def _three_works(tmp_path):
    """A hedgehog game and a films app asked for in the conversation, the hedgehog tried minutes ago and the films app a day
    before; and a little virtual computer of her own."""
    from core.understanding.requests_of_her import HERSELF

    ledger = RequestsOfHer(tmp_path / "r.json")
    hedgehog = ledger.asked("I'd love a game where a hedgehog rolls downhill.", effect="program", conversation="c")
    films = ledger.asked("Make me an app for a list of films.", effect="program", conversation="c")
    computer = ledger.asked("A little computer whose every step can be watched.", effect="program", conversation=HERSELF)
    for request in (hedgehog, films, computer):
        request.made["page"], request.stands = f"/x/{request.id}/index.html", PARTLY
    computer.stands, computer.project_name = MET, "Little Virtual Computer"
    films.opened_at = films.changed_at = hedgehog.changed_at - 86400.0
    return ledger, hedgehog, films, computer


def test_a_turn_about_work_is_about_the_work_it_names_or_the_one_the_conversation_was_last_on(tmp_path):
    """LIVE 4 December 2026: a turn read as going on, while the conversation was on a hedgehog game tried twice in the ten
    minutes before, began again a films app asked for on 29 November; then "Can you look at the Little Virtual Computer
    and read the code", a program of her own, was taken as more for the films app as well."""
    ledger, hedgehog, films, computer = _three_works(tmp_path)
    going_on = Asked(said="Yes, please, go on.", effect="resume", decision="act", by_effect=_p(resume=0.9, talk=0.1))
    assert settle(going_on, ledger, conversation="c").request is hedgehog, "the work last touched, not the work last asked for"
    looked_at = Asked(said="Yes, please. Can you look at the Little Virtual Computer and read the code?", effect="resume",
                      decision="act", by_effect=_p(resume=0.9, talk=0.1))
    settled = settle(looked_at, ledger, conversation="c", about=[computer])
    assert settled.request is computer, "a turn that names a work of hers is about that work, and no other"
    changed = Asked(said="Make its buttons bigger.", effect="program_changed", decision="act", by_effect=_p(program_changed=0.9, talk=0.1))
    assert settle(changed, ledger, conversation="c", about=[films]).request is films
    assert settle(changed, ledger, conversation="c").what == "unbound_change"


def test_a_turn_that_names_no_work_does_not_go_on_with_work_the_conversation_has_left(tmp_path):
    ledger, hedgehog, films, _computer = _three_works(tmp_path)
    going_on = Asked(said="continue", effect="resume", decision="act", by_effect=_p(resume=0.8, program=0.19, talk=0.01))
    settled = settle(going_on, ledger, conversation="c", left=frozenset({hedgehog.id, films.id}))
    assert settled.request is None and not settled.asked.acts, "left for something else, no work is what goes on"
    assert settle(going_on, ledger, conversation="c", left=frozenset({hedgehog.id})).request is films


def test_work_is_left_where_the_turn_is_nearer_what_was_talked_of_since(tmp_path, monkeypatch):
    from core.cognition import what_a_sentence_asks

    ledger, hedgehog, films, _computer = _three_works(tmp_path)
    since, talk = films.changed_at + 60.0, ["Should I post as myself?", "I would say who I am."]
    nearest: dict[str, float] = {}

    def nearness_to(texts, choices):
        return np.array([[nearest.get(name, 0.5) for name in choices] for _ in texts])

    monkeypatch.setattr(what_a_sentence_asks, "nearness_to", nearness_to)
    nearest.update({"": 0.8, films.id: 0.3})
    assert left_since("You can post, and you have credentials.", since, talk, [hedgehog, films]) == {films.id}, \
        "the hedgehog was touched since, and the films app is further from the turn than what was talked of"
    nearest.update({"": 0.3, films.id: 0.8})
    assert left_since("Keep going on the films app.", since, talk, [hedgehog, films]) == frozenset()
    monkeypatch.setattr(what_a_sentence_asks, "nearness_to", lambda texts, choices: None)
    assert left_since("continue", since, talk, [hedgehog, films]) == frozenset(), "nothing is left where it cannot be weighed"


def test_more_of_the_same_request_is_the_same_request(tmp_path):
    ledger = RequestsOfHer(tmp_path / "r.json")
    request = ledger.asked("Find me openings.", effect="found", conversation="c")
    request.stands = WORKING
    asked = Asked(said="Remote, and near the coast.", effect="found", decision="act", by_effect=_p(found=0.97, talk=0.03))
    settled = settle(asked, ledger, conversation="c", before=["Find me openings."])
    assert settled.request is request and settled.what == "told_more"
    other = settle(asked, ledger, conversation="c", before=["I like the sea."])
    assert other.request is None and other.what == "new"



def test_a_new_thing_asked_for_just_after_another_is_a_request_of_its_own(tmp_path):
    """LIVE 7 December 2026 an app for houseplants asked for just after a hedgehog game was taken as more for the game."""
    ledger = RequestsOfHer(tmp_path / "r.json")
    game = ledger.asked("Make me a game where a little hedgehog runs through a garden collecting strawberries and dodging the slugs.",
                        effect="program", conversation="c")
    game.stands = WORKING
    plants = Asked(said="Could you make me an app to keep track of my houseplants: each plant with where it sits, when I last "
                        "watered it, and whether it needs repotting?", effect="program", decision="act", by_effect=_p(program=0.99, talk=0.01))
    settled = settle(plants, ledger, conversation="c", before=[game.said])
    assert settled.request is None and settled.what == "new"
    for more in ("With a pond in the middle.", "Make the slugs a bit slower.", "It should also keep a high score."):
        asked = Asked(said=more, effect="program", decision="act", by_effect=_p(program=0.99, talk=0.01))
        assert settle(asked, ledger, conversation="c", before=[game.said]).request is game, more


# ── carried out until a check says so ────────────────────────────────

def _carried(tmp_path, carrier, said="Make it."):
    ledger = RequestsOfHer(tmp_path / "r.json")
    request = ledger.asked(said, effect="program", conversation="c")
    told: list[str] = []
    asyncio.run(carrying_out.carry_out(request, carrier, tell=told.append, ledger=ledger))
    return request, told


def test_a_carrier_saying_so_does_not_make_it_so(tmp_path):
    async def carrier(request, tell):
        return carrying_out.CameTo(how="said it was done", came_to="Done!")

    request, _told = _carried(tmp_path, carrier)
    assert request.stands == UNMET and request.missing()


def test_it_tries_again_while_that_gains_and_names_what_is_left(tmp_path):
    left = iter([["b", "c"], ["c"], ["c"], []])

    async def carrier(request, tell):
        missing = next(left)
        return carrying_out.CameTo(how="tried", parts=[Part(w, "unmet" if w in missing else "met", "it fails its check")
                                                       for w in ("a", "b", "c")])

    request, told = _carried(tmp_path, carrier)
    assert len(request.tries) == 3 and request.stands == PARTLY
    assert [p.what for p in request.missing()] == ["c"]
    assert any("b; c" in line for line in told)


def test_a_try_that_breaks_is_named_and_not_silent(tmp_path):
    async def carrier(request, tell):
        raise OSError("the disk is full")

    request, _told = _carried(tmp_path, carrier)
    assert request.stands == UNMET
    assert "the disk is full" in "\n".join(request.account())


def test_met_only_when_every_part_is(tmp_path):
    async def carrier(request, tell):
        return carrying_out.CameTo(how="built", parts=[Part("it runs", "met"), Part("it is where it was asked", "met")],
                                   made={"app": "/Applications/Tide Clock.app"})

    request, _told = _carried(tmp_path, carrier)
    assert request.stands == MET and "/Applications/Tide Clock.app" in "\n".join(request.account())


@pytest.mark.parametrize("before_carrier", [False, True])
def test_stopped_work_is_cut_short(tmp_path, monkeypatch, before_carrier):
    from core.understanding.requests_of_her import WORKING

    async def run():
        ledger = RequestsOfHer(tmp_path / "r.json")
        request = ledger.asked("Make it.", effect="program", conversation="c")
        reached = asyncio.Event()
        changed = ledger.changed

        async def persist(current, **state):
            await changed(current, **state)
            if before_carrier and state.get("stands") == WORKING:
                reached.set()
                await asyncio.Future()

        async def carrier(request, tell):
            assert not before_carrier
            reached.set()
            await asyncio.Future()

        monkeypatch.setattr(ledger, "changed", persist)
        task = asyncio.create_task(carrying_out.carry_out(request, carrier, tell=lambda line: None, ledger=ledger))
        await asyncio.wait_for(reached.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert RequestsOfHer(tmp_path / "r.json").get(request.id).stands == CUT_SHORT
        return request

    assert asyncio.run(run()).stands == CUT_SHORT


# ── what it came to, told ────────────────────────────────────────────

def test_completion_projects_the_checked_outcome_and_excludes_amendments():
    from interface.routes.chat_carrying_out import the_message

    request = Request(id="a", conversation="c", said="Build a tide clock.", effect="program", stands=PARTLY,
                      parts=[Part("it runs", "met"), Part("an unrelated astronomy discussion", "unmet")],
                      made={"app": "/Applications/TideClock.app", "heard": "Repair a different app."},
                      added=["Repair a different app."])
    assert the_message(request) == ("**Build a tide clock**\n\nPartly complete.\n\n1 of 2 requirements met."
                                    "\n\nSaved at `/Applications/TideClock.app`.")
    request.made["told"] = "1. [A](https://a.example/1)"
    assert the_message(request).endswith("1. [A](https://a.example/1)")


def test_search_delivery_uses_the_recorded_outcome_and_each_result_once():
    from interface.routes.chat_carrying_out import the_message

    match = "[A](https://a.example/1)"
    request = Request(id="a", conversation="c", said="Find three entries.", effect="found", stands=PARTLY,
                      parts=[Part("A", "met"), Part("Two more", "unmet")], made={"told": match})
    message = the_message(request)
    assert message == f"I found 1 match. I couldn’t confirm the rest.\n\n{match}"


def test_taking_up_opens_begins_and_records_the_call(tmp_path, monkeypatch):
    from interface.routes import chat_carrying_out as chat

    ledger = RequestsOfHer(tmp_path / "r.json")
    monkeypatch.setattr(chat, "get_requests_of_her", lambda: ledger)
    recorded: list[dict] = []
    monkeypatch.setattr(chat, "_recorded", lambda said, returned, ok=True, **_how: recorded.append(returned))

    async def before(session, said):
        return []

    monkeypatch.setattr(chat, "_the_exchange_before", before)
    begun: list[Request] = []
    monkeypatch.setattr(carrying_out, "begin", lambda request, **kw: begun.append(request) or True)
    said = "Could you build me Lanternfall?"

    async def turn():
        hold(_read(said, "program"))
        return await chat.take_up_what_is_asked(said, session_id="c", typed=said), held.this_turn().request_id

    taken, request_id = asyncio.run(turn())
    assert taken and begun and begun[0].said == said and recorded[-1]["status"] == "queued"
    assert request_id == begun[0].id

    held.clear()
    hold(_read("It's a lovely evening.", "talk", "talk"))
    assert not asyncio.run(chat.take_up_what_is_asked("It's a lovely evening.", session_id="c", typed="It's a lovely evening."))
    assert len(begun) == 1

    hold(_read("where is it?", "status"))
    assert asyncio.run(chat.take_up_what_is_asked("where is it?", session_id="c", typed="where is it?"))
    assert "Lanternfall" in json.dumps(recorded[-1])


@pytest.mark.parametrize(("waits", "effect", "decision", "begins"), [
    (None, "program", "act", True), (600.0, "program", "act", False), (600.0, "found", "ask_first", False),
])
def test_an_asker_who_waits_for_the_reply_is_answered_in_it(tmp_path, monkeypatch, waits, effect, decision, begins):
    """LIVE 23 December 2026, 22:55: an asker that had said it would wait forty minutes was told that its request was queued
    in Work, which it cannot see."""
    from core.runtime import response_policy
    from interface.routes import chat_carrying_out as chat

    ledger = RequestsOfHer(tmp_path / "r.json")
    monkeypatch.setattr(chat, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(chat, "_recorded", lambda *_a, **_k: None)

    async def before(session, said):
        return None

    monkeypatch.setattr(chat, "_the_exchange_before", before)
    begun: list[Request] = []
    monkeypatch.setattr(carrying_out, "begin", lambda request, **kw: begun.append(request) or True)
    said = "Write a small function that adds two numbers."

    async def turn():
        response_policy.the_asker_will_wait(waits)
        hold(_read(said, effect, decision))
        return await chat.take_up_what_is_asked(said, session_id="c", typed=said)

    assert asyncio.run(turn()) is begins and bool(begun) is begins and bool(ledger.of("c")) is begins


def test_the_turn_is_read_before_any_door_and_taken_up_before_any_lane():
    import inspect

    from interface.routes import chat

    body = inspect.getsource(chat._api_chat_turn)
    assert body.index("read_what_this_turn_asks(") < body.index("_api_chat_turn__grounded_recall_context(")
    assert body.index("take_up_what_is_asked(") < body.index("_resolve_action_episode_projection(")
    assert body.index("take_up_what_is_asked(") < body.index("_execute_governed_capability_request_from_chat(")
    assert "and not taken_up" in body


@pytest.mark.parametrize(("effect", "decision"), (("resume", "act"), ("resume", "ask_first"), ("talk", "talk")))
def test_resume_in_an_installed_game_leaves_background_work_alone(monkeypatch, effect, decision):
    from unittest.mock import Mock

    from core.runtime import watched_goal
    from interface.routes import chat_carrying_out as chat

    monkeypatch.setattr(watched_goal, "_an_application_here",
                        lambda said, **_kwargs: "Logic Board" if "Logic Board" in said else "")
    monkeypatch.setattr(watched_goal, "_a_game_here",
                        lambda said: "Logic Board" if "Logic Board" in said else "")
    ledger = Mock(side_effect=RuntimeError("test stops on entering the work ledger"))
    monkeypatch.setattr(chat, "get_requests_of_her", ledger)
    asked = "Continue the current game in Logic Board."
    hold(_read(asked, effect, decision))
    assert not asyncio.run(chat.take_up_what_is_asked(asked, session_id="c", typed=asked))
    ledger.assert_not_called()
    if effect == "resume" and decision == "act":
        from core.runtime.desktop_objective_intent import looks_like_desktop_objective

        assert looks_like_desktop_objective(asked)

    asked = "Continue working on the lantern app."
    hold(_read(asked, "resume"))
    assert not asyncio.run(chat.take_up_what_is_asked(asked, session_id="c", typed=asked))
    ledger.assert_called_once()


# ── her model, between people's turns ────────────────────────────────

def _between(monkeypatch, texts, waiting):
    from core.understanding import her_model_between_turns as between

    given, waits = iter(texts), iter(waiting)
    asked: list[str] = []

    async def on_the_lane(prompt, max_tokens, *, so_far="", held=None, **how):
        asked.append(prompt + so_far)
        answer = next(given)
        if isinstance(answer, tuple):
            held[:] = [answer[0]]
            return "", ""
        if isinstance(answer, Exception):
            raise answer
        return answer, "eos" if answer else ""

    async def nobody():
        return None

    monkeypatch.setattr(between, "_on_the_lane", on_the_lane)
    monkeypatch.setattr(between, "nobody_waiting", nobody)
    monkeypatch.setattr(between, "_somebody_is_waiting", lambda: next(waits))
    return between, asked


def test_an_ask_that_gave_way_is_made_again_and_not_called_a_failure(monkeypatch):
    from pydantic import BaseModel

    class It(BaseModel):
        name: str

    between, asked = _between(monkeypatch, ["", TimeoutError("stopped"), '{"name": "a"}'], [True, True])
    got = asyncio.run(between.ask("What?", It, 10))
    assert got is not None and got.name == "a" and len(asked) == 3


def test_what_she_had_written_when_somebody_spoke_is_gone_on_from(monkeypatch):
    between, asked = _between(monkeypatch, [("const a = 1;\n",), ("const b",), " = 2;"], [True, True])
    assert asyncio.run(between.write("Write it.", 100)) == "const a = 1;\nconst b = 2;"
    assert asked == ["Write it.", "Write it.const a = 1;\n", "Write it.const a = 1;\nconst b"]


def test_an_empty_answer_with_nobody_waiting_is_her_model_being_away(monkeypatch):
    from pydantic import BaseModel

    from core.rebuilding.her_model import HerModelIsAwayError

    class It(BaseModel):
        name: str

    for answer, why in (("", "empty answer"), (None, "held for something else")):
        between, _asked = _between(monkeypatch, [answer], [False])
        with pytest.raises(HerModelIsAwayError, match=why):
            asyncio.run(between.ask("What?", It, 10))


def test_work_begins_when_the_turn_that_asked_is_answered(tmp_path, monkeypatch):
    order: list[str] = []

    monkeypatch.setattr("core.brain.llm_health_router_gate_owners.a_person_is_waiting_for_her_model", lambda: True)

    async def run():
        ledger = RequestsOfHer(tmp_path / "r.json")
        request = ledger.asked("Make it.", effect="program", conversation="c")

        async def carrier(request, tell):
            order.append("worked")
            return carrying_out.CameTo(how="built", parts=[Part("it runs", "met")])

        done = asyncio.Event()

        async def told(request):
            order.append("told")
            done.set()

        assert carrying_out.begin(request, tell=lambda line: None, told=told, carrier=carrier, ledger=ledger,
                                  wait_for_reply=True)
        assert not carrying_out.begin(request, tell=lambda line: None, told=told, carrier=carrier, ledger=ledger)
        await asyncio.sleep(0)
        assert order == []
        barrier = carrying_out.reply_for(request.id)
        assert barrier is not None
        order.append("reply sealed")
        barrier.set_result(None)
        await asyncio.wait_for(done.wait(), timeout=5)
        return request

    assert asyncio.run(run()).stands == MET and order == ["reply sealed", "worked", "told"]


# ── her own word ─────────────────────────────────────────────────────

def test_every_reply_example_is_of_a_kind_and_there_are_enough_of_each():
    kinds = [kind for kind, _reply, _said in she_says()]
    assert {kind: kinds.count(kind) >= 20 for kind in set(kinds)} == {"undertakes": True, "reports": True, "offers": True, "none": True}
    text = "\n".join(f"{reply} {said}" for _kind, reply, said in she_says())
    assert not re.search(r"[\w.]+@[\w.]+\.\w+|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", text)


def test_a_reply_is_read_to_the_end_of_her_turn():
    assert reply_transcript("On it.", "Make a clock.") == (
        "<|im_start|>user\nMake a clock.<|im_end|>\n<|im_start|>assistant\nOn it.<|im_end|>")


def test_there_are_enough_undertakings_of_each_kind_and_none_is_a_persons():
    kinds = [kind for kind, _reply, _said in she_undertakes()]
    assert {kind: kinds.count(kind) >= 10 for kind in set(kinds)} == dict.fromkeys(("program", "program_changed", "found", "document_read", "hers", "other"), True)
    text = "\n".join(f"{reply} {said}" for _kind, reply, said in she_undertakes())
    assert not re.search(r"[\w.]+@[\w.]+\.\w+|\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", text)


def test_an_unbound_reply_cannot_begin_or_release_work(monkeypatch, tmp_path):
    from interface.routes import chat_carrying_out as chat

    ledger = RequestsOfHer(tmp_path / "told.json")
    monkeypatch.setattr(chat, "get_requests_of_her", lambda: ledger)
    request = ledger.asked("Make the tide clock.", effect="program", conversation="c")
    chat.work_delivery_commit("")({"response": "I'll build a tide clock now.", "delivery_state": "completed"})
    chat.work_delivery_commit(request.id)({"response": "I'll add new features.", "delivery_state": "completed"})
    assert ledger.of("c") == [request]
    assert not request.told and not carrying_out.is_under_way(request)


def test_a_reply_to_a_turn_that_work_carries_out_is_not_held_to_being_the_work():
    from core.conversation.response_request_coverage import _instruction_coverage_reasons
    from core.runtime.what_this_turn_asks import clear

    said = ("I keep losing track of which houseplants I've watered. Make me an app for it: each plant has a name, a room and how many "
            "days it can go between waterings, I tap to say I've watered it, and the ones that are due or late come first. Explain "
            "how you would order them, and list three things it shows.")
    reply = "I'm building the plant-watering tracker and will confirm here when it's ready."
    clear()
    assert _instruction_coverage_reasons(said, reply) != []
    hold(_read(said, "written"))
    assert _instruction_coverage_reasons(said, reply) != [], "what was asked for is in the reply, so the reply is to be it"
    hold(_read(said, "program"))
    assert _instruction_coverage_reasons(said, reply), "the intent reading has no Work receipt yet"
    hold(dataclasses.replace(_read(said, "program"), request_id="a1"))
    assert _instruction_coverage_reasons(said, reply) == []
    clear()
    assert _instruction_coverage_reasons("List three rivers, and explain how you chose them.", "I'm on it.") != []


def test_what_a_turn_asks_is_held_where_her_worker_reads_her_drafts():
    from core.conversation.response_reliability import _has_internal_task_prompt_leak
    from core.runtime.what_this_turn_asks import carried, clear, take, this_turn

    said = "try the flatmates app again"
    reply = "I'm on it. Let me first look at what actually exists right now, so I want to see the real state before touching anything."
    clear()
    assert carried(said) is None
    hold(dataclasses.replace(_read(said, "resume"), request_id="a1"))
    assert carried(None) is None
    assert carried("the flatmates app") is None
    assert carried(f"A colleague said {said} yesterday.") is None
    assert carried("try  the flatmates app again") == carried(said)
    job = {"what_is_asked": carried(said)}
    clear()
    take(None)
    assert this_turn() is None
    take(job["what_is_asked"])
    assert this_turn().request_id == "a1" and not _has_internal_task_prompt_leak(reply, said)
    assert _has_internal_task_prompt_leak("<think>The user asked for an app.</think>", said)
    take({})
    assert this_turn() is None


@pytest.mark.asyncio
async def test_identical_words_in_two_live_turns_do_not_share_admission():
    said = "Continue with that."
    outer = dataclasses.replace(_read(said, "resume"), request_id="original")
    ready = asyncio.Event()
    release = asyncio.Event()

    async def other_turn():
        with held.in_request_reading():
            held.not_read(said)
            ready.set()
            await release.wait()
            assert held.asked_by(said) is None
            assert held.licensed(said, "resume") is False
            assert held.carried(said) == {"said": said, "unread": True} and held.was_not_read(said)

    with held.in_request_reading():
        task = asyncio.create_task(other_turn())
        try:
            await ready.wait()
            held.hold(outer)
            assert held.asked_by(said) is outer and not held.was_not_read(said)
        finally:
            release.set()
            await task
    assert held.asked_by(said) is None


@pytest.mark.asyncio
async def test_turn_reading_reaches_its_parent_and_expires_for_inherited_tasks():
    said = "What is the project for?"
    result = _read(said, "status")
    release = asyncio.Event()

    async def read_in_child():
        held.hold(result)

    async def late_child():
        await release.wait()
        held.hold(result)
        return held.asked_by(said), held.carried(said)

    with held.in_request_reading():
        await asyncio.create_task(read_in_child())
        assert held.asked_by(said) is result
        assert held.carried("an unrelated request") is None
        late = asyncio.create_task(late_child())
    release.set()
    assert await late == (None, None)


def test_what_they_set_aside_is_gone_on_with_and_not_changed(tmp_path):
    ledger = RequestsOfHer(tmp_path / "r.json")
    request = ledger.asked("Make an app.", effect="program", conversation="c")
    request.made["page"], request.stands = "/x/index.html", SET_ASIDE
    settled = settle(_read("try it again", "resume"), ledger, conversation="c")
    assert settled.what == "on_with" and settled.asked.effect == "program"
    request.stands = MET
    assert settle(_read("try it again", "resume"), ledger, conversation="c").asked.effect == "program_changed"


def test_what_is_said_of_a_program_made_here_is_a_change_to_it_whichever_way_it_is_put(tmp_path):
    """LIVE 24 November: sure to be asking (0.98), 0.64 of it changing the program, and nothing was begun."""
    ledger = RequestsOfHer(tmp_path / "r.json")
    said = "The flat app opens saying Alice is owed 50 when nothing's been put in, and one expense should be for several of us."
    p = _p(program_changed=0.64, resume=0.16, program=0.14, status=0.03, talk=0.02, computed=0.01)
    effect, decision, asking = decide(p)
    asked = Asked(said=said, effect=effect, decision=decision, asking=asking, by_effect=p)
    assert (effect, decision) == ("program_changed", "ask_first")
    request = ledger.asked("Make an app.", effect="program", conversation="c")
    request.made["page"], request.stands = "/x/index.html", MET
    settled = settle(asked, ledger, conversation="c", about=[request])
    assert settled.asked.acts and settled.asked.effect == "program_changed" and settled.request is request and settled.what == "on_with"
    unsure = _p(program_changed=0.40, talk=0.50, program=0.10)
    effect, decision, asking = decide(unsure)
    still = settle(Asked(said=said, effect=effect, decision=decision, asking=asking, by_effect=unsure), ledger, conversation="c").asked
    assert not still.acts, "as likely talk as not"


# ── what she asks them ───────────────────────────────────────────────

def _turns(tmp_path, monkeypatch):
    from interface.routes import chat_carrying_out as chat

    ledger, begun, recorded, sent = RequestsOfHer(tmp_path / "r.json"), [], [], []
    monkeypatch.setattr(chat, "get_requests_of_her", lambda: ledger)
    monkeypatch.setattr(chat, "_recorded", lambda said, returned, ok=True, **_how: recorded.append(returned))

    async def before(session, said):
        requests = ledger.of(session)
        if requests and sent:
            return {"work_subject_id": requests[-1].id, "work_notices": [sent[-1]]}
        return None

    async def shown(message, request):
        sent.append(message)

    monkeypatch.setattr(chat, "_the_exchange_before", before)
    monkeypatch.setattr(chat, "_show_in_its_conversation", shown)
    monkeypatch.setattr(carrying_out, "begin", lambda request, **kw: begun.append(request) or True)

    def turn(said, effect, decision="act", reply="", delivery_state="completed"):
        async def whole():
            held.clear()
            hold(Asked(said=said, effect=effect, decision=decision, asking=0.6, by_effect=_p(program=0.6, talk=0.4)) if decision == "ask_first"
                 else _read(said, effect, decision))
            admitted = []
            taken = await chat.take_up_what_is_asked(said, session_id="c", typed=said, on_admitted=admitted.append)
            for request_id in admitted:
                chat.work_delivery_commit(request_id)({"response": reply, "delivery_state": delivery_state})
            await asyncio.gather(*(task for task in asyncio.all_tasks() if task.get_name().startswith("request.asks.")))
            return taken

        return asyncio.run(whole())

    return ledger, begun, recorded, sent, turn


def test_what_she_is_unsure_was_asked_is_asked_about_and_a_yes_begins_it(tmp_path, monkeypatch):
    """LIVE 24 November: it decided to ask first, nothing made it ask, and nothing held the question open."""
    ledger, begun, recorded, sent, turn = _turns(tmp_path, monkeypatch)
    said = "A tide clock on the wall would be nice."
    assert turn(said, "program", "ask_first", reply="It would, wouldn't it.")
    (request,) = ledger.of("c")
    assert request.stands == ASKED and not begun and recorded[-1]["begun"] is False
    assert sent == [f"Should I go ahead with that: {said.rstrip('.')}?"], "her reply asked nothing, so the question follows it"
    assert turn("Yes, please.", "resume", reply="On it.")
    assert begun == [request] and request.asks[0].answer == "Yes, please." and request.waits_on() is None and len(sent) == 1


def test_a_different_question_in_prose_cannot_change_the_pending_clarification(tmp_path, monkeypatch):
    ledger, begun, _recorded, sent, turn = _turns(tmp_path, monkeypatch)
    turn("A tide clock on the wall would be nice.", "program", "ask_first", reply="Want me to make you one? I could start now.")
    (request,) = ledger.of("c")
    assert sent == [request.asks[0].words] == ["Should I go ahead with that: A tide clock on the wall would be nice?"]
    turn("Nah, just thinking aloud.", "talk", "talk", reply="Fair enough.")
    assert request.stands == ASKED and request.waits_on() is not None and not begun and len(sent) == 1


def test_a_failed_delivery_cannot_leave_an_unseen_work_offer_waiting_for_yes(tmp_path, monkeypatch):
    ledger, begun, _recorded, sent, turn = _turns(tmp_path, monkeypatch)
    older = ledger.asked("Make a recipe organizer.", effect="program", conversation="c")
    assert turn("A tide clock on the wall would be nice.", "program", "ask_first", delivery_state="failed")
    first, latest = ledger.of("c")
    assert first is older and latest.stands == SET_ASIDE and not sent and not begun
    assert not turn("Yes, please.", "resume", reply="I heard you.")
    assert not begun


def test_what_work_asks_is_kept_with_the_request_and_taken_to_them(tmp_path, monkeypatch):
    ledger, _begun, _recorded, sent, turn = _turns(tmp_path, monkeypatch)
    from core.understanding.workbench import Work
    from interface.routes import chat_carrying_out as chat

    request = ledger.asked("Make a settling up app.", effect="program", conversation="c")
    work = Work(request.id, "Make a settling up app.")
    work.when_asked = lambda words, goes_with: carrying_out._asked_of_them(request, words, goes_with, chat.ask_them)

    async def asks():
        work.asks("Does a share that will not divide go to whoever paid", "the first of them")
        await asyncio.gather(*(task for task in asyncio.all_tasks() if task.get_name().startswith("request.asks.")))

    asyncio.run(asks())
    assert sent == ["Does a share that will not divide go to whoever paid? Until you say, I'm going on with the first of them."]
    assert "Asked them" in "\n".join(request.account()) and "going on with the first of them" in "\n".join(request.account())
    request.stands = WORKING
    monkeypatch.setattr(carrying_out, "is_under_way", lambda r: True)
    from core.understanding.workbench import get_workbench

    bench = get_workbench().begin(request.id, "Make a settling up app.")
    turn("Whoever paid.", "resume")
    assert request.asks[0].answer == "Whoever paid." and bench.heard() == ["Whoever paid."]
    again = RequestsOfHer(tmp_path / "r.json")
    assert again.get(request.id).asks[0].answer == "Whoever paid.", "kept across a restart"


# ── what is cut short ────────────────────────────────────────────────

def _away(monkeypatch, closing: bool):
    monkeypatch.setattr(carrying_out, "AWAY_S", 0.001)
    monkeypatch.setattr(carrying_out, "is_shutdown_requested", lambda: closing)

    async def closed(within_s=0.0):
        return closing

    monkeypatch.setattr(carrying_out, "_closing", closed)


def test_work_her_model_went_from_as_she_was_closed_is_left_off_and_not_reported_done(tmp_path, monkeypatch):
    """LIVE 24 November 2026: she was closed as a program was being mended, and it was told as finished."""
    from core.rebuilding.her_model import HerModelIsAwayError
    from core.understanding.requests_of_her import LEFT_OFF

    _away(monkeypatch, closing=True)
    ledger = RequestsOfHer(tmp_path / "r.json")
    request = ledger.asked("Make it.", effect="program", conversation="c")

    async def carrier(request, tell):
        raise HerModelIsAwayError("an empty answer")

    asyncio.run(carrying_out.carry_out(request, carrier, tell=lambda line: None, ledger=ledger))
    assert request.stands == CUT_SHORT and request.tries[-1].how == LEFT_OFF and ledger.left_off() == [request]
    again = RequestsOfHer(tmp_path / "r.json")
    assert [r.id for r in again.left_off()] == [request.id], "and is gone on with when she is opened"


def test_work_her_model_went_from_for_a_while_is_gone_on_with_when_it_is_back(tmp_path, monkeypatch):
    from core.rebuilding.her_model import HerModelIsAwayError

    _away(monkeypatch, closing=False)
    ledger = RequestsOfHer(tmp_path / "r.json")
    request, tries = ledger.asked("Make it.", effect="program", conversation="c"), []

    async def carrier(request, tell):
        tries.append(1)
        if len(tries) < 3:
            raise HerModelIsAwayError("no answer")
        return carrying_out.CameTo(how="built", parts=[Part("it runs", "met")])

    asyncio.run(carrying_out.carry_out(request, carrier, tell=lambda line: None, ledger=ledger))
    assert request.stands == MET and len(tries) == 3

    async def never(request, tell):
        tries.append(1)
        raise HerModelIsAwayError("gone")

    gone = ledger.asked("Make that.", effect="program", conversation="c")
    tries.clear()
    asyncio.run(carrying_out.carry_out(gone, never, tell=lambda line: None, ledger=ledger))
    assert gone.stands == CUT_SHORT and len(tries) == carrying_out.AWAY_TRIES + 1 and ledger.left_off() == []


def test_a_spent_generation_budget_settles_work_and_preserves_its_verified_parts(tmp_path):
    from core.rebuilding.her_model import WorkGenerationExhausted

    ledger = RequestsOfHer(tmp_path / "requests.json")
    request = ledger.asked("Find two entries.", effect="found", conversation="c")
    request.parts = [Part("first entry", "met"), Part("second entry", "unmet")]

    async def carrier(_request, _tell):
        raise WorkGenerationExhausted("The draft ran out of time again after a longer attempt.")

    asyncio.run(carrying_out.carry_out(request, carrier, tell=lambda _line: None, ledger=ledger))
    restored = RequestsOfHer(tmp_path / "requests.json").get(request.id)
    assert restored.stands == "partly" and restored.exhausted_basis
    assert len(restored.tries) == 1 and restored.tries[0].missing == ["second entry"]
    assert "longer attempt" in restored.tries[0].came_to


@pytest.mark.parametrize("failure", ["empty", "exception", "budget"])
def test_a_failed_follow_up_cannot_reuse_an_earlier_completion(tmp_path, failure):
    from core.rebuilding.her_model import WorkGenerationExhausted
    from interface.routes.chat_carrying_out import the_message

    ledger = RequestsOfHer(tmp_path / "requests.json")
    request = ledger.asked("Find an entry about rail gauges.", effect="found", conversation="owner")

    async def first(_request, _tell):
        return carrying_out.CameTo(how="read the source", parts=[Part("an entry was found", MET)],
                                  made={"told": "Result from the first investigation.", "links": ["https://example.test/rail"]})

    async def follow_up(_request, _tell):
        if failure == "exception":
            raise OSError("The source could not be read.")
        if failure == "budget":
            raise WorkGenerationExhausted("The source read ran out of time.")
        return carrying_out.CameTo(how="could not read the source", came_to="The source supplied no result.", again=False)

    asyncio.run(carrying_out.carry_out(request, first, tell=lambda _: None, ledger=ledger))
    assert request.stands == MET
    old_attempt = request.tries[-1]
    request.added.append("Check the second archive instead.")
    asyncio.run(carrying_out.carry_out(request, follow_up, tell=lambda _: None, ledger=ledger))

    restored = RequestsOfHer(tmp_path / "requests.json").get(request.id)
    assert restored is not None and restored.stands == UNMET
    assert restored.tries[0] == old_attempt
    assert restored.tries[-1].missing
    assert "told" not in restored.made and "links" not in restored.made
    assert "Result from the first investigation" not in the_message(restored)


@pytest.mark.parametrize("terminal", ["completed", "cancelled_by_user", "no_reply_formed", "deadline"])
def test_a_work_a_turn_admitted_waits_for_its_exact_sealed_reply(monkeypatch, tmp_path, terminal):
    """LIVE 28 November 2026 the work began in the second her reply was still being finished, before her word on it was kept,
    and was designed against what she had told them."""
    import asyncio

    from core.conversation import surface_disposition
    from core.understanding import carrying_out
    from core.understanding.requests_of_her import Part, SET_ASIDE
    from interface.routes import chat_carrying_out as chat

    async def nobody():
        return None

    for name in ("_keeps_the_bench", "_bench_kept"):
        monkeypatch.setattr(carrying_out, name, nobody)
    monkeypatch.setattr(carrying_out, "REPLY_S", 0.05)
    monkeypatch.setattr(surface_disposition, "turn_tool_receipts", lambda: ())
    ledger = RequestsOfHer(tmp_path / "r.json")
    ledger.keep = nobody
    monkeypatch.setattr(chat, "get_requests_of_her", lambda: ledger)
    said = "Could you make me a little app for keeping track of the books I am reading?"
    request = ledger.asked(said, effect="program", conversation="c")
    held_to: list[str] = []

    async def carrier(begun, tell):
        held_to.append(begun.told)
        return carrying_out.CameTo(how="built", parts=[Part("it runs", "met")])

    async def told(_request):
        return None

    async def turn():
        hold(dataclasses.replace(_read(said, "program"), request_id=request.id))
        unbound = chat.work_delivery_commit(request.id)
        assert carrying_out.begin(request, tell=lambda line: None, told=told, carrier=carrier, ledger=ledger,
                                  wait_for_reply=True)
        commit = chat.work_delivery_commit(request.id)
        unbound({"response": "An unrelated reply.", "delivery_state": "completed"})
        for _ in range(5):
            await asyncio.sleep(0)
        assert held_to == [], "it waits for the reply"
        if terminal != "deadline":
            commit({"response": "A web app, to open in your browser." if terminal == "completed" else "",
                    "status": terminal, "delivery_state": "completed" if terminal == "completed" else "failed"})
        await carrying_out._UNDER_WAY[request.id]

    asyncio.run(turn())
    assert request.id not in carrying_out._REPLY
    if terminal == "completed":
        assert held_to == ["A web app, to open in your browser."]
    else:
        assert not held_to and request.stands == SET_ASIDE and request.now


def test_a_turn_that_takes_a_request_up_as_work_has_done_what_it_says(monkeypatch):
    """LIVE 28 November 2026 every turn that began a work ended "requested_effect_observed_but_unconfirmed", logged as a fault:
    what it did, begin the work, was recorded as only asserted."""
    from core.conversation import surface_disposition
    from interface.routes import chat_carrying_out as chat

    receipts = []
    monkeypatch.setattr(surface_disposition, "record_tool_receipt", lambda name, **how: receipts.append(how))
    monkeypatch.setattr("core.conversation.turn_evidence_custody.record_turn_grounding", lambda text: None)
    chat._recorded("Make me a map.", {"status": "started"}, ok=True)
    chat._recorded("Make me a map.", {"status": "not_started"}, ok=False)
    assert [(r["ok"], r["effect_observed"]) for r in receipts] == [(True, True), (False, False)]
