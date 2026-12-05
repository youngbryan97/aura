"""Tests for the internal STaR/RLVR reasoning self-improvement flywheel."""
from __future__ import annotations

import asyncio

import pytest

from core.brain.reasoning_self_improvement import ReasoningSelfImprovement, training_cohort_sha256


@pytest.fixture(autouse=True)
def admitted_test_domain(monkeypatch):
    """Unit tests isolate trace mechanics from the live Foundry service."""

    monkeypatch.setattr(
        ReasoningSelfImprovement,
        "_domain_admitted",
        staticmethod(lambda _task_type: True),
    )


@pytest.fixture
def si(tmp_path):
    return ReasoningSelfImprovement(tmp_path / "traces.json", min_confidence=0.7)


def test_records_verified_cacheable_win(si):
    assert si.record_win("compute 12 * 12", "math", answer="144", confidence=0.95, mode="deep", verified=True)
    assert si.pending_count() == 1
    ex = si.export_training_examples()
    assert ex[0]["prompt"] == "compute 12 * 12" and ex[0]["completion"] == "144"


def test_rejects_unverified_low_conf_and_source_dependent(si):
    assert si.record_win("q", "math", answer="x", confidence=0.95, mode="deep", verified=False) is False
    assert si.record_win("q", "math", answer="x", confidence=0.3, mode="deep", verified=True) is False
    assert si.record_win("q", "repo_audit", answer="core/x.py", confidence=0.95, mode="deep", verified=True) is False
    assert si.pending_count() == 0


def test_dedup_uses_the_exact_verified_problem(si):
    si.record_win("Convert 'A B'", "math", answer="1", confidence=0.9, mode="deep", verified=True)
    si.record_win("Convert 'A B'", "math", answer="1", confidence=0.9, mode="deep", verified=True)
    assert si.pending_count() == 1
    si.record_win("Convert 'a  b'", "math", answer="2", confidence=0.9, mode="deep", verified=True)
    assert si.pending_count() == 2


def test_disabled_by_flag(tmp_path, monkeypatch):
    monkeypatch.setenv("AURA_REASONING_SELF_IMPROVEMENT", "0")
    s = ReasoningSelfImprovement(tmp_path / "t.json")
    assert s.record_win("p", "math", answer="ans", confidence=0.9, mode="deep", verified=True) is False


def test_maybe_improve_insufficient(si):
    si.record_win("p", "math", answer="ans", confidence=0.9, mode="deep", verified=True)
    result = asyncio.run(si.maybe_improve(min_traces=64))
    assert result["status"] == "insufficient_traces"


def test_maybe_improve_feeds_and_marks(si, monkeypatch):
    # Avoid touching the real LoRA governor / psutil.
    import core.adaptation.online_lora_governor as gov

    class _FakeGov:
        def active_lora_processes(self):
            return []

    monkeypatch.setattr(gov, "get_online_lora_governor", lambda: _FakeGov())

    for i in range(3):
        si.record_win(f"problem {i}", "math", answer=str(i), confidence=0.9, mode="deep", verified=True)

    fed = {}

    async def _feed(examples):
        fed["n"] = len(examples)
        return {"ok": True, "fed": len(examples), "cohort_sha256": training_cohort_sha256(examples)}

    result = asyncio.run(si.maybe_improve(min_traces=2, feed_fn=_feed))
    assert result["status"] == "fed"
    assert result["count"] == 3
    assert fed["n"] == 3
    assert si.pending_count() == 0  # all marked fed


def test_persistence_round_trip(tmp_path):
    path = tmp_path / "persist.json"
    s1 = ReasoningSelfImprovement(path)
    s1.record_win("durable", "code", answer="def f(): return 1", confidence=0.9, mode="deep", verified=True)
    s2 = ReasoningSelfImprovement(path)
    assert s2.pending_count() == 1


def test_max_traces_bounded(tmp_path):
    s = ReasoningSelfImprovement(tmp_path / "t.json", max_traces=64)
    for i in range(200):
        s.record_win(f"p{i}", "math", answer=str(i), confidence=0.9, mode="fast", verified=True)
    assert len(s._traces) <= 64
    assert s.stats()["evicted"] > 0


def test_only_the_confirmed_cohort_is_retired_while_new_traces_arrive(si, monkeypatch):
    import threading

    from core.adaptation import online_lora_governor as gov

    checking_threads = []

    class Governor:
        def active_lora_processes(self):
            checking_threads.append(threading.get_ident())
            return []

    monkeypatch.setattr(gov, "get_online_lora_governor", Governor)

    async def scenario():
        owner = threading.get_ident()
        assert await asyncio.to_thread(si.record_win, "original", "math", answer="1", confidence=0.9,
                                       mode="deep", verified=True)

        async def feed(batch):
            assert [each["prompt"] for each in batch] == ["original"]
            assert await si.maybe_improve(min_traces=1) == {"status": "feed_in_progress"}
            assert await asyncio.to_thread(si.record_win, "new", "math", answer="2", confidence=0.9,
                                           mode="deep", verified=True)
            return {"ok": True, "fed": 1, "cohort_sha256": training_cohort_sha256(batch)}

        assert (await si.maybe_improve(min_traces=1, feed_fn=feed))["status"] == "fed"
        assert checking_threads and checking_threads[0] != owner
        assert [example["prompt"] for example in si.export_training_examples()] == ["new"]

    asyncio.run(scenario())


def test_verified_training_dataset_is_idempotent_across_writers(tmp_path):
    import json

    from core.adaptation.finetune_pipe import FinetunePipe

    first, second = FinetunePipe(str(tmp_path)), FinetunePipe(str(tmp_path))
    left = {"prompt": "Find the area of this 2 by 4 rectangle.", "completion": "8", "task_type": "math"}
    right = {"prompt": "Return the first x after y.", "completion": "x", "task_type": "code"}

    async def scenario():
        assert await asyncio.gather(
            first.record_verified_reasoning([left, right]),
            second.record_verified_reasoning([right]),
        ) == [2, 1]

    asyncio.run(scenario())
    rows = [json.loads(line) for line in first.dataset_path.read_text().splitlines()]
    assert len({row["_meta"]["verified_reasoning_sample_id"] for row in rows}) == len(rows) == 2
    assert {row["text"] for row in rows} == {
        f"User: {item['prompt']}\nAura: {item['completion']}" for item in (left, right)
    }


def test_optimizer_input_reopens_only_content_bound_reasoning_rows(tmp_path):
    import json

    from core.adaptation.finetune_pipe import FinetunePipe, verified_reasoning_examples

    pipe = FinetunePipe(str(tmp_path))
    example = {"prompt": "Add 2 and 2.", "completion": "4", "task_type": "math"}
    assert asyncio.run(pipe.record_verified_reasoning([example, {**example, "task_type": "logic"}])) == 2
    candidate = {"text": "unverified teacher response", "audit_verified": True}
    tampered = json.loads(pipe.dataset_path.read_text().splitlines()[0])
    tampered["text"] = "User: Add 2 and 2.\nAura: 5"
    with pipe.dataset_path.open("a") as stream:
        stream.write(json.dumps(candidate) + "\n")
        stream.write(json.dumps(tampered) + "\n")

    assert verified_reasoning_examples(pipe.dataset_path) == [{"text": "User: Add 2 and 2.\nAura: 4"}]


def test_a_wrong_cohort_ack_preserves_the_verified_trace(si, monkeypatch):
    import core.adaptation.online_lora_governor as gov

    class Governor:
        def active_lora_processes(self):
            return []

    monkeypatch.setattr(gov, "get_online_lora_governor", Governor)
    assert si.record_win("original", "math", answer="1", confidence=0.9, mode="deep", verified=True)

    async def wrong_cohort(_batch):
        return {"ok": True, "fed": 1, "cohort_sha256": training_cohort_sha256([])}

    result = asyncio.run(si.maybe_improve(min_traces=1, feed_fn=wrong_cohort))
    assert result["status"] == "feed_unconfirmed"
    assert si.pending_count() == 1


def test_a_revoked_verifier_domain_is_excluded_at_training_read(tmp_path):
    from core.adaptation.finetune_pipe import FinetunePipe, verified_reasoning_examples

    pipe = FinetunePipe(str(tmp_path))
    examples = [{"prompt": "add", "completion": "4", "task_type": "math"},
                {"prompt": "which branch", "completion": "left", "task_type": "code"}]
    assert asyncio.run(pipe.record_verified_reasoning(examples)) == 2
    assert verified_reasoning_examples(pipe.dataset_path, admitted=lambda task: task == "math") == [
        {"text": "User: add\nAura: 4"},
    ]
