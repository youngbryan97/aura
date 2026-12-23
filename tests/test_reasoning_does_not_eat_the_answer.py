"""A thinking model's budget is spent twice; the ceiling has to know that.

LIVE, 2026-08-27: a question about a number sequence planned at
``max_tokens=1536`` served 1,469 characters and stopped mid-paragraph, before
the part the person had asked for. Under one character per token is not prose;
the reasoning channel had taken the rest of the budget.
"""

from __future__ import annotations

import pytest

from core.brain.llm import thinking_reserve


@pytest.fixture(autouse=True)
def _clean() -> None:
    thinking_reserve.forget()
    yield
    thinking_reserve.forget()


def test_nothing_is_reserved_before_anything_is_measured() -> None:
    assert thinking_reserve.reserve_tokens() == 0
    thinking_reserve.record_reasoning_cost(
        reasoning_chars=4000, surface_chars=400, generated_tokens=1200
    )
    assert thinking_reserve.reserve_tokens() == 0


def test_the_reserve_is_what_reasoning_has_cost() -> None:
    # Four fifths of every generation went to the private channel.
    for _ in range(20):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=4000, surface_chars=1000, generated_tokens=1000
        )
    assert thinking_reserve.reserve_tokens() == 800


def test_the_ratio_comes_from_the_generation_not_from_a_constant() -> None:
    # Same character split, half the tokens: a denser tokenizer must halve the
    # reserve without an edit anywhere.
    for _ in range(20):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=4000, surface_chars=1000, generated_tokens=500
        )
    assert thinking_reserve.reserve_tokens() == 400


def test_a_generation_that_did_not_think_costs_nothing() -> None:
    for _ in range(20):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=0, surface_chars=1500, generated_tokens=400
        )
    assert thinking_reserve.reserve_tokens() == 0


def test_the_window_forgets_an_older_model() -> None:
    for _ in range(200):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=9000, surface_chars=1000, generated_tokens=1000
        )
    for _ in range(200):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=1000, surface_chars=9000, generated_tokens=1000
        )
    assert thinking_reserve.reserve_tokens() == 100


def test_rubbish_readings_are_dropped_rather_than_counted() -> None:
    for _ in range(20):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=-1, surface_chars=0, generated_tokens=0
        )
        thinking_reserve.record_reasoning_cost(
            reasoning_chars="x", surface_chars=None, generated_tokens=1
        )
    assert thinking_reserve.observations() == 0
    assert thinking_reserve.reserve_tokens() == 0


def test_the_worker_widens_the_ceiling_only_while_thinking() -> None:
    from core.brain.llm.mlx_worker import _reasoning_reserve_tokens

    assert _reasoning_reserve_tokens() == 0
    for _ in range(20):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=2000, surface_chars=2000, generated_tokens=800
        )
    assert _reasoning_reserve_tokens() == 400


def test_a_budget_that_ran_out_thinking_is_a_proof_not_a_sample() -> None:
    """One observation is enough, because waiting means every one fails first.

    The only generations that open the private channel are the ones this
    reserve exists to rescue, so a window of them can only accumulate through
    failures.
    """

    assert thinking_reserve.reserve_tokens() == 0
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=896)
    assert thinking_reserve.reserve_tokens() == 896


def test_the_proof_keeps_the_largest_budget_that_was_still_too_small() -> None:
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=512)
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=1280)
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=768)
    assert thinking_reserve.reserve_tokens() == 1280


def test_the_window_wins_when_it_measures_more_than_the_proof() -> None:
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=100)
    for _ in range(20):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=4000, surface_chars=1000, generated_tokens=2000
        )
    assert thinking_reserve.reserve_tokens() == 1600


def test_rubbish_proofs_are_dropped() -> None:
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=-5)
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens="x")
    assert thinking_reserve.reserve_tokens() == 0


def test_forgetting_drops_the_proof_as_well_as_the_window() -> None:
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=2048)
    assert thinking_reserve.reserve_tokens() == 2048
    thinking_reserve.forget()
    assert thinking_reserve.reserve_tokens() == 0


def test_only_a_generation_that_thought_teaches_the_window() -> None:
    """A percentile over mostly-zeros is zero."""

    from pathlib import Path as _Path

    body = _Path("core/brain/llm/mlx_worker.py").read_text()
    start = body.index("reasoning_chars=len(native_channels.reasoning),")
    window = body[start - 700 : start]
    assert "if native_thinking is True:" in window


def test_an_answer_that_died_part_way_through_teaches_the_reserve() -> None:
    """The commoner failure, which taught it nothing for a long time.

    A generation can run out of budget while still inside the private channel
    and return no answer at all — that was recorded. It can also close the
    channel, start the answer, and die part-way through it, which is what
    happens to most questions worth thinking about. Live on 2026-08-28 a
    thinking generation spent all 1,024 of its tokens, covered neither part of
    a two-part question, and returned 1,058 characters; the reserve that
    exists to widen the budget for exactly that stood at zero.

    One proof is enough, because the generations that open the channel are the
    ones the reserve is for: waiting for a window of them means every one of
    them fails first.
    """

    from core.brain.llm import thinking_reserve

    thinking_reserve.forget()
    assert thinking_reserve.reserve_tokens() == 0

    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=1024)
    assert thinking_reserve.reserve_tokens() == 1024
    assert thinking_reserve.proved_insufficient() == 1024

    # A later, smaller failure does not lower what has already been proved.
    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=512)
    assert thinking_reserve.reserve_tokens() == 1024


def test_a_proof_written_by_another_process_reaches_this_one() -> None:
    """The runtime runs more than one worker, each its own process.

    The store was read once at startup and never again, so a proof paid for
    by a failed generation in one worker never reached the worker beside it
    — and never reached anything already running, which is every process that
    matters: the proof is written the moment a turn fails and wanted on the
    turn after. Live on 2026-08-28 the store held 1,024 and the generation
    that needed it was still budgeted at 1,024.
    """

    import json

    from core.brain.llm import thinking_reserve

    thinking_reserve.forget()
    assert thinking_reserve.reserve_tokens() == 0

    target = thinking_reserve._store_path()
    assert target is not None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"proved_insufficient": 2048}))

    # No restart, no reload call: asking is enough.
    assert thinking_reserve.reserve_tokens() == 2048

    # And a store that has not changed is not read again for nothing.
    before = thinking_reserve._last_seen_store_mtime
    assert thinking_reserve.reserve_tokens() == 2048
    assert thinking_reserve._last_seen_store_mtime == before


def test_a_process_that_learned_nothing_cannot_erase_a_proof() -> None:
    """Every process holds the whole document and rewrites all of it.

    So the last writer won, and live on 2026-08-28 the last writer was a
    worker that had just started: proved_insufficient went from 1,024 back to
    zero across a restart, and the next thinking generation died the same way
    the proof had been paid for.
    """

    import json

    from core.brain.llm import thinking_reserve

    thinking_reserve.forget()
    target = thinking_reserve._store_path()
    assert target is not None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps({"proved_insufficient": 1024, "decode_rates": {"": [[64, 9.0]]}})
    )

    # A process that has learned nothing saves. It must not lower the proof.
    assert thinking_reserve.save()
    assert json.loads(target.read_text())["proved_insufficient"] == 1024

    # And the readings it did not take are still there behind its own.
    thinking_reserve.record_decode_rate(generated_tokens=100, elapsed_s=10.0)
    assert thinking_reserve.save()
    stored = json.loads(target.read_text())
    unnamed_rates = stored["decode_rates"].get("", [])
    assert [64, 9.0] in unnamed_rates
    assert [100, 10.0] in unnamed_rates


def test_a_higher_proof_still_wins_over_the_stored_one() -> None:
    """Merging is a maximum, not a preference for whatever was on disk."""

    import json

    from core.brain.llm import thinking_reserve

    thinking_reserve.forget()
    target = thinking_reserve._store_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"proved_insufficient": 512}))

    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=2048)
    assert json.loads(target.read_text())["proved_insufficient"] == 2048


def test_a_token_budget_the_clock_cannot_pay_for_is_cut() -> None:
    """The timeout and the budget came from two tables and were never compared.

    On this hardware the model decodes about ten tokens a second, so a
    1,024-token budget wants a hundred seconds before prefill and was handed
    out beside a deadline of about half that. The turn ended live as "Request
    deadline reached at token 1188", a sentence stopped in the middle, and a
    runtime that named the token budget as the thing that ran out.
    """

    from core.brain.inference_gate import InferenceGate
    from core.brain.llm import thinking_reserve

    thinking_reserve.forget()
    # Ten tokens a second, measured.
    for _ in range(12):
        thinking_reserve.record_decode_rate(generated_tokens=100, elapsed_s=10.0)

    # A hundred seconds of work into a hundred seconds of clock: untouched.
    assert InferenceGate._tokens_the_clock_can_deliver(1000, seconds=100.0) == 1000
    # Into half that clock: halved.
    assert InferenceGate._tokens_the_clock_can_deliver(1000, seconds=50.0) == 500
    # It only ever lowers: a generous clock does not raise the lane's budget.
    assert InferenceGate._tokens_the_clock_can_deliver(1000, seconds=10_000.0) == 1000


def test_an_unmeasured_rate_cuts_nothing() -> None:
    """A budget cut on a rate nobody measured is a guess with a number on it."""

    from core.brain.inference_gate import InferenceGate
    from core.brain.llm import thinking_reserve

    thinking_reserve.forget()
    assert InferenceGate._tokens_the_clock_can_deliver(4096, seconds=1.0) == 4096


def test_the_clock_covers_the_reserve_the_worker_will_add() -> None:
    """The gate sizes the clock; the worker adds the reserve afterwards.

    So the clock was priced for the budget the gate asked for while up to
    twice that many tokens were decoded against it, and the extra was exactly
    the room the reserve had been raised to provide. Live on 2026-08-28 the
    answer arrived correct and stopped at "1." — the first list item.
    """

    from core.brain.inference_gate import InferenceGate
    from core.brain.llm import thinking_reserve

    thinking_reserve.forget()
    assert InferenceGate._reasoning_reserve() == 0

    thinking_reserve.record_budget_that_ran_out_thinking(budget_tokens=1024)
    assert InferenceGate._reasoning_reserve() == 1024


def test_reasoning_evidence_belongs_only_to_the_model_that_produced_it() -> None:
    cortex = "/models/Aura-Qwen3.8-27B"
    brainstem = "/models/Qwen3.5-9B"

    thinking_reserve.record_budget_that_ran_out_thinking(
        budget_tokens=1024, model=cortex
    )
    for _ in range(20):
        thinking_reserve.record_reasoning_cost(
            reasoning_chars=4000,
            surface_chars=1000,
            generated_tokens=2000,
            model=cortex,
        )

    assert thinking_reserve.reserve_tokens(cortex) == 1600
    assert thinking_reserve.proved_insufficient(cortex) == 1024
    assert thinking_reserve.observations(cortex) == 20
    assert thinking_reserve.reserve_tokens(brainstem) == 0
    assert thinking_reserve.reserve_tokens() == 0


def test_legacy_unnamed_reasoning_proof_does_not_contaminate_a_named_model() -> None:
    import json

    target = thinking_reserve._store_path()
    assert target is not None
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        json.dumps(
            {
                "proved_insufficient": 4025,
                "reasoning_tokens": [4000] * 20,
            }
        )
    )

    assert thinking_reserve.reserve_tokens("/models/Aura-Qwen3.8-27B") == 0
    assert thinking_reserve.reserve_tokens() == 4025


def test_answer_clock_prices_only_the_private_channel_worker_will_open() -> None:
    from core.brain.inference_gate import InferenceGate
    from core.runtime.structured_input import A_CLOSED_QUESTIONS_FLOOR

    cortex = "/models/Aura-Qwen3.8-27B"
    thinking_reserve.record_budget_that_ran_out_thinking(
        budget_tokens=1024, model=cortex
    )

    # An ordinary render closes native thinking in the worker. Its clock must
    # not price the private-channel reserve merely because this model has one.
    assert (
        InferenceGate._reasoning_reserve_for_generation(
            model=cortex,
            final_user_surface=True,
            completion_floor=A_CLOSED_QUESTIONS_FLOOR,
            budget_tokens=512,
        )
        == 0
    )
    # A generation that actually owns unresolved computation opens the channel
    # and receives this checkpoint's measured reserve.
    #
    # The zero is stated rather than defaulted, because it stopped meaning what
    # it meant when this was written. It read "no deadline, so the time veto
    # does not apply"; affordability now has one owner, and that owner refuses
    # a channel it cannot price, so zero reads "no clock". This call site is
    # the estimate that computes the deadline and therefore cannot be given
    # one — the case the role question has to answer on its own.
    assert (
        InferenceGate._reasoning_reserve_for_generation(
            model=cortex,
            final_user_surface=True,
            completion_floor=A_CLOSED_QUESTIONS_FLOOR + 1,
            budget_tokens=2048,
            seconds_remaining=0.0,
        )
        == 1024
    )
    # The same generation carrying on a reply already begun starts in the reply, so no channel opens and none is priced.
    # LIVE 23 December 2026: 7,626 tokens set aside for one left 566 to finish a long answer in.
    assert (
        InferenceGate._reasoning_reserve_for_generation(
            model=cortex,
            final_user_surface=True,
            completion_floor=A_CLOSED_QUESTIONS_FLOOR + 1,
            budget_tokens=2048,
            continues_a_reply=True,
        )
        == 0
    )


def test_a_long_budget_is_priced_on_long_runs() -> None:
    """Decoding slows as it goes, so short runs are the wrong evidence.

    The fallback pooled every run long enough to time, on the reasoning that a
    short one amortises its prefill over fewer tokens and is therefore the
    slower per token. This runtime measures the opposite: short runs reach
    eleven to thirty-five tokens a second and a thousand-token run managed
    ten, because the cache being attended over keeps growing.

    Live on 2026-08-28 that put 1,536 tokens at 95 seconds, the deadline was
    set to 99, and the generation was cut at 1,182 with the answer half
    written.
    """

    from core.brain.llm import thinking_reserve

    thinking_reserve.forget()
    # Plenty of fast short runs, and a handful of slow long ones — the shape
    # this runtime actually has.
    for _ in range(30):
        thinking_reserve.record_decode_rate(generated_tokens=50, elapsed_s=2.0)
    for _ in range(4):
        thinking_reserve.record_decode_rate(generated_tokens=1000, elapsed_s=100.0)

    # Nothing is comparable to 1,536 tokens, so the fallback decides. It must
    # answer with the ten-a-second the long runs measured, not the
    # twenty-five-a-second of the short ones.
    priced = thinking_reserve.seconds_to_decode(1536)
    assert priced > 0
    assert 9.0 <= 1536 / priced <= 11.0, f"{1536 / priced:.1f} tok/s"
