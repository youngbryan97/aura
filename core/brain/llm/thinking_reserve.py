"""What the private reasoning channel costs, measured rather than assumed.

A thinking model spends its output budget twice: once on reasoning nobody
reads, then on the answer. Callers size ``max_tokens`` against the answer,
because that is the part they can picture. The worker enforces it against
everything the model emits.

LIVE, 2026-08-27: a question about a number sequence was planned at
``max_tokens=1536`` and served 1,469 characters — a shade under one character
per token, which no prose reaches. The reasoning channel had taken the rest,
and the answer stopped mid-paragraph before it reached the part the person had
actually asked for. The failure lands on hard questions only, because those are
the ones that reason.

The worker already records ``native_thinking_private_chars`` on every
generation and nothing read it. This is the reader. It holds no assumed
constants: the characters-per-token ratio comes from the generation it is
measuring, and the reserve is a percentile of what reasoning has cost so far.
With too few observations to express that percentile it reserves nothing,
because a guess dressed as a measurement is worse than an honest zero — and
the runtime generates often enough that the window fills within minutes.
"""

from __future__ import annotations

import json
import logging
import math
from collections import deque
from pathlib import Path
from typing import Any

from core.runtime.lockdep import checked_lock

#: Debug only. Every measurement here is dropped rather than recorded when its
#: input will not convert, and a reserve that quietly learns from fewer samples
#: than it was given is a reserve nobody can audit.
logger = logging.getLogger("LLM.ThinkingReserve")

#: The smallest window in which a 90th percentile is a real observation rather
#: than a restatement of the largest sample.
_ENOUGH_TO_EXPRESS_A_PERCENTILE = 10

#: How far back reserves are learned from. Long enough to cover a mix of
#: question kinds, short enough that a model swap is forgotten quickly.
_WINDOW = 128

_PERCENTILE = 0.9

# Kept as the unnamed window for compatibility with older local callers that
# explicitly inspect/reset process state. Named models never share it.
_observed: deque[int] = deque(maxlen=_WINDOW)
_observed_by_model: dict[str, deque[int]] = {}

#: The channel budgets the decoder closed a generation's private channel at before the model had, by model, each with
#: when: what reasoning cost MORE than, a censored reading beside the window's exact ones. Counted as exact, the cut
#: readings set the reserve at the bound that cut them: LIVE 27 November 2026, 18 of the cortex's 128 readings were
#: 360 to 372 tokens, generations closed at a 368-token bound, and the window's 90th percentile stood at 371.
_cut_short_by_model: dict[str, deque[tuple[int, float]]] = {}
#: A cut just recorded for a model, whose generation's own spend the window is not to read as what reasoning cost.
_cut_pending: dict[str, int] = {}

#: The largest budget a generation has been given and still not finished
#: thinking inside. Unlike the window this is a proof rather than a sample: the
#: channel demonstrably needs more than this, so one observation is enough and
#: no percentile applies.
_proved_insufficient_by_model: dict[str, int] = {}

#: Observed decode rates in tokens per second, so the time a budget needs can
#: be worked out rather than assumed. The rate moves with the model, the
#: quantisation and what else is on the GPU, none of which a constant tracks.
#: Each entry is (tokens generated, tokens per second). The length is kept
#: because a short generation does not predict a long one: it decodes over a
#: shorter context, spends proportionally more of its time on the prompt, and
#: reads faster per token than the run it is being used to size.
#: Kept per model. One window for all of them let a 9B's rate size a 27B's
#: budget: the smaller model decodes at fifteen tokens a second and the larger
#: at half that, so a turn on the big model was given a clock sized for the
#: small one, ran past it, and was aborted with everything it had written
#: discarded. LIVE 2026-08-30, three times on one question.
_rates: dict[str, deque[tuple[int, float]]] = {}

#: What to call a reading nobody named a model for.
_ANY_MODEL = ""


def _model_key(model: str | None) -> str:
    """The checkpoint a reading belongs to: its own name, whether the caller gave that or the path it was loaded from.

    The worker files what thinking costs under the path of the model it loaded, and the answer clock asks for it by the
    model's name. LIVE 21 December 2026 the 27B's 256 readings stood under the path, where they price its thinking at
    7,626 tokens; asked by name they came back as none, 0. The clock gave a competition question 148 seconds, and the
    decoder shut the thinking at 1,691 tokens to fit it. Alone, with room, the same model used a median of 13,963 on
    the questions of that kind it finished.

    A Hugging Face cache path ends in a revision, so there the repository names the checkpoint.
    """
    given = str(model or _ANY_MODEL).rstrip("/")
    parts = given.split("/")
    if len(parts) > 2 and parts[-2] == "snapshots" and parts[-3].startswith("models--"):
        return parts[-3].rsplit("--", 1)[-1]
    return parts[-1]


def _reasoning_window_for(model: str | None) -> deque[int]:
    """Reasoning-cost readings owned by exactly one checkpoint identity."""

    name = _model_key(model)
    if name == _ANY_MODEL:
        return _observed
    held = _observed_by_model.get(name)
    if held is None:
        held = deque(maxlen=_WINDOW)
        _observed_by_model[name] = held
    return held


def _cut_short_for(model: str | None) -> deque[tuple[int, float]]:
    name = _model_key(model)
    held = _cut_short_by_model.get(name)
    if held is None:
        held = deque(maxlen=_WINDOW)
        _cut_short_by_model[name] = held
    return held


def _window_for(model: str) -> deque[tuple[int, float]]:
    """This model's readings, made on first use."""
    name = _model_key(model)
    held = _rates.get(name)
    if held is None:
        held = deque(maxlen=_WINDOW)
        _rates[name] = held
    return held

_lock = checked_lock("brain.llm.thinking_reserve")

#: Taking back earlier measurements happens once, on first use, because the
#: state root is not ready at import time.
_restored = False

#: How many new readings before they are written down again. Every reading is
#: cheap and the write is not, and losing the last few costs a few seconds of
#: cold start rather than anything a person sees.
_WRITE_EVERY = 25
_since_write = 0


def record_reasoning_cost(
    *,
    reasoning_chars: int,
    surface_chars: int,
    generated_tokens: int,
    model: str = "",
) -> None:
    """Log what one generation spent on its private channel.

    The characters-per-token ratio is taken from this generation rather than
    assumed, so a change of tokenizer needs no edit here.
    """

    try:
        reasoning = max(0, int(reasoning_chars))
        surface = max(0, int(surface_chars))
        tokens = max(0, int(generated_tokens))
    except (TypeError, ValueError) as exc:
        logger.debug("Reasoning cost inputs are not numbers, recording no sample: %s", exc)
        return
    total_chars = reasoning + surface
    if total_chars <= 0 or tokens <= 0:
        return
    spent = int(round(tokens * (reasoning / total_chars)))
    with _lock:
        if _cut_pending.pop(_model_key(model), None) is not None:
            return  # cut short: what it spent is not what reasoning cost, and its reading is the cut's
        _reasoning_window_for(model).append(max(0, spent))
    _written_down()


def record_channel_cut_short(*, budget_tokens: int, model: str = "") -> None:
    """The decoder closed the private channel at this budget before the model had: what reasoning cost was more.

    A censored reading. The same generation's spend is left out of the window, which would read it as an exact cost
    at the bound that cut it. Recorded before that spend is, by the generation that was cut.
    """
    try:
        budget = int(budget_tokens)
    except (TypeError, ValueError) as exc:
        logger.debug("Cut budget is not a number, recording no reading: %s", exc)
        return
    if budget <= 0:
        return
    import time

    with _lock:
        _cut_short_for(model).append((budget, round(time.time(), 3)))
        _cut_pending[_model_key(model)] = budget
    _written_down()


def _what_reasoning_costs(model: str | None) -> int:
    """What the private channel costs at _PERCENTILE, from exact readings and readings cut short, by the product-limit
    estimate of Kaplan and Meier (1958), which takes a cut reading as "more than this"; 0 with too few readings. The
    caller holds ``_lock``.

    Where the cut readings leave more than 1 - _PERCENTILE of generations still thinking past every reading, the
    quantile lies past all of them, and what is given is twice the largest: the doubling search for a bound nothing yet
    reaches (Bentley and Yao, 1976). Each generation it is too small for is a cut reading at it, and the next doubles.
    """
    exact = list(_reasoning_window_for(model))
    cut = [budget for budget, _at in _cut_short_for(model)]
    if len(exact) + len(cut) < _ENOUGH_TO_EXPRESS_A_PERCENTILE:
        return 0
    if not cut:
        seen = sorted(exact)
        return max(0, seen[min(len(seen) - 1, int(_PERCENTILE * len(seen)))])
    at_risk = len(exact) + len(cut)
    surviving = 1.0
    ended: dict[int, int] = {}
    for value in exact:
        ended[value] = ended.get(value, 0) + 1
    censored: dict[int, int] = {}
    for value in cut:
        censored[value] = censored.get(value, 0) + 1
    for value in sorted(set(ended) | set(censored)):
        # At a tie a reading that ended is counted before one cut there, as the estimate is conventionally taken.
        finished = ended.get(value, 0)
        if finished:
            surviving *= 1.0 - finished / at_risk
            if surviving <= 1.0 - _PERCENTILE + 1e-12:
                return max(0, value)
        at_risk -= finished + censored.get(value, 0)
    return 2 * max([*exact, *cut])


def record_budget_that_ran_out_thinking(
    *, budget_tokens: int, model: str = ""
) -> None:
    """A thinking generation spent this budget and still had not finished.

    Two shapes of the same failure. The budget can run out while the model is
    still inside the private channel, leaving no answer at all; or the channel
    can close, the answer start, and the budget die part-way through it. The
    second is much the commoner and was not recorded for a long time, so the
    reserve learned nothing from the failures it exists to prevent.

    Either way this is not a sample of what reasoning costs. It is a proof
    that reasoning cost more than this, and a proof needs no percentile and no
    second opinion — which matters, because the generations that open the
    channel are the ones this reserve is for, and waiting for a window of them
    to accumulate means every one of them fails first.
    """

    try:
        spent = max(0, int(budget_tokens))
    except (TypeError, ValueError) as exc:
        logger.debug("Spent budget is not a number, recording no sample: %s", exc)
        return
    with _lock:
        name = _model_key(model)
        _proved_insufficient_by_model[name] = max(
            _proved_insufficient_by_model.get(name, 0), spent
        )
    save()


#: The smallest budget a thinking generation has been seen to finish inside,
#: by model. The companion to the proof above and monotone in the other
#: direction, so both survive being merged between processes: one takes the
#: maximum, one takes the minimum, and neither depends on which was read
#: first. :func:`proved_insufficient` reads them together.
_finished_within_by_model: dict[str, int] = {}


def record_budget_that_finished_thinking(
    *, budget_tokens: int, model: str = ""
) -> None:
    """A thinking generation closed its channel and finished inside this budget.

    The other half of the proof above, and it was missing, so the threshold
    could only ever rise.

    LIVE, 2026-09-08: the 27B's proof stood at 6,322 tokens, set by one
    generation that ran away inside the channel. Ordinary turns are budgeted
    at 512 to 1,345, and the gate that decides whether the private channel
    opens refuses whenever the budget is no larger than the proof — so no
    ordinary turn could ever think again. The model did its working in the
    visible answer instead, ran out of tokens there, and a question about
    daylight was published with a wrong number at the top and its correction
    two thousand characters below.

    A proof that can only be confirmed is not a proof. A generation that
    finished inside B shows that the largest budget known to be too small is
    smaller than B, and the threshold comes down to say so.
    """

    try:
        spent = max(0, int(budget_tokens))
    except (TypeError, ValueError) as exc:
        logger.debug("Spent budget is not a number, recording no sample: %s", exc)
        return
    if spent <= 0:
        return
    with _lock:
        name = _model_key(model)
        held = _finished_within_by_model.get(name, 0)
        _finished_within_by_model[name] = spent if held <= 0 else min(held, spent)
    save()


#: Prefill rates, as (prompt_chars, chars_per_second) pairs. Beside the decode
#: rates because they are the same kind of fact about the same generations.
_read_rates: list[tuple[int, float]] = []

#: What a turn spends AFTER the model stops decoding: stabilizing, shaping,
#: classifying, persisting, emitting a receipt, writing the response. Declared
#: here beside the other measured windows so save, restore and reset all see
#: it — the first version of this lived at the bottom of the file and none of
#: the three did.
_delivery_costs: deque[float] = deque(maxlen=_WINDOW)

#: When the store was last read, so a proof another process wrote is taken
#: back without re-reading a file that has not changed.
_last_seen_store_mtime: int = -1


def _restore_once() -> None:
    """Take back what earlier processes measured, the first time anyone asks."""

    global _restored
    with _lock:
        if _restored:
            return
        _restored = True
    load()


def _written_down() -> None:
    """Write the measurements out every so often, not on every reading."""

    global _since_write
    with _lock:
        _since_write += 1
        due = _since_write >= _WRITE_EVERY
        if due:
            _since_write = 0
    if due:
        save()


def _take_back_any_newer_proof() -> None:
    """Re-read a proof another process has written since this one started.

    The runtime runs more than one worker, each its own process with its own
    copy of this module, and the store was read once at startup and never
    again. So a proof paid for by a failed generation in one worker never
    reached the worker beside it, and never reached anything already running
    — which is every process that matters, since the proof is written the
    moment a turn fails and read on the turn after.

    Cheap and safe to repeat: the file is consulted only when it has changed,
    and what comes back is folded in as a maximum, so the same proof read
    twice says the same thing.
    """

    global _last_seen_store_mtime
    target = _store_path()
    if target is None:
        return
    try:
        stamp = target.stat().st_mtime_ns
    except OSError as exc:
        logger.debug("Proof file unreadable, taking nothing back: %s", exc)
        return
    with _lock:
        if stamp == _last_seen_store_mtime:
            return
        _last_seen_store_mtime = stamp
    try:
        stored = json.loads(target.read_text())
    except (OSError, ValueError, TypeError) as exc:
        logger.debug("Stored proof will not parse, taking nothing back: %s", exc)
        return
    with _lock:
        _merge_reasoning_measurements(stored)


def reserve_tokens(model: str = "") -> int:
    """Tokens to add to an answer budget so reasoning does not eat it.

    The larger of what the window has measured and what a generation has
    already proved to be too little. The window needs enough observations to
    carry a percentile; the proof needs one.
    """

    _restore_once()
    _take_back_any_newer_proof()
    with _lock:
        measured = _what_reasoning_costs(model)
    # The proof as proved_insufficient bounds it, below a budget since seen to be enough. Read raw, the 27B's stood at
    # 7,955, one runaway's, and once the channel could take the room added for it (1db7e4990) every thinking
    # generation was given a channel that size: LIVE 27 November 2026, 15:52, "Private channel bounded at 7955".
    return max(measured, proved_insufficient(model))


def measured_reserve_tokens(model: str = "") -> int:
    """What the private channel has been MEASURED to cost, and nothing else.

    :func:`reserve_tokens` is the larger of this and the standing proof, which
    is right for buying tokens — a budget should cover the worst thing seen.
    It is wrong for deciding whether the channel opens at all, because the
    proof only ever rose: one runaway generation set the 27B's at 6,322, no
    ordinary turn is budgeted above 1,345, and the gate refused every one of
    them for a fortnight. A veto that nothing can lift is not a veto, it is a
    switch someone left off.
    """

    _restore_once()
    with _lock:
        return _what_reasoning_costs(model)


def record_decode_rate(
    *, generated_tokens: int, elapsed_s: float, model: str = ""
) -> None:
    """Log how fast this generation actually decoded, and on what."""

    try:
        tokens = int(generated_tokens)
        seconds = float(elapsed_s)
    except (TypeError, ValueError) as exc:
        logger.debug("Decode rate inputs are not numbers, recording no sample: %s", exc)
        return
    if tokens <= 0 or not (seconds > 0.0) or seconds != seconds:
        return
    with _lock:
        _window_for(model).append((tokens, tokens / seconds))
    _written_down()


#: Below this a generation is mostly its prompt, and its per-token rate says
#: more about prefill than about decoding.
_LONG_ENOUGH_TO_TIME = 32


def seconds_to_decode(
    tokens: int, model: str = "", *, typical: bool = False
) -> float:
    """How long a budget of this many tokens takes, or 0.0 when unmeasured.

    Deliberately pessimistic: the tenth-percentile rate, because a deadline
    sized on the typical rate misses every generation slower than typical, and
    those are the long ones a deadline is about.

    Only generations of a comparable length count. Pooling them all lets a
    window full of short background prompts report a rate no long foreground
    turn reaches, which is a deadline sized on the wrong evidence.

    ``typical`` asks for the median rate instead of the slow tail, and the
    two callers need opposite tails. A deadline must assume writing will be
    slow or it cancels the long answers it exists to protect. A *reading*
    budget divides the same estimate the other way: assuming writing is
    slow buys more reading, so the pessimism that protects a deadline
    inflates a budget. Measured on this host, the slow tail put a
    457-token answer at 218 seconds and afforded 126,798 characters of
    prompt — while the turn it was sized for read 44,192 characters in
    83 seconds and decoded in 71. The budget could not fire.

    And it rises with the budget, which the comparable-length rule does not
    give on its own. "Comparable" is a *set* that shrinks as the budget
    grows, so its tenth percentile moves as readings drop out of it, and the
    answer moved the wrong way: measured on 512 readings, 101 tokens came
    back at 218.4 seconds and 102 tokens at 35.2, with 26 such steps below
    2,048. Anything sized on this — a deadline, a reading budget — then said
    a longer answer was cheaper than a shorter one. The estimate for a
    budget is now the slowest estimate for any budget it contains, so it can
    only rise, and it is never less pessimistic than the rule alone.
    """

    try:
        wanted = int(tokens)
    except (TypeError, ValueError) as exc:
        logger.debug("Token count is not a number, reporting no seconds: %s", exc)
        return 0.0
    if wanted <= 0:
        return 0.0
    _restore_once()
    with _lock:
        lengths = sorted(
            {length for window in _rates.values() for length, _rate in window}
        )
        recorded = sum(len(window) for window in _rates.values())
    key = (str(model or ""), wanted, recorded, typical)
    cached = _MONOTONE_CACHE.get(key)
    if cached is not None:
        return cached
    # A shorter budget can only be reached through a superset of readings,
    # so its estimate is the one to beat. The set only changes where a
    # reading enters or leaves it, which is at twice a recorded length.
    worst = _comparable_seconds_to_decode(wanted, model, typical=typical)
    if worst <= 0.0:
        # Zero means unmeasured, not instant. Lifting it to a shorter
        # budget's estimate would invent evidence for a budget that has
        # none, which is the reading this whole module exists to refuse.
        _MONOTONE_CACHE[key] = 0.0
        return 0.0
    ladder = sorted({2 * length for length in lengths if 2 * length < wanted})
    for step in ladder:
        earlier = _comparable_seconds_to_decode(step, model, typical=typical)
        if earlier > worst:
            worst = earlier
    if len(_MONOTONE_CACHE) > _MONOTONE_CACHE_ENTRIES:
        _MONOTONE_CACHE.clear()
    _MONOTONE_CACHE[key] = worst
    return worst


#: Monotone estimates are worked out over a ladder, so they are remembered
#: until a new reading changes the answer.
_MONOTONE_CACHE: dict[tuple[str, int, int, bool], float] = {}
_MONOTONE_CACHE_ENTRIES = 512


def _comparable_seconds_to_decode(
    tokens: int, model: str = "", *, typical: bool = False
) -> float:
    """The comparable-length estimate, before it is made to rise."""

    try:
        wanted = int(tokens)
    except (TypeError, ValueError) as exc:
        logger.debug("Token count is not a number, reporting no seconds: %s", exc)
        return 0.0
    if wanted <= 0:
        return 0.0
    _restore_once()
    with _lock:
        # Only runs of a comparable size. Half the wanted length is the
        # boundary because below it the prompt dominates the measurement.
        # This model's readings, and only this model's, where it has enough
        # of them. Falling back to everything is better than refusing to
        # estimate, and it is the reading that was wrong before — so it is
        # used only when the model itself has nothing to say.
        everything = [
            (length, rate) for window in _rates.values() for length, rate in window
        ]
        # A caller that named a model gets that model's readings. One that did
        # not gets all of them, which is what every caller got before and is
        # the right answer when there is nothing better to go on.
        mine = list(_window_for(model)) if model else everything
        comparable = sorted(rate for length, rate in mine if length * 2 >= wanted)
        if len(comparable) < _ENOUGH_TO_EXPRESS_A_PERCENTILE and model:
            comparable = sorted(
                rate for length, rate in everything if length * 2 >= wanted
            )
        if len(comparable) < _ENOUGH_TO_EXPRESS_A_PERCENTILE:
            # Nothing comparable, so anything not dominated by its prompt.
            #
            # This returned 0.0 — "unmeasured, extend nothing" — for every
            # budget worth extending. Measured live: forty readings held, and
            # ZERO of them comparable to a 1536-token budget, because this
            # runtime's generations are mostly nineteen to ninety-nine tokens.
            # The estimator was permanently silent for exactly the turns it
            # exists to protect, and they are rare partly BECAUSE the deadline
            # it could not extend kept cancelling them.
            #
            # The longest runs there are, rather than every run there is.
            #
            # The reasoning here used to be that a short run amortises its
            # prefill over fewer tokens and is therefore the slower per token,
            # so borrowing its rate would over-estimate and ask for more
            # deadline than needed. That is not what this runtime measures.
            # Decoding gets SLOWER as it goes, because the cache it attends
            # over keeps growing: short runs here reach eleven to thirty-five
            # tokens a second and a thousand-token run managed ten.
            #
            # So pooling them all under-priced exactly the budgets this is
            # asked about. Live on 2026-08-28 it put 1,536 tokens at 95
            # seconds — sixteen a second — the deadline was set to 99, and the
            # generation was cut at 1,182 tokens with the answer half-written.
            #
            # Taking the longest runs on record keeps the evidence as close to
            # the question as the readings allow, and the slow-end percentile
            # below still applies within them.
            longest = sorted(
                (
                    (length, rate)
                    for window in _rates.values()
                    for length, rate in window
                    if length >= _LONG_ENOUGH_TO_TIME
                ),
                key=lambda row: row[0],
                reverse=True,
            )[:_ENOUGH_TO_EXPRESS_A_PERCENTILE]
            comparable = sorted(rate for _length, rate in longest)
    if len(comparable) < _ENOUGH_TO_EXPRESS_A_PERCENTILE:
        return 0.0
    share = 0.5 if typical else (1.0 - _PERCENTILE)
    index = min(len(comparable) - 1, int(share * len(comparable)))
    rate = comparable[index]
    if not (rate > 0.0):
        return 0.0
    return wanted / rate





def record_read_rate(*, prompt_chars: int, elapsed_s: float) -> None:
    """Log how fast this generation actually read its prompt."""

    try:
        chars = int(prompt_chars)
        seconds = float(elapsed_s)
    except (TypeError, ValueError) as exc:
        logger.debug("Read rate inputs are not numbers, recording no sample: %s", exc)
        return
    if chars <= 0 or not (seconds > 0.0) or not math.isfinite(seconds):
        return
    with _lock:
        _read_rates.append((chars, chars / seconds))
        del _read_rates[:max(0, len(_read_rates) - _WINDOW)]
    _written_down()


#: Below this a prompt is mostly fixed overhead and its per-character rate says
#: more about starting up than about reading.
_BIG_ENOUGH_TO_TIME = 400


def seconds_to_read(prompt_chars: int) -> float:
    """How long a prompt of this size takes to read, or 0.0 when unmeasured.

    The other half of a generation, and on this hardware the larger half. A
    deadline built from decoding alone gives a turn time to say its answer and
    none to read the question: live on 2026-08-28 a six-kilobyte prompt was
    cancelled at 119.5 seconds of a 120-second prefill, having produced no
    tokens at all.

    Pessimistic in the same way and for the same reason as the decode rate, and
    silent in the same way when it has not been measured: an unmeasured rate
    extends no deadline.
    """

    try:
        wanted = int(prompt_chars)
    except (TypeError, ValueError) as exc:
        logger.debug("Prompt length is not a number, reporting no seconds: %s", exc)
        return 0.0
    if wanted <= 0:
        return 0.0
    _restore_once()
    with _lock:
        comparable = sorted(
            rate for size, rate in _read_rates if size * 2 >= wanted
        )
        if len(comparable) < _ENOUGH_TO_EXPRESS_A_PERCENTILE:
            # Nothing comparable, so anything big enough to time.
            #
            # The same blind spot the decode rate had: readings cluster at the
            # sizes a runtime actually generates, and the prompt sizes worth
            # asking about are far above them. Silence here meant a 47,000
            # character prompt cost nothing as far as any budget could tell.
            #
            # A smaller prompt spreads its fixed overhead over fewer
            # characters, so its per-character rate is the worse one and this
            # over-estimates rather than under-estimates. For a decision about
            # whether to TRIM that is the cautious side while the alternative
            # is three minutes of reading, and the levels are graded rather
            # than all-or-nothing.
            comparable = sorted(
                rate for size, rate in _read_rates if size >= _BIG_ENOUGH_TO_TIME
            )
    if len(comparable) < _ENOUGH_TO_EXPRESS_A_PERCENTILE:
        return 0.0
    index = min(len(comparable) - 1, int((1.0 - _PERCENTILE) * len(comparable)))
    rate = comparable[index]
    if not (rate > 0.0):
        return 0.0
    return wanted / rate


def proved_insufficient(model: str = "") -> int:
    """The largest budget a generation ran out of while still thinking.

    Bounded below anything that has since been seen to be enough. Without that
    the number could only rise: one runaway set the 27B's at 6,322 tokens and
    nothing in the runtime could ever bring it back, so the gate it feeds
    refused every ordinary turn from then on.
    """

    with _lock:
        proof = _proved_insufficient_by_model.get(_model_key(model), 0)
        enough = _finished_within_by_model.get(_model_key(model), 0)
    if enough > 0 and proof >= enough:
        return max(0, enough - 1)
    return proof


def observations(model: str = "") -> int:
    """How many generations the reserve is learned from."""

    with _lock:
        return len(_reasoning_window_for(model))


def _drop_what_was_learned() -> None:
    """Empty every window this process holds. The caller holds ``_lock``."""

    _observed.clear()
    _observed_by_model.clear()
    _cut_short_by_model.clear()
    _cut_pending.clear()
    _rates.clear()
    _read_rates.clear()
    _delivery_costs.clear()
    _proved_insufficient_by_model.clear()
    _finished_within_by_model.clear()
    # Keyed by how many readings there were, so a window emptied and refilled
    # to the same count would be answered from the old one.
    _MONOTONE_CACHE.clear()


def reset_for_test() -> None:
    """Start a test with nothing measured, taking back nothing already on disk.

    Every test process shares one state root, and the store there holds what
    earlier runs recorded. A gate test that never measured anything sized its
    Cortex deadline on twelve decode readings at ten tokens a second, left by
    some other test, and stretched its caller's 196 seconds to 443. Unlike
    ``forget`` this leaves the file alone; a proof written during the test is
    still taken back, because only the stamp already there is marked as read.
    """

    global _restored, _last_seen_store_mtime, _since_write
    try:
        target = _store_path()
    except RuntimeError:
        # not a failure: a test that made the runtime profile unreadable is torn down with it still so: no root, no
        # stamp to take.
        target = None
    try:
        stamp = target.stat().st_mtime_ns if target is not None else -1
    except OSError:
        # not a failure: no store yet is the usual case.
        stamp = -1
    with _lock:
        _drop_what_was_learned()
        _restored = True
        _last_seen_store_mtime = stamp
        _since_write = 0


def forget() -> None:
    """Drop what has been learned. For tests and for a model swap."""

    global _restored, _last_seen_store_mtime
    with _lock:
        _drop_what_was_learned()
        # And forget having read the store, or a re-read would take it back.
        _last_seen_store_mtime = -1
        # Stops THIS process taking the readings back on the next call.
        _restored = True
    # And removes them, which the line above does not do and the comment here
    # used to claim it did. A test named for forgetting the disk was checking
    # that one process refrained from reloading, while the file sat there for
    # the next process to find.
    target = _store_path()
    if target is None:
        return
    # Through the gateway, like every other consequential write here. A raw
    # unlink is a file mutation nothing owns, and the readings this removes are
    # state the runtime is answerable for.
    try:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        with local_internal_governed_scope(
            "brain.thinking_reserve", domain="state_mutation"
        ):
            get_file_write_gateway().delete_file(
                target, source="brain.thinking_reserve"
            )
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Store not cleared: %s", exc)
        return


# ------------------------------------------------------------- across restarts
#
# What was measured is about the machine and the model, not about the session,
# and both outlive the process. Held only in memory, the window emptied on every
# restart and the first long generation after a boot was sized on nothing — so
# the deadline that should have covered it was never extended, and the turn that
# needed the measurement most was the one that never had it.
#
# LIVE, 2026-08-28: a diagnosis turn was sized for one generation because the
# rate window had no runs long enough to speak about a 640-token one. The
# runtime had been up eleven minutes and had generated dozens of times.

#: Where the measurements live between processes.
_STORE = "decode_measurements.json"

#: Which clock the stored read rates were taken with. See the note beside the
#: write.
#:
#: Still "read_rates". The rows already on disk were recorded from first-token
#: latency, and the worry was that they were measuring the queue and the
#: weights as well as the reading — but they read at 1,089 to 7,677 characters
#: a second, which is prefill and nothing else. On a warm worker the two
#: clocks agree. Retiring them would have thrown away 128 good readings to fix
#: a fault they did not have; the fault was a prefill rate shared between
#: models, in core/brain/llm/mlx_client.py.
_READ_RATE_KEY = "read_rates"

#: Which clock the stored decode rates were taken with.
#:
#: "rates" held tokens over the whole stream, and the stream starts before the
#: prompt is read. On a 27B reading at 130 tokens a second and decoding at six,
#: a short answer's reading is most of its stream: 61 tokens MLX decoded at 6.1
#: a second were stored as 2.0. Those rows measure a different quantity, and
#: every clock that read them added the reading a second time. Renaming the key
#: retires them once, on the first write after the fix.
_DECODE_RATE_KEY = "decode_rates"


def _store_path() -> Path | None:
    try:
        from core.runtime.state_ownership import state_root

        return Path(state_root()) / _STORE
    except (ImportError, AttributeError, OSError, TypeError, ValueError) as exc:
        logger.debug("State root unavailable, the reserve has nowhere to persist: %s", exc)
        return None



def _merge_in_what_is_already_stored(target: Path) -> None:
    """Fold the stored document into this process before overwriting it."""

    try:
        stored = json.loads(target.read_text())
    except (OSError, ValueError, TypeError) as exc:
        logger.debug("Stored reserve will not parse, merging nothing: %s", exc)
        return
    if not isinstance(stored, dict):
        return
    with _lock:
        _merge_reasoning_measurements(stored)
        held = stored.get(_DECODE_RATE_KEY)
        if isinstance(held, dict):
            for name, rows in held.items():
                _put_older_readings_first(_window_for(str(name)), rows, _one_pair)
        _read_rates[:0] = [
            row
            for row in (_one_pair(item) for item in (stored.get(_READ_RATE_KEY) or ()))
            if row is not None and row not in _read_rates
        ]
        del _read_rates[: max(0, len(_read_rates) - _WINDOW)]
        for item in stored.get("delivery_costs") or ():
            try:
                value = float(item)
            except (TypeError, ValueError):
                continue
            if 0.0 <= value <= 60.0:
                _delivery_costs.append(value)


def _merge_reasoning_measurements(stored: dict[str, Any]) -> None:
    """Merge model-owned reasoning evidence, quarantining legacy evidence."""

    held = stored.get("reasoning_tokens_by_model")
    if isinstance(held, dict):
        for name, readings in held.items():
            _put_older_readings_first(
                _reasoning_window_for(str(name)), readings, _one_int
            )
    else:
        # Older stores did not identify the checkpoint. They remain usable by
        # legacy unnamed callers, but cannot be evidence about any named model.
        _put_older_readings_first(
            _reasoning_window_for(_ANY_MODEL),
            stored.get("reasoning_tokens"),
            _one_int,
        )

    cut = stored.get("channel_cut_short_by_model")
    if isinstance(cut, dict):
        for name, readings in cut.items():
            _put_older_readings_first(_cut_short_for(str(name)), readings, _one_pair)

    finished = stored.get("finished_within_by_model")
    if isinstance(finished, dict):
        for name, value in finished.items():
            try:
                parsed = max(0, int(value))
            except (TypeError, ValueError):
                continue
            if parsed <= 0:
                continue
            key = _model_key(str(name))
            held = _finished_within_by_model.get(key, 0)
            _finished_within_by_model[key] = parsed if held <= 0 else min(held, parsed)

    proofs = stored.get("proved_insufficient_by_model")
    if isinstance(proofs, dict):
        for name, value in proofs.items():
            try:
                parsed = max(0, int(value))
            except (TypeError, ValueError):
                continue
            key = _model_key(str(name))
            _proved_insufficient_by_model[key] = max(
                _proved_insufficient_by_model.get(key, 0), parsed
            )
    else:
        try:
            parsed = max(0, int(stored.get("proved_insufficient") or 0))
        except (TypeError, ValueError) as exc:
            logger.debug("Stored proved_insufficient is not an integer, reading it as none: %s", exc)
            parsed = 0
        _proved_insufficient_by_model[_ANY_MODEL] = max(
            _proved_insufficient_by_model.get(_ANY_MODEL, 0), parsed
        )


def _one_int(item: Any) -> int | None:
    try:
        return int(item)
    except (TypeError, ValueError) as exc:
        logger.debug("Stored integer will not convert: %s", exc)
        return None


def _one_pair(item: Any) -> tuple[int, float] | None:
    try:
        first, second = item
        return (int(first), float(second))
    except (TypeError, ValueError) as exc:
        logger.debug("Stored pair will not convert: %s", exc)
        return None


def _put_older_readings_first(window: deque, stored: Any, read_one: Any) -> None:
    """Push what was on disk in behind what this process has measured."""

    known = set(window)
    older = [
        value
        for value in (read_one(item) for item in (stored or ()))
        if value is not None and value not in known
    ]
    if not older:
        return
    mine = list(window)
    window.clear()
    window.extend(older + mine)


def save() -> bool:
    """Write the measurements down, through the runtime's own write path.

    Merged with what is already there rather than written over it. Every
    process holds the whole document and each save rewrites all of it, so the
    last writer won — and live on 2026-08-28 the last writer was a worker that
    had just started and learned nothing, which put a zero over a proof
    another process had paid a failed turn for. The proof only ever rises, and
    the measurement windows keep the older readings behind the newer ones up
    to the same bound they always had.
    """

    target = _store_path()
    if target is None:
        return False
    _merge_in_what_is_already_stored(target)
    with _lock:
        payload = json.dumps(
            {
                "reasoning_tokens_by_model": {
                    _ANY_MODEL: list(_observed),
                    **{
                        name: list(window)
                        for name, window in _observed_by_model.items()
                    },
                },
                "channel_cut_short_by_model": {
                    name: [[budget, at] for budget, at in window]
                    for name, window in _cut_short_by_model.items()
                },
                "finished_within_by_model": dict(_finished_within_by_model),
                "proved_insufficient_by_model": dict(
                    _proved_insufficient_by_model
                ),
                # Kept while unnamed callers and older readers still exist.
                "reasoning_tokens": list(
                    _reasoning_window_for(_ANY_MODEL)
                ),
                "proved_insufficient": _proved_insufficient_by_model.get(
                    _ANY_MODEL, 0
                ),
                _DECODE_RATE_KEY: {
                    name: [[length, rate] for length, rate in window]
                    for name, window in _rates.items()
                },
                # Reading rates as well as decoding ones.
                #
                # The measurement was added and its persistence was not, so it
                # was learned in one process and could not be read from any
                # other, and every restart began knowing nothing about how long
                # a prompt takes to read. A measurement that does not survive
                # is a measurement nobody has.
                #
                # The key names the clock. Until 2026-09-08 these were timed
                # from first-token latency, which contains the reading and
                # everything before it, and the stored window had settled at
                # about 14 characters a second against a worker reading at
                # 410 to 990 tokens a second. Those rows are not slow readings;
                # they are measurements of a different quantity, so a reader
                # that wants reading must not find them. Renaming the key
                # retires them once, on the first write after the fix.
                _READ_RATE_KEY: [[size, rate] for size, rate in _read_rates],
                # And what a turn spends AFTER the last token. Added without
                # its persistence at first, which is the mistake the note above
                # this line describes: a fresh boot had no reserve until ten
                # more turns had paid for one, and a restart is exactly when a
                # budget most needs to know what delivery costs.
                "delivery_costs": [round(value, 4) for value in _delivery_costs],
            }
        )
    try:
        from core.governance_context import local_internal_governed_scope
        from core.runtime.file_write_gateway import get_file_write_gateway

        with local_internal_governed_scope(
            "llm.thinking_reserve", domain="state_mutation"
        ):
            get_file_write_gateway().write_text(
                target, payload, source="llm.thinking_reserve"
            )
        return True
    except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
        logger.debug("Reserve not saved: %s", exc)
        return False


def load() -> int:
    """Take back what earlier processes measured. Returns how many readings."""

    target = _store_path()
    if target is None:
        return 0
    try:
        raw = json.loads(target.read_text())
    except (OSError, ValueError) as exc:
        logger.debug("Stored reserve unreadable, loading none: %s", exc)
        return 0
    if not isinstance(raw, dict):
        return 0
    taken = 0
    with _lock:
        before = len(_observed) + sum(
            len(window) for window in _observed_by_model.values()
        )
        _merge_reasoning_measurements(raw)
        taken += (
            len(_observed)
            + sum(len(window) for window in _observed_by_model.values())
            - before
        )
        held = raw.get(_DECODE_RATE_KEY) or {}
        by_model = held.items() if isinstance(held, dict) else ()
        for name, rows in by_model:
            window = _window_for(str(name))
            for row in rows or ():
                try:
                    length, rate = row
                    if int(length) > 0 and float(rate) > 0.0:
                        window.append((int(length), float(rate)))
                        taken += 1
                except (TypeError, ValueError):
                    continue
        for row in raw.get(_READ_RATE_KEY) or ():
            try:
                size, rate = row
                if int(size) > 0 and float(rate) > 0.0:
                    _read_rates.append((int(size), float(rate)))
                    taken += 1
            except (TypeError, ValueError):
                continue
        for item in raw.get("delivery_costs") or ():
            try:
                value = float(item)
            except (TypeError, ValueError):
                continue
            if 0.0 <= value <= 60.0:
                _delivery_costs.append(value)
                taken += 1
    return taken


def chars_readable_in(seconds: float, *, ceiling: int = 1_000_000) -> int:
    """How long a prompt may be to be read in this much time.

    The same question as :func:`seconds_to_read` asked from the other end. A
    turn has to read and to answer, and the reserve already works out what
    answering costs; what is left is what reading may cost, and this says how
    many characters that buys.

    Answered by searching the forward function rather than by inverting its
    arithmetic, so the two can never disagree about the same rates, and so
    the graded fallbacks it uses when nothing comparable has been timed
    apply here unchanged. Returns ``ceiling`` only where the forward
    function is silent altogether, since a rate nobody has measured
    constrains nothing.
    """

    try:
        allowed = float(seconds)
    except (TypeError, ValueError):
        return int(ceiling)
    if allowed <= 0:
        return 0
    if seconds_to_read(int(ceiling)) <= allowed:
        return int(ceiling)
    low, high = 0, int(ceiling)
    while low < high:
        middle = (low + high + 1) // 2
        if seconds_to_read(middle) <= allowed:
            low = middle
        else:
            high = middle - 1
    return low


def tokens_decodable_in(seconds: float, model: str = "", *, ceiling: int = 100_000) -> int:
    """How many tokens fit in this much time, at the rate measured for `model`.

    :func:`seconds_to_decode` asked from the other end, and searched rather
    than inverted for the same reason :func:`chars_readable_in` is: two pieces
    of arithmetic over one set of rates disagree eventually, and the graded
    fallbacks the forward function uses when nothing comparable has been timed
    then apply here unchanged.

    Returns ``ceiling`` where the forward function is silent, because a rate
    nobody has measured constrains nothing.
    """

    try:
        allowed = float(seconds)
    except (TypeError, ValueError):
        return int(ceiling)
    if allowed <= 0:
        return 0
    if seconds_to_decode(int(ceiling), model) <= allowed:
        return int(ceiling)
    low, high = 0, int(ceiling)
    while low < high:
        middle = (low + high + 1) // 2
        if seconds_to_decode(middle, model) <= allowed:
            low = middle
        else:
            high = middle - 1
    return low


def record_delivery_cost(elapsed_s: float) -> None:
    """Log what this turn spent between the last token and the answer landing."""

    try:
        seconds = float(elapsed_s)
    except (TypeError, ValueError) as exc:
        logger.debug("Delivery elapsed is not a number, recording no sample: %s", exc)
        return
    if not (seconds >= 0.0) or not math.isfinite(seconds):
        return
    # A minute of "delivery" is a stall being recorded as a routine cost, and
    # it would size every later budget down to nothing.
    if seconds > 60.0:
        return
    with _lock:
        _delivery_costs.append(seconds)
    _written_down()


def seconds_to_deliver() -> float:
    """Time to reserve for everything after the last token, or 0.0 unmeasured.

    The budget searched for the largest answer that fits the turn's clock and
    found one that fits it EXACTLY, so any turn that used its ceiling had
    nothing left for delivery and expired holding a finished answer. Measured
    live 2026-09-07: the clock predicted 91s of reading and 148s of decoding
    against a 243s deadline, delivery costs about 3.6s, and the turn returned
    nothing at all after five minutes.

    Pessimistic in the same way and for the same reason as the decode and read
    rates: the 90th percentile, because a budget sized on the typical delivery
    overruns on every slower one, and those are the turns that lose an answer
    already written.
    """

    _restore_once()
    with _lock:
        samples = sorted(_delivery_costs)
    if len(samples) < _ENOUGH_TO_EXPRESS_A_PERCENTILE:
        return 0.0
    index = min(len(samples) - 1, int(_PERCENTILE * (len(samples) - 1)))
    return max(0.0, samples[index])


def answer_tokens_seen(model: str = "") -> int:
    """The longest answer this model has actually produced, or 0 unmeasured.

    A budget was raised on every user-facing turn to whatever the wall clock
    could afford. LIVE 2026-09-07: a request to compute a power and show the
    code had its ceiling raised from 1,024 to 2,432 tokens, which the same
    module's own estimate put at 449 seconds of decode, because the route
    allowed 480. A ceiling is not a target — and a clock is not evidence about
    what an answer needs either.

    The longest answer actually produced is evidence. It is censored by the
    ceilings that produced it, which is why the caller keeps whatever the lane
    asked for as a floor and why `_proved_insufficient_by_model` — a
    generation that demonstrably ran out — outranks it. Growth therefore still
    costs at most one discovery, and a quiet window can no longer hand every
    turn eight minutes.
    """

    _restore_once()
    _take_back_any_newer_proof()
    with _lock:
        lengths = [length for length, _rate in _rates.get(_model_key(model), ())]
        if not lengths:
            lengths = [
                length for window in _rates.values() for length, _rate in window
            ]
        proved = _proved_insufficient_by_model.get(_model_key(model), 0)
    return max(max(lengths, default=0), proved)
