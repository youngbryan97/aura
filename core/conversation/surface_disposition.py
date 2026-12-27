"""What to do with a user-facing draft that failed something.

Three independent gates decide whether a draft may reach a person: the MLX
worker before IPC success, the inference gate on the way back from the model,
and the response-generation phase. Each grew its own notion of "unsafe", each
could veto alone, and none of them could see what the others had. The
aggregate behaviour was "any veto anywhere ends the turn", which is how a
correct 735-character derivation became "I couldn't get to an answer I'd stand
behind on that one" on 2026-07-26 — after two of the three had already been
taught to pass it along.

The distinction that actually matters is not per-gate. It is per-REASON, and
the direction of the default is the whole design:

  UNSPEAKABLE — an ALLOWLIST. The text must not be said at all: a control
                token, a prompt artefact, an internal label, corrupted
                language, text with no grammar in it. Every entry is something
                positively identified in the text, never an estimate that
                quality is absent. Only these may destroy an answer.

  EVERYTHING ELSE — at most a request for repair. Truncated, thin, missing a
                requested count, one step short of its conclusion, or flagged
                by a detector written next week. The draft still reaches the
                person if nothing better arrives.

The default used to run the other way: anything unclassified was discarded, on
the theory that failing closed is safe. For a conversation it is not. A reply
withheld is a certain loss; a reply served with a flaw is a partial one — and
because a destroyed answer is indistinguishable from a model failure, the
runtime reported its own vetoes as "I couldn't get to an answer I'd stand
behind". Every incident therefore tightened the gates and nothing ever loosened
them. On 2026-07-26 that ratchet destroyed six consecutive correct answers to
the same question, each for a different heuristic.

A pipeline of gates that can only subtract has an output quality of min() over
all of them, which is why a system this large could answer worse than the bare
model it is built around. Hence the second half of this module: the raw model
draft is kept, and it is the floor nothing is allowed to fall below.
"""

from __future__ import annotations

import contextvars
import json
import logging
import re
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from enum import Enum
from typing import Any

from core.language.told_and_asked import what_is_put_to_her
from core.runtime.tool_result_contracts import captured_output_channels, tool_receipt_is_unconfirmed

__all__ = [
    "SurfaceDisposition",
    "SHORTFALL_REASONS",
    "COMPLETION_REASONS",
    "PHYSICAL_COMPLETION_REASONS",
    "ADVISORY_ONLY_REASONS",
    "CONTINUITY_SAFE_REASONS",
    "UNSPEAKABLE_REASONS",
    "best_available_reply",
    "raw_model_draft",
    "record_raw_model_draft",
    "repair_is_an_improvement",
    "clear_preserved_draft",
    "disposition_for",
    "draft_is_servable",
    "integrity_failures",
    "preserved_draft",
    "preserve_draft",
    "requests_a_brief_answer",
    "short_draft_answers_closed_question",
    "begin_turn_tool_receipts",
    "capabilities_run_this_turn",
    "her_calls_this_turn",
    "record_tool_receipt",
    "turn_tool_receipts",
]

# The turn's best servable draft, from whichever layer last held one.
#
# A draft can be judged repairable deep in the stack — the inference gate and
# the response-generation phase both log that they are preserving one — and
# then be unreachable at the place that decides whether to refuse, because it
# was never threaded that far. Live 2026-07-26 all three gates preserved a
# 199-character draft and the route refused anyway, holding nothing.
#
# A context variable is the right shape: it is turn-scoped without changing any
# signature between here and there, and it cannot leak across requests.
_PRESERVED_DRAFT: contextvars.ContextVar[str] = contextvars.ContextVar(
    "aura_preserved_servable_draft", default=""
)


def preserve_draft(text: Any) -> None:
    """Record a draft this turn could serve if nothing better arrives."""
    body = str(text or "").strip()
    current = preserved_draft()
    # This store is fallback custody, not a latest-event slot. A continuation
    # is generated as a child fragment and passes through the same response
    # phase; last-write-wins let an 87-token continuation erase a 329-token
    # incumbent on 2026-08-17. The normal return path may still choose a
    # shorter proven repair, but fallback custody only advances when the
    # candidate contains at least as much authored material.
    if body and (not current or len(body) >= len(current)):
        _PRESERVED_DRAFT.set(body)


def preserved_draft() -> str:
    """The best draft preserved during this turn, or ""."""
    try:
        return _PRESERVED_DRAFT.get()
    except LookupError:
        return ""


def clear_preserved_draft() -> None:
    """Start a turn holding nothing."""
    _PRESERVED_DRAFT.set("")
    _RAW_MODEL_DRAFT.set("")
    begin_turn_tool_receipts()


# What this turn ACTUALLY executed.
#
# Live 2026-07-27, asked to run a tool for real and show the output, she
# replied "Python code: 2 + 2 Output: 4". No tool ran. The only dispatches in
# the log that minute were the autonomous curiosity and refactor loops; the
# execution, and its result, were written by the language model.
#
# A claim about the world needs something in the world behind it, and for
# "I ran it" that something is a receipt. ContextVar alone cannot hold that
# invariant: an immutable tuple hides legitimate child-task receipts from the
# parent, while a mutable list lets every ambient inherited task write into the
# foreground turn. The exact-turn custody object resolves both. It is shared
# and synchronized, but only the owner execution and explicit one-use child
# leases may mutate it; every receipt carries session and turn identity.
def begin_turn_tool_receipts() -> None:
    """Start a turn having executed nothing."""
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    custody = current_turn_evidence_custody()
    if custody is not None:
        custody.clear_receipts()


_logger = logging.getLogger(__name__)


def _mirror_effect_onto_the_turn(
    name: str,
    action: str,
    *,
    turn_id: str,
    ok: bool,
    effect_observed: bool,
    evidence: str,
    unconfirmed: bool,
) -> None:
    """Put a custody receipt onto the turn's effect ledger as well.

    Two stores hold the same fact and the honesty guards read the second one.
    `record_verified_effects` writes both, and it has exactly one caller — the
    desktop-task lane — so a tool run on any other lane left the effect ledger
    empty. LIVE 2026-09-07: `code_repl` dispatched from the conversational lane
    and completed in 521ms with the right answer, and the reply was served with
    "Correction: ... treat that as not done" appended, because the guard asked
    the ledger and the ledger had never been told.

    The grade is the one `turn_effects` documents and is not cosmetic: a tool
    that merely returned success is ASSERTED, and only an independently
    observed effect is OBSERVED.
    """

    try:
        from core.runtime.turn_outcome import VerificationGrade, current_turn
    # not a failure: the module is optional here, and its absence is the answer.
    except (ImportError, AttributeError):
        return
    outcome = current_turn()
    if outcome is None or outcome.turn_id != turn_id:
        return
    try:
        confirmed = ok and effect_observed and not unconfirmed
        if confirmed:
            status = "verified"
        elif unconfirmed or ok:
            status = "unconfirmed"
        else:
            status = "did not verify"
        outcome.observe_effect(
            name,
            evidence or f"{action or name}: {status}",
            verification=VerificationGrade.OBSERVED if confirmed else VerificationGrade.ASSERTED,
            requested=action or name,
        )
    except RuntimeError:
        # The turn finalized underneath us. Late evidence cannot change a
        # decided turn, and refusing it is the ledger working as designed.
        _logger.debug("turn outcome already finalized; effect %s not mirrored", name)
    except (AttributeError, TypeError, ValueError) as exc:
        _logger.debug("effect %s not mirrored onto the turn: %s", name, exc)


def record_tool_receipt(
    tool_name: Any,
    *,
    ok: bool,
    action: Any = "",
    object_ref: Any = "",
    effect_observed: bool = False,
    input_dispatched: bool | None = None,
    verification: Any = "",
    evidence: Any = "",
    observed_content: Any = "",
    mirror_to_turn: bool = True,
    vouches_for: str = "",  # core/conversation/what_a_record_vouches_for.py
    as_made: Any = None,
    not_so: Any = (),
    executor_result: Mapping[str, Any] | None = None,
    dispatch_id: str = "",
    step_dispatches: Sequence[str] = (),
) -> bool:
    """Record one structured effect under the exact active turn custody.

    A successful dispatch is not automatically proof that the claimed world
    change happened. ``effect_observed`` therefore remains independent from
    ``ok``. Outside an admitted turn participant this is a no-op; intentional
    child tasks must join with a parent-issued evidence lease.

    ``mirror_to_turn`` also puts the effect on the turn's effect ledger, which
    is what the honesty guards read. Callers that record the effect there
    themselves pass False rather than recording it twice under two names.

    ``as_made`` is a call of her own tool loop as her model made it: ``{"arguments": ..., "returned": ...}``, the
    arguments she gave and the result as the loop showed it to her (her_calls_this_turn).

    ``not_so``: what the work the call is about has been asked to make so and is not so yet, each in its own words, so
    that what she says of that work is read against each of them (core/epistemics/what_her_record_refutes.py).
    """
    name = str(tool_name or "").strip()
    if not name:
        return False
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody
    from core.verify.one_way_decisions import record_decision

    custody = current_turn_evidence_custody()
    if custody is None:
        _logger.info(
            "tool receipt for %s dropped: no turn custody in this execution", name
        )
        record_decision(
            "tool_receipt.custody",
            admitted=False,
            reason="no turn custody in this execution",
        )
        return False
    if not custody.admits_current_execution():
        # Written by a child the turn never admitted, so nothing downstream can
        # read it. That is the rule working, and it has been silent about it:
        # the fallback that reports what the tools found had nothing to report,
        # twice, and both times the receipts looked as though they had never
        # been taken rather than as though they had been refused.
        _logger.info(
            "tool receipt for %s refused: this execution is not an admitted "
            "participant of the turn holding the evidence",
            name,
        )
        record_decision(
            "tool_receipt.custody",
            admitted=False,
            reason="execution is not an admitted participant of the turn",
        )
        return False
    record_decision("tool_receipt.custody", admitted=True)
    channels = captured_output_channels(executor_result)
    row = {
        "receipt_id": uuid.uuid4().hex,
        **({"captured_output": channels} if channels else {}),
        "tool": name[:128],
        "action": str(action or name).strip()[:128],
        "object_ref": " ".join(str(object_ref or "").split())[:500],
        "ok": ok is True,
        "effect_observed": effect_observed is True,
        **({"input_dispatched": input_dispatched} if isinstance(input_dispatched, bool) else {}),
        "verification": " ".join(str(verification or "").split())[:160],
        "evidence": " ".join(str(evidence or "").split())[:1000],
        "observed_content": str(observed_content or "")[:16000],
        "vouches_for": str(vouches_for or "")[:32],
        "recorded_at": time.time(),
        **({"dispatch_id": dispatch_id} if dispatch_id else {}),
        **({"step_dispatches": list(step_dispatches)} if 0 < len(step_dispatches) <= 64 else {}),
        **({"as_made": dict(as_made)} if isinstance(as_made, dict) else {}),
        **({"not_so": [" ".join(str(x).split())[:300] for x in list(not_so)[:12] if str(x).strip()]} if not_so else {}),
    }
    if not custody.append_receipt(row):
        return False
    if mirror_to_turn:
        effect_key = f"tool:{row['tool']}:{row['action'][:64]}"
        if dispatch_id:
            effect_key = f"{effect_key}:{dispatch_id}"
        _mirror_effect_onto_the_turn(
            effect_key, row["action"], turn_id=custody.turn_id,
            ok=row["ok"] and input_dispatched is not False,
            effect_observed=row["effect_observed"],
            evidence=row["evidence"],
            unconfirmed=tool_receipt_is_unconfirmed({"verification": verification}),
        )
    return True


def fenced_tool_observation(receipt: Mapping[str, Any]) -> bool:
    """Identify runtime-fenced material before composing any user-facing tool account."""
    from core.security.prompt_fencing import fence_id_pattern

    made = receipt.get("as_made")
    returned = made.get("returned") if isinstance(made, Mapping) else None
    return any(fence_id_pattern().search(value) for value in (
        receipt.get("observed_content"), receipt.get("evidence"), returned,
    ) if isinstance(value, str))


def turn_tool_receipts() -> tuple[dict[str, Any], ...]:
    """Tools that really executed during this turn."""
    from core.conversation.turn_evidence_custody import current_turn_evidence_custody

    custody = current_turn_evidence_custody()
    return custody.receipts() if custody is not None else ()


#: The heading this turn's calls are written under as a record.
WHAT_SHE_DID_THIS_TURN = "## WHAT SHE DID IN THIS TURN"


def _receipt_status(receipt: Mapping[str, Any]) -> str:
    if receipt.get("input_dispatched") is False:
        return "not dispatched"
    if tool_receipt_is_unconfirmed(receipt):
        return "unconfirmed"
    return "done" if receipt.get("ok") is True else "failed"


def _this_turns_receipts() -> list[tuple[tuple[str, str, str, str, str], dict[str, Any]]]:
    """Each receipt of a call this turn, under what the call was and what it came to."""
    receipts = [receipt for receipt in turn_tool_receipts()[:16] if isinstance(receipt, dict)]
    details: dict[tuple[str, str], set[tuple[str, bool]]] = {}
    for step in receipts:
        if (identity := step.get("dispatch_id")) and step.get("action") != step.get("tool"):
            grade = _receipt_status(step), step.get("effect_observed") is True
            details.setdefault((str(step["tool"]), identity), set()).add(grade)
    kept: list[tuple[tuple[str, str, str, str, str], dict[str, Any]]] = []
    for receipt in receipts:
        came_to = " ".join(str(receipt.get("observed_content") or receipt.get("evidence") or "").split())[:300]
        tool = str(receipt.get("tool") or "a tool")
        action = str(receipt.get("action") or "")
        status = _receipt_status(receipt)
        grade = status, receipt.get("effect_observed") is True
        children = receipt.get("step_dispatches") or ()
        if (children and action in {"", tool} and not receipt.get("object_ref") and not receipt.get("as_made")
                and all(details.get((tool, identity)) == {grade} for identity in children)):
            continue
        key = (tool, "" if action == tool else action, str(receipt.get("object_ref") or ""), status, came_to)
        kept.append((key, receipt))
    return kept


def what_she_did_this_turn() -> str:
    """This turn's calls and what each came to, as a record a person reads; "" when none ran. Repeats of one outcome
    are told once, with how many: LIVE 16 November 2026, 23:30 to 23:35, four notify_user calls failed alike ("argv
    entries must not be empty"). Her model reads the calls themselves as her own (her_calls_this_turn, below)."""
    told: dict[tuple[str, str, str], int] = {}
    for (tool, _action, _object, status, came_to), receipt in _this_turns_receipts():
        if fenced_tool_observation(receipt):
            came_to = "Source material was retrieved. The tool record does not verify an answer."
        key = (tool, status, came_to)
        told[key] = told.get(key, 0) + 1
    if not told:
        return ""
    lines = []
    for (tool, status, came_to), times in told.items():
        how_often = f" ({times} times)" if times > 1 else ""
        lines.append(f"- {tool}: {status}{how_often}" + (f": {came_to}" if came_to else ""))
    return "\n".join([WHAT_SHE_DID_THIS_TURN, *lines])


def states_what_her_calls_returned(reply: Any) -> bool:
    """Whether a reply gives a number a call of hers returned this turn: an answer read off work she did, whatever words
    it is put in. LIVE 18 November 2026 a right table from her own program was marked short for not using cue words."""
    returned = " ".join(str(receipt["as_made"].get("returned") or "") for key, receipt in _this_turns_receipts()
                        if key[3] == "done" and isinstance(receipt.get("as_made"), dict))
    numbers = set(re.findall(r"\d{2,}", returned.replace(",", "")))
    return bool(numbers & set(re.findall(r"\d{2,}", str(reply or "").replace(",", ""))))


def _observed_http_documents() -> dict[str, dict[str, str]]:
    """Join admitted document bodies to their exact read request addresses."""
    from hashlib import sha256

    from core.conversation.turn_evidence_custody import turn_world_sources
    from core.runtime.turn_outcome import current_turn

    turn = current_turn()
    if turn is None:
        return {}
    observed = {
        (receipt["payload"].get("address_digest"), receipt["payload"].get("material_digest"))
        for receipt in turn.receipts() if receipt["kind"] == "supporting_document_read"
    }
    documents = {}
    for source in turn_world_sources():
        address = source.get("requested_url") or source.get("location", "")
        material = source.get("material_digest")
        if (address and material and source.get("evidence_kind") == "article_body" and source.get("passage")
                and (sha256(address.encode()).hexdigest(), material) in observed):
            documents[address] = source
    return documents


def her_calls_this_turn() -> list[dict[str, Any]]:
    """This turn's calls as her own transcript, for after the person's message: each call she made, in the form her
    template gives a call of hers, then what it came back with as its result. [] when none ran.

    Her tool loop writes every call it makes this way, and her model reads them as calls it made. The same calls made
    on the turn's way to her (a desktop step, a page read for her) reached her as a reading under a heading, among the
    grounding a character budget fits whole blocks into and drops the rest of without a word
    (core/brain/inference_gate_prompt.py, _fit_grounding_blocks). LIVE 17 November 2026, 01:58: the ring was drawn
    around Finder's back button and her reply offered to point at Chrome's.

    A call her own tool loop made goes back as she made it, with what the loop showed her. Summarised, it read as a
    call she had never made: LIVE 17 and 18 November 2026, code_repl had answered, and the transcript her reply was
    written from showed her calling it with an "action" of "execute" and her program cut off at 200 characters, so she
    called it again, in a pass that runs no tools, until the turn ran out.
    """
    calls: dict[tuple[str, str, str, str, str], list[dict[str, Any]]] = {}
    for key, receipt in _this_turns_receipts():
        calls.setdefault(key, []).append(receipt)

    from core.security.prompt_fencing import fence

    documents = _observed_http_documents() if any(key[0] == "http_request" for key in calls) else {}
    messages: list[dict[str, Any]] = []
    for index, ((tool, action, object_ref, status, came_to), receipts) in enumerate(calls.items()):
        call_id = f"call_this_turn_{index}"
        made = next((receipt["as_made"] for receipt in receipts if receipt.get("as_made")), None)
        arguments = {name: value for name, value in (("action", action), ("object", object_ref)) if value}
        result: dict[str, Any] = {"ok": status == "done", "came_to": came_to or status}
        if status in {"unconfirmed", "not dispatched"}:
            result["status"] = status
            if status == "not dispatched":
                result["input_dispatched"] = False
            elif made:
                result["returned"] = str(made["returned"])
        if (made is None and tool == "http_request" and status == "done"
                and (source := documents.get(object_ref)) is not None):
            result["observed_document"] = {
                "material_digest": source["material_digest"],
                "passage": fence(source["passage"], label="observed HTTP response body"),
            }
        if len(receipts) > 1:
            result["times"] = len(receipts)
        messages.append({"role": "assistant", "content": "", "tool_calls": [
            {"id": call_id, "type": "function",
             "function": {"name": tool, "arguments": dict(made["arguments"]) if made else arguments}}]})
        content = str(made["returned"]) if made and status not in {"unconfirmed", "not dispatched"} else json.dumps(result, ensure_ascii=False)
        messages.append({"role": "tool", "tool_call_id": call_id, "name": tool, "content": content})
    return messages


def bounded_turn_tool_receipts() -> list[dict[str, Any]]:
    """This turn's receipts, bounded, for a judge that runs where the turn's custody does not: her model's worker, and
    the chat's post-reply step. Callers cannot supply arbitrary receipts through it."""
    bounded: list[dict[str, Any]] = []
    total_chars = 0
    for raw in turn_tool_receipts()[:16]:
        if not isinstance(raw, dict):
            continue
        item = {
            "receipt_id": str(raw.get("receipt_id") or "").strip()[:64],
            "tool": str(raw.get("tool") or "").strip()[:128],
            "action": str(raw.get("action") or "").strip()[:128],
            "object_ref": str(raw.get("object_ref") or "").strip()[:500],
            "ok": raw.get("ok") is True,
            "effect_observed": raw.get("effect_observed") is True,
            "verification": str(raw.get("verification") or "").strip()[:160],
        }
        if isinstance(raw.get("input_dispatched"), bool):
            item["input_dispatched"] = raw["input_dispatched"]
        if raw.get("dispatch_id"):
            item["dispatch_id"] = str(raw["dispatch_id"])[:64]
        if isinstance(channels := raw.get("captured_output"), dict):
            item["captured_output"] = {
                name: value if isinstance(value, str) and len(value) <= 1500 else None
                for name, value in channels.items() if name in {"stdout", "stderr"}
            }
        if raw.get("vouches_for"):  # it vouches only for what it read, so what it read goes too
            item.update(vouches_for=str(raw["vouches_for"])[:32], observed_content=str(raw.get("observed_content") or "")[:2000])
        if not item["receipt_id"] or not item["tool"]:
            continue
        item_chars = sum(len(str(value)) for value in item.values())
        if total_chars + item_chars > 8_000:
            break
        bounded.append(item)
        total_chars += item_chars
    return bounded


def capabilities_run_this_turn() -> frozenset[str]:
    """The capabilities this turn already ran and that came back done.

    A turn is answered in passes: the reply, then a pass that may check or
    better it. Each pass that reads the request afresh finds the same
    capability asked for, and LIVE on 2026-10-04 a repair that had run for
    sixteen minutes and come back mended was dispatched twice more by the pass
    after it. What was asked for once is done once.
    """
    return frozenset(
        str(row.get("tool") or "") for row in turn_tool_receipts() if row.get("ok") and row.get("tool")
    )


# The bare model's own answer, before any of this runs.
#
# The vanilla floor: whatever the surrounding architecture does, the person
# should never receive LESS than the model alone would have given them. A
# dozen gates that can each only subtract make that guarantee impossible to
# hold by accident — it has to be an explicit fallback, holding the one thing
# every layer downstream is capable of losing.
_RAW_MODEL_DRAFT: contextvars.ContextVar[str] = contextvars.ContextVar(
    "aura_raw_model_draft", default=""
)


def record_raw_model_draft(text: Any) -> None:
    """Remember what the model actually said, before the pipeline touched it."""
    body = str(text or "").strip()
    current = raw_model_draft()
    # The first ordinary incumbent is the answer floor. Retry and
    # continuation generations are downstream candidates, not authority to
    # overwrite that floor with a shorter fragment.
    if body and (not current or len(body) >= len(current)):
        _RAW_MODEL_DRAFT.set(body)


def raw_model_draft() -> str:
    """What the model said this turn, or ""."""
    try:
        return _RAW_MODEL_DRAFT.get()
    except LookupError:
        return ""


def repair_is_an_improvement(
    before: Any,
    after: Any,
    question: Any = "",
    *,
    targeted: Any = (),
) -> bool:
    """Whether a repair actually made the reply better, or merely different.

    Most of the gates in this pipeline were written when Aura was a weaker
    system, and they encode style expectations from that period — deflection,
    generic-assistant phrasing, status-page tone. Since the disposition
    inversion none of them can destroy an answer any more. What they could
    still do is trigger a repair that REPLACES a good answer with a blander
    one, which is the same loss arriving by a different route.

    So a repair has to earn the substitution: it may not introduce an objection
    the original did not have, and it may not be substantially shorter. If it
    does neither, it is an improvement and it wins; otherwise the original
    stands. A gate that cannot describe a better answer does not get to
    replace this one.

    ``targeted`` names the objections the repair was INVOKED to fix, and a
    repair that leaves one of them in place is not accepted. That is the rule a
    trust-region optimizer applies to every step it takes: compute the
    reduction the step PREDICTED, measure the reduction it DELIVERED, and
    reject the step when the ratio is poor rather than moving because the step
    was computed. Without it, ``_attempt_repair_retry(text, (failure_reason,))``
    could return a draft that still carries ``failure_reason``, differ from the
    original in some incidental way, satisfy "no new objections, not much
    shorter", and be served — a substitution that traded a known answer for an
    equally objectionable one and called it a repair.
    """
    from core.conversation.response_reliability import assess_user_facing_reply

    original = str(before or "").strip()
    replacement = str(after or "").strip()
    if not replacement:
        return False
    if not original:
        return True
    try:
        original_reasons = set(assess_user_facing_reply(question, original).reasons)
        replacement_reasons = set(assess_user_facing_reply(question, replacement).reasons)
    # not a failure: a reply that cannot be assessed is not a proven improvement, and
    # False is the refusing direction.
    except (RuntimeError, TypeError, ValueError):
        return False
    if (replacement_reasons - original_reasons) - ADVISORY_ONLY_REASONS:
        return False
    if replacement_reasons & UNSPEAKABLE_REASONS:
        return False
    # It did not do the thing it was called to do.
    unresolved = _reason_set(targeted) & replacement_reasons
    if unresolved:
        return False

    # A response transform is a transaction over the user's request, not a
    # free-standing style rewrite.  The aggregate assessor deliberately emits
    # one coarse ``unanswered_question_part`` reason, so comparing reason sets
    # alone cannot distinguish "still missing the same part" from "dropped a
    # different part".  Compare the actual request obligations as well.  This
    # is what prevents a voice shaper or dialogue cleaner from exchanging a
    # five-edge worked example for a three-edge one while both surfaces carry
    # the same coarse quality label.
    if str(question or "").strip():
        try:
            from core.conversation.request_coverage import unanswered_question_parts
            from core.runtime.structured_input import analyze_prompt_shape

            request_contract = analyze_prompt_shape(str(question))
            original_missing = set(
                unanswered_question_parts(original, request_contract)
            )
            replacement_missing = set(
                unanswered_question_parts(replacement, request_contract)
            )
            if replacement_missing - original_missing:
                return False
        # not a failure: the same: unprovable is refused.
        except (ImportError, RuntimeError, TypeError, ValueError):
            return False
    # Losing a third of the answer is a downgrade even when it silences a
    # complaint — unless the complaint was that the answer must be shorter.
    if len(replacement.split()) * 3 < len(original.split()) * 2:
        # Removing positively identified unspeakable material is allowed to
        # be large.  The semantic-coverage check above still prevents the
        # sanitizer from taking requested content with it.
        cleared_unspeakable = bool(
            (original_reasons & UNSPEAKABLE_REASONS)
            - replacement_reasons
        )
        if cleared_unspeakable:
            return True
        return bool(
            original_reasons
            and original_reasons - replacement_reasons
            and any("count" in reason or "brev" in reason for reason in original_reasons)
        )
    return True


def best_available_reply(*, minimum_words: int = 12, question: Any = "") -> str:
    """The best thing this turn produced that is safe to say, or "".

    Checked in order of preference: a draft some layer deliberately preserved,
    then the model's own raw output. Either is returned only if nothing in it
    is unspeakable — a leak never becomes the fallback — and only if it is
    substantial enough to be worth more than an honest "ask me again".
    """
    from core.conversation.response_reliability import assess_user_facing_reply

    for candidate in (preserved_draft(), raw_model_draft()):
        body = str(candidate or "").strip()
        if not body:
            continue
        # The word floor is a preference, not a verdict. A complete answer to
        # a closed question clears nothing and is still the answer — and so
        # does a sentence that finishes: what the floor is for is a fragment
        # the generator dropped, and a fragment is what stops mid-thought
        # (2026-09-20, the same rule one layer up in
        # interface/routes/chat_lane_bookkeeping.py).
        # With no question in hand, a two-word sentence cannot be shown to
        # answer anything, and the floor is the honest default.
        finished = bool(str(question or "").strip()) and body[-1] in ".!?\"')"
        if (
            len(body.split()) < minimum_words
            and not finished
            and not short_draft_answers_closed_question(body, question)
        ):
            continue
        try:
            reasons = assess_user_facing_reply("", body).reasons
        except (RuntimeError, TypeError, ValueError):
            continue
        if not (set(reasons) & UNSPEAKABLE_REASONS):
            return body
    return ""


class SurfaceDisposition(Enum):
    """What a gate should do with the draft it is holding."""

    SERVE = "serve"
    """Nothing objected, or nothing that matters. Hand it over."""

    REPAIR = "repair"
    """Real content that fell short. Try to improve it; serve it regardless."""

    DISCARD = "discard"
    """Must not be spoken. Another generation, or an honest refusal."""


#: The only reasons that may DESTROY a reply.
#:
#: This list is an allowlist, and that direction is the whole point. Every
#: entry is something POSITIVELY IDENTIFIED in the text — a control token, a
#: prompt artefact, an internal label, text with no grammar in it. None of them
#: is an absence-of-quality judgement, because absence judgements are
#: heuristics and heuristics are wrong on a fraction of good answers.
#:
#: Everything else — every quality heuristic, present and future — can at most
#: ask for repair. A new detector therefore cannot silently start destroying
#: answers; to gain that power it has to be added here, deliberately, with the
#: evidence that it identifies rather than estimates.
#:
#: The old direction was the opposite: anything unclassified was DISCARD, on
#: the theory that failing closed is safe. For a conversation it is not. A
#: reply withheld is a certain loss; a reply served with a flaw is a partial
#: one. On 2026-07-26 a dozen gates each failing closed on their own heuristic
#: destroyed six consecutive correct answers to the same question, and every
#: one of them was reported to the person as though the model had failed.
#: Objections that DESCRIBE a reply without condemning it.
#:
#: An advisory reason is worth logging and worth repairing later; it is never
#: worth acting on destructively. response_reliability declares the same idea
#: in ADVISORY_REASONS, whose docstring says these "describe a turn but never
#: destroy it" — and disposition_for did not know about it, so every advisory
#: reason came back REPAIR. At the conversation-learning gate REPAIR means
#: "do not remember this exchange", and a paraphrased reply with low literal
#: overlap was therefore erased from memory for the crime of not repeating
#: the user's words.
#:
#: Declared HERE, in the lower-level module, so the two definitions cannot
#: disagree: response_reliability imports this one.
#: Verdicts on what a draft CLAIMS, reached by detectors reading its wording: a voice she did not use, a tool she did
#: not run, a shared past the record does not hold, a sense with no reading, her model's name. They were in
#: UNSPEAKABLE_REASONS, so a detector's verdict discarded the whole draft and her worker regenerated it.
#:
#: Bryan, 13 November 2026: "gates and stabilizers have a tendancy to throw away fine drafts ... certainly shouldnt be
#: throwing away legit responses. doing the job theyre there for doesnt mean again defaulting to heuristics or
#: replacing with canned speech ... and ideally they dont slow down the process either." LIVE that afternoon, her
#: answer to "What have you been thinking about while I was testing your voice?" was thrown away three times as
#: fabricated_shared_history (the testing had happened), in a turn of 131 s, 93 s of it in the stabilizer.
#:
#: Her draft is served. A claim the record itself refutes (a file not on disk, a sense with no reading, an action
#: with no receipt, a number no channel produced) is taken out where her reply is checked against the record
#: (interface/routes/chat_reply_repair._through_the_record), and the record's fact reaches her as a reading.
CLAIM_VERDICT_REASONS: frozenset[str] = frozenset(
    {
        "unfounded_voice_intrusion",
        "unfounded_tool_execution_claim",
        "sensory_evidence_contradiction",
        "unsupported_sensor_scope_claim",
        "unsupported_embodiment_claim",
        "self_claim_contradiction",
        "self_claim_verification_unavailable",
        "unsupported_affection_claim",
        "unsupported_self_telemetry_claim",
        "unsupported_external_provider_path_claim",
        "unsupported_context_continuation_claim",
        "unsupported_deployment_routing_claim",
        "unsupported_runtime_limits_claim",
        "host_telemetry_substituted_for_self_condition",
        "ungrounded_person_narrative",
        "fabricated_shared_history",
        "ungrounded_person_address",
        "template_telemetry_greeting",
        "unfounded_alarm_derailment",
        "unrequested_pop_culture_intrusion",
        "raw_model_identity_leak",
    }
)

ADVISORY_ONLY_REASONS: frozenset[str] = frozenset(
    {
        "possible_internal_task_commentary",
        "borrowed_owner_first_person_speech",
        "reply_abandons_thread",
        # Asked how she feels from -1 to 1, she sometimes answers "I feel clear
        # and gathered". That is an answer, and the person should be told the
        # number is missing from it. Holding it against the reply would be a
        # check deciding how she has to answer a question about herself, and
        # a retry at the same temperature returns the same words anyway.
        "missing_requested_scale_placement",
        # How it was worded: noted, never a reason to withhold or rewrite her words.
        "generic_assistant_language",
        "persona_card_deflection",
        "detail_request_deflection",
        "vague_status_derailment",
        "status_page_self_reflection",
        "pseudo_internal_jargon",
        "off_topic_self_reflection_reply",
    }
) | CLAIM_VERDICT_REASONS

#: Objections about HOW something was said, not about whether it was true or
#: responsive. A turn carrying only these is still a real exchange: the person
#: asked, Aura answered, and the answer was merely worded badly.
#:
#: The distinction is load-bearing. Refusing to LEARN from a poorly worded
#: reply is right — storing it as experience primes the model to repeat the
#: shape. Refusing to REMEMBER the exchange is not: it discards the person's
#: half of the conversation to punish Aura's half. Seen in the 2026-07-30
#: demo, where a desktop answer in internal vocabulary tripped
#: pseudo_internal_jargon and the whole turn vanished from continuity.
#:
#: Deliberately narrow, and it does NOT include grounding failures such as
#: host_telemetry_substituted_for_self_condition. A reply that asserted the
#: wrong thing about her own state is not merely worded badly, and the record
#: of it would be retrieved as evidence about that state.
CONTINUITY_SAFE_REASONS: frozenset[str] = frozenset(
    {
        "borrowed_owner_first_person_speech",
        "reply_abandons_thread",
        "pseudo_internal_jargon",
        "function_word_starvation",
        # Asked for a number about herself, she answered in words. The words
        # are her answer, and the exchange is kept with the number said to be
        # missing from it.
        "missing_requested_scale_placement",
    }
) | ADVISORY_ONLY_REASONS  # what she said and was served happened: it is remembered

UNSPEAKABLE_REASONS: frozenset[str] = frozenset(
    {
        "empty_reply",
        "empty_model_output",
        "escaped_control_artifact",
        "prompt_artifact",
        "prompt_echo_contamination",
        "protocol_artifact_leakage",
        "runtime_boilerplate",
        "raw_lane_telemetry",
        "raw_tool_result_fragment",
        "internal_live_gate_leak",
        "cognitive_engine_failure_envelope",
        "backend_symbolic_surface_leak",
        "telemetry_path_wall",
        "unbounded_numeric_identifier",
        "corrupted_language",
        "unexpected_cjk_intrusion",
        # A measurement with a wide margin rather than a guess: English prose
        # runs 13-48% function words and these collapses run 0-5%. It is here
        # because it identifies text that is not language, without needing to
        # know the topic — the one judgement no other gate can make safely.
        "function_word_starvation",
        # The question demanded a quantity and the reply contains none, so it
        # answers a different question. Checkable, not estimated.
        "numeric_answer_missing",
        "arithmetic_answer_missing",
        "surface_validation_prompt_binding_invalid",
        "surface_quality_gate_unavailable",
        "integrity_check_unavailable",
        # An explicit instruction, checked by string comparison rather than
        # judged: the person said "answer exactly: yes" and the reply is
        # something else. Identification, not estimate.
        "missing_requested_exact_reply",
        # Unquoted control delimiters from the rendering protocol.
        "internal_task_prompt_leak",
        # An earlier reply of hers, said again word for word to a later turn that did not ask for it: an answer to
        # what was the case then (core/brain/llm/mlx_worker_surface_quality.repeats_an_earlier_reply). Checked by
        # comparing the words, not judged.
        # A dated assertion computed against the host civil calendar.
        "local_calendar_conflict",
        "repeated_earlier_reply",
    }
)

#: Reasons that mean "the turn wanted more of this". Retained as the explicit
#: record of what has been triaged; the disposition no longer depends on a
#: reason appearing here, only on its absence from UNSPEAKABLE_REASONS.
SHORTFALL_REASONS: frozenset[str] = frozenset(
    {
        # Content that exists and stopped short.
        #
        # THINNESS IS NOT HERE, deliberately. A truncated derivation has real
        # content the person can use; a thin one has none, and downstream
        # repair cannot invent the missing answer — "I don't know what caused
        # that timeout yet" clears every length floor and is still a
        # non-answer. Those need another generation, which is the existing
        # documented decision in inference_gate and stays that way.
        "truncated_tail",
        "final_answer_missing",
        "incomplete_code_response",
        # Requested-shape shortfalls
        "missing_requested_word_count",
        "missing_requested_sentence_count",
        "missing_requested_counted_parts",
        "missing_requested_line_count",
        "missing_requested_paragraph_count",
        "missing_requested_list_count",
        "missing_requested_scale_placement",
        "missing_requested_followup_question",
        "missing_requested_self_process_coverage",
        "missing_requested_objective_facets",
        "missing_requested_memory_limit_coverage",
        # Tone and framing: worth improving, not worth withholding
        "generic_assistant_language",
        "persona_card_deflection",
        "detail_request_deflection",
        "vague_status_derailment",
        "status_page_self_reflection",
        "pseudo_internal_jargon",
        "off_topic_self_reflection_reply",
        "unsupported_operational_status_overclaim",
        "unsupported_runtime_telemetry_inference",
        "unsupported_tool_readiness_claim",
    }
)

#: Reasons that say the text itself goes round: a phrase or a statement said over, an answer that says nothing new.
#: They ask for repair, which cuts the repeats; where repair cannot run, the draft would reach the person as the loop
#: it is. LIVE 19 November 2026: asked whether he could beat her 968-move 2048, she tried to run a simulation, the code
#: did not parse, and her answer pass wrote "let me fix that and run it" five times over; flagged
#: repetitive_phrase_loop, it was served as it stood because repair "could not run for this turn".
LOOPED_TEXT_REASONS: frozenset[str] = frozenset(
    {
        "low_information_loop",
        "repeated_get_it_loop",
        "self_contradictory_loop",
        "repetitive_phrase_loop",
        "low_lexical_diversity_loop",
        "verbatim_statement_repeat",
    }
)

#: Reasons that mean an authored answer has unfinished work.  This vocabulary
#: is shared by the model boundary, CognitiveEngine, and the chat continuation
#: owner.  Separate copies previously let the inference gate identify a clipped
#: answer while CognitiveEngine called it complete and the route started a
#: stylistic rewrite from zero.
COMPLETION_REASONS: frozenset[str] = frozenset(
    {
        "truncated_tail",
        "final_answer_missing",
        "missing_final_answer",
        "incomplete_code_response",
        "unanswered_question_part",
    }
)

#: Completion failures caused by interrupted generation rather than an
#: uncovered semantic obligation. These resume the existing assistant branch;
#: ``unanswered_question_part`` schedules the missing work unit instead.
PHYSICAL_COMPLETION_REASONS: frozenset[str] = COMPLETION_REASONS - {
    "unanswered_question_part"
}


def _reason_set(reasons: Any) -> set[str]:
    if reasons is None:
        return set()
    if isinstance(reasons, str):
        return {reasons} if reasons else set()
    if isinstance(reasons, Iterable):
        return {str(reason) for reason in reasons if str(reason)}
    return set()


def integrity_failures(reasons: Any) -> tuple[str, ...]:
    """The reasons in this set that make the text unspeakable."""
    return tuple(sorted(_reason_set(reasons) & UNSPEAKABLE_REASONS))


def disposition_for(reasons: Any) -> SurfaceDisposition:
    """What should happen to a draft carrying these objections.

    A quality heuristic may ask for repair. Only positively identified
    unspeakable content may destroy the answer.
    """
    found = _reason_set(reasons)
    if not found:
        return SurfaceDisposition.SERVE
    if found & UNSPEAKABLE_REASONS:
        return SurfaceDisposition.DISCARD
    if not (found - ADVISORY_ONLY_REASONS):
        # Nothing here but advisory observations. Serving is the correct
        # disposition: the reply is fine, and something merely noticed a
        # property of it worth writing down.
        return SurfaceDisposition.SERVE
    return SurfaceDisposition.REPAIR


def draft_is_servable(reasons: Any) -> bool:
    """Whether this draft may still reach the person, repaired or as-is.

    The question every gate should be asking instead of "did anything fail".
    """
    return disposition_for(reasons) is not SurfaceDisposition.DISCARD


#: A question whose correct answer is allowed to be two characters long.
_CLOSED_QUANTITY_PROMPT_RE = re.compile(
    r"\b(?:how many|how much|how old|how long|how far|what(?:'s| is| are)\s+"
    r"[^?]*\b(?:\d|times|plus|minus|divided|multiplied|squared|percent|sum|"
    r"total|average)\b)",
    re.IGNORECASE,
)
_ARITHMETIC_PROMPT_RE = re.compile(
    r"\d\s*(?:[-+*/x×÷]|times|plus|minus|divided by|multiplied by)\s*\d",
    re.IGNORECASE,
)
_POLAR_PROMPT_RE = re.compile(
    r"^\s*(?:is|are|was|were|do|does|did|can|could|will|would|should|has|have|"
    r"had|am)\b",
    re.IGNORECASE,
)
#: A request that asks for a SHORT answer in so many words.
#:
#: LIVE DEFECT, 2026-08-18. Told "don't acknowledge that rule beyond a yes.
#: just hold it", the Cortex answered "Yes." — len=4, exactly what was asked
#: for. It was rejected as too_short_for_user_turn, retried, produced "Yes."
#: again, was rejected again, and the turn died as "I couldn't get to an answer
#: I'd stand behind." She obeyed the instruction and was punished for obeying
#: it, twice.
#:
#: The existing exemption covers arithmetic and GRAMMATICALLY polar questions —
#: prompts opening with is/are/do/can. An instruction that constrains the reply
#: is neither, so a request for brevity was the one shape that could not
#: license brevity.
#:
#: Matched on the request asking for it, not on the answer being short, so it
#: cannot excuse a stub nobody asked for.
_REQUESTS_BREVITY_RE = re.compile(
    r"\b(?:just|only|simply)\s+(?:say|answer|reply|tell\s+me)\b"
    r"|\bone\s+word\b|\bin\s+a\s+word\b|\bsingle\s+word\b"
    r"|\byes\s+or\s+no\b|\bnothing\s+(?:else|more)\b"
    r"|\bdon'?t\s+(?:elaborate|explain|expand|acknowledge)\b"
    r"|\bno\s+(?:preamble|explanation|elaboration|commentary)\b"
    r"|\bbeyond\s+a\s+(?:yes|no)\b"
    r"|\bjust\s+the\s+(?:number|answer|word|name|result)\b"
    r"|\bshort\s+answer\b|\bbriefly\b",
    re.IGNORECASE,
)


def requests_a_brief_answer(question: Any) -> bool:
    """Whether the person asked, in words, for a short reply."""
    return bool(_REQUESTS_BREVITY_RE.search(what_is_put_to_her(question)))


#: Acknowledgements that answer nothing on their own.
_FILLER_DRAFTS = frozenset(
    {"ok", "okay", "sure", "fine", "done", "right", "yep", "got it"}
)


def short_draft_answers_closed_question(text: Any, question: Any) -> bool:
    """Whether a SHORT draft is a finished answer rather than a stub.

    Thinness gates cannot tell "68" from "ok". Both are two-or-three
    character replies; one is the complete and correct answer to "what's 17
    times 4?" and the other is an acknowledgement that answers nothing. A
    gate that judges on length alone must get one of them wrong, and the
    one it gets wrong is the correct answer — every time the question was
    a closed one.

    Measured live 2026-08-04: Bryan asked "what's 17 times 4?", the Cortex
    answered "68", and three separate gates rejected it for being three
    characters long. He was told "I couldn't get to an answer I'd stand
    behind" about arithmetic she had already got right, and the runtime's
    own degradation record read "turn ended holding a servable answer that
    was never shown to the person".

    So the question decides, not the length. A quantity or a yes/no admits
    a brief answer; an open question does not, and a stub answering one
    still goes back for another generation.
    """
    draft = str(text or "").strip()
    prompt = str(question or "").strip()
    if not draft or not prompt:
        return False
    if draft.casefold().strip(".!") in _FILLER_DRAFTS:
        return False
    wants_quantity = bool(
        _ARITHMETIC_PROMPT_RE.search(prompt) or _CLOSED_QUANTITY_PROMPT_RE.search(prompt)
    )
    if wants_quantity and any(char.isdigit() for char in draft):
        return True
    if _POLAR_PROMPT_RE.match(prompt) and re.match(
        r"^\s*(?:yes|no|yeah|nope|not\b|it\s+is|it\s+isn't)\b", draft, re.IGNORECASE
    ):
        return True
    # The person asked for a short answer. Brevity is compliance here, and the
    # filler check above already keeps "ok" and "sure" out.
    if requests_a_brief_answer(prompt):
        return True
    return False


# Importing registers the structural invariants over the reason sets declared
# above — that no reason is both advisory and unspeakable, that an advisory one
# cannot cost the turn its memory, that the names are comparable as strings, and
# that `disposition_for` implements the classification it is given. Registered
# HERE, at the bottom of the module that owns the sets, so a check nothing
# imports cannot be a check nothing runs. Last line of the file: everything the
# checks reach for is already defined, and they import this module lazily.
from core.conversation import disposition_invariants as _disposition_invariants  # noqa: E402,F401
