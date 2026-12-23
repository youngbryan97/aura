"""A kept procedure's answer in a turn: found before she drafts, and her reply kept when it says the answer.

A procedure she wrote for a kind of problem, kept because it agreed with
every answer she knew for that kind, computes the answer in milliseconds
(core/learning/procedures_from_solved_examples.py). A request worded like the
kind's problems is answered as it stands. One that means the kind but is
worded otherwise is found by her embedding (core/learning/kinds_by_meaning.py),
restated in the kind's form by her model, and answered from the restatement.
Its result enters the turn when an independent verifier reaches the answer to
the original request. Few kinds have a verifier that can, so it also enters
when nothing in the request is new to the problems its procedure was proven on
(core/learning/what_a_proof_covers.py) and no verifier finds a fault in it.

Both response phases use this, and so does the path that answers her desktop
chat (core/brain/cognitive_engine_quick_reply.py), which runs before the
phases and, when it answers, instead of them. The unitary phase her kernel
runs had only the first: a request had to be worded like a benchmark's
problems to reach a procedure at all, and the computed answer replaced her
draft rather than being put in front of her before it.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from typing import Any

from core.memory.embedding_runtime import her_query_vector
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.KeptProceduresInATurn")

def _a_problem() -> Any:
    from core.brain.llm.an_envelope_the_decoder_enforces import AnEnvelope

    # restatement_request shows each problem under "Problem:", so the next one would begin there.
    return AnEnvelope(opens="Problem:\n", closes="\n\nProblem:")


A_PROBLEM = _a_problem()


async def _check_kept_answer(objective: str, candidate: str) -> Any:
    """Run the ordinary verifier on the original question and this exact text."""
    from core.brain.reasoning_task_kinds import classify_task_type
    from core.brain.verifiers.registry import verify_candidate
    from core.conversation.computable_math import complete_integer_arithmetic

    def task_type() -> str:
        if complete_integer_arithmetic(objective) is not None:
            return "math"
        return classify_task_type(objective)

    try:
        return await verify_candidate(
            candidate, task_type=await asyncio.to_thread(task_type),
            context={"objective": objective, "read_only_evaluation": True},
        )
    except (OSError, RuntimeError, AttributeError, ValueError, TypeError) as exc:
        record_degradation("kept_procedure_verification", exc)
        return None


def _with_answer_verification(kept: Any, verdict: Any) -> Any:
    operations = [dict(item) for item in kept.receipt.cognitive_operations]
    if operations:
        operations[0]["original_request_verification"] = verdict.to_dict()
    receipt = replace(
        kept.receipt, verifiers_run=[name for name in verdict.engine.split("+") if name],
        valid_candidates=1, promotion_authority="checked_verifier", verification_outcome="verified",
        cognitive_operations=operations,
    )
    return replace(kept, verified=True, receipt=receipt)


#: How a kept answer that no verifier could reach came to be trusted, and what was found of the request.
PROVEN_ON_ITS_KIND, COVERED_BY_ITS_PROOF = "proven_on_its_kind", "covered_by_its_proof"
_MAY_BE_GIVEN = {("checked_verifier", "verified"), (PROVEN_ON_ITS_KIND, COVERED_BY_ITS_PROOF)}


async def answer_her_proof_covers(problem: str) -> Any:
    """What her procedures answer to a problem with nothing in it that is new to their proof; None otherwise."""
    from core.brain.reasoning_amplifier_v2 import amplified_from_kept_receipt
    from core.brain.verifiers.base import verifies_answer
    from core.learning.procedures_from_solved_examples import kept_procedure_book

    book = await asyncio.to_thread(kept_procedure_book)
    receipt = await asyncio.to_thread(book.proven_answer, problem) if book is not None else None
    kept = amplified_from_kept_receipt(receipt) if receipt is not None else None
    if kept is None:
        return None
    verdict = await _check_kept_answer(problem, kept.answer)
    if verifies_answer(verdict):
        return _with_answer_verification(kept, verdict)
    if getattr(verdict, "ok", True) is False:
        logger.warning("the answer of her %s procedure was refused by %s", receipt["family"], getattr(verdict, "engine", ""))
        return None
    return replace(kept, receipt=replace(kept.receipt, promotion_authority=PROVEN_ON_ITS_KIND,
                                         verification_outcome=COVERED_BY_ITS_PROOF))


async def _admit_kept_candidate(objective: str, kept: Any) -> Any:
    from core.brain.verifiers.base import verifies_answer

    if kept is None:
        return None
    verdict = await _check_kept_answer(objective, kept.answer)
    return _with_answer_verification(kept, verdict) if verifies_answer(verdict) else None


async def checked_direct_kept_answer(objective: str) -> Any:
    """Check the live result of a learned procedure before it can be delivered."""
    from core.brain.reasoning_amplifier_v2 import answer_from_kept_procedures

    if (proven := await answer_her_proof_covers(objective)) is not None:
        return proven
    candidate = await asyncio.to_thread(answer_from_kept_procedures, objective)
    return await _admit_kept_candidate(objective, candidate)


async def kept_answer_by_meaning(objective: str, *, router: Any, origin: str, tier: str | None) -> Any:
    """Use restatements as proposals and check results against the original request."""
    from core.brain.reasoning_amplifier_v2 import amplified_from_kept_receipt
    from core.brain.verifiers.base import verifies_answer
    from core.learning.kinds_by_meaning import TASK, kinds_near_by_meaning
    from core.learning.procedures_from_solved_examples import kept_procedure_book

    if router is None:
        return None
    book = await asyncio.to_thread(kept_procedure_book)
    if book is None or not book.meanings:
        return None
    vector = await asyncio.to_thread(her_query_vector, objective, TASK)
    if vector is None:
        return None
    kind, similarity, why = book.route_by_meaning(vector)
    tried = [kind] if kind is not None else [k for k in kinds_near_by_meaning(vector, book.meanings)
                                             if book.procedures.get(k) and book.examples.get(k)]
    checked = {}
    for one in tried:
        if not book.procedures.get(one) or not book.examples.get(one):
            continue
        written = await _restated_as(objective, one, book.examples[one], router=router, origin=origin, tier=tier)
        if not written:
            continue
        receipt = await asyncio.to_thread(book.answer_restated, one, written)
        candidate = receipt.get("answer")
        if not isinstance(candidate, str) or not candidate.strip():
            continue
        verdict = await _check_kept_answer(objective, candidate)
        if verifies_answer(verdict):
            checked.setdefault(candidate.strip(), []).append((receipt, verdict))
    if len(checked) != 1:
        logger.debug("no unique restated answer passed the original request (%s, %.3f; %d of %d)",
                     why, similarity, len(checked), len(tried))
        return None
    witnesses, = checked.values()
    receipt, verdict = witnesses[0]
    receipt["verified_proposals"] = [witness.get("family") for witness, _ in witnesses]
    receipt["similarity"] = round(similarity, 4)
    kept = amplified_from_kept_receipt(receipt)
    return _with_answer_verification(kept, verdict) if kept is not None else None


async def _restated_as(objective: str, kind: str, examples: Any, *, router: Any, origin: str, tier: str | None) -> str:
    """The request written in the form of ``kind``'s problems by her model, where her own check reads it as the problem
    asked; "" otherwise."""
    from core.learning.kinds_by_meaning import restatement_request, restates

    # About as long as the kind's longest shown problem and the request together, at under two
    # characters a token: room for the problem written out, and no more.
    cap = (max(len(e["problem"]) for e in examples) + len(objective)) // 2
    # Her reply opens inside the label her shown problems carry, so what she writes is a problem and not an
    # account of how she would write one (live 2026-10-16: twice "To write the problem in the same form as the
    # examples, we need to ..."), and it stops where the next problem would begin.
    from core.brain.llm.an_envelope_the_decoder_enforces import the_request_for

    try:
        out = await router.think(
            **the_request_for(A_PROBLEM, [{"role": "user", "content": restatement_request(objective, examples)}]),
            priority=1.0,
            origin=f"kept_procedure_restatement_{origin}",
            purpose="kept_procedure_restatement",
            prefer_tier=tier or "primary",
            is_background=False,
            foreground_request=True,
            allow_cloud_fallback=False,
            skip_runtime_payload=True,
            clean_user_surface_contract=True,
            # A procedure reads it and nobody hears it. Taken for something she was saying, "my hand is empty" ended it as a
            # claim to have a body, and the problem never reached the procedure (live, 22 December 2026).
            read_by_a_machine=True,
            temperature=0.0,
            max_tokens=max(1, cap),
        )
    except (OSError, ConnectionError, TimeoutError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        record_degradation("kept_procedure_restatement", exc, severity="warning",
                           action="drafted without restating the request for its kind")
        return ""
    restated = str((out.get("content") or out.get("response") or "") if isinstance(out, dict) else (out or ""))
    restated = restated.strip().removeprefix(A_PROBLEM.opens.strip()).split(A_PROBLEM.closes.strip())[0]
    if not restated.strip():
        return ""
    if not restates(objective, restated, examples):
        logger.info("kept procedure for %s not consulted: the restatement is not the problem asked (%r)",
                    kind, restated[:160])
        return ""
    return restated.strip()


async def kept_answer_among_the_word_near(objective: str) -> Any:
    """A kept answer when the words leave several kinds near and her meaning picks one of them.

    Typed in plain words, "What are the prime factors of 21000063?" is as near by its words to
    the kind that lists a number's prime factors as to the kind that computes the number first
    from equations, which keeps no procedure, so it was declined (live, 17 October). The plain
    kind's procedure answers the other kind's problems wrongly, so the words alone must not
    choose. Her embedding chooses among those kinds only: the one the request is as typical of as
    its least typical sealed problem was, when exactly one is.
    """
    from core.brain.reasoning_amplifier_v2 import amplified_from_kept_receipt
    from core.learning.kinds_by_meaning import TASK
    from core.learning.procedures_from_solved_examples import (
        SOLVED_EXAMPLE_PROCEDURES_SCHEMA,
        kept_procedure_book,
    )

    book = await asyncio.to_thread(kept_procedure_book)
    if book is None or not book.meanings:
        return None
    receipt = await asyncio.to_thread(book.answer, objective)
    near = list(receipt.get("near_enough") or [])
    if receipt.get("answer") is not None or len(near) < 2:
        return None
    vector = await asyncio.to_thread(her_query_vector, objective, TASK)
    if vector is None:
        return None
    kind = book.typical_among(vector, near)
    if kind is None or not book.procedures.get(kind):
        logger.debug("the kinds near by words are not told apart by meaning (%s)", near)
        return None
    run = await asyncio.to_thread(book._run_kind, kind, objective, {
        "schema": SOLVED_EXAMPLE_PROCEDURES_SCHEMA, "family": kind, "answer": None,
        "form": "words_then_meaning", "near_by_words": near,
    })
    return amplified_from_kept_receipt(run)


async def kept_answer_for(objective: str, *, router: Any, origin: str, tier: str | None) -> dict[str, Any] | None:
    """What a kept procedure computed for this request, by its words or else by its meaning; None when none did.

    The record is what a phase keeps in ``response_modifiers["kept_procedure"]``
    and puts in front of her: the answer, the kind, how the request reached it,
    and a one-line summary of where the answer came from.
    """
    kept = await checked_direct_kept_answer(objective)
    form = "words"
    if kept is None:
        candidate = await kept_answer_among_the_word_near(objective)
        kept = await _admit_kept_candidate(objective, candidate)
        form = "words_then_meaning"
    if kept is None:
        kept = await kept_answer_by_meaning(objective, router=router, origin=origin, tier=tier)
        form = "restated"
    if kept is None:
        return None
    operation = dict(kept.receipt.cognitive_operations[0]) if kept.receipt.cognitive_operations else {}
    known = int(operation.get("agreed_known") or 0)
    family = str(operation.get("family") or "")
    proven = kept.receipt.promotion_authority == PROVEN_ON_ITS_KIND
    summary = (
        f"computed by the procedure she keeps for problems of the kind {family!r}, "
        f"which agreed with all {known} answers she knows for that kind. "
        + ("Nothing in the request is new to those problems." if proven
           else "An independent check also reached this answer on the original request.")
    )
    if form == "restated":
        summary += f" The request was first written in that kind's form as {operation.get('restated', '')}."
    return {
        "objective": objective,
        "answer": kept.answer,
        "family": family,
        "form": form,
        "agreed_known": known,
        "confidence": float(kept.confidence),
        "receipt": kept.receipt.to_dict(),
        "generation_metadata": dict(kept.generation_metadata),
        "summary": summary,
    }


def kept_answer_evidence(planted: dict[str, Any]) -> str:
    """A kept answer as she is shown it before drafting: the skill result the phases put in front of her."""
    return f"[SKILL RESULT: kept_procedure] ok Answer: {planted['answer']}\nSummary: {planted['summary']}"


def planted_for(state: Any, objective: str) -> dict[str, Any] | None:
    """The kept answer found before this turn's draft, only if it was found for this very request."""
    planted = (getattr(state, "response_modifiers", None) or {}).get("kept_procedure")
    if not isinstance(planted, dict) or not planted.get("answer") or planted.get("objective") != objective:
        return None
    receipt = planted.get("receipt")
    if not isinstance(receipt, dict):
        return None
    if (receipt.get("promotion_authority"), receipt.get("verification_outcome")) not in _MAY_BE_GIVEN:
        return None
    return planted


async def after_the_draft(draft: str, planted: dict[str, Any]) -> tuple[bool, str]:
    """Use the checked result when the draft cannot establish the same answer."""
    objective = str(planted.get("objective") or "")
    if not objective:
        return True, "kept_result_has_no_request"
    if draft.strip() == str(planted.get("answer") or "").strip():
        return True, "her_reply_states_it"
    if draft.strip():
        from core.brain.verifiers.base import verifies_answer

        if verifies_answer(await _check_kept_answer(objective, draft)):
            return True, "her_reply_states_it"
    return False, "computed_answer_served"


__all__ = ["after_the_draft", "answer_her_proof_covers", "checked_direct_kept_answer", "her_query_vector", "kept_answer_among_the_word_near", "kept_answer_by_meaning",
           "kept_answer_evidence", "kept_answer_for", "planted_for"]
