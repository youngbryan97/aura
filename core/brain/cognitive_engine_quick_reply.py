"""The desktop quick reply, and the recovery it falls back to.

Lifted whole out of `cognitive_engine`. Every name taken from it is imported at
CALL time: that module imports this one to build the class, and a test that
patches a name on it has to reach the code that reads it.
"""
from __future__ import annotations

import asyncio
import json
import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .cognitive_engine import (
        ThinkingMode,
        Thought,
    )


def said_once(text: str) -> str:
    """A reply up to the paragraph where it starts saying itself again: one made mostly of the runs of words of a
    paragraph before it, measured as an earlier reply said again is (``repeats_an_earlier_reply``).

    LIVE 8 November 2026, dress rehearsal: her answer to "So what did you think of all three?" went through the three
    and then began again, "**Optimistic Nihilism** was the heavyweight ... I think you felt it land at 2:43", in the
    words of its own first paragraph.
    """
    import re

    from core.brain.llm.mlx_worker_surface_quality import (
        A_REPEAT_SHARES,
        A_REPLY_HAS_RUNS,
        _runs_of_words,
    )

    paragraphs = re.split(r"(\n\s*\n)", str(text or ""))
    kept: list[str] = []
    before: set[tuple[str, ...]] = set()
    openings: set[tuple[str, ...]] = set()
    dropped = False
    for index in range(0, len(paragraphs), 2):
        part = paragraphs[index]
        runs = _runs_of_words(part)
        if before and len(runs) >= A_REPLY_HAS_RUNS and len(runs & before) >= A_REPEAT_SHARES * len(runs):
            return "".join(kept).rstrip()
        # A paragraph begun again in other words: the same opening words as one before it, and the rest of the reply
        # going on after it. LIVE 8 November 2026, rehearsal 11: "**Homemade Hoverbike** was the opposite energy" and,
        # straight after it, "**Homemade Hoverbike** was the opposite register".
        opening = tuple(re.findall(r"[a-z0-9']+", part.lower())[:A_PARAGRAPH_BEGUN_AGAIN_IN])
        if len(opening) == A_PARAGRAPH_BEGUN_AGAIN_IN and opening in openings:
            dropped = True
            continue
        openings.add(opening)
        kept.append(part + (paragraphs[index + 1] if index + 1 < len(paragraphs) else ""))
        before |= runs
    return "".join(kept).rstrip() if dropped else str(text or "")


#: How many opening words two paragraphs share where the second is the first begun again.
A_PARAGRAPH_BEGUN_AGAIN_IN = 5


def what_it_is_given(system_prompt: Any, history: Any, blocks: Any) -> str:
    """What a turn is given and how long each part of it is, by the names the parts have; none of what they say."""
    import re

    def named(block: str) -> str:
        head = re.match(r"\s*(?:\[([^\]\n]{2,60})\]|#+ ([^\n]{2,60}))", block)
        return (head.group(1) or head.group(2)).strip() if head else "unnamed"

    said = [str(message.get("content") or "") for message in (history or []) if isinstance(message, dict)]
    parts = ", ".join(f"{named(str(block))} {len(str(block))}" for block in (blocks or []))
    return f"{len(str(system_prompt or ''))} characters of herself, {sum(map(len, said))} of {len(said)} messages, and {parts or 'no readings'}"


class _AnswersTheDesktopDirectly:
    """Lifted whole out of CognitiveEngine; see cognitive_engine.py."""

    async def _direct_user_facing_recovery(
        self,
        objective: str,
        mode: ThinkingMode,
        origin: str,
        reason: str,
    ) -> Thought | None:
        from .cognitive_engine import (
            _COGNITIVE_ENGINE_RECOVERABLE_ERRORS,
            Thought,
            get_container,
            logger,
            record_degradation,
            uuid,
        )

        if not self._is_user_facing_origin(origin):
            return None

        container = get_container()
        router = container.get("llm_router", default=None)
        if router is None or not hasattr(router, "think"):
            return None

        max_tokens = 384 if len(str(objective or "")) <= 900 else 640
        system_prompt = (
            "You are Aura's live CognitiveEngine recovery path. The main phase loop "
            "timed out or failed, but the user still needs one coherent answer. "
            "Answer the current user request directly and honestly. Do not mention "
            "reactive recovery, fallback, internal errors, hidden gates, or implementation "
            "details unless the user specifically asked for them."
        )
        try:
            content = await asyncio.wait_for(
                router.think(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": objective},
                    ],
                    origin=f"recovery_{origin}",
                    prefer_tier="primary",
                    foreground_request=True,
                    protected_foreground_lane=True,
                    is_background=False,
                    deep_handoff=False,
                    allow_deep_handoff=False,
                    allow_cloud_fallback=False,
                    skip_runtime_payload=False,
                    disable_prompt_cache=True,
                    clear_prompt_cache=True,
                    max_tokens=max_tokens,
                    num_predict=max_tokens,
                    timeout=15.0,
                ),
                timeout=17.0,
            )
        except _COGNITIVE_ENGINE_RECOVERABLE_ERRORS as rec_err:
            record_degradation(
                "cognitive_engine",
                rec_err,
                severity="degraded",
                action="continued after bounded user-facing direct recovery failed",
            )
            logger.warning("Bounded CognitiveEngine direct recovery failed (%s): %s", reason, rec_err)
            return None

        text = str(content or "").strip()
        if not text or text == "…" or text.startswith("background_thought_suppressed"):
            return None

        thought = Thought(
            id=str(uuid.uuid4()),
            content=text,
            mode=mode,
            confidence=0.65,
            reasoning=[
                f"Bounded user-facing direct recovery succeeded after cognitive failure: {reason}",
                "Recovery used the governed primary router with compact payload and no deep handoff.",
            ],
        )
        self.thoughts.append(thought)
        return thought

    @staticmethod
    def _direct_desktop_quick_reply_prompt_shape(
        context: dict[str, Any] | None,
        objective: str,
        self_condition_contract_covers_turn: bool,
    ) -> tuple[bool, Any]:
        from .cognitive_engine import (
            _turn_wants_a_derivation,
            answer_surface_token_floor,
        )

        prompt_shape = context.get("prompt_shape")
        if not isinstance(prompt_shape, dict):
            prompt_shape = {}
        visible_capacity_request = str(
            context.get("visible_user_message") or objective or ""
        ).strip()
        structural_answer_floor = answer_surface_token_floor(
            visible_capacity_request
        )
        # How much room an answer needs is a property of the question, not of
        # the lane it arrived on. "When does the second train catch the first,
        # and how far from the station?" is a two-part derivation either way;
        # on the quick lane it got the 512 floor, ran out mid-derivation at
        # "The first train has been traveling for 3:00pm + 2.25", and was
        # trimmed back to the last complete sentence — so the answer was never
        # given. Measured live 2026-07-27, along with a recall answer cut at
        # "Probably just read".
        shape_wants_room = bool(
            context.get("bounded_planning_contract", False)
            or prompt_shape.get("prefers_extended_answer", False)
            or prompt_shape.get("requires_single_reply_coverage", False)
            or int(prompt_shape.get("question_parts", 0) or 0) >= 2
            or structural_answer_floor > 256
            or _turn_wants_a_derivation(
                str(context.get("visible_user_message") or objective or "")
            )
        )
        if self_condition_contract_covers_turn:
            # A multi-clause condition check remains one bounded state report.
            # The route has already proved that no planning, execution,
            # retrieval, identity, or memory contract competes for coverage.
            # Treating its evidence distinctions as independent long-form asks
            # previously expanded a 256-token answer into a 1,024-token job.
            shape_wants_room = False
        return shape_wants_room, structural_answer_floor

    @staticmethod
    def _direct_desktop_quick_reply_part_2(
        advisory_factors: list[float],
        capability_inventory_contract: bool,
        context: dict[str, Any] | None,
        extended_full_mind_reply: bool,
        max_tokens: Any,
        memory_state_contract: bool,
        shape_wants_room: Any,
        structural_answer_floor: Any,
    ) -> tuple[Any, Any]:
        from .cognitive_engine import (
            _combine_advisory_token_factors,
        )

        if advisory_factors:
            max_tokens = max(
                128,
                int(max_tokens * _combine_advisory_token_factors(advisory_factors)),
            )
        # A narrow budget requires a narrow turn.
        #
        # These caps are right for what they were written for: "what did I
        # pin?" and "how much RAM?" have bounded, machine-readable answers.
        # A self-condition question is natural conversation: its evidence is
        # structured, but the answer is authored by the resident model and can
        # legitimately need more than a status-line budget. These caps are
        # wrong the moment such a request shares a message with something
        # substantive — the cap then sizes the whole turn by its smallest part.
        # Measured live 2026-07-27:
        # a pin-plus-philosophy message drew 172 tokens, ran out mid-sentence,
        # and the answer was discarded as a truncated tail.
        #
        # memory_state_contract_covers_turn is chat.py reporting what its own
        # parser found.
        narrow_state_contract = bool(
            memory_state_contract
            and context.get("memory_state_contract_covers_turn", True)
        )
        if narrow_state_contract and not shape_wants_room:
            max_tokens = max(128, min(max_tokens, 256))
        elif capability_inventory_contract and not shape_wants_room:
            max_tokens = max(160, min(max_tokens, 220))
        elif extended_full_mind_reply:
            max_tokens = max(1024, structural_answer_floor, min(max_tokens, 4096))
        elif shape_wants_room:
            # Capacity follows the visible work contract. Natural EOS keeps a
            # short answer short; reducing a five-part answer to a generic
            # middle band only guarantees a later retry.
            max_tokens = max(896, structural_answer_floor, min(max_tokens, 4096))
        else:
            # 512-token floor: a live conversational reply must have room to
            # finish its sentences even after advisory reductions.
            max_tokens = max(512, min(max_tokens, 1024))
        # The allocation includes spare room for finishing a sentence. The
        # completion floor describes the work the visible request requires;
        # the worker also uses it to decide whether computation is unresolved.
        # Passing the allocation as that floor made a greeting open a private
        # reasoning channel just because conversational replies get 512 tokens.
        completion_floor = min(max_tokens, max(1, int(structural_answer_floor)))
        return (int(context.get("max_tokens") or max_tokens),) * 2 if context.get("her_own_turn") else (completion_floor, max_tokens)

    @staticmethod
    def _direct_desktop_quick_reply_authority_head_always(
        capability_inventory_contract: bool,
        completion_retry_contract: bool,
        continuation_contract: bool,
        memory_state_contract: bool,
        obligation_contract: bool,
        self_condition_contract: bool,
        visible_user_message: str,
    ) -> tuple[Any, list[str]]:
        # ONE authority head, always the same bytes.
        #
        # This used to be five hand-written system prompts selected by contract
        # flag, all opening with the same sentence and differing after it. That
        # made the front of the prompt a different token sequence on almost
        # every turn, and the front of the prompt is the only part a KV cache
        # can reuse. Measured live 2026-09-07: two consecutive turns of one
        # conversation produced authority heads of 587 and 459 characters with
        # different digests, the prompt cache matched 0 tokens of 1,844, and
        # prefill was 17.7s of a 22s turn.
        #
        # The principle is the one already written forty lines below about
        # per-turn control state: what governs THIS turn belongs next to the
        # turn, not in the head every turn shares. These directives govern one
        # turn, so they travel with it.
        from .cognitive_engine import (
            _DESKTOP_AUTHORITY_HEAD,
            _record_the_capability_inventory_miss,
        )

        system_prompt = _DESKTOP_AUTHORITY_HEAD
        turn_dynamic_contracts: list[str] = []
        # No per-turn instructions. Every chat turn used to carry one of five scripts
        # under the label GROUNDING EVIDENCE ("Answer the user's current message
        # directly and naturally...", "Write exactly four short complete sentences
        # under 80 words..."), and a retry carried a sixth. They told her model how to
        # answer; none was evidence. What reaches her now is the turn and what is known
        # about it (tests/test_no_instruction_reaches_her.py).
        _record_the_capability_inventory_miss(
            capability_inventory_contract=capability_inventory_contract,
            system_prompt=system_prompt,
            visible_user_message=visible_user_message,
        )

        return system_prompt, turn_dynamic_contracts

    @staticmethod
    def _direct_desktop_quick_reply_task_grounding_blocks(
        capability_inventory_contract: bool,
        live_mind_context: Any,
        live_speech_frame: Any,
        memory_state_contract: bool,
        mind_context_contract: Any,
        self_condition_contract: bool,
    ) -> tuple[list[str], list[str]]:
        from .cognitive_engine import (
            _note_the_quick_reply_contract,
            get_lesion_registry,
            influence_channels,
        )

        task_grounding_blocks: list[str] = []
        ambient_grounding_blocks: list[str] = []
        # The block below tells the model its own state is "causal grounding for
        # the reply". Whether it is, is a measurement, and this is the switch
        # that lets the measurement happen: lesioned, the whole block is absent
        # and the turn runs without ever being told about the mind behind it.
        mind_context_lesioned = get_lesion_registry().is_lesioned(
            influence_channels.LIVE_MIND_CONTEXT_BLOCK
        )
        _note_the_quick_reply_contract(
            ambient_grounding_blocks=ambient_grounding_blocks,
            capability_inventory_contract=capability_inventory_contract,
            live_mind_context=live_mind_context,
            memory_state_contract=memory_state_contract,
            mind_context_contract=mind_context_contract,
            mind_context_lesioned=mind_context_lesioned,
            self_condition_contract=self_condition_contract,
        )
        if isinstance(live_speech_frame, dict) and live_speech_frame and not capability_inventory_contract:
            compact_frame = {
                key: live_speech_frame.get(key)
                for key in (
                    "attention_focus",
                    "dominant_action",
                    "dominant_emotions",
                    "interests",
                    "mood",
                    "requires_explicit_live_grounding",
                )
                if live_speech_frame.get(key) not in (None, "", [], {})
            }
            if compact_frame:
                ambient_grounding_blocks.append(
                    "[LIVE SPEECH GROUNDING]\n"
                    f"{compact_frame}\n"
                    "[END LIVE SPEECH GROUNDING]"
                )
        return ambient_grounding_blocks, task_grounding_blocks

    @staticmethod
    def _direct_desktop_quick_reply_context_challenge_evidence(
        canonical_memory_state_evidence: str,
        canonical_self_condition_context: str,
        context: dict[str, Any] | None,
        contract_grounding_blocks: Any,
        discourse_repair_contract: Any,
        self_condition_contract: bool,
        task_grounding_blocks: list[Any],
        user_prompt: Any,
    ) -> str:
        from .cognitive_engine import (
            logger,
        )

        context_challenge_evidence = str(
            context.get("contextual_relevance_evidence") or ""
        ).strip()
        if context_challenge_evidence:
            task_grounding_blocks.append(
                "[CONTEXT CHALLENGE EVIDENCE]\n"
                f"{context_challenge_evidence}"
            )
        action_episode_evidence = str(
            context.get("action_episode_evidence") or ""
        ).strip()
        if action_episode_evidence:
            task_grounding_blocks.append(action_episode_evidence)
        from core.conversation.answer_provenance import (
            AnswerProvenance,
            affect_context_for_prior_answer,
            provenance_grounding_json,
        )

        prior_answer_provenance = AnswerProvenance.from_value(
            context.get("prior_answer_provenance")
        )
        if prior_answer_provenance is not None:
            task_grounding_blocks.append(provenance_grounding_json(prior_answer_provenance))
            affect_reading = affect_context_for_prior_answer(prior_answer_provenance)
            if affect_reading:
                task_grounding_blocks.append(affect_reading)
        recall_evidence = str(context.get("conversation_recall_evidence") or "").strip()
        if recall_evidence:
            task_grounding_blocks.append(
                "[CONVERSATION RECALL EVIDENCE]\n"
                f"{recall_evidence}"
            )
        dated_passages = str(context.get("dated_transcript_passages") or "").strip()
        if dated_passages:
            task_grounding_blocks.append(dated_passages)
        deep_memory = str(context.get("deep_memory_context") or "").strip()
        if deep_memory:
            task_grounding_blocks.append(
                "[DEEP MEMORY RECALL]\n"
                f"{deep_memory}"
            )
        if canonical_memory_state_evidence:
            contract_grounding_blocks.append(
                "[CANONICAL MEMORY STATE EVIDENCE]\n"
                f"{canonical_memory_state_evidence}"
            )
        if self_condition_contract and canonical_self_condition_context:
            contract_grounding_blocks.append(
                "[CANONICAL SELF-CONDITION EVIDENCE]\n"
                f"{canonical_self_condition_context}"
            )
        declared_interlocutor = context.get("declared_interlocutor")
        if isinstance(declared_interlocutor, dict) and declared_interlocutor:
            # Typed turn data, separate from the utterance. The declaration is
            # retained in the transcript, while the final user role contains
            # only the text Aura must answer.
            contract_grounding_blocks.append(
                "[TURN INTERLOCUTOR]\n"
                + json.dumps(
                    {
                        "display_name": str(
                            declared_interlocutor.get("display_name") or ""
                        )[:80],
                        "speaking_role": "user",
                        "source": str(
                            declared_interlocutor.get("source") or ""
                        )[:80],
                        "authenticated": bool(
                            declared_interlocutor.get("authenticated", False)
                        ),
                    },
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                )
                + "\n[END TURN INTERLOCUTOR]"
            )
        if isinstance(discourse_repair_contract, dict) and discourse_repair_contract:
            # Typed discourse state, not a replacement answer.  The rejected
            # assistant wording was removed from role history above; this
            # preserves only the open semantic dimension the user pursued.
            contract_grounding_blocks.append(
                "[DISCOURSE REPAIR STATE]\n"
                + json.dumps(
                    {
                        "act": "repair_pursuit",
                        "focus_kind": str(
                            discourse_repair_contract.get("focus_kind") or ""
                        ),
                        "focus_terms": list(
                            discourse_repair_contract.get("focus_terms") or ()
                        )[:8],
                        "prior_question": str(
                            discourse_repair_contract.get("prior_question") or ""
                        )[:420],
                        "current_question": str(
                            discourse_repair_contract.get("current_question") or ""
                        )[:420],
                        "prior_answer_status": "rejected_by_user_pursuit",
                    },
                    ensure_ascii=True,
                    separators=(",", ":"),
                    sort_keys=True,
                )
                + "\n[END DISCOURSE REPAIR STATE]"
            )
        live_capability_condition = str(
            context.get("live_capability_condition") or ""
        ).strip()
        if live_capability_condition:
            # Facts, not a script. She says it however she says things.
            task_grounding_blocks.append(live_capability_condition)
        capability_evidence = str(
            context.get("grounded_capability_inventory_context") or ""
        ).strip()
        if capability_evidence:
            contract_grounding_blocks.append(
                "[GOVERNED CAPABILITY INVENTORY EVIDENCE]\n"
                f"{capability_evidence}"
            )
        self_claim_evidence = str(
            context.get("evidence_bound_self_claim_context") or ""
        ).strip()
        if self_claim_evidence:
            contract_grounding_blocks.append(
                "[EVIDENCE-BOUND SELF-CLAIM EVIDENCE]\n"
                f"{self_claim_evidence}"
            )
        try:
            from core.introspection.capability_map import (
                build_capability_map_context,
                is_actionable_request,
            )

            if is_actionable_request(user_prompt):
                # Action requests get the honest lane map so the mind
                # decomposes to granted paths (filesystem → scripting →
                # GUI) instead of declining whole tasks — observed live:
                # a notes+folder+export task declined entirely when only
                # raw GUI control was actually blocked.
                _cap_map = build_capability_map_context()
                if _cap_map:
                    task_grounding_blocks.append("[CAPABILITY MAP]\n" + _cap_map)
        except (ImportError, AttributeError, RuntimeError, OSError) as _cm_exc:
            logger.debug("Capability-map grounding unavailable: %s", _cm_exc)

        try:
            from core.introspection.self_forensics import (
                build_self_forensics_context,
                is_self_forensics_question,
            )

            if is_self_forensics_question(user_prompt):
                # Asked about her own shutdown/crash history, she gets her
                # actual black boxes (grace flag, sentinel log, incident
                # records, faults) — observed live: without this she
                # confabulated electromagnetic interference for a
                # generation-gate wedge, three rejected drafts in a row.
                _forensics = build_self_forensics_context()
                if _forensics:
                    task_grounding_blocks.append(
                        "[SELF-FORENSICS EVIDENCE]\n" + _forensics
                    )
        except (ImportError, AttributeError, RuntimeError, OSError) as _sf_exc:
            logger.debug("Self-forensics grounding unavailable: %s", _sf_exc)
        return action_episode_evidence

    @staticmethod
    async def _direct_desktop_quick_reply_part_6(
        context: dict[str, Any] | None,
        live_mind_generation_controls: Any,
        obligation_contract: bool,
        obligation_segment: str,
        origin: str,
        request_timeout: Any,
        router: Any,
        router_generation_metadata: dict[str, Any],
        router_kwargs: dict[str, Any],
    ) -> tuple[Any, dict[str, Any]]:
        from .cognitive_engine import (
            get_lesion_registry,
            influence_channels,
        )

        if obligation_contract:
            router_kwargs["user_surface_obligation_contract"] = True
            router_kwargs["user_surface_obligation_segment"] = obligation_segment
        # The lesion for this channel is omission, not substitution: a
        # neutral temperature is still a temperature somebody chose, and
        # measuring against one would compare two mind-derived settings
        # instead of comparing the mind's setting against its absence.
        if not get_lesion_registry().is_lesioned(
            influence_channels.LIVE_MIND_GENERATION_CONTROLS
        ):
            if "temperature" in live_mind_generation_controls:
                router_kwargs["temperature"] = live_mind_generation_controls["temperature"]
                router_kwargs["temp"] = live_mind_generation_controls["temperature"]
            if "top_p" in live_mind_generation_controls:
                router_kwargs["top_p"] = live_mind_generation_controls["top_p"]
        router_generation_metadata_sink: dict[str, Any] = {}
        from core.conversation.reply_stream import active_reply_stream

        router_kwargs['stream_user_surface'] = active_reply_stream() is not None
        router_kwargs["_generation_metadata_sink"] = (
            router_generation_metadata_sink
        )
        # The ninth clock, and the last hard one on this path.
        #
        # asyncio.wait_for cancels on a stopwatch and cannot tell a
        # generation that is writing from one that has stopped. Every
        # other clock a desktop turn passes through has been taught the
        # difference; this one was still counting.
        #
        # LIVE 2026-08-29: asked what she could work out about herself
        # from what she can measure, the turn ran 185 seconds and ended
        # in "TimeoutError: <no message; raised in
        # asyncio.timeouts:__aexit__>" — the empty message being what a
        # stopwatch has to say about work it did not watch. The person got
        # the canned apology.
        #
        # Same helper as the rest of them: it waits while tokens are
        # arriving, gives up on silence, and is bounded by the turn's own
        # ceiling. This origin is one a person types into, and the caller
        # already said so.
        from core.brain.llm_health_router_waiting import _await_while_it_is_working
        from core.runtime.turn_origin import a_person_is_waiting

        content = await _await_while_it_is_working(
            router.think(**router_kwargs),
            budget_s=request_timeout + 3.0,
            user_facing=True,
            # The bare origin, not the decorated one: every
            # "desktop_quick_*" matches the foreground prefix, so asking
            # about the decorated name says yes for an autonomous
            # initiative too. The origin judged as itself is the fact.
            person_is_waiting=a_person_is_waiting(
                origin, stated=context.get("a_person_is_waiting")
            ),
        )
        if router_generation_metadata_sink:
            router_generation_metadata = dict(router_generation_metadata_sink)
        elif hasattr(router, "get_last_generation_metadata"):
            raw_metadata = router.get_last_generation_metadata()
            if isinstance(raw_metadata, dict):
                router_generation_metadata = dict(raw_metadata)
        return content, router_generation_metadata

    @staticmethod
    def _direct_desktop_quick_reply_semantic_completion_incomplete(
        generation_stop_reason: str,
        surface_reasons: tuple[Any, ...],
        surface_receipt: Any,
        text: Any,
    ) -> tuple[Any, bool]:
        from .cognitive_engine import (
            _her_model_ended_it,
            _truncation_verdict,
            record_degradation,
        )

        semantic_completion_incomplete = bool(
            surface_receipt.get("semantic_completion_incomplete", False)
        )
        reply_generation_incomplete = not _her_model_ended_it(generation_stop_reason) and bool(
            semantic_completion_incomplete
            or "truncated_tail" in surface_reasons
            or generation_stop_reason
            in {"max_tokens", "deadline_exceeded", "soft_cancelled"}
            or _truncation_verdict(
                text,
                generation_stop_reason=generation_stop_reason,
            )
        )
        if reply_generation_incomplete:
            record_degradation(
                "cognitive_engine",
                RuntimeError("desktop_quick_reply_midsentence_cutoff"),
                severity="info",
                action=(
                    "preserved a clipped draft as incomplete so the chat route can "
                    "replace it with a full answer before surfacing"
                ),
            )
        # 0.8 immediately after a nonempty generation, before user feedback,
        # task outcome, factual verification, or even a correlated quality
        # receipt — so a fluent failure reinforced the components that shaped
        # it. The reply is not yet known to be good; what IS known is whether
        # it came out whole. A reply the budget cut mid-sentence is the one
        # signal available here, and it is negative.
        _quick_reward = 0.4 if reply_generation_incomplete else 0.6
        return _quick_reward, reply_generation_incomplete

    async def _direct_desktop_quick_reply_note_a_stated_answer(
        self, context: dict[str, Any], said: str
    ) -> tuple[str, str] | None:
        """When a person says what the answer was to the request she just answered, keep it as a solved example.

        Examples she meets are what she learns new kinds of problem from while
        idle (core/learning/examples_she_meets.py), and an answer a person
        gives is one she can learn from. Nothing in her chat recorded one until
        16 October, so she had never learned a kind from anything she met.
        """
        from core.conversation.delivered_history import delivered_exchange_messages
        from core.learning.examples_she_meets import a_person_answered, note_met_async

        from .cognitive_engine import logger, record_degradation

        messages = delivered_exchange_messages(context.get("recent_completed_exchanges"))
        if len(messages) < 2 or messages[-1].get("role") != "assistant" or messages[-2].get("role") != "user":
            return None
        request = str(messages[-2].get("content") or "")
        answer = a_person_answered(request, str(messages[-1].get("content") or ""), said)
        if answer is None:
            return None
        try:
            noted = await note_met_async(request, answer, "a_person_gave_it")
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("cognitive_engine", exc, severity="warning",
                               action="did not keep the answer a person gave as a solved example")
            return None
        if noted:
            logger.info("CognitiveEngine: kept %r, the answer a person gave, as a solved example for %r.",
                        answer, request[:120])
        return (request, answer)

    async def _direct_desktop_quick_reply_what_her_procedure_says(
        self, request: str, stated: str, router: Any, origin: str
    ) -> str | None:
        """What a kept procedure answers for the request a person just gave an answer to, when it answers otherwise.

        A person can be wrong. One who tells her the gcd of 4862 and 7854 is 375,
        when the procedure she keeps for that kind agreed with all 5,000 answers
        she knows, should meet that fact, not have her agree by default; the
        procedure is not retired on one person's word either
        (core/learning/examples_she_meets.py, disputes). Shown as evidence, as
        a skill's result is.
        """
        from core.learning.procedures_from_solved_examples import answers_agree

        planted = await self._direct_desktop_quick_reply_kept_procedure(request, router, origin)
        if planted is None or answers_agree(str(planted["answer"]), stated):
            return None
        from .cognitive_engine import logger

        logger.info("CognitiveEngine: the answer a person gave (%r) is not what her %s procedure says (%r).",
                    stated, planted["family"], planted["answer"])
        return (
            f"[SKILL RESULT: kept_procedure] For the earlier request \"{request[:300]}\", the procedure she keeps for "
            f"problems of the kind {planted['family']!r}, which agreed with all {planted['agreed_known']} answers she "
            f"knows for that kind, answers {planted['answer']}. The answer just given for it is {stated}."
        )

    async def _direct_desktop_quick_reply_queue_for_programs(self, request: str) -> bool:
        """Queue a request no kept procedure answered, when independent programs could settle it while she is idle.

        What they settle becomes a solved example she met
        (core/learning/examples_she_meets.note_to_check_async); the search is
        minutes long on her model, so it runs after the turn, not in it.
        """
        from core.brain.executable_reasoning import should_use_executable_reasoning
        from core.brain.reasoning_amplifier_v2 import is_amplifiable
        from core.conversation.session_scope import is_her_own_turn
        from core.learning.examples_she_meets import note_to_check_async

        from .cognitive_engine import record_degradation

        # A turn of hers answered no request: what it read is what she saw. LIVE 7 November 2026, dress rehearsal: a
        # remark's reading of a video ("playing, at 0:02 of 11:13. 0:01 seen: A man in a yellow shirt ...") was queued
        # as a problem she answered, taken for mathematics, and checked by three samples on her model while the
        # person's next request waited 35 seconds for it.
        if is_her_own_turn():
            return False
        task_type = await asyncio.to_thread(is_amplifiable, request)
        if task_type is None or not should_use_executable_reasoning(request, task_type=task_type):
            return False
        try:
            return await note_to_check_async(request)
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("cognitive_engine", exc, severity="warning",
                               action="did not queue the request for independent programs")
            return False

    async def _direct_desktop_quick_reply_kept_procedure(
        self, request: str, router: Any, origin: str
    ) -> dict[str, Any] | None:
        """What a kept procedure computes for this request, found before she drafts.

        Her desktop chat is answered here, and when it is no phase runs, so
        the phases' consult (core/phases/kept_procedures_in_a_turn.py) never
        reached a typed turn. Live 2026-10-16: asked a greatest common
        divisor her book keeps a procedure for, she worked it out alone.
        """
        from core.phases.kept_procedures_in_a_turn import kept_answer_for

        from .cognitive_engine import (
            _COGNITIVE_ENGINE_RECOVERABLE_ERRORS,
            logger,
            record_degradation,
        )

        try:
            planted = await kept_answer_for(request, router=router, origin=origin, tier="primary")
        except _COGNITIVE_ENGINE_RECOVERABLE_ERRORS as exc:
            record_degradation(
                "cognitive_engine",
                exc,
                severity="warning",
                action="drafted without consulting her kept procedures",
            )
            return None
        if planted is not None:
            logger.info(
                "CognitiveEngine: kept procedure for %s answered before the draft (%s).",
                planted["family"], planted["form"],
            )
        return planted

    async def _direct_desktop_quick_reply_amplify(
        self,
        request: str,
        draft: str,
        router: Any,
        router_kwargs: dict[str, Any],
        context: dict[str, Any],
        *,
        first_generation_s: float = 0.0,
    ) -> str | None:
        """Her draft, searched past by the verifier-backed amplifier when the question can be checked.

        The amplifier ran only in the phase pipeline, and desktop chat answers
        here without a phase, so on the turns people type it stood down as
        "not a user-facing turn" every time: about 300 times from 4 to 17
        October. Candidates go through her own turn's lane and messages, her
        draft is the first of them, and the search spends what is left of the
        turn's clock and no more. An answer replaces the draft only under the
        same authority the phase requires: a verifier that checked it, or
        independent programs that agree.
        """
        import time as _time

        from core.brain.generation_provenance import attributed_text
        from core.brain.reasoning_amplifier_flags import reasoning_amplifier_v2_enabled
        from core.conversation.supporting_evidence import has_supporting_reply_evidence

        from .cognitive_engine import (
            _COGNITIVE_ENGINE_RECOVERABLE_ERRORS,
            logger,
            record_degradation,
        )

        if has_supporting_reply_evidence() or not reasoning_amplifier_v2_enabled():
            return None
        from core.brain.reasoning_amplifier_v2 import amplify_turn, is_amplifiable

        from .cognitive_engine import _time_the_answer_needs

        task_type = await asyncio.to_thread(is_amplifiable, request)
        if task_type is None:
            return None
        try:
            token_cap = max(1, int(router_kwargs.get("max_tokens") or 1024))
        except (TypeError, ValueError, OverflowError):
            token_cap = 1024
        # A candidate is another answer to this request through this turn's lane, so it costs what her draft just
        # cost, as the turn's receipt measured it (docs/evidence/G09_BROAD_GAIN_PLAN_2026-10-07.md: "each
        # candidate's allowance from what her draft cost"); before anything is measured, the unit the turn's room was
        # granted in. LIVE 12 November 2026 it was priced as a generation with her whole private channel, which this
        # lane does not open: "52 s left on the turn, one candidate costs 741 s", and it had never run on a typed turn.
        from core.verify.turn_receipt import current_receipt

        spent = current_receipt().latency_s if current_receipt() is not None else {}
        candidate_s = max(first_generation_s, float(spent.get("prefill", 0.0)) + float(spent.get("decode", 0.0)))
        if candidate_s <= 0.0:
            candidate_s = await asyncio.to_thread(_time_the_answer_needs, request)
        deadline = context.get("cognitive_cycle_deadline_monotonic")
        try:
            from core.runtime.the_turn_clock import ROOM_KEPT_FOR_DELIVERY_S, the_turn_clock

            left_s = float(deadline) - _time.monotonic() - ROOM_KEPT_FOR_DELIVERY_S
            clock = the_turn_clock()
            if clock is not None:
                left_s = min(left_s, clock.remaining(reserve=ROOM_KEPT_FOR_DELIVERY_S))
        except (TypeError, ValueError):
            # not a failure: a turn with no deadline has no measured time to give; the stand-down below says so
            left_s = 0.0
        if candidate_s <= 0.0 or left_s < candidate_s:
            logger.info(
                "Reasoning amplifier in chat stood down for %s: %.0f s left on the turn, "
                "one candidate costs %.0f s.", task_type, max(0.0, left_s), candidate_s,
            )
            return None

        messages = list(router_kwargs.get("messages") or [])

        async def _gen(prompt: str, temperature: float) -> str:
            asked = [dict(m) for m in messages]
            for message in reversed(asked):
                if message.get("role") == "user":
                    message["content"] = prompt
                    break
            else:
                asked.append({"role": "user", "content": prompt})
            sink: dict[str, Any] = {}
            kwargs = dict(router_kwargs)
            kwargs.update(
                messages=asked,
                temperature=temperature,
                temp=temperature,
                timeout=candidate_s * 1.5,
                _generation_metadata_sink=sink,
                # What a candidate asks for is written and not done: a program for her sandbox to run, or another
                # answer to hold beside the first. LIVE 29 November 2026 a question of arithmetic was read as one to
                # call a tool for, every time it was asked again. She ran code and answered in a sentence where a
                # program was asked for, so none came, and seven of them took what was left of the turn: 393 s, and
                # her first answer was kept.
                allow_tools=False,
            )
            out = await router.think(**kwargs)
            if isinstance(out, dict):
                out = out.get("content") or out.get("response") or ""
            return attributed_text(str(out or "").strip(), dict(sink))

        try:
            result = await asyncio.wait_for(
                amplify_turn(
                    request,
                    _gen,
                    task_type=task_type,
                    time_budget_s=left_s,
                    extra_context={
                        "live_response_phase": True,
                        "disable_batched_candidates": True,
                        "generation_max_tokens": token_cap,
                        "seed_candidates": [draft] if draft else [],
                        "allow_textual_fallback_after_executable": True,
                    },
                ),
                timeout=left_s,
            )
        except (TimeoutError, *_COGNITIVE_ENGINE_RECOVERABLE_ERRORS) as exc:
            record_degradation(
                "cognitive_engine",
                exc,
                severity="warning",
                action="kept her draft after the amplifier in chat failed",
            )
            return None
        receipt = result.receipt.to_dict()
        authority = str(receipt.get("promotion_authority") or "none")
        promoted = ""
        if authority == "checked_verifier" and result.verified:
            promoted = str(result.answer or "").strip()
        logger.info(
            "[AmplifyV2-chat] task=%s mode=%s candidates=%s authority=%s -> %s",
            task_type, receipt.get("mode"), receipt.get("num_candidates"), authority,
            "adopted" if promoted and promoted != draft else "kept her draft",
        )
        return promoted if promoted and promoted != draft else None

    async def _direct_desktop_quick_reply(
        self,
        objective: str,
        mode: ThinkingMode,
        origin: str,
        context: dict[str, Any] | None,
        *,
        timeout_s: float,
    ) -> Thought | None:
        from .cognitive_engine import (
            _COGNITIVE_ENGINE_RECOVERABLE_ERRORS,
            _SINGLE_PASS,
            _STEERING_OFF,
            Thought,
            _apply_neurodynamic_sampling_bias,
            _bind_live_mind_generation_contract,
            _desktop_history_messages_from_context,
            _fit_history_to_what_is_left,
            _fit_prompt_to_what_the_turn_can_read,
            _live_mind_controls_bound,
            _restore_sentence_spacing,
            apply_channel,
            continuation_prompt_prefix,
            continuation_state_text,
            get_container,
            influence_channels,
            logger,
            normalize_live_mind_surface_control_receipt,
            project_user_surface_resume_capability,
            record_degradation,
            response_policy,
            uuid,
        )

        if not self._is_user_facing_origin(origin):
            return None
        if not isinstance(context, dict) or not bool(context.get("desktop_quick_reply_contract")):
            return None

        container = get_container()
        router = container.get("llm_router", default=None)

        # int() on caller input, outside the guarded router call below: a
        # string or a NaN raised TypeError/ValueError here and took the turn
        # down before any bounded failure thought could be produced. A bad
        # request is a bad request, not a crash.
        max_tokens = self._bounded_request_int(
            context.get("max_tokens"), default=768, low=1, high=32_768
        )
        advice = context.get("spiking_active_inference")
        imagination_frame = context.get("imagination_workspace")
        bicameral_frame = context.get("bicameral_advisory")
        cognitive_situation_frame = context.get("cognitive_situation_frame")
        sampling_sources: list[Any] = []
        if isinstance(advice, dict):
            sampling_sources.append(advice.get("sampling_bias") or {})
        if isinstance(imagination_frame, dict):
            sampling_sources.append(imagination_frame.get("sampling_bias") or {})
        if isinstance(bicameral_frame, dict):
            sampling_sources.append(bicameral_frame.get("sampling_bias") or {})
        if isinstance(cognitive_situation_frame, dict):
            sampling_sources.append(cognitive_situation_frame.get("sampling_bias") or {})
        memory_state_contract = bool(context.get("memory_state_contract", False))
        self_condition_contract = bool(context.get("self_condition_contract", False))
        self_condition_contract_covers_turn = bool(
            context.get(
                "self_condition_contract_covers_turn",
                self_condition_contract,
            )
        )
        capability_inventory_contract = bool(context.get("capability_inventory_contract", False))
        identity_continuity_contract = bool(
            context.get("identity_continuity_contract", False)
            or context.get("grounded_identity_continuity_context")
        )
        completion_retry_contract = bool(
            context.get("user_surface_completion_retry", False)
        )
        continuation_partial = continuation_state_text(
            context.get("user_surface_continuation_partial")
        )
        continuation_prefix = continuation_prompt_prefix(continuation_partial)
        continuation_contract = bool(
            completion_retry_contract
            and context.get("user_surface_continuation_contract", False)
            and continuation_partial
        )
        resume_capability = project_user_surface_resume_capability(
            context,
            continuation_contract=continuation_contract,
            # State, memory and identity readings arrive as fresh evidence
            # after cached dialogue. They share this lane's authority head;
            # only a different execution or decoder contract needs a rebuild.
            conversation_contract_compatible=not any(
                (
                    bool(context.get("desktop_execution_contract", False)),
                    bool(context.get("strict_answer_contract", False)),
                    bool(context.get("strict_value_contract", False)),
                    bool(context.get("proof_evaluation_contract", False)),
                    bool(context.get("completed_capability_evidence")),
                )
            ),
        )
        obligation_segment = str(
            context.get("user_surface_obligation_segment") or ""
        ).strip()
        obligation_parent_request = str(
            context.get("user_surface_obligation_parent_request") or ""
        ).strip()
        obligation_partial = continuation_state_text(
            context.get("user_surface_obligation_partial")
        )
        obligation_contract = bool(
            completion_retry_contract
            and context.get("user_surface_obligation_contract", False)
            and obligation_segment
            and obligation_parent_request
        )
        shape_wants_room, structural_answer_floor = self._direct_desktop_quick_reply_prompt_shape(context, objective, self_condition_contract_covers_turn)
        extended_full_mind_reply = bool(
            context.get("require_full_foreground_mind_reply", False) and shape_wants_room
        )
        canonical_memory_state_evidence = str(
            context.get("canonical_memory_state_evidence") or ""
        ).strip()
        canonical_self_condition_context = str(
            context.get("canonical_self_condition_context") or ""
        ).strip()
        advisory_factors: list[float] = []
        for sampling in sampling_sources:
            if isinstance(sampling, dict):
                try:
                    factor_value = float(sampling.get("max_tokens_factor", 1.0))
                except (TypeError, ValueError):
                    factor_value = 1.0
                if 0.25 <= factor_value <= 1.25:
                    if capability_inventory_contract and factor_value < 1.0:
                        continue
                    advisory_factors.append(factor_value)
        completion_floor, max_tokens = self._direct_desktop_quick_reply_part_2(advisory_factors, capability_inventory_contract, context, extended_full_mind_reply, max_tokens, memory_state_contract, shape_wants_room, structural_answer_floor)
        request_timeout_cap = (
            response_policy.USER_FACING_COMPLETION_DEADLINE_MAX_S
            if shape_wants_room
            else 180.0
        )
        request_timeout = max(
            12.0,
            min(
                max(12.0, float(timeout_s or 32.0) - 5.0),
                request_timeout_cap,
            ),
        )
        if memory_state_contract or self_condition_contract:
            request_timeout = min(request_timeout, 90.0)
        if capability_inventory_contract:
            request_timeout = min(request_timeout, 28.0)
        visible_user_message = str(context.get("visible_user_message") or objective or "").strip()
        stated = None
        if not (continuation_contract or obligation_contract):
            stated = await self._direct_desktop_quick_reply_note_a_stated_answer(context, visible_user_message)
        recent_conversation_context = str(context.get("recent_conversation_context") or "").strip()
        history_messages, history_reach_note = await asyncio.to_thread(
            _desktop_history_messages_from_context, context,
        )
        discourse_repair_contract = context.get("discourse_repair_contract")
        if isinstance(discourse_repair_contract, dict):
            from core.utils.injected_blocks import is_stamped_runtime_payload

            if is_stamped_runtime_payload(discourse_repair_contract) and bool(
                discourse_repair_contract.get("active")
            ):
                from core.conversation.discourse_repair_pursuit import (
                    apply_repair_pursuit_to_history,
                )

                # The user's pursuit rejects the prior answer, not the earlier
                # context.  Leaving that assistant text in history turns it
                # into the strongest few-shot example for the replacement and
                # reproduces the same evasion nearly verbatim.
                history_messages = apply_repair_pursuit_to_history(
                    history_messages,
                    discourse_repair_contract,
                )
            else:
                discourse_repair_contract = {}
        live_speech_frame = context.get("live_speech_grounding_frame")
        live_mind_context = context.get("live_mind_context")
        live_mind_required = bool(context.get("live_mind_context_required", False))
        # The visible request is bound before the cognitive loop starts. Use
        # that turn-owned control contract here instead of deriving a second
        # one from a later view of the same context. Two derivations produced
        # requested-depth=2 in the parent and applied-depth=1 in the worker on
        # one live turn, so neither receipt described the execution it judged.
        live_mind_generation_controls = _bind_live_mind_generation_contract(context)
        # The spiking model's temperature and top-p deltas reach the sampler
        # here. Before this they were computed every turn and dropped, leaving
        # a prompt sentence as the neurodynamics' only actuator.
        live_mind_generation_controls = _apply_neurodynamic_sampling_bias(
            live_mind_generation_controls, advice
        )
        context["live_mind_generation_controls"] = dict(
            live_mind_generation_controls
        )
        live_mind_controls_bound = _live_mind_controls_bound(
            live_mind_context,
            live_mind_generation_controls,
        )
        # The three flags below gate the structured floors, which return
        # self-condition, planning, capability and identity answers at high
        # confidence with live-mind metadata attached. They used to be
        # satisfiable from the caller's own context booleans — and the last
        # branch re-derived controls_bound as True from them, bypassing
        # _live_mind_controls_bound entirely. A caller could therefore mint a
        # proof-bearing reply by asserting that it was entitled to one.
        #
        # A context fallback is still allowed, but only when the payload
        # carries this runtime's stamp: then the booleans are the runtime's own
        # summary of a snapshot it produced, not a claim about itself.
        from core.utils.injected_blocks import is_stamped_runtime_payload

        _context_attested = is_stamped_runtime_payload(live_mind_context)
        live_mind_snapshot_ready = bool(
            isinstance(live_mind_context, dict)
            and isinstance(live_mind_context.get("mind_snapshot_quality"), dict)
            and live_mind_context["mind_snapshot_quality"].get("ready")
        )
        if not live_mind_snapshot_ready and _context_attested:
            live_mind_snapshot_ready = bool(context.get("live_mind_snapshot_ready"))
        live_mind_required_subsystems_ok = bool(
            isinstance(live_mind_context, dict)
            and live_mind_context.get("required_subsystems_ok")
        )
        if not live_mind_required_subsystems_ok and _context_attested:
            live_mind_required_subsystems_ok = bool(
                context.get("live_mind_required_subsystems_ok")
            )
        # controls_bound comes from _live_mind_controls_bound and nowhere else.
        # It used to be re-derived True here from the flags above, which is the
        # check answering to the thing it was checking.
        if live_mind_controls_bound and not (
            live_mind_generation_controls
            and live_mind_snapshot_ready
            and live_mind_required_subsystems_ok
        ):
            live_mind_controls_bound = False
        # A typed self-condition projection is evidence for Aura's answer, not
        # Aura's answer.  Returning it here bypassed the resident model entirely
        # and made an ordinary "how are you?" turn look like a health endpoint.
        # Keep the projection in the grounded prompt below.  The route may use a
        # visibly bounded projection only after model generation and one
        # same-worker corrective attempt have both failed.
        # A planning outline, the capability catalogue and the identity text were
        # each returned here as her reply, without her model: three written
        # answers spoken in her name. The catalogue is a measurement and reaches
        # her below as evidence; the outline and the identity text were written
        # by hand for her to say, so they are not evidence of anything.
        if router is None or not hasattr(router, "think"):
            return None
        live_runtime_required = bool(
            context.get("live_runtime_payload_required", False)
            or (live_mind_required and isinstance(live_mind_context, dict))
        )
        system_prompt, turn_dynamic_contracts = self._direct_desktop_quick_reply_authority_head_always(capability_inventory_contract, completion_retry_contract, continuation_contract, memory_state_contract, obligation_contract, self_condition_contract, visible_user_message)
        mind_context_contract = self._contract_safe(
            context.get("mind_context_contract"), self._MIND_CONTRACT_LIMIT
        )
        # Per-turn control state belongs next to the turn it governs. Keeping it
        # out of the stable system head lets the resident model reuse the full
        # identity/persona prefix and prior conversation KV across turns.
        contract_grounding_blocks: list[str] = list(turn_dynamic_contracts)
        ambient_grounding_blocks, task_grounding_blocks = self._direct_desktop_quick_reply_task_grounding_blocks(capability_inventory_contract, live_mind_context, live_speech_frame, memory_state_contract, mind_context_contract, self_condition_contract)
        user_prompt = visible_user_message or objective
        # What she senses for this turn, and what she has verified that it bears on (L10).
        from .what_she_brings_to_a_turn import grounding_she_brings_off_the_loop

        if not (continuation_contract or obligation_contract):
            task_grounding_blocks.extend(await grounding_she_brings_off_the_loop(context, user_prompt))
        kept_planted = None
        if not (continuation_contract or obligation_contract):
            kept_planted = await self._direct_desktop_quick_reply_kept_procedure(user_prompt, router, origin)
            if kept_planted is not None:
                from core.phases.kept_procedures_in_a_turn import kept_answer_evidence

                task_grounding_blocks.append(kept_answer_evidence(kept_planted))
            elif stated is not None:
                contradiction = await self._direct_desktop_quick_reply_what_her_procedure_says(*stated, router, origin)
                if contradiction:
                    task_grounding_blocks.append(contradiction)
        action_episode_evidence = self._direct_desktop_quick_reply_context_challenge_evidence(canonical_memory_state_evidence, canonical_self_condition_context, context, contract_grounding_blocks, discourse_repair_contract, self_condition_contract, task_grounding_blocks, user_prompt)

        # What the turn can afford to read, now that both claimants exist.
        # The system prompt is what she cannot answer without, so it is
        # served first and the conversation takes the remainder; both are
        # held to the same measured rate.
        history_messages, budget_note = _fit_history_to_what_is_left(
            history_messages,
            system_prompt=system_prompt,
            max_tokens=max_tokens,
        )
        if budget_note or history_reach_note:
            ambient_grounding_blocks.append(budget_note or history_reach_note)
        from core.conversation.delivered_history import retained_exchange_timing

        if transcript_timing := retained_exchange_timing(history_messages):
            ambient_grounding_blocks.append(transcript_timing)

        if recent_conversation_context and not history_messages:
            ambient_grounding_blocks.append(
                "[RECENT COMPLETED CONVERSATION FOR CONTINUITY ONLY]\n"
                f"{recent_conversation_context}\n"
                "[END RECENT COMPLETED CONVERSATION]"
            )

        # Completion needs the observations for the original turn. Keep them
        # while skipping a fresh read of ambient state or unrelated memory.
        if continuation_contract or obligation_contract:
            from core.conversation.supporting_evidence import fenced_specialist_findings
            from core.conversation.turn_evidence_custody import turn_world_evidence

            request = obligation_parent_request if obligation_contract else user_prompt
            findings = fenced_specialist_findings(request)
            contract_grounding_blocks = []
            task_grounding_blocks = list(turn_world_evidence())
            if findings:
                task_grounding_blocks.append(findings)
            ambient_grounding_blocks = []

        router_generation_metadata: dict[str, Any] = {}
        try:
            from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE, stamp_grounding

            # The other prompt builder has a budget table and trims to it.
            # This one is the builder every desktop conversation goes through
            # and it had none: measured live on 2026-08-28, a turn whose
            # question was 213 characters carried a 96,430-character system
            # message — 28,147 tokens, ~46 seconds of reading before a token —
            # to serve an answer of fifty.
            #
            # The budget is not a number chosen here. It is what the turn can
            # afford to read given what its own answer costs to write, from
            # rates the reserve measured on this hardware and kept across
            # restarts. A thousand-token answer buys more prompt than the
            # assembler produces and is not trimmed at all.
            system_prompt = _fit_prompt_to_what_the_turn_can_read(
                system_prompt,
                request=visible_user_message or objective,
                max_tokens=max_tokens,
                room_taken=sum(
                    len(str(message.get("content") or ""))
                    for message in (history_messages or [])
                )
                + len(str(visible_user_message or objective or "")),
            )
            messages = [stamp_grounding({"role": "system", "content": system_prompt})]
            if history_messages:
                messages.extend(history_messages)
            grounding_blocks = [
                *contract_grounding_blocks,
                *task_grounding_blocks,
                *ambient_grounding_blocks,
            ]
            logger.info("This turn is given %s.", what_it_is_given(system_prompt, history_messages, grounding_blocks))
            if grounding_blocks:
                messages.append(
                    stamp_grounding(
                        {
                            "role": RUNTIME_EVIDENCE_ROLE,
                            "content": (
                                "[GROUNDING EVIDENCE FOR THIS TURN]\n"
                                + "\n\n".join(grounding_blocks)
                                + "\n[END GROUNDING EVIDENCE FOR THIS TURN]"
                            ),
                            "metadata": {
                                "type": "turn_grounding",
                                "snapshot_owner": "cognitive_engine",
                                "evidence_priority": (
                                    "contract",
                                    "task",
                                    "ambient",
                                ),
                                "live_mind_context_bound": bool(
                                    isinstance(live_mind_context, dict)
                                    and live_mind_context
                                    and _context_attested
                                ),
                            },
                        }
                    )
                )
            # A turn of her own that nobody's words open is checked against no one's question. LIVE 7 November 2026,
            # rehearsal 1: each remark while a video played was checked against the request that started the watching,
            # and refused for not answering "tell me what you think it'll be about"; the one let through answered it again.
            her_own = bool(context.get("her_own_turn")) and not str(context.get("visible_user_message") or "").strip()
            validation_prompt = "" if her_own else (visible_user_message or objective)
            if obligation_contract:
                messages.append(
                    {"role": "user", "content": obligation_parent_request}
                )
                if obligation_partial:
                    messages.append(
                        {"role": "assistant", "content": obligation_partial}
                    )
                messages.append({"role": "user", "content": obligation_segment})
                validation_prompt = obligation_segment
            elif not context.get("her_own_turn") or context.get("visible_user_message"):  # a remark of hers ends on what she senses
                from core.conversation.supporting_evidence import (
                    questions_remaining_after_checked_clauses,
                    the_question_after_specialist_inputs,
                )

                delivered = "\n\n".join(grounding_blocks)
                question = the_question_after_specialist_inputs(user_prompt, user_prompt, delivered)
                if question != user_prompt and not continuation_contract:
                    validation_prompt = questions_remaining_after_checked_clauses(user_prompt) or validation_prompt
                messages.append({"role": "user", "content": question})
            if continuation_contract:
                messages.append(
                    {"role": "assistant", "content": continuation_prefix}
                )
            router_kwargs = {
                "messages": messages,
                "origin": f"desktop_quick_{origin}",
                "cognitive_mode": mode.name.lower(),
                "prefer_tier": "primary",
                "foreground_request": True,
                "protected_foreground_lane": True,
                "cognitive_engine_required": bool(
                    context.get("cognitive_engine_required", False)
                ),
                "desktop_cognitive_engine_required": bool(
                    context.get("desktop_cognitive_engine_required", False)
                ),
                "is_background": False, "her_own_turn": bool(context.get("her_own_turn")), "hard_output_token_ceiling": int(context.get("hard_output_token_ceiling") or 2 * int(max_tokens)) if context.get("her_own_turn") else None, "stop_sequences": context.get("stop_sequences") or None, "private_channel_budget": context.get("private_channel_budget") or None,
                "deep_handoff": False,
                "allow_deep_handoff": False,
                "allow_cloud_fallback": False,
                "allow_mesh_cognition": False,
                "skip_runtime_payload": True,
                "memory_state_contract": memory_state_contract,
                "self_condition_contract": self_condition_contract,
                "self_condition_contract_covers_turn": (
                    self_condition_contract_covers_turn
                ),
                "capability_inventory_contract": capability_inventory_contract,
                "clean_user_surface_contract": True,
                # Every clean user turn measures semantic completion. Natural
                # EOS remains available; this contract preserves an incomplete
                # deadline/max-token draft and its exact continuation state.
                "semantic_completion_contract": not context.get("her_own_turn"),  # a turn of hers owes no one an answer
                "user_surface_validation_prompt": validation_prompt,
                "user_surface_sensory_evidence": context.get(
                    "turn_sensory_evidence"
                ),
                # Wrapped so a paired trial can run this exact code with the
                # contribution removed, rather than reconstructing what that
                # would have looked like. Outside a trial this is one dict
                # lookup and the value passes through unchanged.
                "clean_user_surface_recurrent_loops": apply_channel(
                    influence_channels.LIVE_MIND_RECURRENT_LOOPS,
                    live_mind_generation_controls.get(
                        "clean_user_surface_recurrent_loops",
                        _SINGLE_PASS,
                    ),
                    neutral=_SINGLE_PASS,
                ),
                "clean_user_surface_steering_alpha": apply_channel(
                    influence_channels.LIVE_MIND_STEERING_ALPHA,
                    live_mind_generation_controls.get(
                        "clean_user_surface_steering_alpha",
                        _STEERING_OFF,
                    ),
                    neutral=_STEERING_OFF,
                ),
                "live_mind_controls_bound": live_mind_controls_bound,
                "live_mind_generation_controls": dict(live_mind_generation_controls),
                "live_mind_snapshot_ready": live_mind_snapshot_ready,
                "live_mind_required_subsystems_ok": live_mind_required_subsystems_ok,
                "live_context_already_grounded": bool(
                    isinstance(live_mind_context, dict)
                    and live_mind_context
                    and _context_attested
                ),
                "recent_actions_already_grounded": bool(action_episode_evidence),
                # No disable_prompt_cache here. This is the lane the desktop UI
                # actually talks through (origin=desktop_quick_*), and it was
                # the FOURTH place independently switching the cache off for the
                # conversation — after the chat contract, the inference gate's
                # foreground force-set, and the worker's own bypass list. Each
                # one made the others invisible: lifting three still produced a
                # turn with no cache lookup logged at all.
                #
                # Reuse is scoped to `user_surface` and is KV for a
                # byte-identical prefix, so within the scope the only shared
                # state is this conversation's own history. `clear_prompt_cache`
                # was worse than the disable: it wiped every other lane's entry
                # on every user turn.
                "max_tokens": max_tokens,
                "num_predict": max_tokens,
                # Why this budget, not just how big. The gate's starvation
                # floor is flat 512, so pressure scaling could cut a 896-token
                # derivation to 459 and the floor would "rescue" it back to
                # 512 — the caller's reason for asking was never carried, so
                # the train problem still ran out of room at "- The".
                "reply_needs_room": shape_wants_room,
                "user_surface_completion_floor": completion_floor,
                "sampling_bias": apply_channel(
                    influence_channels.SPIKING_SAMPLING_BIAS,
                    advice.get("sampling_bias") if isinstance(advice, dict) else None,
                    neutral=None,
                ),
                "imagination_sampling_bias": apply_channel(
                    influence_channels.IMAGINATION_SAMPLING_BIAS,
                    (
                        imagination_frame.get("sampling_bias")
                        if isinstance(imagination_frame, dict)
                        else None
                    ),
                    neutral=None,
                ),
                "bicameral_sampling_bias": apply_channel(
                    influence_channels.BICAMERAL_SAMPLING_BIAS,
                    (
                        bicameral_frame.get("sampling_bias")
                        if isinstance(bicameral_frame, dict)
                        else None
                    ),
                    neutral=None,
                ),
                "cognitive_situation_sampling_bias": (
                    cognitive_situation_frame.get("sampling_bias")
                    if isinstance(cognitive_situation_frame, dict)
                    else None
                ),
                "timeout": request_timeout,
            }
            if continuation_contract:
                # One continuation owns the remaining surface. Keep enough
                # capacity for any unserved obligations rather than splitting
                # completion across a chain of progressively smaller decodes.
                continuation_tokens = max(512, min(structural_answer_floor, 1024))
                router_kwargs["max_tokens"] = continuation_tokens
                router_kwargs["num_predict"] = continuation_tokens
                router_kwargs["user_surface_completion_floor"] = continuation_tokens
                router_kwargs["reply_needs_room"] = True
                router_kwargs["user_surface_continuation_contract"] = True
                router_kwargs["user_surface_continuation_partial"] = continuation_partial
            router_kwargs.update(resume_capability.context)
            # The corpus reading the gate takes for this turn sees the conversation it continues, so "how
            # many did he win?" knows who he is (core/knowledge/corpus_grounding.py).
            from core.knowledge.corpus_grounding import the_conversation_this_turn_continues
            from core.state.aura_state import IdentityKernel

            her_name = str(getattr(IdentityKernel, "name", "") or "")
            with the_conversation_this_turn_continues(
                [
                    ("user" if message.get("role") == "user" else "aura", str(message.get("content") or ""))
                    for message in (history_messages or [])
                    if message.get("role") in {"user", "assistant"}
                ],
                speakers=(her_name, *her_name.split()) if her_name else (),
            ):
                generation_started = time.monotonic()
                content, router_generation_metadata = await self._direct_desktop_quick_reply_part_6(context, live_mind_generation_controls, obligation_contract, obligation_segment, origin, request_timeout, router, router_generation_metadata, router_kwargs)
                first_generation_s = time.monotonic() - generation_started
        except _COGNITIVE_ENGINE_RECOVERABLE_ERRORS as exc:
            record_degradation(
                "cognitive_engine",
                exc,
                severity="degraded",
                action=(
                    "surfaced bounded desktop inference failure without entering "
                    "a second heavyweight model path"
                ),
                enforce_failure_policy=False,
            )
            logger.warning("Desktop quick CognitiveEngine generation failed: %s", exc)
            if kept_planted is None:
                if bool(
                    context.get("desktop_cognitive_engine_required", False)
                    or context.get("cognitive_engine_required", False)
                ):
                    return self._desktop_cognitive_failure_thought(
                        mode,
                        f"compact_desktop_generation_failed:{type(exc).__name__}",
                    )
                return None
            content = ""

        from core.conversation.runtime_notice import is_the_runtimes_notice

        notice = is_the_runtimes_notice(content)
        text = str(content or "").strip()
        if not text or text == "…" or text.startswith("background_thought_suppressed"):
            if kept_planted is not None:
                text = ""
            elif bool(
                context.get("desktop_cognitive_engine_required", False)
                or context.get("cognitive_engine_required", False)
            ):
                generation_failure_class = str(
                    router_generation_metadata.get("error") or ""
                ).strip()
                if generation_failure_class != "surface_quality_rejected":
                    record_degradation(
                        "cognitive_engine",
                        RuntimeError("compact desktop generation returned no usable text"),
                        severity="degraded",
                        action=(
                            "surfaced bounded desktop inference failure without entering "
                            "a second heavyweight model path"
                        ),
                        enforce_failure_policy=False,
                    )
                else:
                    logger.warning(
                        "Desktop quick CognitiveEngine generation was intentionally "
                        "rejected by the worker quality gate."
                    )
                return self._desktop_cognitive_failure_thought(
                    mode,
                    generation_failure_class or "compact_desktop_generation_empty",
                    generation_metadata=router_generation_metadata,
                )
            else:
                return None
        # What a person says, and not what they would do: a gesture is not said, in a reply as in a remark.
        from core.skills.watching_along import without_gestures

        if not notice:
            text = without_gestures(said_once(_restore_sentence_spacing(text))) or text
        served_kept_result = False
        if kept_planted is not None:
            from core.phases.kept_procedures_in_a_turn import after_the_draft

            stated, voice = await after_the_draft("" if notice else text, kept_planted)
            logger.info(
                "CognitiveEngine: kept answer for %s, %s (known answers agreed: %s).",
                kept_planted.get("family"), voice, kept_planted.get("agreed_known"),
            )
            if not stated:
                text = str(kept_planted["answer"])
                router_generation_metadata = dict(kept_planted.get("generation_metadata") or {})
                served_kept_result = True
        elif not (continuation_contract or obligation_contract):
            await self._direct_desktop_quick_reply_queue_for_programs(user_prompt)
            amplified = await self._direct_desktop_quick_reply_amplify(
                user_prompt, "" if notice else text, router, router_kwargs, context,
                first_generation_s=first_generation_s,
            )
            if amplified is not None:
                text = amplified
        surface_receipt = (
            router_generation_metadata.get("surface_control_receipt")
            if isinstance(router_generation_metadata, dict)
            else None
        )
        if not isinstance(surface_receipt, dict):
            surface_receipt = {}
        from core.conversation.left_unanswered import settle_by_meaning

        await asyncio.to_thread(settle_by_meaning, surface_receipt, user_prompt, text)
        surface_reasons = tuple(surface_receipt.get("surface_quality_gate_reasons") or ())
        generation_stop_reason = str(
            surface_receipt.get("generation_stop_reason") or ""
        )
        _quick_reward, reply_generation_incomplete = self._direct_desktop_quick_reply_semantic_completion_incomplete(generation_stop_reason, surface_reasons, surface_receipt, text)
        imagination_feedback = self._learn_imagination_workspace_outcome(
            context,
            outcome="desktop_quick_reply",
            reward=_quick_reward,
        )
        bicameral_feedback = self._learn_bicameral_advisory_outcome(
            context,
            outcome="desktop_quick_reply",
            reward=_quick_reward,
        )
        surface_control_receipt = (
            router_generation_metadata.get("surface_control_receipt")
            if isinstance(router_generation_metadata, dict)
            else None
        )
        if not isinstance(surface_control_receipt, dict):
            surface_control_receipt = {}
        surface_control_receipt = normalize_live_mind_surface_control_receipt(
            surface_control_receipt,
            controls_bound=live_mind_controls_bound,
            generation_controls=live_mind_generation_controls,
            source="cognitive_engine_direct_quick_reply_controls",
        )

        return Thought(
            id=str(uuid.uuid4()),
            content=text,
            mode=mode,
            confidence=0.72,
            reasoning=[
                (
                    "Desktop quick reply used the independently checked procedure result."
                    if served_kept_result
                    else "Desktop quick reply used the governed primary router through CognitiveEngine."
                ),
                (
                    "The compact path disabled deep handoff and prompt-cache reuse; "
                    "live mind context was embedded without duplicating the heavyweight runtime payload."
                    if live_runtime_required
                    else "The compact path disabled deep handoff, runtime payload, and prompt-cache reuse."
                ),
            ],
            metadata={
                "kept_procedure": kept_planted,
                "spiking_active_inference": advice
                if isinstance(advice, dict)
                else None,
                "imagination_workspace": imagination_frame
                if isinstance(imagination_frame, dict)
                else None,
                "imagination_workspace_feedback": imagination_feedback,
                "bicameral_advisory": bicameral_frame
                if isinstance(bicameral_frame, dict)
                else None,
                "bicameral_advisory_feedback": bicameral_feedback,
                "cognitive_situation_frame": cognitive_situation_frame
                if isinstance(cognitive_situation_frame, dict)
                else None,
                "live_mind_controls_bound": live_mind_controls_bound,
                "live_mind_generation_controls": dict(live_mind_generation_controls),
                "live_mind_snapshot_ready": live_mind_snapshot_ready,
                "live_mind_required_subsystems_ok": live_mind_required_subsystems_ok,
                "live_mind_context_required": live_mind_required,
                "live_mind_surface_control_receipt": surface_control_receipt,
                "live_mind_controls_worker_applied": bool(
                    surface_control_receipt.get("live_mind_controls_bound")
                    and surface_control_receipt.get("applied")
                ),
                "reply_generation_incomplete": reply_generation_incomplete,
                "reply_generation_stop_reason": generation_stop_reason,
                "reply_generation_failure_reasons": surface_reasons,
                "reply_original_chars": len(text),
                "self_condition_contract": self_condition_contract,
                "self_condition_evidence_id": str(
                    (
                        context.get("canonical_self_condition_projection")
                        if isinstance(
                            context.get("canonical_self_condition_projection"),
                            dict,
                        )
                        else {}
                    ).get("evidence_id")
                    or ""
                ),
                "response_path": (
                    "kept_procedure" if served_kept_result
                    else "cognitive_engine_self_condition"
                    if self_condition_contract
                    else ""
                ),
            },
        )

