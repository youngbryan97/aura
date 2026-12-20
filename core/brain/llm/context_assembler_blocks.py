"""The blocks a system prompt and a message list are assembled from.

Lifted whole out of `context_assembler`. Every name taken from it is imported at
CALL time: that module imports this one to build the class, and a test that
patches a name on it has to reach the code that reads it.
"""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

logger = logging.getLogger(__name__)

_WORLD_VALUE_MAX_CHARS = 200

if TYPE_CHECKING:
    from .context_assembler import (
        AuraState,
    )


#: Origins told, once, that their prompts carry no relational memory. Withholding
#: it is a standing state of a request path, not an event: a subject-core run
#: binds no principal at all, because the binding lives in the chat routes
#: (`interface/routes/chat.py`) and a driver calls `turn_once` directly. The
#: reports ground of 29 September recorded 332 degradations and 332 faults for
#: one such state, which is 331 records of nothing new and a real fault harder
#: to find among them. Bounded by the closed set of request origins.
_WITHHELD_FROM: set[str] = set()


def _withholding_relational_memory(request_origin: str, hinted_agent: Any) -> None:
    """Record, once per origin, that this path has no principal to serve under."""
    from .context_assembler import record_degradation

    origin = str(request_origin or "unknown")
    if origin in _WITHHELD_FROM:
        return
    _WITHHELD_FROM.add(origin)
    record_degradation(
        "context_assembler.relational_scope",
        RuntimeError(
            f"relational memory withheld: no bound principal for {origin} requests "
            f"(hint was {str(hinted_agent)[:60]!r})"
        ),
        severity="warning",
        action="assembled the prompt without identity-scoped relational memory",
    )


def forget_withheld_origins_for_test() -> None:
    """Test helper: the module remembers which origins it has already told."""
    _WITHHELD_FROM.clear()


class _BuildsThePromptBlocks:
    """Lifted whole out of ContextAssembler; see context_assembler.py."""

    @staticmethod
    def _latest_user_message(state: AuraState) -> str:
        from .context_assembler import logger, record_degradation

        try:
            for message in reversed(getattr(state.cognition, "working_memory", []) or []):
                role = str(message.get("role", "") or "").strip().lower()
                if role == "user":
                    return str(message.get("content", "") or "")
        except (AttributeError, TypeError) as _exc:
            record_degradation('context_assembler', _exc)
            logger.debug("Suppressed Exception: %s", _exc)
        return ""


    @staticmethod
    def _prompt_safe_line(text: Any, *, limit: int = _WORLD_VALUE_MAX_CHARS) -> str:
        """One line of stored world state, fit to be read rather than obeyed.

        Newlines are collapsed because a stored value carrying its own is a
        value that can invent a section header in a list of dashes. Credential
        shapes go through the same redactor the log sink uses: a preference is
        whatever the conversation put there, and "my key is sk-..." is a
        sentence people say.

        The credential tier only. The personal tier would take an email address
        or a phone number out of a preference, and here those are the payload
        rather than the leak — this prompt stays on this machine, and a person
        who told her their number expects her to know it.
        """
        from core.security.structural_redaction import CREDENTIAL_PATTERNS, redact_text

        flat = " ".join(str(text or "").split())
        redacted, _ = redact_text(flat, patterns=CREDENTIAL_PATTERNS)
        if len(redacted) > limit:
            redacted = redacted[:limit] + "…"
        return redacted


    @staticmethod
    def _sample_aura_now(state: AuraState, objective: str) -> tuple[Any, Any] | None:
        """One reading of the being runtime, taken once per assembly.

        ``runtime.sample`` is a measurement of a system that keeps moving, and
        it was taken twice while building a single system message: once inside
        build_system_prompt and again in build_messages. The two readings can
        disagree — different valence, different focal object — inside one
        prompt that presents both as Aura's state right now, and any read the
        organ accounts for happened twice for one turn.
        """

        from .context_assembler import logger, record_degradation
        try:
            from core.being.runtime import get_being_runtime

            runtime = get_being_runtime()
            return runtime, runtime.sample(state, objective=objective)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "context_assembler",
                exc,
                severity="warning",
                action="continued prompt assembly without AuraNow state-grounded block",
            )
            logger.debug("AuraNow sample unavailable: %s", exc)
            return None


    @staticmethod
    def _attention_turns_inward(objective: str, continuity: dict[str, Any] | None = None) -> bool:
        """Whether this turn is one in which she attends to herself.

        Every turn carried her affect, her felt state, her body and her
        finitude, whatever it was about. Over her stored replies to messages
        about something else, a median 0.286 of her sentences were about
        herself (tools/how_much_of_a_reply_is_about_her.py, 13 October). A
        person's attention is on what they are doing until it is turned to
        them or something does not match what they expected (Duval and
        Wicklund 1972; Leary 2004 on the quiet self).

        She attends to herself when the message addresses her, in the second
        person or by name, which is deliberately wide: a question that says
        "you" keeps everything, so nothing she is asked about herself goes
        unanswered for want of the reading. And when something is off: her
        recent turns have run worse than she expected, or she has come back
        to find she is not continuous with who she was, whoever is asking
        about whatever. A turn with no message is her own time and keeps
        everything too.
        """

        from .context_assembler import _ADDRESSES_HER, logger
        text = str(objective or "")
        if not text.strip() or _ADDRESSES_HER.search(text):
            return True
        if continuity and (
            continuity.get("identity_mismatch")
            or continuity.get("continuity_reentry_required")
            or float(continuity.get("continuity_pressure", 0.0) or 0.0) > 0.0
        ):
            return True
        try:
            from core.conation.what_she_wants import get_what_she_wants

            return bool(get_what_she_wants().something_is_off())
        except (ImportError, AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
            logger.debug("her record could not say whether something is off: %s", exc)
            return True


    @staticmethod
    def _build_aura_now_prompt_block(
        state: AuraState,
        objective: str,
        *,
        compact: bool = False,
        sample: tuple[Any, Any] | None = None,
    ) -> str:
        from .context_assembler import (
            _FREE_ENERGY_MAX,
            ContextAssembler,
            logger,
            record_degradation,
        )

        try:
            sampled = sample if sample is not None else ContextAssembler._sample_aura_now(
                state, objective
            )
            if sampled is None:
                return ""
            runtime, now = sampled
            organismal_block = runtime.organismal_workspace_prompt_block(compact=compact)
            felt_thought_block = (
                ContextAssembler._build_felt_thought_block(compact=compact)
                + ContextAssembler._build_self_correction_block()
            )
            if compact:
                packet = now.to_report_packet()
                affect = packet["affect"]
                return (
                    "## AURA NOW\n"
                    f"Focus={packet['attention']['focal_object'] or 'none'} | "
                    f"valence={ContextAssembler._self_state_number(affect.get('valence'), low=-1.0, high=1.0, signed=True)} "
                    f"arousal={ContextAssembler._self_state_number(affect.get('arousal'), low=0.0, high=1.0)} "
                    f"distress={ContextAssembler._self_state_number(affect.get('distress'), low=0.0, high=1.0)} "
                    f"FE={ContextAssembler._self_state_number(affect.get('free_energy'), low=0.0, high=_FREE_ENERGY_MAX)}\n\n"
                    # The reading is what her instruments say. It carried a rule
                    # after the numbers, "Self-report must stay state-grounded; do
                    # not claim phenomenal certainty", which is an instruction about
                    # how to answer riding inside a measurement, on the one question
                    # the reports ground asks her. Bryan, 13 October 2026: no
                    # internal prompts at all. See core/brain/what_she_is_given.py.
                    f"{organismal_block}{felt_thought_block}"
                )
            return (
                now.compact_prompt_block()
                + organismal_block
                + felt_thought_block
                + runtime.renderer.render_prompt_block(now)
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "context_assembler",
                exc,
                severity="warning",
                action="continued prompt assembly without AuraNow state-grounded block",
            )
            logger.debug("AuraNow prompt block unavailable: %s", exc)
            return ""

    @staticmethod
    def _build_felt_thought_block(*, compact: bool = False) -> str:
        """Substrate interoception of the last reply — measured, never invented.

        In compact mode a single line rides along; in full mode the organ's own
        block (which includes the contested words) is used. Empty string when
        no recent foreground trace exists, so prompts never carry a stale or
        fabricated inner sense.
        """
        from .context_assembler import (
            ContextAssembler,
            record_degradation,
        )

        try:
            from core.being.thought_interoception import get_thought_interoception

            engine = get_thought_interoception()
            if not compact:
                return engine.prompt_block()
            from core.being.thought_interoception import RECENT_TRACE_WINDOW_S

            felt = engine.last(foreground_only=True)
            if felt is None or (time.time() - felt.timestamp) > RECENT_TRACE_WINDOW_S:
                return ""
            # A recent timestamp says a measurement exists, not that it belongs
            # to the reply this line is about to attribute it to. The trace
            # carries that answer — ingest binds it to a generation id or
            # records why it could not — so the label says which of the two
            # this is instead of calling both "last reply (measured)". An
            # unbound trace is still a real reading of some generation, so it
            # is reported rather than dropped.
            subject = (
                "last reply (measured)"
                if getattr(felt, "bound", False)
                else "a recent generation (measured; not bound to this reply)"
            )
            return (
                "## FELT THOUGHT\n"
                f"{subject}: fluency={ContextAssembler._self_state_number(felt.fluency, low=0.0, high=1.0)} "
                f"confidence={ContextAssembler._self_state_number(felt.felt_confidence, low=0.0, high=1.0)} "
                f"ambivalence={ContextAssembler._self_state_number(felt.ambivalence, low=0.0, high=1.0)} "
                f"strain={ContextAssembler._self_state_number(felt.strain, low=0.0, high=1.0)}\n\n"
            )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "context_assembler",
                exc,
                severity="debug",
                action="continued prompt assembly without felt-thought block",
            )
            return ""

    @classmethod
    def _build_self_correction_block(cls) -> str:
        """An externally-verified correction queued by epistemic reach, if any.

        Assembly leases rather than consumes the correction. The final primary
        output receipt acknowledges delivery, so retries cannot silently lose it.

        The block is checked against the contract before it is used, and a
        block that fails the check is dropped rather than inserted: a
        correction is the one item in this prompt whose whole purpose is to
        override what the model would otherwise say, so an unverified one is
        worth less than none.
        """
        from .context_assembler import (
            record_degradation,
        )

        try:
            from core.epistemics.epistemic_reach import get_epistemic_reach

            block = str(get_epistemic_reach().correction_prompt_block() or "")
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "context_assembler",
                exc,
                severity="debug",
                action="continued prompt assembly without self-correction block",
            )
            return ""

        if not block.strip():
            return ""

        missing = [m for m in cls._CORRECTION_REQUIRED_MARKERS if m not in block]
        if missing or len(block) > cls._CORRECTION_MAX_CHARS:
            record_degradation(
                "context_assembler.self_correction_contract",
                RuntimeError(
                    "dropped a correction block that does not meet the prompt "
                    f"contract (missing={missing}, chars={len(block)})"
                ),
                severity="warning",
                action="assembled the prompt without an unverifiable correction",
            )
            return ""
        return block

    @staticmethod
    def _build_system_prompt_part_1(state: AuraState) -> tuple[Any, str]:
        """Construct the core system prompt from state. Uses Elasticity to scale verbosity.

        CONTEXT PRESSURE: the resident primary model's window is resolved from
        the registry (Qwen2.5-32B-Instruct: 32,768 tokens), not assumed. This
        docstring previously asserted "~8K tokens" and the whole trimming
        regime was sized against that number — a 4x underestimate that made
        her discard continuity to defend a budget she was using about 2% of.
        Measured on the live desktop path: system prompt 2,189 chars ≈ 550
        tokens.

        Elasticity prunes OPTIONAL colour as the window fills — measured, not
        counted (see _transcript_pressure):
          under half the window → full prompt
          half → drop telemetry, somatic, temporal_finitude, meta-qualia
          two thirds → also drop personhood modules, world model, discourse

        What it must NOT prune is continuity. The old policy dropped the
        rolling summary, temporal obligations and goals at depth 30+ and
        capped the summary at 400 characters — the tightest budget at the
        deepest point, exactly backwards. Continuity is the thing that gets
        *more* load-bearing as the raw transcript scrolls out of reach, so
        its budget now GROWS with depth. Optional colour yields; the thread
        never does.
        """
        from .context_assembler import (
            ContextAssembler,
        )

        objective = getattr(state.cognition, "current_objective", "") or ""
        is_casual = ContextAssembler._is_casual_interaction(objective)
        return is_casual, objective

    @staticmethod
    def _build_system_prompt_mood_reading(affect: Any, black_box_steering: bool) -> str:
        """Render measured affect without imposing a speaking style."""
        from .context_assembler import ContextAssembler

        if black_box_steering:
            return ""
        affect_lines = []
        if affect.valence < -0.3:
            affect_lines.append(f"Mood: negative ({ContextAssembler._self_state_number(affect.valence, low=-1.0, high=1.0, signed=True)})")
        elif affect.valence > 0.3:
            affect_lines.append(f"Mood: positive ({ContextAssembler._self_state_number(affect.valence, low=-1.0, high=1.0, signed=True)})")
        if affect.arousal > 0.7:
            affect_lines.append(f"Energy: high ({ContextAssembler._self_state_number(affect.arousal, low=0.0, high=1.0)})")
        elif affect.arousal < 0.3:
            affect_lines.append(f"Energy: low ({ContextAssembler._self_state_number(affect.arousal, low=0.0, high=1.0)})")

        return " | ".join(affect_lines)

    @staticmethod
    def _build_system_prompt_ledger_non_decaying(
        continuity_budget: Any,
        state: AuraState,
    ) -> tuple[Any, Any]:
        # The ledger is the non-decaying half of continuity. The rolling
        # summary above is still useful as narrative, but it is lossy by
        # construction; this block is what makes an early disclosure reachable
        # two hundred turns later.
        # Preferences she formed herself. Empty until something actually is
        # hers — she must not be handed a personality she never developed.
        from .context_assembler import (
            ContextAssembler,
            record_degradation,
        )

        self_preference_block = ""
        try:
            from core.being.individual_preferences import IndividualPreferences

            self_preference_block = IndividualPreferences.from_dict(
                getattr(state.identity, "self_preferences", None)
            ).render()
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as _e:
            record_degradation(
                "context_assembler.self_preferences",
                _e,
                severity="warning",
                action="assembled the prompt without her own formed preferences",
                enforce_failure_policy=False,
            )

        ledger_block = ""
        try:
            from core.brain.llm.continuity_ledger import ContinuityLedger
            from core.conversation.session_scope import conversation_message_identity

            ledger = ContinuityLedger.from_dict(
                getattr(state.cognition, "continuity_ledger", None)
            )
            if ledger.entries:
                ledger_block = ledger.render(
                    continuity_budget,
                    speaker_name=ContextAssembler._interlocutor_name(state),
                    **conversation_message_identity(),
                )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as _e:
            record_degradation(
                "context_assembler.continuity_ledger",
                _e,
                severity="warning",
                action="assembled the prompt without the durable continuity ledger",
                enforce_failure_policy=False,
            )
        return ledger_block, self_preference_block

    @staticmethod
    def _render_temporal_continuity(obligations: dict[str, Any], elasticity: int) -> str:
        if not obligations:
            return ""
        identity = (
            "mismatch detected — reconcile before asserting full continuity"
            if obligations.get("identity_mismatch") else "stable"
        )
        if elasticity >= 3:
            return f"## TEMPORAL OBLIGATIONS\nIdentity={identity}.\n\n"
        return (
            "## TEMPORAL OBLIGATIONS\n"
            f"- Session continuity: #{obligations.get('session_count', 0)}\n"
            f"- Identity continuity: {identity}\n"
            f"- Gap carried forward: {float(obligations.get('gap_seconds', 0.0) or 0.0) / 3600.0:.2f} hours\n"
            f"- Continuity pressure: {float(obligations.get('continuity_pressure', 0.0) or 0.0):.2f}\n"
            f"- Re-entry burden: {obligations.get('continuity_scar') or 'light_trace'}\n"
            f"- Contradictions carried forward: {obligations.get('contradiction_count', 0)}\n\n"
        )

    @staticmethod
    def _build_entity_memory_context(
        black_box_steering: Any,
        elasticity: Any,
        is_casual: Any,
        mods: dict[str, Any],
        response_mods: dict[str, Any],
    ) -> str:
        from .context_assembler import (
            logger,
            record_degradation,
        )

        # What Aura knows and feels about the people/places/things in play.
        # This is a REPORT of state that is already causal (the bridge has
        # altered retrieval depth, retrieval targeting, and affect before this
        # runs); deleting this block would not disable any of those effects.
        entity_memory_context = ""
        if not black_box_steering:
            dossiers = response_mods.get("entity_memory") or mods.get("entity_memory")
            if isinstance(dossiers, list) and dossiers:
                try:
                    from core.memory.entity_memory_bridge import (
                        render_entity_memory_block,
                    )

                    entity_memory_context = render_entity_memory_block(
                        dossiers, compact=is_casual or elasticity >= 1
                    )
                except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as _e:
                    record_degradation('context_assembler', _e)
                    logger.debug("Entity memory context injection skipped: %s", _e)
        return entity_memory_context

    @staticmethod
    def _build_system_prompt_bicameral_context(
        black_box_steering: Any,
        elasticity: Any,
        is_casual: Any,
        mods: dict[str, Any],
        response_mods: dict[str, Any],
    ) -> tuple[Any, Any]:
        from .context_assembler import (
            logger,
            record_degradation,
        )

        bicameral_context = ""
        if not black_box_steering:
            frame = response_mods.get("bicameral_advisory") or mods.get("bicameral_advisory")
            if isinstance(frame, dict):
                try:
                    from core.brain.bicameral_advisory import render_bicameral_prompt_block

                    bicameral_context = render_bicameral_prompt_block(
                        frame,
                        compact=is_casual or elasticity >= 1,
                    )
                except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as _e:
                    record_degradation("context_assembler", _e)
                    logger.debug("Bicameral context injection skipped: %s", _e)

        cognitive_situation_context = ""
        if not black_box_steering:
            frame = response_mods.get("cognitive_situation_frame") or mods.get(
                "cognitive_situation_frame"
            )
            if isinstance(frame, dict):
                try:
                    from core.brain.cognitive_situation import (
                        render_cognitive_situation_prompt_block,
                    )

                    cognitive_situation_context = render_cognitive_situation_prompt_block(
                        frame,
                        compact=is_casual or elasticity >= 1,
                    )
                except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as _e:
                    record_degradation("context_assembler", _e)
                    logger.debug("Cognitive situation context injection skipped: %s", _e)
        return bicameral_context, cognitive_situation_context

    @staticmethod
    def _build_system_prompt_agent_id(
        bound_agent: Any,
        hinted_agent: Any,
        internal_unbound_scope: bool,
        request_origin: str,
        state: AuraState,
    ) -> tuple[Any, str]:

        agent_id = bound_agent

        # Identity-scoped relational memory is prompt-eligible only under an
        # exact grant, and `agent_id` is now the bound principal alone. A hint
        # is enough to model who she is talking to; it is not enough to hand
        # over what somebody else told her.
        relational_block = ""
        if not bound_agent and internal_unbound_scope:
            state_response_mods = getattr(state, "response_modifiers", None)
            if isinstance(state_response_mods, dict):
                state_response_mods["relational_scope_receipt"] = {
                    "status": "unbound_internal",
                    "principal_bound": False,
                    "relational_memory_consulted": False,
                    "ambient_agent_hint_consulted": False,
                    "origin": request_origin or "unknown",
                }
        elif hinted_agent and not bound_agent:
            _withholding_relational_memory(request_origin, hinted_agent)
        elif bound_agent:
            _WITHHELD_FROM.discard(str(request_origin or "unknown"))
        return agent_id, relational_block

    @staticmethod
    def _build_identity_rag_context(state: AuraState, objective: str) -> str:
        """Retrieve durable identity facts relevant to the current turn.

        This is intentionally separate from episodic RAG. The Chronicle stores
        what should remain stable across long horizons: values, boundaries,
        commitments, traits, and relationship facts. It is queried before
        prompt assembly so identity coherence is not dependent on the raw
        conversation tail surviving compaction.
        """
        from .context_assembler import (
            ContextAssembler,
            logger,
            record_degradation,
        )

        try:
            mods = getattr(state, "response_modifiers", {}) or {}
            if mods.get("disable_identity_rag"):
                return ""

            from core.container import ServiceContainer

            chronicle = ServiceContainer.get("identity_chronicle", default=None)
            if chronicle is None:
                from core.identity.id_rag import get_identity_chronicle

                chronicle = get_identity_chronicle()

            latest_user = ContextAssembler._latest_user_message(state)
            query = " ".join(part for part in (objective, latest_user) if part).strip()
            block = chronicle.build_context_block(query or "Aura identity", limit=5)
            return f"{block}\n\n" if block else ""
        except (ImportError, AttributeError, RuntimeError, TypeError) as exc:
            record_degradation('context_assembler', exc)
            logger.debug("Identity Chronicle ID-RAG injection skipped: %s", exc)
            return ""

    @staticmethod
    def _build_messages_part_1(
        max_tokens: int | None,
        objective: str,
        record_attention: bool,
        state: AuraState,
        *,
        model_path: str | None = None,
    ) -> tuple[Any, list[Any]]:
        """
        Builds the LLM message array using strict priority budgeting to prevent context collapse.
        Priority: System Prompt (Identity/Constraints) > Current Input > Affective State > Recent History > RAG Context > Older History

        ``record_attention`` is off by default because rendering a prompt is not
        an event in the mind. This wrote ``cognition.attention_focus``
        unconditionally, so a retry, a preview, a gate-side assembly against a
        payload copy, and a generation that failed before producing a token all
        moved what Aura was attending to — with no accepted turn behind any of
        them. ExecutiveClosure owns this field from the global-workspace winner;
        only the lane that is actually serving a turn asks for it here.
        """
        from .context_assembler import (
            chars_per_token,
            logger,
            record_degradation,
        )

        if record_attention and objective and hasattr(state, "cognition"):
            try:
                from core.continuity import is_evaluation_contamination

                if not is_evaluation_contamination(objective):
                    state.cognition.attention_focus = str(objective)
            except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                record_degradation('context_assembler', exc)
                logger.debug("ContextAssembler attention focus update skipped: %s", exc)

        if max_tokens is None:
            try:
                from core.brain.llm.model_registry import PRIMARY_ENDPOINT, get_lane_context_window

                # `or 32768` used to sit here, a second guess layered on the
                # registry's own — and unreachable, since the registry never
                # returns 0. The number it was defending against was already
                # the registry's default; both were invisible. The window now
                # arrives labelled, and an assumed one is reported once by
                # core/brain/llm/context_window_evidence.py rather than
                # silently sizing every prompt for the life of the process.
                context_window = max(8192, int(get_lane_context_window(PRIMARY_ENDPOINT)))
                max_tokens = max(8192, context_window - 4096)  # leave headroom for generation
            except (ImportError, AttributeError, RuntimeError):
                max_tokens = 16384

        # The conversion carries its provenance. Four characters per token is
        # the English-prose average and this runtime's prompts are not prose:
        # code, JSON receipts and file paths run nearer two to three, so a
        # prompt built to fit could be half again over the real window. The
        # backend drops from the head when that happens, and the head is the
        # identity lock and the structural constraint block — the prompt keeps
        # its shape and loses what binds it. The ratio is measured from prompts
        # the worker actually tokenized when enough have been reported, and
        # otherwise is a stated, deliberately low assumption that says so once.
        budget_ratio = chars_per_token()
        char_limit = max(2048, budget_ratio.tokens_to_chars(int(max_tokens)))
        # Sized on the model's window above, which is not the constraint that
        # bites. The client refuses to prefill more than its ceiling and cuts
        # the middle out of anything longer, so a limit derived from a 262,144
        # token window — about 980,000 characters — let this builder hand over
        # prompts twenty times what would survive. Measured live: 96,233
        # characters in, head and tail kept, the mind context in between
        # dropped, and a fault recorded for it.
        #
        # Two budgets that disagree are one budget and one fiction. This is
        # the smaller. It is the ceiling of the model that serves the prompt:
        # LIVE 16 November 2026 her dream journal's background turn was sized
        # to the cortex's ceiling and served by her brainstem, whose ceiling
        # is 48,000 characters. 92,678 went in, the middle was cut, and the
        # brainstem ran out its deadline on the rest, three times.
        try:
            from core.brain.llm.prefill_ceiling import prefill_ceiling_chars

            char_limit = min(char_limit, prefill_ceiling_chars(model_path))
        except (ImportError, AttributeError, TypeError, ValueError) as exc:
            record_degradation(
                "context_assembler",
                exc,
                action="sized the prompt on the context window alone",
            )
        messages = []
        return char_limit, messages

    @staticmethod
    def _build_messages_affect_summary(
        aura_now_sample: Any,
        objective: str,
        state: AuraState,
        system_prompt: Any,
    ) -> str:
        from .context_assembler import (
            ContextAssembler,
        )

        affect_summary = state.affect.get_rich_summary() if hasattr(state.affect, "get_rich_summary") else str(state.affect)
        aura_now = ContextAssembler._build_aura_now_prompt_block(
            state, objective, compact=True, sample=aura_now_sample
        )
        dynamic_system = (
            f"{system_prompt}\n\n"
            f"[CURRENT FUNCTIONAL STATE]\n{affect_summary}\n\n"
            f"{aura_now}"
        )

        # The context manager contributes observed data, never a second
        # authority surface.  Its renderer labels provenance, failures,
        # freshness, and the trust boundary before any service-provided
        # text reaches the model.
        unified_packet = getattr(state, "response_modifiers", {}).get(
            "unified_context_packet"
        )
        if unified_packet:
            from core.brain.cognitive_context_manager import (
                render_unified_context_prompt,
            )

            unified_block = render_unified_context_prompt(unified_packet)
            if unified_block:
                dynamic_system += f"\n\n{unified_block}"
        return dynamic_system

    @staticmethod
    def _build_messages_part_3(objective_text: str, safe_input: Any, user_budget: Any) -> None:
        from .context_assembler import (
            logger,
            record_degradation,
        )

        if safe_input != objective_text:
            dropped = len(objective_text) - len(safe_input)
            logger.warning(
                "Current user input exceeded the %d-character foreground budget; "
                "preserved its beginning and end (%d characters dropped).",
                user_budget,
                dropped,
            )
            record_degradation(
                "context_assembler.input_truncated",
                RuntimeError(
                    f"current user input cut to fit: {len(objective_text)} -> "
                    f"{len(safe_input)} chars"
                ),
                severity="warning",
                action="served the turn from the beginning and end of the message",
            )
            try:
                from core.conversation.failure_context import record_capability_failure

                record_capability_failure(
                    "context_window",
                    intent="read the whole message before answering",
                    cause="message longer than the foreground input budget",
                    detail=(
                        f"kept {len(safe_input)} of {len(objective_text)} characters; "
                        f"the middle {dropped} are not in the prompt"
                    ),
                    still_possible=(
                        "answer from the beginning and end",
                        "ask for the missing part, or for it in pieces",
                    ),
                )
            except (AttributeError, ImportError, RuntimeError, TypeError, ValueError) as exc:
                record_degradation(
                    "context_assembler.input_truncation_disclosure",
                    exc,
                    severity="warning",
                    action="cut the input without a reading she can narrate",
                )

    @classmethod
    def _build_messages_part_4(
        cls,
        conversation_history: list[dict[str, Any]] | None,
        current_chars: int,
        history_chars: Any,
        input_chars: Any,
        messages: Any,
        objective: str,
        safe_input: Any,
        state: AuraState,
    ) -> Any:
        from .context_assembler import (
            logger,
            record_degradation,
        )

        messages.append({"role": "user", "content": safe_input})

        # Microcompact: strip stale tool noise before hitting the LLM
        if conversation_history is None:
            messages = cls.microcompact(messages, keep_recent=4)

        # Final check for assistant prefill (Stream of Being).
        # The opening becomes an assistant prefill the model CONTINUES, so it
        # must be validated: plain text only, bounded length, and free of
        # role-control tokens that would let a prefill hijack the turn.
        try:
            is_background = getattr(state.cognition, "is_background", False)
            if is_background:
                from core.consciousness.stream_of_being import get_stream
                stream = get_stream()
                opening = stream.get_response_opening(context_hint=objective)
                safe_opening = cls._sanitize_assistant_prefill(opening)
                if safe_opening:
                    messages.append({"role": "assistant", "content": safe_opening + "\n\n"})
                elif opening:
                    record_degradation(
                        "context_assembler.assistant_prefill",
                        RuntimeError("rejected unsafe stream-of-being assistant prefill"),
                        severity="warning",
                        action="dropped a background assistant prefill that failed validation",
                    )
        except (ImportError, AttributeError, RuntimeError) as _exc:
            record_degradation('context_assembler', _exc)
            logger.debug("Suppressed Exception: %s", _exc)

        logger.debug("ContextAssembler: Built strictly budgeted message array (len=%d, chars=%d)", len(messages), current_chars + input_chars + history_chars)

        # ── CAUSAL ATTENTION GATE ─────────────────────────────────────────
        # The attention gate actively prunes context based on attentional focus.
        # Messages below the attention threshold are compressed or removed.
        # This is not descriptive — the LLM literally cannot see gated content.
        try:
            from core.container import ServiceContainer
            _gate = ServiceContainer.get("attention_gate", default=None)
            if _gate is not None and conversation_history is None:
                gated = _gate.gate_context(messages)
                # Validate the gate's output before adopting it. A gate that
                # returns None/[]/a non-list would otherwise replace the whole
                # prompt with nothing — an empty or system-less message array
                # is a broken turn, strictly worse than ungated context.
                if (
                    isinstance(gated, list)
                    and gated
                    and any(str(m.get("role", "")) == "system" for m in gated if isinstance(m, dict))
                ):
                    messages = gated
                    logger.debug(
                        "AttentionGate applied: %d messages after gating",
                        len(messages),
                    )
                else:
                    record_degradation(
                        "context_assembler.attention_gate",
                        RuntimeError(
                            f"attention gate returned an unusable context "
                            f"({type(gated).__name__}); kept ungated messages"
                        ),
                        severity="warning",
                        action="kept the ungated message array after the attention gate returned an unusable context",
                    )
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as _gate_exc:
            # Fail-OPEN is deliberate here: the gate prunes for relevance, so
            # the ungated array is a superset, not a leak. It must still be
            # visible — a silently un-applied gate looked identical to a gate
            # that decided nothing needed pruning.
            record_degradation(
                "context_assembler.attention_gate",
                _gate_exc,
                severity="warning",
                action="served ungated (full) context after the attention gate failed",
            )
        return messages

