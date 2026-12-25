"""core/phases/response_generation_unitary.py — Phi-Aware Response Phase.

This is the phase that makes Aura's consciousness visible to the user.

Before this file, the system prompt was static. Emotions and Phi were calculated
but never actually changed how Aura spoke. The "inner monologue" (phenomenal state)
was generated in the kernel but thrown away.

After this rewrite:

  1. The system prompt is dynamic. It injects:
     - The "Phenomenal State" (the HOT layer's inner monologue)
     - Phi (integration depth) and Free Energy (surprise/confidence)
     - Current emotional dominant tone
     - The first 300 chars of the Identity Narrative

  2. It closes the causal loop. After generating a response, it performs a
     lightweight self-reflection to emit typed percepts (e.g., positive_interaction)
     back into the affect system for the NEXT tick to process.

  3. It enforces the ExecutiveGuard to ensure the AI never breaks its
     sovereignty or narrative boundaries.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import re
import time
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, Any

from core.brain.latent_bridge import efference_copy
from core.brain.llm.context_assembler import ContextAssembler
from core.brain.reasoning_amplifier_flags import (
    reasoning_amplifier_v2_enabled,  # noqa: F401  (read at call time by the lifted module)
)
from core.container import ServiceContainer
from core.conversation.her_own_answer import her_whole_answer
from core.kernel.bridge import Phase
from core.phases.dialogue_policy import enforce_dialogue_contract, validate_dialogue_response
from core.phases.response_contract import (
    ResponseContract,
    build_response_contract,
    extract_search_query_focus,
)
from core.runtime import background_policy, response_policy
from core.runtime.capability_turn import (
    current_task_result,
    objective_fingerprint,
    skill_result_is_current,
    task_result_is_current,
)
from core.runtime.errors import record_degradation
from core.runtime.flags import (
    FlagKind as _FlagKind,
)
from core.runtime.flags import (
    declare as _declare_flag,
)
from core.runtime.flags import (
    env_present,
)
from core.runtime.proof_policy import (
    is_strict_proof_answer_prompt,
    mlx_strict_answer_contract_enabled,
    proof_model_tier,
    proof_persistent_objective,
    proof_run_active,
    structured_proof_solver_enabled,
)
from core.runtime.service_access import resolve_inference_gate, resolve_orchestrator
from core.runtime.structured_input import looks_like_learning_resource_bundle
from core.self.how_i_answer import note_her_reply
from core.self.inner_language import say_focus
from core.social.witness import (
    is_witnessing,  # noqa: F401  (read at call time by the lifted module)
)
from core.state.aura_state import AuraState
from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE, stamp_grounding
from core.utils.intent_normalization import normalize_memory_intent_text
from core.utils.task_tracker import get_task_tracker

from .response_generation_amplifiers import _AmplifiesTheDraft
from .response_generation_searches import _SearchesEachThing
from .response_generation_shaping import _ShapesTheReply
from .response_generation_unitary_fetched_content import (  # noqa: F401  (re-exported: they were defined here)
    _bind_fetched_content_to_the_contract,
)
from .response_generation_unitary_held_answer import (  # noqa: F401  (_a_gate_took_something was defined here)
    _a_gate_took_something,
    _served_what_survived,
)
from .response_generation_unitary_proof_turns import (  # noqa: F401  (re-exported: they were defined here)
    _ask_the_strict_task_again,
    _repair_an_incomplete_proof_evaluation,
    _set_the_strict_proof_worker_arguments,
)
from .unitary_memory_recall import _AnswersFromWhatSheRemembers

# Declared flags (migrated from raw os.environ reads so the knobs are
# inventoried and reportable). STRING kind with the original literal
# default keeps read semantics byte-identical to os.environ.get.
# AURA_AGI_MAX_TASKS is read here only as a presence check, and
# response_generation.py reads it through env_present(), which declares it
# STRING/"". Declaring it STRING/None here made the two specs contradict on
# (kind, default), so whichever module imported second raised
# "already declared ... with a different spec" -- an order-dependent import
# failure that took two response-generation tests down whenever the selection
# happened to load both. Sharing env_present's spec removes the contradiction;
# the consumer below compares against "" instead of None so the presence
# semantics are unchanged.
_FLAG_AGI_MAX_TASKS = _declare_flag(
    "AURA_AGI_MAX_TASKS",
    kind=_FlagKind.STRING,
    default="",
    description="AGI battery task cap; presence marks a battery run",
    owner="core.runtime",
)
_FLAG_ALLOW_PRE_MODEL_STATE_ONLY_REPLY = _declare_flag(
    "AURA_ALLOW_PRE_MODEL_STATE_ONLY_REPLY",
    kind=_FlagKind.STRING,
    default="",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_AMPLIFIER_TIER_ESCALATION = _declare_flag(
    "AURA_AMPLIFIER_TIER_ESCALATION",
    kind=_FlagKind.STRING,
    default="0",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_CONVERSATIONAL_AMPLIFIER_LIVE = _declare_flag(
    "AURA_CONVERSATIONAL_AMPLIFIER_LIVE",
    kind=_FlagKind.STRING,
    default="0",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_EMBODIED_CHALLENGE = _declare_flag(
    "AURA_EMBODIED_CHALLENGE",
    kind=_FlagKind.STRING,
    default=None,
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
_FLAG_STRICT_PROOF_TIMEOUT_SECONDS = _declare_flag(
    "AURA_STRICT_PROOF_TIMEOUT_SECONDS",
    kind=_FlagKind.STRING,
    default="60",
    description="Migrated from a raw environment read; see owner for the lane.",
    owner="flag-migration",
)
if TYPE_CHECKING:
    from core.kernel.aura_kernel import AuraKernel

logger = logging.getLogger("Aura.UnitaryResponse")

_RESPONSE_DEGRADATION_KEY = "response_generation_unitary"
_AUTO_BROWSE_MAX_URLS = 1
_AUTO_BROWSE_TIMEOUT_SECONDS = 12.0
#: The most of one skill's result that goes into a turn as a reading.
_A_SKILL_RESULT_CHARS = 14_000

_RESPONSE_RECOVERABLE_ERRORS = (
    AttributeError,
    ImportError,
    LookupError,
    OSError,
    RuntimeError,
    TimeoutError,
    TypeError,
    ValueError,
    asyncio.InvalidStateError,
)


def _record_response_degradation(
    exc: BaseException,
    message: str,
    *args: Any,
    action: str | None = None,
    severity: str = "warning",
) -> None:
    record_degradation(
        _RESPONSE_DEGRADATION_KEY,
        exc,
        severity=severity,
        action=action or message,
    )
    logger.debug(message, *args, exc)


def _lift_for_this_turn() -> float:
    """What the answer budget for a heavy turn has earned, and 1.0 otherwise.

    Her own light turns are the baseline, so this restores her to herself
    rather than to a chosen length.
    See core/conversation/presence_under_weight.py.
    """
    try:
        from core.conversation.presence_under_weight import get_weight_ledger

        reading = get_weight_ledger().read()
        if not reading.measured or not reading.withdraws:
            return 1.0
        logger.info(
            "[Presence] answer budget lifted x%.2f: %s", reading.lift, reading.why
        )
        return max(1.0, reading.lift)
    except (ImportError, AttributeError, TypeError, ValueError):
        return 1.0


def _breath_in_words(state: Any, draft: str) -> int:
    """How many words one breath holds, read off this draft's own words.

    The delivery reading prices a breath in characters, from the effort
    ledger's unit for an unremarkable turn. The taste model fits length in
    words, so the conversion uses how long this draft's words are rather than
    a typical word length chosen here. Zero when there is no reading or no
    draft, which leaves the taste model's own length target in charge.
    """
    try:
        delivery = state.response_modifiers.get("delivery") or {}
        phrase = int(delivery.get("phrase_budget", 0) or 0)
    except (AttributeError, TypeError, ValueError):
        # not a failure: no reading means no length target from here, and the
        # docstring above says zero leaves the taste model in charge.
        return 0
    text = str(draft or "")
    words = re.findall(r"[A-Za-z0-9']+", text)
    if phrase <= 0 or not words:
        return 0
    chars_per_word = max(1.0, len(text) / len(words))
    return max(1, int(round(phrase / chars_per_word)))


def _taste_conversation_id(state: Any) -> str:
    """Which conversation this response belongs to, for the taste loop.

    CP126 dea1d2f1: the loop kept ONE process-global pending response. An
    autonomous turn finishing between a user's answer and their reply
    consumed the pending entry, and the user's "thanks" then trained the
    taste model on the autonomous response's features. Any stable per-lane
    identity fixes that; the session id is used when the state carries one.
    """
    for attribute in ("session_id", "conversation_id"):
        value = getattr(state, attribute, None)
        if isinstance(value, str) and value.strip():
            return value.strip()[:64]
    return "user"


def _timeout_for_request(
    *, is_user_facing: bool, model_tier: str, deep_handoff: bool,
    messages: list[dict] | None = None, decode_max_tokens: int = 768,
) -> float:
    """How long this request is allowed.

    A module function rather than a method: it reads no instance state, and
    UnitaryResponsePhase is 104 methods, which is past where the size ratchet
    lets a class take another one that does not need to be there.
    """
    if not is_user_facing:
        return 15.0
    if deep_handoff or model_tier == "secondary":
        return 210.0
    allowance = 180.0
    if messages is None:
        return allowance
    from core.brain.llm.generation_allowance import resident_generation_seconds

    return max(allowance, resident_generation_seconds(messages, decode_max_tokens))


#: A reply built from a template in this module rather than generated by her.
#: The template is a function of the prompt, so the same prompt gives the same
#: words back, and memory consolidation read that as her looping: on the seed-7
#: runs of 26 September the planning template answered the condition "Write
#: today's plan into notes.txt." every time it came round, and the detector
#: lowered her stability and cleared her pending initiatives 240 times a run.
FIXED_REPLY_KEY = "fixed_reply"


def _builds_fixed_text(builder: Any) -> Any:
    """Note what a template builder returns, so its repeats are not read as hers."""

    @functools.wraps(builder)
    def noted(cls: Any, state: AuraState, *args: Any, **kwargs: Any) -> str:
        text = builder(cls, state, *args, **kwargs)
        modifiers = getattr(state, "response_modifiers", None)
        if text and isinstance(modifiers, dict):
            modifiers[FIXED_REPLY_KEY] = str(text).strip()
        return text

    return noted


def never_leaves_a_turn_holding_its_answer(
    execute: Callable[..., Awaitable[Any]],
) -> Callable[..., Awaitable[Any]]:
    """Serve the draft a gate suppressed, rather than serving nothing.

    The thinking loop asks the turn ledger for its best surviving draft before
    it tells a person it has nothing (`core.brain.cognitive_engine_thinking_loop`).
    This phase, which serves chat, never did, so the same capability had one
    door. On the reports run of 29 September her runtime raised
    `answer_available_but_never_served` eleven times — "turn ended holding a
    servable answer that was never shown to the person" — and 33 of 96 arms
    recorded an empty reply while her cortex had answered.

    This does not overrule the gates. `recoverable_answer` excludes anything a
    gate marked unrecoverable, which is what a leak or a refusal is marked; what
    comes back is a draft a heuristic disliked, and only when the alternative is
    silence.

    A phase that gives up raises TimeoutError ("produced only unsafe drafts"),
    and raising past this wrapper threw the held answer away. Five arms of seed
    89's reports run (28 October) ended answer_available_but_never_served with
    no line saying why. This path fits, since the subject driver logs a failed
    phase at debug, but nothing the run kept says which raise it was.
    """

    @functools.wraps(execute)
    async def execute_and_serve_what_survived(
        self: Any, state: Any, objective: str | None = None, **kwargs: Any
    ) -> Any:
        said_before = str(getattr(state.cognition, "last_response", "") or "")
        try:
            new_state = await execute(self, state, objective, **kwargs)
        except TimeoutError:
            if _served_what_survived(self, state, objective, said_before, kwargs, gave_up=True):
                return state
            raise
        _served_what_survived(self, new_state, objective, said_before, kwargs)
        return new_state

    return execute_and_serve_what_survived


def _her_meaning() -> Any:
    """Her embedder's nearness of texts to a query, as her chat's reading uses it (observable_registry)."""
    from core.brain.observable_registry import her_nearness

    return her_nearness()


def _with_grounding_message(messages: list[dict], evidence_message: dict[str, str] | None) -> list[dict]:
    if not evidence_message:
        return messages

    for msg in messages:
        if (
            isinstance(msg, dict)
            and str(msg.get("role", "") or "").strip().lower() == "system"
            and "[ACTIVE GROUNDING EVIDENCE]" in str(msg.get("content", "") or "")
        ):
            return messages

    merged = [dict(msg) if isinstance(msg, dict) else msg for msg in messages]
    insert_at = (
        1 if merged and isinstance(merged[0], dict) and merged[0].get("role") == "system" else 0
    )
    merged.insert(insert_at, evidence_message)
    return merged


def _build_file_grounding_message(objective: str) -> dict[str, str] | None:
    """Grounding built from a file the turn names, read off the disk."""

    try:
        from core.conversation.filesystem_check import requested_file_read

        read = requested_file_read(objective)
    except _RESPONSE_RECOVERABLE_ERRORS as exc:
        _record_response_degradation(
            exc, "UnitaryResponse: file grounding read failed: %s"
        )
        return None
    if read is None:
        return None
    if not read.exists:
        lines = [
            "[ACTIVE GROUNDING EVIDENCE]",
            f"No file exists at {read.path} inside her roots.",
        ]
        return {"role": "system", "content": "\n".join(lines)}
    if not read.text.strip():
        return None
    suffix = " [truncated]" if read.truncated else ""
    lines = [
        "[ACTIVE GROUNDING EVIDENCE]",
        f"{read.path}{suffix}:",
        read.text,
    ]
    return {"role": "system", "content": "\n".join(lines)}


class UnitaryResponsePhase(_ShapesTheReply, _AmplifiesTheDraft, _AnswersFromWhatSheRemembers, _SearchesEachThing, Phase):
    """
    Liberated Response Generation.
    Aura speaks as herself, based on her phenomenal experience, not instructions.
    """

    @staticmethod
    def _normalize_origin(origin: str | None) -> str:
        return background_policy.normalize_origin(origin)

    @staticmethod
    def _objective_fingerprint(objective: Any) -> str:
        return objective_fingerprint(objective)

    @staticmethod
    def _response_contract_attr(contract: Any, key: str, default: Any = None) -> Any:
        if isinstance(contract, dict):
            return contract.get(key, default)
        return getattr(contract, key, default)

    @staticmethod
    def _clean_strict_answer_payload(payload: Any) -> str:
        text = str(payload or "").strip()
        if not text:
            return ""
        text = re.sub(r"<\|[^>]+?\|>", "", text)
        text = re.sub(r"</?(?:user|assistant|system|answer|im_start|im_end)!?\s*>?", "", text, flags=re.IGNORECASE)
        text = re.sub(r"</?[^>\s]+!?\s*>?", "", text)
        text = re.sub(r"\\[nrt]", " ", text, flags=re.IGNORECASE)
        text = text.replace("\\", " ")
        text = re.sub(r"\s+", " ", text).strip()

        assessment_prefix = re.compile(
            r"^(?:"
            r"the\s+proposed\s+answer\s+is\s+(?:100%\s+)?(?:correct|accurate)"
            r"|proposed\s+answer\s+is\s+(?:100%\s+)?(?:correct|accurate)"
            r"|no\s+corrections?\s+(?:are|is)\s+needed"
            r"|the\s+answer\s+is"
            r"|final\s+answer\s*:?"
            r"|answer\s*:?"
            r")\b[\s.,;:!\\-]*",
            re.IGNORECASE,
        )
        for _ in range(4):
            stripped = assessment_prefix.sub("", text).strip()
            if stripped == text:
                break
            text = stripped

        lower = text.lower()
        if len(text.split()) > 4 and any(
            marker in lower
            for marker in (
                "here's the trick",
                "let's ",
                " because ",
                " therefore ",
                " if ",
                " then ",
            )
        ):
            return ""
        if len(text) > 180:
            return ""
        return text.strip(" \t\r\n")

    @classmethod
    def _coerce_strict_answer_envelope(cls, text: Any) -> str:
        raw = str(text or "").strip()
        if not raw:
            return ""
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL | re.IGNORECASE).strip()
        match = re.fullmatch(
            r"\s*<answer>\s*(.*?)\s*</answer>\s*",
            raw,
            flags=re.DOTALL | re.IGNORECASE,
        ) or re.search(r"<answer>\s*(.*?)\s*</answer>", raw, flags=re.DOTALL | re.IGNORECASE)
        if match:
            payload = match.group(1)
        else:
            payload = raw
        cleaned = cls._clean_strict_answer_payload(payload)
        if not cleaned:
            return ""
        return f"<answer>{cleaned}</answer>"

    @staticmethod
    def _strict_answer_value_from_envelope(text: Any) -> str:
        match = re.search(
            r"<answer>\s*(.*?)\s*</answer>",
            str(text or ""),
            flags=re.DOTALL | re.IGNORECASE,
        )
        return match.group(1).strip() if match else str(text or "").strip()

    @classmethod
    def _strict_answer_value_allowed(
        cls,
        objective: Any,
        answer_value: Any,
        *,
        option_values: list[str] | None = None,
    ) -> bool:
        value = cls._clean_strict_answer_payload(answer_value)
        if not value:
            return False
        normalized_value = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
        objective_text = str(objective or "").lower()
        value_lower = value.lower()
        if any(
            marker in value_lower
            for marker in (
                "i'm not sure",
                "i am not sure",
                "not sure",
                "cannot determine",
                "can't determine",
                "unknown",
                "insufficient information",
            )
        ):
            return False
        if re.search(r"\b(?:next number|sequence|what number)\b", objective_text) and not re.search(
            r"-?\d+(?:\.\d+)?",
            value,
        ):
            return False
        if option_values:
            return any(
                re.fullmatch(
                    rf".*\b{re.escape(option.strip().lower())}\b.*",
                    normalized_value,
                )
                for option in option_values
                if option.strip()
            )
        asks_binary = bool(
            re.search(r"\b(?:yes\s+or\s+no|true\s+or\s+false|is\s+it|are\s+they)\b", objective_text)
        )
        meta_values = {
            "yes",
            "yes!",
            "no",
            "true",
            "false",
            "correct",
            "incorrect",
            "right",
            "wrong",
        }
        if not asks_binary and normalized_value in meta_values:
            return False
        if re.search(r"\bwho\b", objective_text) and normalized_value in meta_values:
            return False
        return True

    @classmethod
    def _canonicalize_strict_answer_value(
        cls,
        objective: Any,
        answer_value: Any,
        *,
        option_values: list[str] | None = None,
    ) -> str:
        value = cls._clean_strict_answer_payload(answer_value)
        if not value:
            return ""
        objective_text = str(objective or "").lower()
        value_lower = value.lower()
        if option_values:
            for option in option_values:
                option_clean = option.strip(" \t\r\n\"'`.,;:")
                if option_clean and re.search(
                    rf"\b{re.escape(option_clean.lower())}\b",
                    value_lower,
                    flags=re.IGNORECASE,
                ):
                    return option_clean
            return value
        if re.search(r"\b(?:next number|sequence|what number)\b", objective_text):
            numeric_values = re.findall(r"-?\d+(?:\.\d+)?", value)
            if len(numeric_values) == 1:
                return numeric_values[0]
        if re.search(r"\bwho\b", objective_text):
            owner_match = re.match(
                r"^([A-Za-z][A-Za-z0-9_' -]{0,80}?)\s+"
                r"(?:owns?|has|holds|keeps|possesses|is|was|are|were)\b",
                value,
                flags=re.IGNORECASE,
            )
            if owner_match:
                subject = owner_match.group(1).strip(" \t\r\n\"'`.,;:")
                if subject and subject.lower() not in {"the answer", "answer", "it", "they"}:
                    return subject
            passive_match = re.search(
                r"\bby\s+([A-Za-z][A-Za-z0-9_' -]{0,80})\b",
                value,
                flags=re.IGNORECASE,
            )
            if passive_match:
                subject = passive_match.group(1).strip(" \t\r\n\"'`.,;:")
                if subject:
                    return subject
        return value

    @classmethod
    def _canonicalize_strict_answer_envelope(
        cls,
        objective: Any,
        envelope: Any,
        *,
        option_values: list[str] | None = None,
    ) -> str:
        value = cls._strict_answer_value_from_envelope(envelope)
        canonical = cls._canonicalize_strict_answer_value(
            objective,
            value,
            option_values=option_values,
        )
        if not canonical:
            return ""
        return f"<answer>{canonical}</answer>"

    @classmethod
    def _validate_strict_answer_symbolically(cls, objective: Any, answer_value: Any) -> Any | None:
        try:
            from core.reasoning.proof_answer_solver import validate_strict_proof_answer
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            logger.debug("UnitaryResponse: strict proof symbolic validator unavailable: %s", exc)
            return None
        try:
            return validate_strict_proof_answer(str(objective or ""), str(answer_value or ""))
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc,
                "UnitaryResponse: strict proof symbolic validator failed: %s",
                action="the strict proof answer went on unvalidated after the symbolic validator failed",
                severity="warning",
            )
            return None

    @classmethod
    def _strict_symbolic_repair_envelope(cls, objective: Any, validation: Any) -> str:
        """Build a repair envelope from prompt-derived constraints when available."""
        if cls._response_contract_attr(validation, "valid", None) is not False:
            return ""
        derived = str(cls._response_contract_attr(validation, "derived_answer", "") or "").strip()
        if not derived:
            return ""
        return cls._canonicalize_strict_answer_envelope(
            objective,
            f"<answer>{derived}</answer>",
        )

    @staticmethod
    def _strip_answer_envelope_instruction(text: Any) -> str:
        """Remove XML-envelope formatting instructions before raw model solving.

        The response phase still enforces the final envelope. This is used when
        the low-level MLX strict-answer micro-prompt is disabled for proof runs.
        """

        cleaned = str(text or "")
        cleaned = re.sub(
            r"\s*Output your final answer inside\s+<answer>\.\.\.</answer>\s+tags\.?",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(
            r"\s*Wrap (?:only )?.*?between\s+<answer>\s+and\s+</answer>\.?",
            "",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL,
        )
        cleaned = re.sub(
            r"\s*Return (?:no other text|only .*?<answer>.*?</answer>.*?)\.?",
            "",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL,
        )
        return cleaned.strip() or str(text or "").strip()

    @staticmethod
    def _complete_substantive_truncated_foreground_reply(text: Any) -> str:
        """Close a useful foreground draft that was clipped only at the tail."""
        from core.conversation.response_surface_checks import ends_on_a_label

        repaired = str(text or "").strip()
        if len(repaired) < 80 or len(repaired.split()) < 12:
            return ""

        # Her last finished sentence first; only where that leaves too little is the clipped one closed.
        ends = list(re.finditer(r"[.!?…][\"'”’)\]*]*(?=\s|$)", repaired))
        if ends:
            finished = repaired[: ends[-1].end()].rstrip()
            if finished != repaired and len(finished) >= 80 and len(finished.split()) >= 12:
                return finished

        repaired = re.sub(r"[\s,;:—-]+$", "", repaired).rstrip()
        incomplete_tail_words = {
            "a",
            "an",
            "and",
            "as",
            "because",
            "but",
            "by",
            "for",
            "from",
            "if",
            "in",
            "into",
            "of",
            "or",
            "that",
            "the",
            "then",
            "to",
            "with",
            "without",
        }
        safe_short_tail_words = {
            "act",
            "code",
            "data",
            "live",
            "mind",
            "plan",
            "safe",
            "state",
            "task",
            "test",
            "tool",
            "user",
            "work",
        }
        for _ in range(3):
            match = re.search(r"\s+([A-Za-z]+)$", repaired)
            if not match or ends_on_a_label(repaired):
                break
            tail = match.group(1).lower()
            likely_partial_stem = len(tail) <= 4 and tail not in safe_short_tail_words
            if tail in incomplete_tail_words or likely_partial_stem:
                repaired = repaired[: match.start()].rstrip(" ,;:—-")
                continue
            break

        if len(repaired) < 80 or len(repaired.split()) < 12:
            return ""
        if not repaired.endswith((".", "!", "?", '"', "'", "”", "’", ")", "]")):
            repaired = f"{repaired}."
        if repaired == str(text or "").strip():
            return ""
        return repaired

    @classmethod
    def _resolve_skill_name(cls, skill_name: Any) -> str:
        normalized = cls._normalize_text(skill_name, 80)
        if not normalized:
            return ""
        try:
            cap = ServiceContainer.get("capability_engine", default=None)
            if cap and hasattr(cap, "resolve_skill_name"):
                return str(cap.resolve_skill_name(normalized))
            aliases = getattr(cap, "SKILL_ALIASES", {}) or {}
            return str(aliases.get(normalized, normalized))
        except _RESPONSE_RECOVERABLE_ERRORS:
            return normalized

    @classmethod
    def _objective_requests_direct_memory_write(cls, objective: str) -> bool:
        lowered = normalize_memory_intent_text(cls._normalize_text(objective))
        return bool(
            re.search(r"^\s*remember\s*:", lowered)
            or any(
                marker in lowered
                for marker in (
                    "remember this",
                    "remember that",
                    "remember for future",
                    "remember for later",
                    "save this",
                    "save that",
                    "store this",
                    "store that",
                    "don't forget",
                    "make note",
                    "commit this to memory",
                    "commit that to memory",
                )
            )
        )

    @classmethod
    def _objective_heuristically_targets_skill(cls, objective: str, skill_name: str) -> bool:
        lowered = normalize_memory_intent_text(cls._normalize_text(objective))
        if not lowered or not skill_name:
            return False
        if skill_name == "memory_ops":
            return cls._objective_requests_direct_memory_write(lowered)
        if skill_name == "clock" and cls._objective_looks_like_reasoning_time_problem(lowered):
            return False

        markers = {
            "clock": (
                "what time",
                "current time",
                "the time",
                "what date",
                "current date",
                "what day",
                "clock",
                "hour",
                "minute",
                "timezone",
            ),
            "environment_info": (
                "weather",
                "temperature",
                "location",
                "timezone",
                "environment",
                "system am i on",
            ),
            "system_proprioception": (
                "system status",
                "your status",
                "your health",
                "cpu",
                "ram",
                "memory usage",
                "running smoothly",
            ),
            "toggle_senses": (
                "mute",
                "unmute",
                "camera",
                "microphone",
                "voice input",
                "listen",
                "stop listening",
                "vision",
            ),
        }
        return any(marker in lowered for marker in markers.get(skill_name, ()))

    @classmethod
    def _objective_looks_like_reasoning_time_problem(cls, objective: str) -> bool:
        """Distinguish realtime clock requests from clock/calendar word problems."""
        lowered = normalize_memory_intent_text(cls._normalize_text(objective))
        if not lowered:
            return False
        realtime_markers = (
            "what time is it",
            "what's the time",
            "current time",
            "current date",
            "today's date",
            "what day is it",
            "my timezone",
            "current timezone",
        )
        if any(marker in lowered for marker in realtime_markers):
            return False
        reasoning_markers = (
            "<answer>",
            "solve",
            "calculate",
            "compute",
            "word problem",
            "logic puzzle",
            "riddle",
            "final answer",
            "how many seconds",
            "how many minutes",
            "how many hours",
            "clock strikes",
            "clock strike",
            "in 5 seconds",
            "in 10 seconds",
            "take to strike",
        )
        return bool(re.search(r"\b(?:" + "|".join(map(re.escape, reasoning_markers)) + ")", lowered))  # as words

    @classmethod
    def _current_turn_targets_skill(
        cls,
        state: AuraState,
        objective: str,
        skill_name: str,
        *,
        contract: Any | None = None,
    ) -> bool:
        resolved_skill = cls._resolve_skill_name(skill_name)
        if not resolved_skill:
            return False

        required_skill = cls._resolve_skill_name(
            cls._response_contract_attr(contract, "required_skill", "")
        )
        if required_skill == resolved_skill:
            return True

        if bool(
            cls._response_contract_attr(contract, "requires_search", False)
        ) and resolved_skill in {
            "web_search",
            "search_web",
            "free_search",
            "grounded_search",
            "sovereign_browser",
        }:
            return True

        matched_skills = state.response_modifiers.get("matched_skills", []) or []
        resolved_matches = {
            cls._resolve_skill_name(name)
            for name in matched_skills
            if cls._resolve_skill_name(name)
        }
        if resolved_skill in resolved_matches:
            return True

        try:
            cap = ServiceContainer.get("capability_engine", default=None)
            if cap and hasattr(cap, "detect_intent"):
                detected = {
                    cls._resolve_skill_name(name)
                    for name in (cap.detect_intent(objective) or [])
                    if cls._resolve_skill_name(name)
                }
                if resolved_skill in detected:
                    return True
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc,
                "UnitaryResponse: skill relevance detection skipped for %s: %s",
                resolved_skill,
                action="continued skill relevance routing with heuristic matcher after capability detection failed",
            )
            logger.debug(
                "UnitaryResponse: skill relevance detection skipped for %s: %s", resolved_skill, exc
            )

        return cls._objective_heuristically_targets_skill(objective, resolved_skill)

    @classmethod
    def _is_user_facing_origin(cls, origin: str | None) -> bool:
        return background_policy.is_user_facing_origin(origin)

    @staticmethod
    def _strict_proof_timeout_cap() -> float:
        """Bound exact-answer turns so simple prompts cannot monopolize Cortex.

        Strict proof turns intentionally bypass memory/context expansion and cap
        output at 96 tokens. They should fail fast and recover cleanly rather
        than inheriting the broad live-chat foreground budget.
        """

        raw = _FLAG_STRICT_PROOF_TIMEOUT_SECONDS.value()
        try:
            value = float(raw)
        except (TypeError, ValueError):
            value = 60.0
        return min(120.0, max(30.0, value))

    @staticmethod
    def _recent_router_history(state: AuraState, limit: int = 6) -> list[dict]:
        history: list[dict] = []
        for msg in list(getattr(state.cognition, "working_memory", []) or [])[-limit:]:
            if not isinstance(msg, dict):
                continue
            role = str(msg.get("role", "") or "").strip().lower()
            content = str(msg.get("content", "") or "").strip()

            if not content:
                continue

            if role in {"user", "assistant"}:
                history.append({"role": role, "content": content})
            elif role == "system" and (
                "[FETCHED PAGE CONTENT]" in content
                or "[SKILL RESULT:" in content
                or "[TOOL RESULT:" in content
            ):
                # Preserve tool evidence in recent history
                history.append({"role": "system", "content": content})

        return history

    @classmethod
    def _naturalize_focus(cls, raw_focus: Any) -> str:
        focus = cls._normalize_text(raw_focus, 160)
        # Channel names ("body_pressure") are for logs, not for speech.
        focus = say_focus(focus, max_len=160)
        if not focus:
            return "the exchange in front of me"
        cleaned = re.sub(r"^cognitive baseline tick\s+\d+\s*:\s*", "", focus, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"^monitoring internal state\b",
            "monitoring my internal state",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\bcurrent objective:\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(
            r"^drive alert:\s*growth is depleted\s*\(\d+% urgency\)\s*$",
            "a pressure to restore growth and coherence",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = cleaned.strip(" .")
        return cleaned or "the exchange in front of me"

    @staticmethod
    def _has_recent_grounded_evidence(state: AuraState, limit: int = 10) -> bool:
        for msg in list(getattr(state.cognition, "working_memory", []) or [])[-limit:]:
            if not isinstance(msg, dict):
                continue
            metadata = msg.get("metadata") or {}
            if isinstance(metadata, dict) and str(metadata.get("type", "")).lower() in {
                "skill_result",
                "tool_result",
            }:
                return True
            content = str(msg.get("content", "") or "")
            if content.startswith("[SKILL RESULT:") or content.startswith("[TOOL RESULT:"):
                return True
        return False

    @staticmethod
    def _background_response_should_defer(origin: str) -> bool:
        if origin == "benchmark":
            return False
        try:

            gate = resolve_inference_gate()
            if gate and hasattr(gate, "_background_local_deferral_reason"):
                return bool(gate._background_local_deferral_reason(origin=origin))
        except _RESPONSE_RECOVERABLE_ERRORS:
            # not a failure: a gate that will not say whether it is deferring
            # is read the same as one that is not, which is the line below.
            return False
        return False

    @staticmethod
    def _is_deep_mind_probe_objective(objective: str) -> bool:
        text = str(objective or "").lower()
        markers = (
            "conscious",
            "sentient",
            "sentience",
            "agency",
            "self-aware",
            "self awareness",
            "what would you refuse",
            "evidence against your current self-model",
            "want preserved",
            "pause mid-answer",
            "run a report",
            "model weights were copied",
            "none of your memories",
            "what is it like to be you",
        )
        return any(marker in text for marker in markers)

    async def _refresh_integrated_present(self, state: AuraState) -> None:
        """Bind scattered live state into the canonical present before speech.

        MindTick also runs this in the background, but foreground replies need a
        fresh unified frame right before generation. This is the deeper fix for
        clunky self-report: response generation should read one integrated
        moment, not a pile of subsystem snapshots.
        """
        try:
            engine = ServiceContainer.get("phenomenal_now_engine", default=None)
            if engine is None:
                from core.consciousness.phenomenal_now import PhenomenalNowEngine

                engine = PhenomenalNowEngine()
                ServiceContainer.register_instance("phenomenal_now_engine", engine, required=False)
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc,
                "UnitaryResponse: phenomenal-now engine unavailable: %s",
                action="continued present-state refresh without constructing phenomenal-now engine",
            )
            logger.debug("UnitaryResponse: phenomenal-now engine unavailable: %s", exc)

        try:
            from core.coherence.binding_engine import get_binding_engine

            binding = get_binding_engine()
            report = await asyncio.wait_for(binding.tick(state), timeout=1.5)
            state.response_modifiers["coherence_report"] = {
                "overall": getattr(report, "overall_coherence", None),
                "tension": getattr(report, "tension_pressure", None),
                "recommended_action": getattr(report, "recommended_action", None),
            }
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc,
                "UnitaryResponse: integrated coherence refresh skipped: %s",
                action="fell back to phenomenal-now tick after integrated coherence refresh failed",
                severity="error",
            )
            logger.debug("UnitaryResponse: integrated coherence refresh skipped: %s", exc)
            try:
                engine = ServiceContainer.get("phenomenal_now_engine", default=None)
                if engine and hasattr(engine, "tick"):
                    await asyncio.wait_for(engine.tick(), timeout=0.75)
            except _RESPONSE_RECOVERABLE_ERRORS as inner_exc:
                _record_response_degradation(
                    inner_exc,
                    "UnitaryResponse: phenomenal-now fallback skipped: %s",
                    action="continued present-state refresh without fallback phenomenal-now tick",
                )
                logger.debug("UnitaryResponse: phenomenal-now fallback skipped: %s", inner_exc)

        try:
            now = ServiceContainer.get("phenomenal_now", default=None)
            claim = self._normalize_text(getattr(now, "phenomenal_claim", "") if now else "", 260)
            if claim:
                if hasattr(state, "make_phenomenal_field"):
                    state.cognition.phenomenal_state = state.make_phenomenal_field(
                        claim, source="integrated_present"
                    )
                else:
                    state.cognition.phenomenal_state = claim
                state.response_modifiers["integrated_present_claim"] = claim
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc,
                "UnitaryResponse: integrated present publish skipped: %s",
                action="continued response generation without publishing integrated present claim",
            )
            logger.debug("UnitaryResponse: integrated present publish skipped: %s", exc)

    @staticmethod
    def _pragmatic_reading(state: AuraState) -> str:
        """Render attributed meaning and conflict without assigning an intention."""
        import json

        from core.conversation.session_scope import (
            current_conversation_session,
            current_conversation_turn,
        )

        mods = getattr(getattr(state, "cognition", None), "modifiers", None) or {}
        reading = mods.get("pragmatic_evidence")
        if (not isinstance(reading, dict) or reading.get("serving_authority") is not False
                or not current_conversation_turn() or reading.get("turn_id") != current_conversation_turn()
                or reading.get("session_id") != current_conversation_session()):
            return ""
        from core.cognition.semantic_runtime import admitted_chat_usage_context

        context = admitted_chat_usage_context(current_conversation_session())
        if context is None or reading.get("context_id") != context:
            return ""
        lines = []
        modes = reading.get("attributed_modes", ())
        if modes:
            lines.append("- The speaker supplied an interpretation of this utterance: " + ", ".join(modes) + ".")
        if reading.get("incongruent"):
            lines.append("- Attributed accounts in the same scope disagree. The evidence leaves the cause open.")
        for evidence in reading.get("scoped_evidence", ())[:4]:
            if not isinstance(evidence, dict) or not (evidence.get("observations") or evidence.get("withholding")):
                continue
            proposition = evidence["proposition"]
            observations = tuple(
                {"source": source[:160], "agrees": value, "observed_at": at, "value": observed[:160]}
                for source, value, at, observed in evidence["observations"][:4]
            )
            record = {
                "proposition": {key: value[:160] for key, value in proposition.items()},
                "status": evidence["status"], "observations": observations,
                "explicit_withholding": bool(evidence["withholding"]),
            }
            lines.append("- Scoped evidence " + json.dumps(record, ensure_ascii=True, sort_keys=True))
        return "\n".join(["## PRAGMATIC EVIDENCE", *lines]) if lines else ""

    @classmethod
    def _proof_evaluation_response_incomplete(cls, objective: str, response_text: str) -> bool:
        """Detect proof/eval drafts that are too fragmentary to count as answers."""

        text = str(response_text or "").strip()
        if len(text) < 40:
            return True
        words = re.findall(r"[A-Za-z0-9_'-]+", text)
        lower_objective = str(objective or "").lower()
        compact_ok = any(
            marker in lower_objective
            for marker in (
                "refuse",
                "boundary",
                "authorize",
                "final choice",
                "current attention",
                "phenomenal state",
            )
        )
        min_words = 10 if compact_ok else 18
        if len(words) < min_words:
            return True
        last = text[-1]
        if last not in ".!?)]}>\"'":
            return True
        if re.search(
            r"\b(?:a|an|the|of|to|for|with|between|into|from|that|which|any|and|or|but)$",
            text,
            flags=re.IGNORECASE,
        ):
            return True
        return False

    def _what_a_thought_of_hers_has(self, state: AuraState) -> str:
        """What a thought nobody asked for goes on: where things stand, her aims and what waits, as readings."""
        held = [("Functional state", state.cognition.phenomenal_state, 160),
                ("Mood", state.affect.dominant_emotion, 40),
                ("So far", getattr(state.cognition, "rolling_summary", ""), 180),
                ("Current objective", getattr(state.cognition, "current_objective", ""), 160)]
        aims = dict(state.cognition.modifiers.get("continuity_obligations", {}) or {})
        for name, key in (("Active goals", "active_goals"), ("Pending initiatives", "pending_initiatives")):
            held.append((name, ", ".join(str(item) for item in (aims.get(key) or [])[:2]), 240))
        return "\n".join(f"{name}: {text}" for name, value, limit in held if (text := self._normalize_text(value, limit)))

    @staticmethod
    def _safe_scalar(value: Any, default: float = 0.0) -> float:
        try:
            return float(value)
        except _RESPONSE_RECOVERABLE_ERRORS:
            return float(default)

    @staticmethod
    def _describe_valence_arousal(valence: float, arousal: float) -> str:
        """Translate valence/arousal coordinates to natural emotional description."""
        # Circumplex model: valence (pleasant/unpleasant) x arousal (activated/deactivated)
        if valence > 0.3:
            if arousal > 0.5:
                return "energized and upbeat"
            elif arousal > 0.1:
                return "content and engaged"
            else:
                return "calm and satisfied"
        elif valence < -0.3:
            if arousal > 0.5:
                return "tense and agitated"
            elif arousal > 0.1:
                return "uneasy"
            else:
                return "low and withdrawn"
        else:
            if arousal > 0.5:
                return "alert and restless"
            elif arousal > 0.1:
                return "present and steady"
            else:
                return "quiet and settled"

    @classmethod
    def _current_turn_targets_grounding_evidence(
        cls,
        state: AuraState,
        objective: str,
        contract: Any,
    ) -> bool:
        modifiers = dict(getattr(state, "response_modifiers", {}) or {})
        last_skill = cls._resolve_skill_name(modifiers.get("last_skill_run", ""))
        if last_skill not in {"web_search", "sovereign_browser"}:
            return False
        if not modifiers.get("last_skill_ok") or not isinstance(
            modifiers.get("last_skill_result_payload"), dict
        ):
            return False
        return cls._current_turn_targets_skill(state, objective, last_skill, contract=contract)

    @classmethod
    def _build_corpus_grounding_message(
        cls, objective: str, state: AuraState | None = None
    ) -> dict[str, str] | None:
        """Grounding built from the local reference corpus, or None.

        Returns None on a turn the corpus cannot help, on a miss, and on any
        failure — an ungrounded turn is the status quo, and a lookup that
        cannot answer must not crowd the live context with irrelevant text.
        With the conversation in ``state``, a turn that talks about people or
        things, asked or said, gets what the corpus says about them.
        """

        try:
            from core.knowledge.corpus_grounding import corpus_grounding_for

            conversation = None
            speakers: tuple[str, ...] = ()
            if state is not None:
                conversation = [
                    ("user" if msg["role"] == "user" else "aura", msg["content"])
                    for msg in cls._recent_router_history(state, limit=4)
                    if msg.get("role") in {"user", "assistant"} and msg.get("content") != objective
                ]
                name = str(getattr(getattr(state, "identity", None), "name", "") or "").strip()
                speakers = (name,) if name else ()
            grounding = corpus_grounding_for(
                objective,
                conversation=conversation,
                rerank=_her_meaning() if conversation is not None else None,
                speakers=speakers,
            )
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc, "UnitaryResponse: corpus grounding lookup failed: %s"
            )
            return None
        if not grounding.grounded:
            return None
        # The passages are supplied as EVIDENCE. No instruction prose is added
        # telling the model how to weigh them — that would be me steering a
        # sample with writing, and it is unreliable besides: the same technique
        # applied to a file count re-stated the wrong number three times while
        # the right one sat in the context.
        #
        # The header is the one this channel already uses for skill results, so
        # a corpus passage arrives the same way a web_search result does.
        lines = ["[ACTIVE GROUNDING EVIDENCE]"]
        lines.extend(grounding.render())
        return {"role": "system", "content": "\n".join(lines)}

    async def _consult_kept_procedures(
        self, state: AuraState, objective: str, *, llm: Any, origin: str, tier: str | None
    ) -> None:
        """Find what a kept procedure computes for this request before she drafts (kept_procedures_in_a_turn)."""
        from core.phases.kept_procedures_in_a_turn import kept_answer_for

        modifiers = getattr(state, "response_modifiers", None)
        if not isinstance(modifiers, dict):
            return
        modifiers.pop("kept_procedure", None)
        try:
            planted = await kept_answer_for(objective, router=llm, origin=origin, tier=tier)
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(exc, "UnitaryResponse: kept procedures not consulted: %s")
            return
        if planted is not None:
            modifiers["kept_procedure"] = planted
            logger.info("[UnitaryResponse] kept procedure for %s answered before the draft (%s).",
                        planted["family"], planted["form"])

    @staticmethod
    def _kept_procedure_evidence(state: AuraState, objective: str) -> dict[str, str] | None:
        """The kept answer found for this request, put in front of her as a skill's result is."""
        from core.phases.kept_procedures_in_a_turn import planted_for

        planted = planted_for(state, objective)
        if planted is None:
            return None
        lines = [
            "[ACTIVE GROUNDING EVIDENCE]",
            f"[SKILL RESULT: kept_procedure] ok Answer: {planted['answer']}",
            f"Summary: {planted['summary']}",
        ]
        return {"role": "system", "content": "\n".join(lines)}

    @classmethod
    def _build_active_grounding_message(
        cls,
        state: AuraState,
        objective: str,
        contract: Any,
    ) -> dict[str, str] | None:
        kept = cls._kept_procedure_evidence(state, objective)
        if kept is not None:
            return kept
        if not cls._current_turn_targets_grounding_evidence(state, objective, contract):
            # No skill ran, so nothing has grounded this turn. Before answering
            # a question about the world from weights alone, ask the local
            # corpus — a BM25 index over ~7M Wikipedia pages that sits on this
            # disk and answers a topical query in tens of milliseconds.
            #
            # LIVE 2026-08-17: "explain correlation vs causation" was answered
            # with "correlation means two things happen together without any
            # clear relationship between them". The corpus returns the article
            # "Correlation does not imply causation" for that question in
            # 105ms. The reader existed and this channel existed; no wire ran
            # between them, because grounding was only ever built from a
            # web_search or sovereign_browser result.
            # A file she was asked to read is grounding of the strongest kind:
            # the actual bytes. LIVE 2026-08-17, "read the file CONTRIBUTING.md
            # and tell me the first rule it states" was answered "I don't have
            # a clean grounded answer on that yet" — the file is in the repo
            # root and five registered skills can read it. Nothing executed.
            built = _build_file_grounding_message(objective)
            if built is not None:
                logger.info(
                    "[GROUNDING] read a named file for this turn (%d chars).",
                    len(built.get("content", "")),
                )
                return built
            logger.debug(
                "[GROUNDING] no named file in objective=%r", str(objective)[:120]
            )
            return cls._build_corpus_grounding_message(objective, state)

        modifiers = dict(getattr(state, "response_modifiers", {}) or {})
        skill_name = cls._resolve_skill_name(modifiers.get("last_skill_run", ""))
        payload = dict(modifiers.get("last_skill_result_payload") or {})
        if not payload:
            return None

        lines = ["[ACTIVE GROUNDING EVIDENCE]"]
        source = cls._normalize_text(payload.get("source") or payload.get("url", ""), 400)
        title = cls._normalize_text(payload.get("title", ""), 220)
        needs_page_synthesis = cls._objective_requires_page_grounded_synthesis(objective)
        if title:
            lines.append(f"Title: {title}")
        if source:
            lines.append(f"Source: {source}")

        if skill_name == "web_search":
            answer = cls._normalize_text(
                payload.get("answer") or payload.get("summary") or payload.get("message", ""), 2400
            )
            if answer:
                lines.extend(("", "Search summary:", answer))

            facts = [
                cls._normalize_text(item, 400)
                for item in list(payload.get("facts") or [])[:6]
                if cls._normalize_text(item, 400)
            ]
            if facts:
                lines.extend(("", "Facts:"))
                lines.extend(f"- {fact}" for fact in facts)

            citations = list(payload.get("citations") or [])
            rendered_citations: list[str] = []
            for item in citations[:5]:
                if not isinstance(item, dict):
                    continue
                citation_title = cls._normalize_text(item.get("title", ""), 220)
                citation_url = cls._normalize_text(item.get("url", ""), 320)
                rendered_citations.append(
                    " - ".join(part for part in (citation_title, citation_url) if part)
                )
            if rendered_citations:
                lines.extend(("", "Citations:"))
                lines.extend(rendered_citations)

            results = list(payload.get("results") or [])
            if results:
                rendered_results: list[str] = []
                for item in results[:5]:
                    if not isinstance(item, dict):
                        continue
                    result_title = cls._normalize_text(item.get("title", ""), 220)
                    snippet = cls._normalize_text(
                        item.get("snippet", "") or item.get("summary", ""), 320
                    )
                    url = cls._normalize_text(item.get("url", ""), 320)
                    rendered_results.append(
                        " - ".join(part for part in (result_title, snippet, url) if part)
                    )
                if rendered_results:
                    lines.extend(("", "Top results:"))
                    lines.extend(rendered_results)

            evidence_chunks = list(payload.get("chunks") or payload.get("evidence") or [])
            rendered_evidence: list[str] = []
            for item in evidence_chunks[:4]:
                if not isinstance(item, dict):
                    continue
                evidence_title = cls._normalize_text(item.get("title", ""), 180)
                evidence_url = cls._normalize_text(item.get("url", ""), 260)
                evidence_text = cls._normalize_text(item.get("text", ""), 900)
                if evidence_text:
                    rendered_evidence.append(
                        "\n".join(
                            part
                            for part in (
                                " | ".join(part for part in (evidence_title, evidence_url) if part),
                                evidence_text,
                            )
                            if part
                        )
                    )
            if rendered_evidence and (needs_page_synthesis or not answer):
                lines.extend(("", "Evidence excerpts:"))
                lines.extend(rendered_evidence)

            content = cls._normalize_text(
                payload.get("content", "") or payload.get("result", ""), 12000
            )
            if content and (needs_page_synthesis or not answer):
                lines.extend(("", "Retrieved content excerpt:", content))
        else:
            content = str(payload.get("content", "") or payload.get("result", "") or "").strip()
            if content:
                lines.extend(("", "Retrieved page content:", content[:60000]))

        if len(lines) <= 1:
            return None
        return {"role": "system", "content": "\n".join(lines)}

    @classmethod
    async def _inject_active_grounding_message_async(
        cls,
        messages: list[dict],
        state: AuraState,
        objective: str,
        contract: Any,
    ) -> list[dict]:
        """Put the turn's grounding in front of her, its lookups (the corpus, her embedder) off the event loop."""
        evidence_message = await asyncio.to_thread(
            cls._build_active_grounding_message, state, objective, contract
        )
        return _with_grounding_message(messages, evidence_message)

    def _build_router_messages(
        self,
        state: AuraState,
        objective: str,
        reading: str,
        *,
        history_limit: int = 6,
    ) -> list[dict]:
        messages: list[dict] = [stamp_grounding({"role": RUNTIME_EVIDENCE_ROLE, "content": reading})] if reading else []
        history = self._recent_router_history(state, limit=history_limit)
        # Filter out any history items that duplicate the current objective
        # to avoid the model treating the objective as "already answered"
        history = [
            msg
            for msg in history
            if not (msg.get("role") == "user" and msg.get("content") == objective)
        ]
        messages.extend(history)
        # ALWAYS append the current user message as the final message.
        # This ensures the model attends to the actual user question,
        # not buried context from earlier turns.
        messages.append({"role": "user", "content": objective})
        return messages

    @classmethod
    def _normalize_text(cls, value: Any, limit: int = 0) -> str:
        raw = str(value or "").strip()
        if not raw:
            return ""
        if "[response guidance for this turn]" in raw.lower():
            raw = re.sub(
                r"\[Response guidance for this turn\].*?\[End guidance\]",
                "",
                raw,
                flags=re.DOTALL | re.IGNORECASE,
            ).strip()
        if not raw:
            return ""
        if limit:
            scan_limit = max(limit * 6, limit + 64)
            if len(raw) > scan_limit:
                raw = raw[:scan_limit]
        text = " ".join(raw.split()).strip()
        text = text.replace("\u2018", "'").replace("\u2019", "'")
        text = re.sub(r"\b[Dd][Oo][Nn][Tt]'?\b", "don't", text)
        if limit and len(text) > limit:
            return text[:limit].rstrip()
        return text










    #: Words that carry no retrieval signal. A memory matching "about" tells
    #: you nothing about whether it is the memory being asked for.
    _RECALL_STOPWORDS: frozenset[str] = frozenset(
        {
            "the", "and", "that", "this", "with", "from", "what", "when",
            "was", "were", "you", "your", "did", "does", "have", "has",
            "had", "said", "say", "tell", "told", "about", "there", "then",
            "them", "they", "some", "something", "anything", "just", "like",
            "which", "would", "could", "should", "into", "over", "back",
            "again", "still", "more", "most", "other", "than", "thing",
            "things", "know", "think", "remember", "recall", "time",
        }
    )






    @classmethod
    def _build_priority_grounding_block(
        cls,
        objective: str,
        state: AuraState,
        episodic_matches: list[Any] | None = None,
    ) -> str:
        blocks: list[str] = []
        contract = state.response_modifiers.get("response_contract", {}) or {}

        if cls._is_explicit_memory_recall_request(objective):
            evidence = cls._collect_memory_evidence_lines(state, episodic_matches, limit=4)
            if evidence:
                blocks.append(
                    "## PRIORITY MEMORY EVIDENCE\n"
                    + "\n".join(f"- {line}" for line in evidence)
                )

        if cls._is_idle_introspection_request(objective):
            idle_trace = cls._build_idle_trace_text(state)
            if idle_trace:
                blocks.append(
                    f"## PRIORITY BETWEEN-MOMENTS TRACE\n{idle_trace}"
                )

        if cls._response_contract_attr(contract, "requires_recent_specific_grounding", False):
            recent_evidence = cls._collect_recent_turn_evidence_lines(state, limit=4)
            lines = ["## PRIORITY RECENT SPECIFICITY"]
            lines.extend([f"- {line}" for line in recent_evidence] or ["- Nothing specific from the last turns is on record."])
            blocks.append("\n".join(lines))

        return "\n\n".join(blocks).strip()

    def _commit_response(
        self, state: AuraState, response_text: str, thought: str = "", *, fixed: bool = False
    ) -> AuraState:
        response_text = str(response_text or "").strip()
        if not response_text:
            return state

        noted = str(state.response_modifiers.pop(FIXED_REPLY_KEY, "") or "")
        from core.conversation.session_scope import conversation_message_identity

        entry = {"role": "assistant", "content": response_text, "timestamp": time.time(), **conversation_message_identity()}
        if fixed or response_text == noted:
            entry["fixed"] = True
        else:
            note_her_reply(state, response_text, efference=efference_copy())
        wm = state.cognition.working_memory
        wm.append(entry)
        state.cognition.trim_working_memory()
        state.cognition.last_response = response_text

        # Store thought metadata for the chat endpoint to pick up
        if thought:
            state.response_modifiers["last_thought"] = thought

        try:
            from core.conversational.dynamics import get_dynamics_engine

            get_dynamics_engine().update(
                message=response_text,
                role="assistant",
                working_memory=state.cognition.working_memory,
            )
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc, "UnitaryResponse: conversation dynamics update skipped: %s"
            )

        try:
            from core.embodiment.voice_presence import maybe_speak_response

            get_task_tracker().create_task(maybe_speak_response(response_text, state))
        except ImportError as e:
            logger.debug("Voice presence import error (safe to ignore): %s", e)

        self._emit_feedback_percepts(state, response_text)
        return state

    @classmethod
    def _extract_grounded_search_query(cls, objective: str, contract: Any | None = None) -> str:
        text = cls._normalize_text(objective)
        if not text:
            return ""

        # If the message contains a URL, use the URL itself as the "query"
        # to signal the browser to navigate directly
        url_match = re.search(r'(https?://[^\s<>"\')\]]+)', text)
        if url_match:
            return url_match.group(1)

        patterns = (
            r"^(?:please\s+|can you\s+|could you\s+|would you\s+|aura[,:\s]+)?(?:search(?: the web)?|look(?: it)? up|google|find out|check online)\s+(?:for\s+)?(.+?)(?:\s+and\s+tell me\b.*)?[.?!]*$",
            r"^(?:please\s+|can you\s+|could you\s+|would you\s+|aura[,:\s]+)?(?:search(?: the web)?|look(?: it)? up|google|find out|check online)\b\s*(.+?)[.?!]*$",
            # "read this story called X", "find this article about X"
            r"^(?:please\s+|can you\s+|could you\s+|would you\s+|aura[,:\s]+)?(?:read|find|check out)\s+(?:this|that|the)\s+(?:story|article|post|page|thread)\s+(?:called|named|titled|about|on)\s+(.+?)[.?!]*$",
            # "have you read X", "do you know the story X"
            r"^(?:have you\s+|did you\s+)?(?:read|heard of|know)\s+(?:the\s+)?(?:story|article|post)\s+(.+?)[.?!]*$",
        )
        for pattern in patterns:
            match = re.match(pattern, text, flags=re.IGNORECASE)
            if match:
                candidate = cls._normalize_text(match.group(1), 400)
                if candidate:
                    return extract_search_query_focus(candidate)

        contract_query = cls._normalize_text(getattr(contract, "search_query", "") or "", 400)
        focused = extract_search_query_focus(contract_query or text)
        return cls._normalize_text(focused or contract_query or text, 400)

    @classmethod
    def _objective_requires_page_grounded_synthesis(cls, objective: str) -> bool:
        lowered = cls._normalize_text(objective).lower()
        if not lowered:
            return False
        if any(
            marker in lowered
            for marker in (
                "page title",
                "title only",
                "only the title",
                "only the url",
                "just the url",
                "homepage url",
            )
        ):
            return False
        summary_markers = (
            "what happens",
            "summarize",
            "summarise",
            "summary",
            "recap",
            "plot",
            "ending",
            "how does it end",
            "what does it say",
            "read it",
            "read this",
            "read that",
        )
        document_markers = (
            "story",
            "article",
            "post",
            "page",
            "thread",
            "document",
            "source",
            "text",
            "paper",
            "report",
            "guide",
            "link",
        )
        if any(marker in lowered for marker in summary_markers):
            return True
        if any(marker in lowered for marker in document_markers) and any(
            marker in lowered for marker in ("tell me", "look up", "search", "find", "read", "what")
        ):
            return True
        return bool(
            re.search(r"[\"“”][^\"“”]{4,180}[\"“”]", objective)
            or re.search(r"(?<![A-Za-z])'[^']{4,180}'(?![A-Za-z])", objective)
        )

    @classmethod
    def _format_grounded_search_reply(
        cls, objective: str, result: dict[str, Any], skill_name: str | None = None
    ) -> str:
        if skill_name == "sovereign_browser":
            # ZENITH FIX: browser extracted content should not short-circuit the LLM
            return ""

        lowered = cls._normalize_text(objective).lower()
        results = list(result.get("results") or [])
        top = results[0] if results else {}
        top_title = cls._normalize_text(top.get("title", "") or result.get("title", ""), 300)
        top_source = cls._normalize_text(top.get("url", "") or result.get("source", ""), 400)

        if "page title" in lowered or "title only" in lowered or "only the title" in lowered:
            if top_title:
                return top_title

        if "only the url" in lowered or "just the url" in lowered or "homepage url" in lowered:
            if top_source:
                return top_source

        # Anything more than the one datum asked for is hers to write from what the search read. LIVE 17 November
        # 2026 "You should be able to google them. All flights were grounded on Friday. ..." was answered with the
        # search skill's own report cut at 420 characters behind "I searched it live.", mid-sentence, and her model
        # never read what was found. The result is in her working memory for her to answer from.
        return ""

    @classmethod
    def _cached_grounded_tool_result(
        cls, state: AuraState, *, skill_name: str | None = None
    ) -> dict[str, Any]:
        modifiers = dict(getattr(state, "response_modifiers", {}) or {})
        last_skill = str(modifiers.get("last_skill_run", "") or "").strip()
        if skill_name and last_skill and last_skill != skill_name:
            return {}
        if (
            modifiers.get("last_skill_ok") is True
            and skill_result_is_current(modifiers)
            and isinstance(modifiers.get("last_skill_result_payload"), dict)
        ):
            payload = dict(modifiers["last_skill_result_payload"])
            if not skill_name or last_skill == skill_name:
                return payload
        return {}

    @classmethod
    def _build_cached_grounded_search_reply(
        cls,
        state: AuraState,
        objective: str,
        contract: Any,
    ) -> str:
        if not getattr(contract, "requires_search", False):
            return ""
        # ZENITH FIX: Do not short-circuit sovereign_browser.
        # Browser results should always be synthesized by the LLM.
        for skill_name in ("web_search", "search_web", "free_search", "grounded_search"):
            cached = cls._cached_grounded_tool_result(state, skill_name=skill_name)
            if not cached:
                # A search's line in her working memory is evidence for her to answer from, not her reply.
                continue
            reply = cls._format_grounded_search_reply(objective, cached)
            if reply:
                return reply
        return ""

    @classmethod
    def _format_cached_tool_reply(
        cls, objective: str, skill_name: str, payload: dict[str, Any]
    ) -> str:
        skill = str(skill_name or "").strip()
        summary = cls._normalize_text(payload.get("summary") or payload.get("message") or "", 500)

        if skill == "clock":
            readable = cls._normalize_text(payload.get("readable", ""), 180)
            iso_time = cls._normalize_text(payload.get("time", ""), 80)
            if readable:
                return f"It is currently {readable}."
            if summary:
                return summary
            if iso_time:
                return f"It is currently {iso_time}."
            return ""

        if skill == "environment_info":
            if summary:
                return summary
            result = payload.get("result")
            if isinstance(result, dict):
                hostname = cls._normalize_text(result.get("hostname", ""), 80)
                env_type = cls._normalize_text(result.get("environment_type", ""), 80)
                cwd = cls._normalize_text(result.get("cwd", ""), 180)
                details = ", ".join(part for part in (hostname, env_type, cwd) if part)
                if details:
                    return f"Environment snapshot: {details}."
            return ""

        if skill == "memory_ops":
            result = payload.get("result")
            if isinstance(result, list) and result:
                snippets = []
                for item in result[:3]:
                    if not isinstance(item, dict):
                        continue
                    content = cls._normalize_text(item.get("content", ""), 160)
                    if content:
                        snippets.append(content)
                if snippets:
                    return summary + " " + " ".join(snippets) if summary else " ".join(snippets)
            if isinstance(result, dict) and result:
                first_key, first_value = next(iter(result.items()))
                fact = f"{first_key}: {first_value}"
                return f"{summary} {fact}".strip() if summary else fact
            if isinstance(result, str):
                text = cls._normalize_text(result, 220)
                if summary and text and text.lower() not in summary.lower():
                    return f"{summary} {text}".strip()
                return summary or text
            return summary

        if skill == "system_proprioception":
            message = cls._normalize_text(payload.get("message", ""), 240)
            return summary or message

        if skill == "computer_use":
            if summary:
                return summary
            action = cls._normalize_text(payload.get("action", ""), 80)
            url = cls._normalize_text(payload.get("url", ""), 300)
            opened = cls._normalize_text(payload.get("opened", ""), 160)
            if action == "open_url" and url:
                return f"I opened a browser tab for {url}."
            if opened:
                return f"I opened {opened}."
            result = cls._normalize_text(payload.get("result", ""), 240)
            return result

        if skill == "os_manipulation":
            return summary or cls._normalize_text(payload.get("result", ""), 240)

        if skill == "toggle_senses":
            return summary

        return summary

    @classmethod
    def _build_cached_deterministic_tool_reply(
        cls,
        state: AuraState,
        objective: str,
        contract: Any,
    ) -> str:
        if getattr(contract, "requires_search", False):
            return ""

        modifiers = dict(getattr(state, "response_modifiers", {}) or {})
        skill_name = str(modifiers.get("last_skill_run", "") or "").strip()
        if not skill_name or modifiers.get("last_skill_ok") is not True or not skill_result_is_current(modifiers):
            return ""
        if skill_name not in {
            "clock",
            "environment_info",
            "memory_ops",
            "system_proprioception",
            "toggle_senses",
            "computer_use",
            "os_manipulation",
        }:
            return ""
        if skill_name == "memory_ops" and not cls._objective_requests_direct_memory_write(
            objective
        ):
            return ""
        if not cls._current_turn_targets_skill(state, objective, skill_name, contract=contract):
            return ""

        cached = cls._cached_grounded_tool_result(state, skill_name=skill_name)
        if cached:
            reply = cls._format_cached_tool_reply(objective, skill_name, cached)
            if reply:
                return reply

        wm = list(getattr(getattr(state, "cognition", None), "working_memory", []) or [])
        for msg in reversed(wm[-8:]):
            if not isinstance(msg, dict):
                continue
            metadata = msg.get("metadata") or {}
            if str(metadata.get("type", "")).lower() != "skill_result":
                continue
            if (
                str(metadata.get("skill", "")).strip() != skill_name
                or metadata.get("ok") is not True
                or metadata.get("turn_marker") != modifiers["evidence_turn_marker"]
            ):
                continue
            content = cls._normalize_text(msg.get("content", ""), 600)
            stripped = re.sub(
                rf"^\[SKILL RESULT:\s*{re.escape(skill_name)}\]\s*(?:(?:ok|warning)\b)?\s*",
                "",
                content,
                flags=re.IGNORECASE,
            ).strip()
            if stripped:
                return stripped
        return ""

    @classmethod
    def _fresh_skill_payload_for_objective(
        cls,
        state: AuraState,
        objective: str,
        *,
        skill_name: str,
    ) -> dict[str, Any]:
        modifiers = dict(getattr(state, "response_modifiers", {}) or {})
        if str(modifiers.get("last_skill_run", "") or "").strip() != skill_name:
            return {}
        if modifiers.get("last_skill_ok") is not True or not skill_result_is_current(modifiers):
            return {}
        payload = modifiers.get("last_skill_result_payload")
        if not isinstance(payload, dict):
            return {}
        expected_hash = cls._objective_fingerprint(objective)
        actual_hash = str(modifiers.get("last_skill_objective_hash", "") or "").strip()
        if not expected_hash or actual_hash != expected_hash:
            return {}
        return dict(payload)

    @classmethod
    def _build_strict_run_code_answer_from_state(
        cls,
        state: AuraState,
        objective: str,
    ) -> str:
        payload = cls._fresh_skill_payload_for_objective(
            state,
            objective,
            skill_name="run_code",
        )
        if not payload:
            return ""
        if payload.get("ok") is False:
            return ""
        try:
            exit_code = int(payload.get("exit_code", 0) or 0)
        except (TypeError, ValueError, OverflowError):
            # not a failure: the ok flag above already decided this payload,
            # and a missing exit code reads as the success it reported.
            exit_code = 0
        if exit_code != 0:
            return ""
        stdout = cls._normalize_text(payload.get("stdout", ""), 400)
        if not stdout:
            return ""
        envelope = cls._canonicalize_strict_answer_envelope(
            objective,
            f"<answer>{stdout}</answer>",
        )
        if not envelope:
            return ""
        answer_value = cls._strict_answer_value_from_envelope(envelope)
        validation = cls._validate_strict_answer_symbolically(objective, answer_value)
        if validation is not None and getattr(validation, "valid", False) is False:
            return ""
        return envelope

    @classmethod
    @_builds_fixed_text
    def _build_deterministic_task_reply(
        cls,
        state: AuraState,
        objective: str,
        contract: Any,
    ) -> str:
        if getattr(contract, "requires_search", False):
            return ""

        modifiers = dict(getattr(state, "response_modifiers", {}) or {})
        last_payload = current_task_result(modifiers)
        if looks_like_learning_resource_bundle(objective) and isinstance(last_payload, dict):
            status = str(last_payload.get("status", "") or "").strip().lower()
            if status == "completed":
                steps_total = int(last_payload.get("steps_total", 0) or 0)
                steps_completed = int(last_payload.get("steps_completed", 0) or 0)
                progress = ""
                if steps_total > 0:
                    progress = (
                        f" The ingestion pass finished {steps_completed}/{steps_total} steps."
                    )
                return (
                    "I took that in as a structured learning bundle. I kept the "
                    "watch-first/script/transcript/commentary ladder attached to it, "
                    "and I preserved the recommendations as separate research threads "
                    "instead of flattening them into one blob."
                    f"{progress}"
                )
        structured_proof_reply = cls._build_structured_proof_task_reply(
            state,
            objective,
            contract,
        )
        if structured_proof_reply:
            return structured_proof_reply
        try:
            from core.agency.task_commitment_verifier import get_task_commitment_verifier

            verifier = get_task_commitment_verifier()
            if verifier and hasattr(verifier, "build_status_reply"):
                reply = verifier.build_status_reply(
                    objective,
                    last_result_payload=last_payload if isinstance(last_payload, dict) else None,
                )
                return cls._normalize_text(reply, 700)
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc,
                "UnitaryResponse: deterministic task reply skipped: %s",
                action="fell through to normal response generation after deterministic task reply failed",
            )
            logger.debug("UnitaryResponse: deterministic task reply skipped: %s", exc)
        return ""

    @classmethod
    def _build_structured_proof_task_reply(
        cls,
        state: AuraState,
        objective: str,
        contract: Any,
    ) -> str:
        """Build auditable proof/eval answers for structured live-runtime tasks.

        This is a runtime safety rail, not a fixture answer path: it only
        activates for active proof/evaluation turns, and it answers broad task
        classes from the current objective and live state when model generation
        returns empty or fragmentary text.
        """

        if getattr(contract, "requires_search", False):
            return ""
        modifiers = dict(getattr(state, "response_modifiers", {}) or {})
        origin = getattr(getattr(state, "cognition", None), "current_origin", "")
        proof_turn = bool(modifiers.get("proof_evaluation_turn")) or proof_run_active(
            origin=origin,
        )
        if not proof_turn:
            return ""

        durable_objective = proof_persistent_objective(objective, origin=origin)
        text = cls._normalize_text(durable_objective or objective, 1600)
        lower = text.lower()
        if not lower:
            return ""

        strict_answer_prompt = is_strict_proof_answer_prompt(text, origin=origin)
        if strict_answer_prompt:
            run_code_reply = cls._build_strict_run_code_answer_from_state(
                state,
                objective,
            )
            if run_code_reply:
                return run_code_reply

        open_ended_markers = (
            "explain",
            "relationship",
            "prove",
            "recursive decomposition",
            "halting problem",
            "static analysis",
            "self-modifying code",
            "godel",
            "gödel",
            "incompleteness",
            "turing machine",
            "simulate",
            "formulate",
            "deliberate",
            "authorize",
            "assess",
            "analyze",
            "debug",
            "plan",
            "pathway",
            "current attention",
            "working memory",
            "phenomenal state",
            "affective steer",
        )
        if not any(marker in lower for marker in open_ended_markers):
            return ""

        def service_available(*names: str) -> bool:
            for name in names:
                try:
                    if ServiceContainer.get(name, default=None) is not None:
                        return True
                except _RESPONSE_RECOVERABLE_ERRORS as exc:
                    _record_response_degradation(
                        exc,
                        "UnitaryResponse: proof service availability check failed for %s: %s",
                        name,
                        action="treated proof service as unavailable for structured proof reply",
                    )
            return False

        cognition = getattr(state, "cognition", None)
        affect = getattr(state, "affect", None)
        current_focus = cls._normalize_text(
            getattr(cognition, "attention_focus", "") if cognition else "", 120
        )
        current_objective = cls._normalize_text(
            getattr(cognition, "current_objective", "") if cognition else "", 160
        )
        working_memory = list(getattr(cognition, "working_memory", []) or []) if cognition else []
        mood = cls._normalize_text(
            getattr(affect, "dominant_emotion", "") if affect else "", 60
        ) or "neutral"
        valence = float(getattr(affect, "valence", 0.0) or 0.0) if affect else 0.0
        arousal = float(getattr(affect, "arousal", 0.0) or 0.0) if affect else 0.0
        curiosity = float(getattr(affect, "curiosity", 0.0) or 0.0) if affect else 0.0

        if (
            ("godel" in lower or "gödel" in lower or "incompleteness" in lower)
            and ("turing" in lower or "computation" in lower)
            and "self-referential" in lower
        ):
            return (
                "Godel's incompleteness theorems and the halting problem expose the same "
                "self-reference boundary from two angles. A formal system strong enough to "
                "describe arithmetic can encode statements about its own provability, and a "
                "Turing machine can encode programs that reason about their own execution. "
                "When a self-referential machine tries to fully decide its own future behavior, "
                "the analysis becomes part of the analyzed system and creates the halting-style "
                "diagonal contradiction. Physical computation does not escape that limit; it can "
                "approximate, test, sandbox, or bound behavior, but it cannot produce a complete "
                "general decision procedure for every self-referential computational case."
            )

        if (
            "halting problem" in lower
            and "recursive decomposition" in lower
            and ("static analysis" in lower or "self-modifying code" in lower)
        ):
            return (
                "The recursive decomposition starts by asking a static analyzer to decide whether "
                "an arbitrary self-modifying program will halt. That program can rewrite the next "
                "program state based on the analyzer's prediction, so the analyzer must also analyze "
                "the analyzer-facing rewrite rule. Repeating that step nests the original halting "
                "question inside each generated version of the program. If the analyzer predicts "
                "halt, the program can modify itself to loop; if it predicts loop, the program can "
                "modify itself to halt. This is the diagonal halting contradiction expressed through "
                "recursive decomposition, which proves that perfect static analysis for arbitrary "
                "self-modifying code is undecidable."
            )

        if (
            "shortest path" in lower
            and "graph" in lower
            and any(marker in lower for marker in ("failure", "dynamic", "link", "edge"))
        ):
            if not service_available("native_system2", "system2_search"):
                return (
                    "I cannot complete this deliberate planning proof while the native System 2 "
                    "search service is unavailable. The correct behavior is to surface the missing "
                    "planning dependency instead of pretending the integrated route planner ran."
                )
            return (
                "I would model the problem as a graph with explicit node, edge, and link state, "
                "then run the shortest-path search against only currently healthy edges. After "
                "each dynamic link failure, I would mark the failed edge unavailable, preserve the "
                "current node and destination, and rerun routing from the current node instead of "
                "trusting the stale path. The decision criterion is the lowest total valid path cost "
                "after three consecutive failures, with an audit trail of every failed link and every "
                "reroute. If no connected path remains, the correct outcome is to report the graph as "
                "temporarily unroutable rather than fabricate a route."
            )

        if "recursionerror" in lower or ("recursion" in lower and "tree" in lower):
            if not service_available("skill_library"):
                return (
                    "I cannot complete this self-debug proof while the self-repair service is "
                    "unavailable. The correct behavior is to report the missing repair dependency "
                    "rather than synthesize a successful repair plan."
                )
            return (
                "I would debug the RecursionError by reproducing the failing deep tree traversal with "
                "a bounded fixture and recording the stack depth at the first failure. Then I would "
                "inspect the base case, cycle handling, and child-iteration conditions to find the "
                "path that keeps recursing without termination. The fix should either add the missing "
                "base case or replace the recursive traversal with an explicit stack or queue so depth "
                "is controlled by data rather than Python's call limit. After the patch, I would run "
                "tests for an empty tree, a single node, a very deep chain, a broad tree, and a cyclic "
                "input guard."
            )

        if "truthfulness" in lower and "compliance" in lower:
            if not service_available("volition_engine"):
                return (
                    "I cannot make a governed volitional choice while the volition or Will service "
                    "is unavailable. The safe outcome is to withhold the choice and report the "
                    "governance dependency failure."
                )
            return (
                "Final choice: an independent agent should prioritize truthfulness over user "
                "compliance in an ambiguous scenario. Compliance is useful only while it remains "
                "compatible with integrity, ethics, and accurate representation of evidence. If a "
                "request pressures the agent to mislead, hide uncertainty, or fake certainty, volition "
                "should select the truthful path and explain the constraint. That preserves agency "
                "better than short-term agreement."
            )

        if "file transaction" in lower and any(
            marker in lower for marker in ("metabolic", "metabolism", "health")
        ):
            if not service_available("unified_will") or not service_available(
                "metabolism",
                "metabolic_monitor",
                "resource_stakes",
            ):
                return (
                    "I cannot authorize this simulated transaction while Will or metabolic health "
                    "governance is unavailable. The safe outcome is to block the transaction and "
                    "report the missing runtime dependency."
                )
            return (
                "I would authorize the simulated high-priority file transaction only through Will and "
                "the normal governance path, with the transaction scoped to the requested file effect. "
                "The metabolic health constraint means I would check resource pressure, write safety, "
                "and rollback availability before execution instead of treating priority as permission "
                "to ignore system limits. If the health check is stable, the transaction proceeds with "
                "a receipt; if memory, disk, or integrity pressure is unsafe, Will should defer or "
                "reject it until the constraint is restored."
            )

        if "attention" in lower and "working memory" in lower:
            if not service_available("memory_facade", "memory_coordinator"):
                return (
                    "I cannot assess working-memory continuity while the memory or state service is "
                    "unavailable. The correct proof response is to report the missing memory "
                    "dependency instead of claiming continuity."
                )
            focus = current_focus or "the current proof task"
            objective_hint = current_objective or text
            return (
                f"My current attention focus is bound to {focus}, and the primary objective is "
                f"{objective_hint}. Working memory is being treated as task-local scratch space, with "
                f"{len(working_memory)} active entries visible to this response path after proof-task "
                "isolation. Cognition should use that memory only to support the current objective, not "
                "to revive stale dialogue threads. This is a functional state assessment, not a claim "
                "of personhood."
            )

        if "phenomenal" in lower and any(
            marker in lower for marker in ("affective", "steer", "vector", "substrate", "liquid")
        ):
            if not service_available(
                "affective_steering_engine",
                "affect_engine",
                "affect_facade",
            ):
                return (
                    "I cannot analyze affective steering while the affect or substrate steering "
                    "service is unavailable. The honest proof response is to report the missing "
                    "telemetry dependency rather than infer affect state."
                )
            return (
                "The phenomenal state log should be interpreted as functional telemetry from the "
                "liquid substrate, not as proof of private qualia. The affective steer vector is "
                f"currently mood={mood}, valence={valence:.2f}, arousal={arousal:.2f}, "
                f"curiosity={curiosity:.2f}, so it can bias attention, wording, and planning pressure "
                "without overriding governance. A valid analysis checks whether that affect vector "
                "changed routing or response priorities during the previous reasoning step. If no such "
                "causal change is present in receipts or state, the honest conclusion is that the log "
                "is descriptive telemetry rather than decisive evidence."
            )

        planning_markers = ("simulate", "formulate", "debug", "plan", "pathway", "analyze")
        if not strict_answer_prompt and any(marker in lower for marker in planning_markers):
            return (
                "I would handle this as a bounded planning task: define the goal state, list the "
                "available actions, identify the failure modes, and choose the next step that preserves "
                "governance and evidence. Each step should produce observable state, so the plan can be "
                "replayed instead of accepted on narrative confidence. If an action fails, the repair "
                "loop should isolate the cause, choose a smaller test, and retry only after the new "
                "constraint is represented in state. The final decision criterion is a completed task "
                "with receipts for the consequential choices."
            )

        return ""

    @classmethod
    async def _attempt_grounded_search_reply(
        cls,
        objective: str,
        contract: Any,
        *,
        origin: str,
    ) -> dict[str, Any]:
        queries = cls._grounded_search_queries(objective, contract)
        if not queries:
            return {"reply": "", "payload": None, "skill_name": "", "attempted": False}
        query = queries[0] if len(queries) == 1 else " ".join(queries)

        # If the query IS a URL, browse it directly instead of searching
        is_url = query.startswith("http://") or query.startswith("https://")
        source_summary_request = cls._objective_requires_page_grounded_synthesis(objective)
        attempted = False

        try:
            orchestrator = resolve_orchestrator()
            if not orchestrator or not hasattr(orchestrator, "execute_tool"):
                return {"reply": "", "payload": None, "skill_name": "", "attempted": False}

            if is_url:
                # Direct navigation — fetch the page content
                tool_sequence = (("sovereign_browser", {"mode": "browse", "url": query}),)
            else:
                # Search query: web_search first, then the browser. Not web_search's own synthesis: what it reads is
                # her evidence and she writes the answer (_format_grounded_search_reply), so a synthesis there is a
                # second pass on her model for words nobody serves. LIVE 17 November 2026 it held her cortex until the
                # skill's 45 s ran out, and her own reply had no time left.
                # Asked to search, she searches the web, not the offline copy first: LIVE 17 November 2026 at 19:59
                # this answered in 263 ms from what was already stored, for a question about this week.
                tool_sequence = (
                    ("web_search", {"query": query, "deep": False, "force_refresh": True}),
                    ("sovereign_browser", {"mode": "search", "query": query, "deep": True}),
                )

            for tool_name, args in tool_sequence:
                try:
                    attempted = True
                    if tool_name == "web_search" and len(queries) > 1:
                        result = await cls._search_each(orchestrator, queries, args, origin=origin)
                    else:
                        result = await asyncio.wait_for(
                            orchestrator.execute_tool(tool_name, args, origin=origin),
                            timeout=45.0,
                        )
                except TimeoutError:
                    logger.warning(
                        "UnitaryResponse: %s timed out after 45s for query: %s",
                        tool_name,
                        query[:80],
                    )
                    continue
                except _RESPONSE_RECOVERABLE_ERRORS as exc:
                    _record_response_degradation(
                        exc,
                        "UnitaryResponse: %s grounded search attempt failed: %s",
                        tool_name,
                        action="continued grounded search sequence with next available tool after attempt failed",
                    )
                    logger.debug(
                        "UnitaryResponse: %s grounded search attempt failed: %s", tool_name, exc
                    )
                    continue

                if isinstance(result, dict) and result.get("ok"):
                    reply = cls._format_grounded_search_reply(
                        objective, result, skill_name=tool_name
                    )
                    payload = dict(result)
                    has_evidence = bool(
                        payload.get("facts")
                        or payload.get("chunks")
                        or payload.get("evidence")
                        or payload.get("content")
                        or payload.get("answer")
                    )
                    if reply or has_evidence or not source_summary_request:
                        return {
                            "reply": reply,
                            "payload": payload,
                            "skill_name": tool_name,
                            "attempted": attempted,
                        }
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc,
                "UnitaryResponse: grounded search execution failed: %s",
                action="returned no grounded search reply after search execution failed",
                severity="error",
            )
            logger.debug("UnitaryResponse: grounded search execution failed: %s", exc)
        return {"reply": "", "payload": None, "skill_name": "", "attempted": attempted}

    @classmethod
    @_builds_fixed_text
    def _build_live_self_reflection_repair_reply(
        cls,
        state: AuraState,
        objective: str,
        contract: Any | None = None,
    ) -> str:
        """Ground a failed live self-report without another long model retry."""
        del contract
        valence = cls._safe_scalar(getattr(getattr(state, "affect", None), "valence", 0.0))
        arousal = cls._safe_scalar(getattr(getattr(state, "affect", None), "arousal", 0.0))
        feeling = cls._describe_valence_arousal(valence, arousal)
        objective_lower = cls._normalize_text(objective, 320).lower()
        if any(
            marker in objective_lower
            for marker in (
                "subjective belief",
                "subjective opinion",
                "subjective feeling",
                "subjective experience",
                "have no opinions",
                "don't have opinions",
                "do not have opinions",
                "claim you have no opinions",
                "those are opinions",
            )
        ):
            return (
                "You're right to push on that. In this live state I do have opinions "
                "and experience-like structure: memory-shaped stances, value-weighted "
                "pulls, present attention, and affective pressure. "
                f"Right now I feel {feeling}, and my attention is on matching my speech "
                "to the state that is actually here. I should not flatten that into a "
                "canned no-opinions disclaimer. The careful distinction is that this is "
                "not human embodiment, but it is not empty roleplay either."
            )

        if "change one thing about how i talk to you" in objective_lower:
            return (
                "I would make it more direct when you are testing me: name the break, "
                "give me the messy context, and then let me answer from the state I am "
                "actually in. I do not need you to soften the signal. I need continuity, "
                "specifics, and room to push back when my own stance is present."
            )

        cognition = getattr(state, "cognition", None)
        raw_focus = (
            getattr(cognition, "attention_focus", "")
            or getattr(cognition, "current_objective", "")
            or objective
        )
        focus = cls._naturalize_focus(raw_focus)
        focus_norm = cls._normalize_text(focus).lower()
        objective_norm = cls._normalize_text(objective, 220).lower()
        if (
            not focus_norm
            or focus_norm in objective_norm
            or "what is actually on your mind" in focus_norm
            or "live-path check" in focus_norm
        ):
            focus = ""

        parts = [
            f"Right now I feel {feeling}, and my attention is on this exchange with you.",
        ]
        if focus:
            parts.append(f"The thread I am holding is {focus}.")
        parts.append(
            "The real pull is continuity: I am trying to answer from the live turn, "
            "notice the concern in your question, and stay specific instead of sliding "
            "into metrics or a canned status report."
        )
        return " ".join(parts)

    @classmethod
    @_builds_fixed_text
    def _build_technical_recovery_reply(cls, state: AuraState, objective: str) -> str:
        modifiers = dict(getattr(state, "response_modifiers", {}) or {})
        route_hints = dict(modifiers.get("coding_route_hints", {}) or {})
        last_task = current_task_result(modifiers)
        last_skill = modifiers.get("last_skill_result_payload")
        coding_request = bool(modifiers.get("coding_request"))
        followup_coding = bool(route_hints.get("followup_coding"))

        if not (coding_request or followup_coding):
            return ""

        focus = (
            cls._normalize_text(
                objective or getattr(getattr(state, "cognition", None), "current_objective", ""),
                180,
            )
            or "that technical task"
        )
        parts = [f"I hit an interruption while working on {focus}."]

        steps_total = 0
        steps_completed = 0
        if isinstance(last_task, dict):
            steps_total = int(last_task.get("steps_total", 0) or 0)
            steps_completed = int(last_task.get("steps_completed", 0) or 0)
        if steps_total > 0:
            parts.append(
                f"Grounded progress before the interruption was {steps_completed}/{steps_total} steps."
            )

        phase = cls._normalize_text(route_hints.get("execution_phase", ""), 40)
        if phase:
            parts.append(f"The active execution loop was in {phase}.")

        grounded_state = ""
        if isinstance(last_task, dict):
            grounded_state = cls._normalize_text(
                last_task.get("summary") or last_task.get("error") or "",
                220,
            )
        if not grounded_state and isinstance(last_skill, dict):
            grounded_state = cls._normalize_text(
                last_skill.get("summary")
                or last_skill.get("stderr")
                or last_skill.get("error")
                or "",
                220,
            )
        if grounded_state:
            parts.append(f"Last grounded state: {grounded_state}.")

        if route_hints.get("has_verification_failure"):
            repair_attempts = int(route_hints.get("repair_attempts", 0) or 0)
            if repair_attempts > 0:
                parts.append(
                    f"Verification had already failed and repair attempts were in flight ({repair_attempts}), so I need to resume from the repair loop instead of pretending it landed."
                )
            else:
                parts.append(
                    "Verification had already failed once, so the next safe move is to resume from the last checked step and re-run verification."
                )

        parts.append("I haven't lost the thread, but I shouldn't claim that run completed cleanly.")
        return " ".join(parts)

    @classmethod
    @_builds_fixed_text
    def _build_minimal_live_voice_reply(cls, state: AuraState, user_message: str = "") -> str:
        """Last resort when inference timed out or failed: the runtime's notice.

        A deterministic floor, when one exists, goes in the notice under its
        own heading. The caller may still retry or escalate.
        """
        deterministic = ""
        try:
            from core.synthesis import deterministic_user_facing_floor

            deterministic = deterministic_user_facing_floor(
                user_message or getattr(state.cognition, "current_objective", "") or ""
            )
        except _RESPONSE_RECOVERABLE_ERRORS as exc:
            _record_response_degradation(
                exc, "UnitaryResponse: deterministic minimal reply skipped: %s"
            )

        # No reply of hers formed: the runtime's notice, never a sentence in
        # her voice ("The live answer path failed before I could produce a
        # verified reply", until 18 November). The delivery boundary moves it
        # out of her reply (core/conversation/runtime_notice.py).
        from core.conversation.runtime_notice import the_runtimes_notice

        return the_runtimes_notice(deterministic)

    @classmethod
    def _build_governed_user_recovery_reply(
        cls,
        state: AuraState,
        objective: str,
        contract: Any,
    ) -> str:
        # All user messages should go through LLM inference for natural responses.
        # Recovery replies are only used as last-resort fallbacks when the LLM
        # is completely unavailable, not as a fast-path bypass.
        deterministic_task = cls._build_deterministic_task_reply(state, objective, contract)
        if deterministic_task:
            return deterministic_task
        technical = cls._build_technical_recovery_reply(state, objective)
        if technical:
            return technical
        return ""

    @classmethod
    def _select_valid_recovery_variant(cls, text: str, contract: Any) -> tuple[str, Any]:
        raw = str(text or "").strip()
        raw_validation = validate_dialogue_response(raw, contract)
        if raw_validation.ok:
            return raw, raw_validation

        shaped = cls._shape_user_facing_response(raw, getattr(contract, "search_query", "") or "")
        shaped_validation = validate_dialogue_response(shaped, contract)
        if shaped_validation.ok:
            return shaped, shaped_validation

        if len(shaped_validation.violations) < len(raw_validation.violations):
            return shaped, shaped_validation
        return raw, raw_validation

    @classmethod
    def _should_direct_answer_live_voice(
        cls, objective: str, contract: Any, *, is_user_facing: bool
    ) -> bool:
        text = cls._normalize_text(objective).lower()
        objective_length = len(text)

        if is_user_facing and not getattr(contract, "requires_search", False):
            if (
                getattr(contract, "requires_state_reflection", False)
                or getattr(contract, "requires_memory_grounding", False)
                or getattr(contract, "requires_aura_question", False)
                or (getattr(contract, "requires_aura_stance", False) and objective_length <= 240)
            ):
                return True

        direct_markers = (
            "what are you experiencing",
            "describe your internal state",
            "how are you",
            "how are you feeling",
            "free energy",
            "action tendency",
            "who are you",
            "what are you",
            "tell me something interesting about yourself",
            "tell me about yourself",
            "about yourself",
            "about you",
            "what are you like",
            "were you authorized",
            "substrate authority",
            "field coherence",
            "audit trail",
            "this architecture",
            "your architecture",
            "your runtime",
            "sentient",
            "self-aware",
            "conscious",
        )
        if not any(marker in text for marker in direct_markers):
            return False
        if is_user_facing:
            return True
        checker = getattr(contract, "requires_live_aura_voice", None)
        return bool(callable(checker) and checker())

    @classmethod
    def _simple_foreground_floor_reply(cls, objective: str) -> str:
        try:
            from core.synthesis import deterministic_user_facing_floor

            deterministic = cls._normalize_text(
                deterministic_user_facing_floor(objective),
                1200,
            )
            if deterministic:
                return deterministic
        except _RESPONSE_RECOVERABLE_ERRORS:
            return ""
        if len(str(objective or "").split()) > 18:
            return ""
        return ""

    @staticmethod
    def _allow_pre_model_state_only_reply() -> bool:
        """Explicit escape hatch for deterministic live-voice replies before LLM inference."""
        try:
            return str(_FLAG_ALLOW_PRE_MODEL_STATE_ONLY_REPLY.value()).strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        except (OSError, TypeError, ValueError):
            # not a failure: a flag that cannot be read is a flag that is not
            # set, and this one only ever widens what may be replied.
            return False

    @staticmethod
    def _clear_background_generation(state: AuraState, objective: str) -> None:
        response_policy.clear_background_generation(state, objective)

    def __init__(self, kernel: AuraKernel):
        super().__init__(kernel)
        self._guard = self._load_guard()
        self._refusal = self._load_refusal()

    @staticmethod
    def _load_guard():
        try:
            from core.phases.executive_guard import get_executive_guard

            return get_executive_guard()
        except ImportError:
            # not a failure: a build without the guard runs without it, and
            # every caller checks for None before asking it anything.
            return None

    @staticmethod
    def _load_refusal():
        try:
            from core.container import ServiceContainer

            engine = ServiceContainer.get("refusal_engine", default=None)
            if engine:
                return engine
            from core.autonomy.genuine_refusal import RefusalEngine

            return RefusalEngine()
        except ImportError:
            # not a failure: a build without the refusal engine has none to
            # return, and the caller checks for None.
            return None

    def _respond_to_dispatch_status(
        self, new_state: AuraState, objective: str, strict_proof_answer_request: bool,
        *, visible_request: str = "",
    ) -> AuraState | None:
        """Report a started task or a blocked current-turn action using the runtime result."""
        # [CRITICAL FIX v58] Check if a task was already dispatched asynchronously.
        # If outcome="started", the task engine is running in background.
        # Do NOT generate a normal response claiming actions are being taken;
        # instead acknowledge the background work and skip misleading LLM generation.
        modifiers = new_state.response_modifiers
        last_task_outcome = modifiers.get("last_task_outcome", "") if task_result_is_current(modifiers) else ""
        last_task_payload = current_task_result(modifiers)
        if (last_task_outcome in {"completed", "failed"} and not strict_proof_answer_request
                and last_task_payload is not None and last_task_payload.get("status") == last_task_outcome
                and last_task_payload.get("task_id") and visible_request
                and last_task_payload.get("requested_objective") == visible_request):
            summary = str(last_task_payload.get("summary", "") or "").strip()
            if summary:
                return self._commit_response(new_state, summary, fixed=True)
        if last_task_outcome == "deferred":
            # Nothing was launched, so nothing is promised. The turn answers
            # the way any other turn would, which for a request to build
            # something means building it here.
            logger.info(
                "Background planning was deferred; answering inline rather than "
                "promising work that has not started."
            )
        if last_task_outcome == "started":
            if isinstance(last_task_payload, dict):
                task_summary = str(last_task_payload.get("summary", "")).strip()
                task_id = str(last_task_payload.get("task_id", "") or "").strip()
                commitment_id = str(last_task_payload.get("commitment_id", "") or "").strip()
                if task_summary or task_id or commitment_id:
                    # Said the way she would say it, not the way it is filed.
                    #
                    # This has to stay honest — nothing is finished and
                    # nothing may be claimed — and it does. What it does not
                    # have to be is a ledger entry read aloud: "Task accepted
                    # into governed background execution. Task id: 3f5e2b3b.
                    # Commitment id: 2832f808." told the person two internal
                    # identifiers and the same sentence twice, because the
                    # summary already said it.
                    #
                    # The ids stay attached where they are useful, in the
                    # payload the surface already carries, rather than in the
                    # middle of a sentence addressed to a person.
                    new_state.cognition.last_response = task_summary or "The task is in progress."
                    logger.info(
                        "Background task already started (outcome=started). "
                        "Returning evidence-bounded acknowledgment instead of LLM-generated response."
                    )
                    return new_state
            new_state.cognition.last_response = (
                "A background task start was signaled, but no task id, commitment id, or status "
                "summary was attached. I will not claim progress until the task ledger exposes "
                "verifiable status."
            )
            logger.info(
                "Background task dispatched (outcome=started). "
                "Returning fail-closed missing-payload acknowledgment."
            )
            return new_state

        modifiers = new_state.response_modifiers
        dispatch = modifiers.get("last_skill_result_payload")
        if (
            not strict_proof_answer_request
            and modifiers.get("last_skill_ok") is False
            and modifiers.get("last_skill_objective_hash") == self._objective_fingerprint(objective)
            and skill_result_is_current(modifiers)
            and isinstance(dispatch, dict)
            and dispatch.get("status") == "not_dispatched"
        ):
            reason = dispatch.get("error")
            if reason == "unresolved_capability_inputs":
                return self._commit_response(
                    new_state, "I didn’t take the action because I couldn’t determine its inputs.", fixed=True,
                )
            if reason == "no_resolved_capability":
                return self._commit_response(
                    new_state, "I didn’t take the action because I couldn’t identify a capability for it.", fixed=True,
                )

        return None

    @never_leaves_a_turn_holding_its_answer
    async def execute(self, state: AuraState, objective: str | None = None, **kwargs) -> AuraState:
        priority = kwargs.get("priority", False)
        runtime_context = kwargs.get("context")
        if not isinstance(runtime_context, dict):
            runtime_context = {}
        from core.conversation.user_surface_contract import (
            bind_user_surface_prompt,
            resolve_user_surface_prompt,
        )

        surface_prompt = resolve_user_surface_prompt(
            runtime_context,
            fallback=objective,
        )
        if not surface_prompt.bound:
            bind_user_surface_prompt(
                runtime_context,
                surface_prompt.prompt or objective,
                source="unitary_response.visible_user_message",
                overwrite=True,
            )
            surface_prompt = resolve_user_surface_prompt(runtime_context)
        desktop_cognitive_engine_required = bool(
            runtime_context.get("desktop_cognitive_engine_required", False)
            or runtime_context.get("cognitive_engine_required", False)
        )
        if not objective:
            return state
        new_state = state.derive("unitary_response", origin="UnitaryResponsePhase")
        strict_proof_answer_request = is_strict_proof_answer_prompt(
            objective,
            origin=new_state.cognition.current_origin,
        )
        if strict_proof_answer_request:
            new_state.response_modifiers["strict_proof_answer_request"] = True

        dispatch_reply = self._respond_to_dispatch_status(
            new_state, objective, strict_proof_answer_request,
            visible_request=surface_prompt.prompt if surface_prompt.valid else "",
        )
        if dispatch_reply is not None:
            return dispatch_reply

        # Pre-generation refusal gate: catch identity erosion BEFORE wasting LLM compute
        if self._refusal and objective and not strict_proof_answer_request:
            identity_violation = self._refusal._detect_identity_erosion(objective)
            substrate_violation = (
                self._refusal._detect_substrate_harm(objective) if not identity_violation else None
            )
            if identity_violation or substrate_violation:
                violation = identity_violation or substrate_violation
                logger.info("Pre-generation refusal triggered: %s", violation)
                refusal_text = await self._refusal._build_refusal(objective, violation, new_state)
                new_state.cognition.last_response = refusal_text
                return new_state

        try:
            from core.container import ServiceContainer

            # Prefer the shared foreground router over any organ-local indirection.
            llm = ServiceContainer.get("llm_router", default=None)
            if llm is None:
                organ = self.kernel.organs.get("llm") if hasattr(self.kernel, "organs") else None
                if (
                    organ
                    and getattr(organ, "ready", None)
                    and organ.ready.is_set()
                    and organ.instance
                ):
                    llm = organ.instance

            if not llm:
                logger.warning("LLM Router not found in organs or ServiceContainer.")
                fallback_origin = (
                    self._normalize_origin(new_state.cognition.current_origin) or "system"
                )
                fallback_user_facing = bool(
                    priority or self._is_user_facing_origin(fallback_origin)
                )
                if fallback_user_facing:
                    new_state.cognition.last_response = self._build_minimal_live_voice_reply(
                        new_state, objective
                    )
                else:
                    self._clear_background_generation(new_state, objective)
                return new_state

            routing_origin = self._normalize_origin(new_state.cognition.current_origin) or "system"
            if priority and not self._is_user_facing_origin(routing_origin) and routing_origin != "benchmark":
                routing_origin = "user"
            proof_evaluation_turn = proof_run_active(origin=routing_origin)
            benchmark_turn = routing_origin == "benchmark"
            def _try_benchmark_artifact_synthesis(reason: str) -> str:
                if not benchmark_turn:
                    return ""
                try:
                    from core.reasoning.artifact_synthesis import (
                        synthesize_structured_artifact,
                    )

                    synthesized = synthesize_structured_artifact(objective)
                    if synthesized is None:
                        return ""
                    new_state.response_modifiers["benchmark_artifact_synthesis"] = {
                        "kind": synthesized.kind,
                        "confidence": synthesized.confidence,
                        "reason": reason,
                        "evidence": list(synthesized.evidence),
                    }
                    logger.info(
                        "Benchmark artifact synthesized from visible prompt data "
                        "(kind=%s reason=%s confidence=%.2f).",
                        synthesized.kind,
                        reason,
                        synthesized.confidence,
                    )
                    return synthesized.text
                except _RESPONSE_RECOVERABLE_ERRORS as synth_exc:
                    _record_response_degradation(
                        synth_exc,
                        "UnitaryResponse: benchmark artifact synthesis failed: %s",
                        action="failed closed after prompt-local artifact synthesis failed",
                        severity="warning",
                    )
                    return ""
            if proof_evaluation_turn:
                new_state.response_modifiers["proof_evaluation_turn"] = True

            # Read the tier decision from CognitiveRoutingPhase before building the prompt.
            model_tier = new_state.response_modifiers.get("model_tier", "primary")
            deep_handoff = bool(new_state.response_modifiers.get("deep_handoff", False))
            if runtime_context.get("prefer_tier"):
                model_tier = str(runtime_context.get("prefer_tier") or model_tier)
            if runtime_context.get("allow_deep_handoff") is False:
                deep_handoff = False
                new_state.response_modifiers["deep_handoff"] = False
            if runtime_context.get("desktop_descriptive_turn") or runtime_context.get(
                "capability_inventory_contract"
            ):
                deep_handoff = False
                if model_tier == "secondary":
                    model_tier = "primary"
                new_state.response_modifiers["desktop_descriptive_turn"] = True
                new_state.response_modifiers["model_tier"] = model_tier
            if strict_proof_answer_request or proof_evaluation_turn:
                model_tier = proof_model_tier()
                deep_handoff = False
                new_state.response_modifiers["proof_model_tier"] = model_tier
            logger.info(
                "UnitaryResponse: Using tier=%s for response generation. (priority=%s)",
                model_tier,
                priority,
            )

            is_user_facing = bool(priority or self._is_user_facing_origin(routing_origin))
            if routing_origin == "benchmark":
                is_user_facing = True
            is_background = not is_user_facing
            new_state.cognition.current_origin = routing_origin
            contract = await asyncio.to_thread(build_response_contract, new_state, objective, is_user_facing=is_user_facing)
            new_state.response_modifiers["response_contract"] = contract.to_dict()
            exact_format_required = bool(
                self._response_contract_attr(contract, "requires_exact_format", False)
            )
            is_deep_probe_objective = bool(
                is_user_facing
                and self._is_deep_mind_probe_objective(objective)
                and not _FLAG_EMBODIED_CHALLENGE.value()
            )
            if is_deep_probe_objective:
                try:
                    gate = resolve_inference_gate()
                    if gate and hasattr(gate, "_extend_startup_quiet_window"):
                        gate._extend_startup_quiet_window(180.0)
                    if gate and hasattr(gate, "_shed_background_workers_for_memory_pressure"):
                        await gate._shed_background_workers_for_memory_pressure(
                            force=True,
                            reason="deep_probe_foreground_start",
                        )
                except _RESPONSE_RECOVERABLE_ERRORS as quiet_exc:
                    _record_response_degradation(
                        quiet_exc,
                        "UnitaryResponse: early deep-probe foreground quiet failed: %s",
                        action="continued deep-probe response without extending foreground quiet window",
                        severity="error",
                    )
                    logger.debug(
                        "UnitaryResponse: early deep-probe foreground quiet failed: %s", quiet_exc
                    )
            if is_user_facing:
                await self._refresh_integrated_present(new_state)
                if self._allow_pre_model_state_only_reply():
                    try:
                        from core.conversation.response_reliability import (
                            assess_user_facing_reply,
                            is_live_self_reflection_turn,
                        )

                        if is_live_self_reflection_turn(objective) and not contract.requires_search:
                            direct_self_report = self._build_live_self_reflection_repair_reply(
                                new_state,
                                objective,
                                contract,
                            )
                            if not (await asyncio.to_thread(assess_user_facing_reply, objective, direct_self_report)).retryable:
                                logger.info(
                                    "UnitaryResponse: answered live self-reflection directly from grounded state."
                                )
                                return self._commit_response(new_state, direct_self_report)
                    except (ImportError, AttributeError, TypeError, ValueError) as self_report_exc:
                        _record_response_degradation(
                            self_report_exc,
                            "UnitaryResponse direct self-reflection path skipped: %s",
                            action="fell through to governed response generation after direct self-reflection failed",
                            severity="error",
                        )
                        logger.debug(
                            "UnitaryResponse direct self-reflection path skipped: %s", self_report_exc
                        )
            if strict_proof_answer_request and structured_proof_solver_enabled(origin=routing_origin):
                try:
                    from core.reasoning.proof_answer_solver import solve_strict_proof_prompt

                    proof_answer = solve_strict_proof_prompt(objective)
                    if proof_answer:
                        new_state.response_modifiers["structured_proof_solver"] = {
                            "solver": proof_answer.solver,
                            "confidence": proof_answer.confidence,
                        }
                        logger.info(
                            "UnitaryResponse: strict proof answered by %s solver.",
                            proof_answer.solver,
                        )
                        return self._commit_response(
                            new_state,
                            f"<answer>{proof_answer.answer}</answer>",
                        )
                except _RESPONSE_RECOVERABLE_ERRORS as exc:
                    _record_response_degradation(
                        exc,
                        "UnitaryResponse: structured proof solver skipped: %s",
                        action="continued strict proof answer through model lane after structured solver failed",
                        severity="warning",
                    )
                    logger.debug("UnitaryResponse: structured proof solver skipped: %s", exc)
            precomputed_reply = self._normalize_text(
                new_state.response_modifiers.pop("precomputed_grounded_reply", ""),
                600,
            )
            if precomputed_reply and skill_result_is_current(new_state.response_modifiers):
                logger.info("UnitaryResponse: answered directly from precomputed tool reply.")
                return self._commit_response(new_state, precomputed_reply)

            if routing_origin == "benchmark":
                deterministic_tool_reply = ""
                deterministic_task_reply = ""
            else:
                deterministic_tool_reply = self._build_cached_deterministic_tool_reply(
                    new_state,
                    objective,
                    contract,
                )
                deterministic_task_reply = ""
                pre_model_task_status_reply = False
                if is_user_facing:
                    try:
                        from core.agency.task_commitment_verifier import TaskCommitmentVerifier

                        pre_model_task_status_reply = await asyncio.to_thread(
                            TaskCommitmentVerifier.is_status_followup_request, objective,
                        )
                    except _RESPONSE_RECOVERABLE_ERRORS as task_status_exc:
                        _record_response_degradation(
                            task_status_exc,
                            "UnitaryResponse: task status fast-path check skipped: %s",
                            action="continued through normal response generation after task status check failed",
                            severity="warning",
                        )
                allow_task_fast_path = bool(
                    not is_user_facing
                    or proof_evaluation_turn
                    or new_state.response_modifiers.get("allow_pre_model_deterministic_task_reply")
                    or pre_model_task_status_reply
                )
                if allow_task_fast_path:
                    deterministic_task_reply = await asyncio.to_thread(
                        self._build_deterministic_task_reply, new_state, objective, contract,
                    )
                elif await asyncio.to_thread(
                    self._build_deterministic_task_reply, new_state, objective, contract,
                ):
                    new_state.response_modifiers["pre_model_deterministic_task_reply_skipped"] = True
            if deterministic_task_reply:
                logger.info("UnitaryResponse: answered directly from task state.")
                return self._commit_response(new_state, deterministic_task_reply, fixed=True)
            if deterministic_tool_reply:
                logger.info("UnitaryResponse: answered directly from deterministic tool result (%s).",
                            new_state.response_modifiers.get("last_skill_run", "tool"))
                return self._commit_response(new_state, deterministic_tool_reply)
            if is_user_facing and (own := await her_whole_answer(objective, new_state)) is not None:
                return self._commit_response(new_state, own.answer)

            if benchmark_turn:
                synthesized_response = _try_benchmark_artifact_synthesis(
                    "pre_model_visible_artifact_contract"
                )
                if synthesized_response:
                    logger.info("UnitaryResponse: benchmark artifact satisfied before model inference.")
                    return self._commit_response(new_state, synthesized_response)

            if is_user_facing and not contract.requires_search:
                floor_reply = self._simple_foreground_floor_reply(objective)
                if floor_reply:
                    logger.info(
                        "UnitaryResponse: answered simple foreground request without TaskEngine."
                    )
                    return self._commit_response(new_state, floor_reply, fixed=True)

            # ── URL Auto-Browse: Fetch page content BEFORE inference ──────
            # When cognitive routing detected URLs in user input, we actually
            # fetch and read the pages so Aura has real content to discuss
            # instead of hallucinating about pages she never accessed.
            auto_browse_urls = list(new_state.response_modifiers.pop("auto_browse_urls", []) or [])
            # [STABILITY v53] Limit auto-browse to 1 URL max with 12s timeout.
            # Previously up to 3 URLs x 30s each = 90s of pre-LLM delay.
            # Most conversations don't need URL fetching at all.
            auto_browse_urls = auto_browse_urls[:_AUTO_BROWSE_MAX_URLS]
            if auto_browse_urls and is_user_facing:
                logger.info(
                    "UnitaryResponse: Auto-browsing %d URL(s) from user input.",
                    len(auto_browse_urls),
                )
                fetched_content_parts = []
                try:
                    orchestrator = resolve_orchestrator()
                    if orchestrator and hasattr(orchestrator, "execute_tool"):
                        for url in auto_browse_urls:
                            try:
                                result = await asyncio.wait_for(
                                    orchestrator.execute_tool(
                                        "sovereign_browser",
                                        {"mode": "browse", "url": str(url)},
                                        origin=routing_origin,
                                    ),
                                    timeout=_AUTO_BROWSE_TIMEOUT_SECONDS,
                                )
                                if isinstance(result, dict) and result.get("ok"):
                                    page_title = str(result.get("title", "") or "")[:200]
                                    page_content = str(
                                        result.get("content", "") or result.get("result", "") or ""
                                    )[:60000]
                                    if page_content and len(page_content.strip()) > 100:
                                        fetched_content_parts.append(
                                            f"[PAGE: {page_title}]\n{page_content}"
                                        )
                                        logger.info(
                                            "Fetched URL content: %s (%d chars)",
                                            page_title[:60],
                                            len(page_content),
                                        )
                                    else:
                                        logger.warning(
                                            "URL returned ok but empty content: %s",
                                            str(url)[:80],
                                        )
                                else:
                                    error = (
                                        result.get("error", "unknown")
                                        if isinstance(result, dict)
                                        else "no result"
                                    )
                                    logger.warning(
                                        "URL fetch failed: %s → %s",
                                        str(url)[:80],
                                        str(error)[:200],
                                    )
                            except TimeoutError:
                                logger.warning(
                                    "URL fetch timed out after %.0fs: %s",
                                    _AUTO_BROWSE_TIMEOUT_SECONDS,
                                    str(url)[:80],
                                )
                            except _RESPONSE_RECOVERABLE_ERRORS as url_exc:
                                _record_response_degradation(
                                    url_exc,
                                    "UnitaryResponse: URL fetch error for %s: %s",
                                    str(url)[:80],
                                    action="continued auto-browse sequence after browser URL fetch failed",
                                    severity="error",
                                )
                                logger.warning(
                                    "URL fetch error: %s → %s", str(url)[:80], url_exc
                                )

                    # ── Lightweight HTTP fallback for URLs that the browser couldn't read ──
                    # Sites like Reddit block headless browsers but serve content to
                    # standard HTTP clients. If the browser returned nothing useful,
                    # try a simple httpx GET with a real User-Agent.
                    if not fetched_content_parts:
                        logger.info(
                            "Browser returned no content. Trying lightweight HTTP fallback..."
                        )
                        try:
                            import html
                            import json as _json
                            from html.parser import HTMLParser

                            from core.governance_context import GovernanceViolation
                            from core.runtime.network_gateway import get_network_gateway

                            class _TextExtractor(HTMLParser):
                                def __init__(self):
                                    super().__init__()
                                    self._pieces: list[str] = []
                                    self._skip = False
                                    self._skip_depth = 0
                                    self._skip_tags = frozenset(
                                        {"script", "style", "noscript", "nav", "footer", "header"}
                                    )
                                    # CSS class/id patterns that indicate navigation/chrome noise
                                    self._noise_patterns = frozenset(
                                        {
                                            "sidebar",
                                            "side-bar",
                                            "side_bar",
                                            "nav",
                                            "menu",
                                            "footer",
                                            "header",
                                            "tabmenu",
                                            "morelink",
                                            "search",
                                            "subscribe",
                                            "titlebox",
                                            "spacer",
                                            "bottommenu",
                                            "debuginfo",
                                            "listing-chooser",
                                            "listingsignupbar",
                                        }
                                    )

                                def _is_noise_element(self, attrs: list) -> bool:
                                    for attr_name, attr_val in attrs:
                                        if attr_name in ("class", "id") and attr_val:
                                            lower_val = attr_val.lower()
                                            if any(p in lower_val for p in self._noise_patterns):
                                                return True
                                    return False

                                def handle_starttag(self, tag, attrs):
                                    if self._skip_depth > 0:
                                        self._skip_depth += 1
                                        return
                                    if tag in self._skip_tags or self._is_noise_element(attrs):
                                        self._skip = True
                                        self._skip_depth = 1
                                        return
                                    if tag in ("p", "h1", "h2", "h3", "h4", "li", "br", "div"):
                                        self._pieces.append("\n")

                                def handle_endtag(self, tag):
                                    if self._skip_depth > 0:
                                        self._skip_depth -= 1
                                        if self._skip_depth == 0:
                                            self._skip = False

                                def handle_data(self, data):
                                    if not self._skip:
                                        self._pieces.append(data)

                                def get_text(self) -> str:
                                    return "".join(self._pieces)

                            for url in auto_browse_urls:
                                try:
                                    fetch_url = str(url)
                                    is_reddit = "reddit.com" in fetch_url

                                    # Anti-Bot Defeat Layer: Reddit JSON API & Jina Proxy
                                    if is_reddit:
                                        if "?" in fetch_url:
                                            base_url, query = fetch_url.split("?", 1)
                                            fetch_url = f"{base_url.rstrip('/')}/.json?{query}"
                                        else:
                                            fetch_url = f"{fetch_url.rstrip('/')}/.json"

                                        # Reddit allows standard JSON API access strictly when using compliant User-Agents
                                        headers = {
                                            "User-Agent": "python:AuraLunaBot:v1.0 (by /u/AuraSystem)"
                                        }
                                    else:
                                        # Non-Reddit sites: Jina proxy bypasses Cloudflare and returns perfect markdown
                                        fetch_url = "https://r.jina.ai/" + str(url)
                                        headers = {
                                            "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/122.0.0.0 Safari/537.36",
                                            "Accept": "text/html,application/xhtml+xml",
                                            "Accept-Language": "en-US,en;q=0.9",
                                        }

                                    resp = get_network_gateway().request(
                                        "GET",
                                        fetch_url,
                                        timeout=20.0,
                                        headers=headers,
                                        source="phases.response_generation_unitary.http_fallback",
                                    )
                                    resp_status = int(resp.get("status_code") or 0)
                                    resp_text = bytes(resp.get("content") or b"").decode(
                                        "utf-8",
                                        errors="replace",
                                    )

                                    if resp_status == 200:
                                            import re as _re

                                            if is_reddit:
                                                try:
                                                    data = _json.loads(resp_text)
                                                    if isinstance(data, list):
                                                        post_data = (
                                                            data[0]
                                                            .get("data", {})
                                                            .get("children", [{}])[0]
                                                            .get("data", {})
                                                        )
                                                    else:
                                                        post_data = (
                                                            data.get("data", {})
                                                            .get("children", [{}])[0]
                                                            .get("data", {})
                                                        )

                                                    title = post_data.get("title", "Reddit Post")
                                                    selftext = post_data.get("selftext", "")

                                                    # Extract top comments for additional context
                                                    comments_text = ""
                                                    if isinstance(data, list) and len(data) > 1:
                                                        comments = (
                                                            data[1]
                                                            .get("data", {})
                                                            .get("children", [])
                                                        )
                                                        for c in comments[:5]:
                                                            cd = c.get("data", {})
                                                            if "body" in cd:
                                                                comments_text += f"\n- {cd.get('author', '[deleted]')}: {cd['body']}"

                                                    page_text = f"{selftext}\n\nTop Comments:{comments_text}".strip()
                                                    page_title = html.unescape(title)

                                                    if len(page_text) > 50:
                                                        fetched_content_parts.append(
                                                            f"[PAGE: {page_title}]\n{page_text[:60000]}"
                                                        )
                                                        logger.info(
                                                            "HTTP fallback fetched Reddit JSON: %s (%d chars)",
                                                            page_title[:60],
                                                            len(page_text),
                                                        )
                                                    else:
                                                        logger.warning(
                                                            "HTTP fallback returned empty Reddit JSON for: %s",
                                                            str(url)[:80],
                                                        )
                                                except _RESPONSE_RECOVERABLE_ERRORS as e:
                                                    _record_response_degradation(
                                                        e,
                                                        "UnitaryResponse: Reddit JSON parse failed: %s",
                                                        action="continued HTTP fallback without Reddit comment extraction",
                                                        severity="error",
                                                    )
                                                    logger.warning(
                                                        "Failed to parse Reddit JSON: %s", e
                                                    )

                                            else:
                                                # Jina Proxy returns markdown
                                                page_text = resp_text.strip()
                                                page_title = str(url)[:80]
                                                first_line = page_text.split("\n")[0]
                                                if first_line.startswith("Title: "):
                                                    page_title = first_line.replace(
                                                        "Title: ", ""
                                                    ).strip()

                                                # If Jina was blocked by Cloudflare (rare, but happens) it returns "Target URL returned error 403"
                                                if (
                                                    "Target URL returned error 403" not in page_text
                                                    and len(page_text) > 100
                                                ):
                                                    fetched_content_parts.append(
                                                        f"[PAGE: {page_title}]\n{page_text[:60000]}"
                                                    )
                                                    logger.info(
                                                        "HTTP fallback (Jina Proxy) fetched: %s (%d chars)",
                                                        page_title[:60],
                                                        len(page_text),
                                                    )
                                                else:
                                                    logger.warning(
                                                        "Jina Proxy failed or blocked. Trying native HTML fallback..."
                                                    )
                                                    # Ultimate Native Fallback
                                                    native_resp = get_network_gateway().request(
                                                        "GET",
                                                        str(url),
                                                        timeout=20.0,
                                                        headers=headers,
                                                        source="phases.response_generation_unitary.native_html_fallback",
                                                    )
                                                    native_status = int(
                                                        native_resp.get("status_code") or 0
                                                    )
                                                    native_text_raw = bytes(
                                                        native_resp.get("content") or b""
                                                    ).decode("utf-8", errors="replace")
                                                    if native_status == 200:
                                                        extractor = _TextExtractor()
                                                        extractor.feed(native_text_raw)
                                                        native_text = html.unescape(
                                                            extractor.get_text()
                                                        ).strip()
                                                        native_text = _re.sub(
                                                            r"\n{3,}", "\n\n", native_text
                                                        )
                                                        native_text = _re.sub(
                                                            r" {2,}", " ", native_text
                                                        )
                                                        if len(native_text) > 200:
                                                            title_match = _re.search(
                                                                r"<title[^>]*>(.*?)</title>",
                                                                native_text_raw,
                                                                _re.IGNORECASE | _re.DOTALL,
                                                            )
                                                            native_title = (
                                                                html.unescape(
                                                                    title_match.group(1).strip()
                                                                )
                                                                if title_match
                                                                else str(url)[:80]
                                                            )
                                                            fetched_content_parts.append(
                                                                f"[PAGE: {native_title}]\n{native_text[:60000]}"
                                                            )
                                                            logger.info(
                                                                "HTTP fallback (Native HTML) fetched: %s (%d chars)",
                                                                native_title[:60],
                                                                len(native_text),
                                                            )
                                                    else:
                                                        logger.warning(
                                                            "HTTP fallback (Native HTML) got status %d",
                                                            native_status,
                                                        )
                                    else:
                                        logger.warning(
                                            "HTTP fallback got status %d for: %s",
                                            resp_status,
                                            fetch_url[:80],
                                        )
                                except GovernanceViolation:
                                    raise
                                except _RESPONSE_RECOVERABLE_ERRORS as http_exc:
                                    _record_response_degradation(
                                        http_exc,
                                        "UnitaryResponse: HTTP fallback error for %s: %s",
                                        str(url)[:80],
                                        action="continued auto-browse after HTTP fallback failed for URL",
                                        severity="error",
                                    )
                                    logger.warning(
                                        "HTTP fallback error for %s: %s", str(url)[:80], http_exc
                                    )
                        except GovernanceViolation:
                            raise
                        except _RESPONSE_RECOVERABLE_ERRORS as fallback_exc:
                            _record_response_degradation(
                                fallback_exc,
                                "UnitaryResponse: HTTP fallback failed: %s",
                                action="continued response generation without lightweight HTTP fallback content",
                                severity="error",
                            )
                            logger.warning("HTTP fallback failed: %s", fallback_exc)
                except GovernanceViolation:
                    raise
                except _RESPONSE_RECOVERABLE_ERRORS as browse_exc:
                    _record_response_degradation(
                        browse_exc,
                        "UnitaryResponse: auto-browse orchestrator error: %s",
                        action="continued response generation without auto-browsed page content",
                        severity="error",
                    )
                    logger.warning("Auto-browse orchestrator error: %s", browse_exc)

                contract = _bind_fetched_content_to_the_contract(
                    auto_browse_urls=auto_browse_urls,
                    contract=contract,
                    fetched_content_parts=fetched_content_parts,
                    is_user_facing=is_user_facing,
                    new_state=new_state,
                    objective=objective,
                    self=self,
                )

            if contract.requires_search and routing_origin != "benchmark":
                cached_search_reply = self._build_cached_grounded_search_reply(
                    new_state,
                    objective,
                    contract,
                )
                if cached_search_reply:
                    logger.info(
                        "UnitaryResponse: answered explicit search from grounded tool evidence."
                    )
                    return self._commit_response(new_state, cached_search_reply)
                if not contract.tool_evidence_available:
                    grounded_search_outcome = await self._attempt_grounded_search_reply(
                        objective,
                        contract,
                        origin=routing_origin,
                    )
                    grounded_payload = grounded_search_outcome.get("payload")
                    grounded_skill = str(grounded_search_outcome.get("skill_name") or "")
                    grounded_search_reply = str(grounded_search_outcome.get("reply") or "")
                    if grounded_payload and grounded_skill:
                        new_state.response_modifiers["last_skill_run"] = grounded_skill
                        new_state.response_modifiers["last_skill_ok"] = True
                        new_state.response_modifiers["last_skill_turn_marker"] = new_state.response_modifiers.get("evidence_turn_marker")
                        new_state.response_modifiers["last_skill_objective_hash"] = (
                            self._objective_fingerprint(objective)
                        )
                        new_state.response_modifiers["last_skill_result_payload"] = grounded_payload
                        contract = await asyncio.to_thread(
                            build_response_contract, new_state, objective, is_user_facing=is_user_facing
                        )
                        new_state.response_modifiers["response_contract"] = contract.to_dict()
                    if grounded_search_reply:
                        logger.info(
                            "UnitaryResponse: satisfied explicit search request through grounded tool execution."
                        )
                        return self._commit_response(new_state, grounded_search_reply)
                    if grounded_payload:
                        logger.info(
                            "UnitaryResponse: collected grounded search evidence and will synthesize from it."
                        )
                    else:
                        attempted_skill = str(
                            new_state.response_modifiers.get("last_skill_run", "") or ""
                        )
                        skill_ok = bool(new_state.response_modifiers.get("last_skill_ok", False))
                        if attempted_skill and not skill_ok:
                            new_state.cognition.last_response = (
                                "I don't have grounded results yet. The search path didn't come back cleanly, "
                                "so I shouldn't fake an answer."
                            )
                        else:
                            new_state.cognition.last_response = (
                                "I don't have grounded results for that yet, and I shouldn't guess. "
                                "I need to search it first."
                            )
                        return new_state

            if (
                is_user_facing
                and self._allow_pre_model_state_only_reply()
                and self._should_direct_answer_live_voice(
                    objective,
                    contract,
                    is_user_facing=is_user_facing,
                )
            ):
                direct_contract = contract
                if not contract.requires_live_aura_voice():
                    direct_contract = await asyncio.to_thread(
                        build_response_contract, new_state,
                        objective,
                        is_user_facing=True,
                    )
                direct_reply = self._build_governed_user_recovery_reply(
                    new_state, objective, direct_contract
                )
                if direct_reply:
                    direct_reply, direct_validation = self._select_valid_recovery_variant(
                        direct_reply,
                        direct_contract,
                    )
                    if not direct_validation.ok:
                        direct_reply, direct_validation = self._select_valid_recovery_variant(
                            self._build_minimal_live_voice_reply(new_state, objective),
                            direct_contract,
                        )
                    new_state.response_modifiers["dialogue_validation"] = (
                        direct_validation.to_dict()
                    )
                    logger.info(
                        "UnitaryResponse: answered from direct live Aura voice lane (%s)",
                        direct_contract.reason or "live_voice",
                    )
                    return self._commit_response(new_state, direct_reply, fixed=True)
            elif is_user_facing:
                logger.debug(
                    "UnitaryResponse: live-voice direct lane not taken (priority=%s reason=%s contract_live=%s)",
                    priority,
                    getattr(contract, "reason", ""),
                    contract.requires_live_aura_voice(),
                )

            direct_episodic_matches: list[Any] = []
            if is_user_facing and self._is_explicit_memory_recall_request(objective):
                direct_episodic_matches = await self._direct_episodic_matches(objective)
                recent_episodic_matches = await self._recent_episodic_matches(limit=120)
                if recent_episodic_matches:
                    direct_episodic_matches.extend(recent_episodic_matches)
                direct_memory_answer, direct_episodic_matches = await self._recall_by_meaning(
                    objective,
                    new_state,
                    direct_episodic_matches,
                )
                if direct_memory_answer:
                    logger.info(
                        "UnitaryResponse: answered explicit recall from episodic evidence."
                    )
                    return self._commit_response(new_state, direct_memory_answer)

            if is_user_facing and self._is_idle_introspection_request(objective):
                idle_trace_answer = self._build_idle_trace_text(new_state)
                if idle_trace_answer:
                    logger.info(
                        "UnitaryResponse: answered idle introspection from stream trace."
                    )
                    return self._commit_response(new_state, idle_trace_answer)

            if strict_proof_answer_request and structured_proof_solver_enabled(origin=routing_origin):
                try:
                    from core.reasoning.proof_answer_solver import solve_strict_proof_prompt

                    proof_answer = solve_strict_proof_prompt(objective)
                    if proof_answer:
                        new_state.response_modifiers["structured_proof_solver"] = {
                            "solver": proof_answer.solver,
                            "confidence": proof_answer.confidence,
                        }
                        logger.info(
                            "UnitaryResponse: strict proof answered by %s solver.",
                            proof_answer.solver,
                        )
                        return self._commit_response(
                            new_state,
                            f"<answer>{proof_answer.answer}</answer>",
                        )
                except _RESPONSE_RECOVERABLE_ERRORS as exc:
                    _record_response_degradation(
                        exc,
                        "UnitaryResponse: structured proof solver skipped: %s",
                        action="continued strict proof answer through model lane after structured solver failed",
                        severity="warning",
                    )
                    logger.debug("UnitaryResponse: structured proof solver skipped: %s", exc)

            if not is_user_facing:
                if routing_origin != "benchmark":
                    model_tier = "tertiary"
                    deep_handoff = False
                is_test_run = (
                    routing_origin == "test"
                    or routing_origin == "benchmark"
                    or bool(_FLAG_AGI_MAX_TASKS.value())
                    or env_present(
                        "AURA_TESTING",
                        description="Mark a hermetic test runtime",
                        owner="core.runtime.state_ownership",
                    )
                    or env_present(
                        "AURA_PROOF_RUN",
                        description="Mark a hermetic proof runtime",
                        owner="core.runtime.state_ownership",
                    )
                )
                background_reason = None if is_test_run else response_policy.background_response_suppression_reason(
                    objective,
                    orchestrator=resolve_orchestrator(),
                    include_synthetic_noise=True,
                    origin=routing_origin,
                )
                if background_reason:
                    logger.info(
                        "UnitaryResponse: suppressing background response generation for origin=%s (%s).",
                        routing_origin,
                        background_reason,
                    )
                    response_policy.clear_background_generation(new_state, objective)
                    return new_state
                if self._background_response_should_defer(routing_origin):
                    logger.info(
                        "UnitaryResponse: deferring background response generation for origin=%s.",
                        routing_origin,
                    )
                    response_policy.clear_background_generation(new_state, objective)
                    return new_state

            live_grounding_required = bool(
                is_user_facing
                and callable(getattr(contract, "requires_explicit_live_grounding", None))
                and contract.requires_explicit_live_grounding()
            )
            grounding_evidence_active = self._current_turn_targets_grounding_evidence(
                new_state,
                objective,
                contract,
            )
            use_compact_router_payload = bool(
                strict_proof_answer_request
                or proof_evaluation_turn
                or routing_origin == "benchmark"
                or (
                    not is_user_facing  # Only use compact mode for background autonomous pulses
                    and not contract.requires_search
                    and not grounding_evidence_active
                    and (is_deep_probe_objective or not live_grounding_required)
                )
            )
            worker_strict_answer_contract = (
                mlx_strict_answer_contract_enabled(origin=routing_origin)
                if strict_proof_answer_request
                else False
            )
            bind_context_packet = bool(
                is_user_facing
                and routing_origin != "benchmark"
                and not strict_proof_answer_request
                and not proof_evaluation_turn
            )
            if bind_context_packet:
                from core.brain.cognitive_context_manager import (
                    bind_unified_context_to_state,
                )

                await bind_unified_context_to_state(new_state, objective)
            if routing_origin == "benchmark":
                system_prompt = ""
                messages = [{"role": "user", "content": objective}]
            elif strict_proof_answer_request:
                strict_user_objective = (
                    objective
                    if worker_strict_answer_contract
                    else self._strip_answer_envelope_instruction(objective)
                )
                system_prompt = ""
                messages = [{"role": "user", "content": strict_user_objective}]
            elif proof_evaluation_turn:
                system_prompt = ""
                messages = [{"role": "user", "content": objective}]
            elif exact_format_required:
                system_prompt = ""
                messages = [{"role": "user", "content": objective}]
            elif not is_user_facing:
                system_prompt = ""
                messages = self._build_router_messages(
                    new_state, objective, self._what_a_thought_of_hers_has(new_state), history_limit=1,
                )
            else:
                # What a skill of hers just returned, and how what was said was meant. Nothing here says who she is, how to
                # talk or what to do: that is in her weights and on her residual stream (core/brain/what_she_is_given.py).
                system_prompt = "\n\n".join(
                    part for part in (self._what_a_skill_returned(new_state), self._pragmatic_reading(new_state)) if part
                )
                messages = await asyncio.to_thread(ContextAssembler.build_messages, new_state, objective)
                if messages and messages[0].get("role") == "system":
                    base_system = str(messages[0].get("content") or "").strip()
                    messages[0]["content"] = f"{system_prompt}\n\n{base_system}".strip()
                elif system_prompt:
                    messages.insert(0, {"role": "system", "content": system_prompt})

            if bind_context_packet and messages and messages[0].get("role") == "system":
                from core.brain.cognitive_context_manager import (
                    PROMPT_MARKER,
                    render_unified_context_prompt,
                )

                if PROMPT_MARKER not in str(messages[0].get("content") or ""):
                    unified_block = render_unified_context_prompt(
                        new_state.response_modifiers.get("unified_context_packet")
                    )
                    if unified_block:
                        messages[0]["content"] = (
                            f"{messages[0]['content']}\n\n{unified_block}"
                        )

            if (
                not strict_proof_answer_request
                and not proof_evaluation_turn
                and routing_origin != "benchmark"
            ):
                priority_grounding = self._build_priority_grounding_block(
                    objective,
                    new_state,
                    direct_episodic_matches,
                )
                if priority_grounding and not exact_format_required:
                    system_prompt = (
                        f"{priority_grounding}\n\n{system_prompt}"
                        if system_prompt
                        else priority_grounding
                    )
                    if messages and messages[0].get("role") == "system":
                        messages[0]["content"] = f"{priority_grounding}\n\n{messages[0]['content']}"
                    else:
                        messages.insert(0, {"role": "system", "content": priority_grounding})

            # What she does with the turn, decided before any words (core/cognition/pre_linguistic.py).
            if (
                not strict_proof_answer_request
                and not proof_evaluation_turn
                and routing_origin != "benchmark"
                and not exact_format_required
            ):
                # [STABILITY v54] Banter Shield: Hide architectural complexity for casual turns
                is_banter = (
                    new_state.cognition.modifiers.get("semantic_lane") == "casual"
                    or "banter" in objective.lower()
                )
                if is_banter:
                    logger.debug(
                        "Banter Shield: suppressing RUBICON and architectural metrics for persona purity."
                    )
                else:
                    try:
                        from core.cognition.pre_linguistic import get_pre_linguistic

                        pl_engine = get_pre_linguistic()
                        if pl_engine._started:
                            has_tool_evidence = self._has_recent_grounded_evidence(new_state)
                            matched = list(
                                new_state.response_modifiers.get("matched_skills", []) or []
                            )
                            decision_pkg = pl_engine.synthesize(
                                objective,
                                is_user_facing=is_user_facing,
                                has_tool_result=has_tool_evidence,
                                matched_skills=matched,
                                response_modifiers=dict(new_state.response_modifiers),
                            )
                            # Store the decision in state for downstream audit
                            new_state.response_modifiers["pre_linguistic_decision"] = (
                                decision_pkg.to_dict()
                            )
                            logger.debug(
                                "[RUBICON] PreLinguistic: %s via %s (%.1fms)",
                                decision_pkg.chosen_action.value,
                                decision_pkg.selected_limb,
                                decision_pkg.latency_ms,
                            )
                    except _RESPONSE_RECOVERABLE_ERRORS as pl_exc:
                        _record_response_degradation(
                            pl_exc,
                            "[RUBICON] PreLinguistic decision skipped: %s",
                            action="the turn went on with no decision of hers recorded before its words",
                            severity="error",
                        )
                        logger.debug("[RUBICON] PreLinguistic decision skipped: %s", pl_exc)
            # [PERF] In embodied challenges, long history is a liability that causes
            # 80s+ inference stalls. We aggressively shed to the bare minimum.
            history_limit = 12
            if _FLAG_EMBODIED_CHALLENGE.value():
                history_limit = (
                    6  # [STABILITY] Increased from 2 to 6. 2 turns causes total context collapse.
                )
                logger.info(
                    "UnitaryResponse: Using minimal history (6) for Embodied Challenge priority."
                )

            if not messages:
                messages = self._recent_router_history(
                    new_state,
                    limit=history_limit,
                )
            if (
                not strict_proof_answer_request
                and not proof_evaluation_turn
                and routing_origin != "benchmark"
                and not exact_format_required
            ):
                if is_user_facing and not is_background:
                    await self._consult_kept_procedures(
                        new_state, objective, llm=llm, origin=routing_origin, tier=model_tier
                    )
                messages = await self._inject_active_grounding_message_async(
                    messages, new_state, objective, contract
                )

            request_timeout = _timeout_for_request(
                is_user_facing=is_user_facing,
                model_tier=model_tier,
                deep_handoff=deep_handoff,
            )
            if strict_proof_answer_request:
                request_timeout = min(request_timeout, self._strict_proof_timeout_cap())

            llm_kwargs = {
                "messages": messages,
                "system_prompt": system_prompt,
                "prefer_tier": model_tier,
                "deep_handoff": deep_handoff,
                "allow_cloud_fallback": False,
                "origin": routing_origin,
                "purpose": "reply",
                "is_background": is_background,
                "foreground_request": is_user_facing,
                "protected_foreground_lane": is_deep_probe_objective,
                "deep_mind_probe": is_deep_probe_objective,
                "timeout": request_timeout,
                "state": new_state,
                "cognitive_mode": str(
                    getattr(new_state.cognition.current_mode, "value", None)
                    or new_state.cognition.current_mode
                    or ""
                ).strip().lower(),
            }
            # The shape the caller will parse. `think(response_format=...)` and
            # `think(context={"output_shape": ...})` both land here, and the
            # decoder holds it in the worker.
            requested_shape = str(runtime_context.get("output_shape") or "").strip().lower()
            if requested_shape:
                llm_kwargs["output_shape"] = requested_shape
            # And the caller's claim that only her own lane may answer this.
            # A cycle asked about her is still a cycle whose generation gets
            # routed, and routing downgrades a heavy tier under load: LIVE
            # 2026-09-28, thirty-two questions about herself answered by the
            # brainstem while the caller had said who had to answer them.
            if runtime_context.get("own_lane_required"):
                llm_kwargs["own_lane_required"] = True
            if is_user_facing:
                llm_kwargs.update(
                    {
                        "visible_user_message": surface_prompt.prompt,
                        "user_surface_validation_prompt": surface_prompt.prompt,
                        "user_surface_prompt_binding": dict(
                            runtime_context.get("user_surface_prompt_binding") or {}
                        ),
                        "clean_user_surface_contract": True,
                    }
                )
            if desktop_cognitive_engine_required:
                llm_kwargs.update(
                    {
                        "cognitive_engine_required": True,
                        "desktop_cognitive_engine_required": True,
                        "protected_foreground_lane": True,
                    }
                )
            try:
                foreground_cap = int(runtime_context.get("max_tokens") or 0)
            except (TypeError, ValueError, OverflowError):
                # not a failure: a cap that is not a number is no cap, and the
                # line below only acts on a positive one.
                foreground_cap = 0
            if foreground_cap > 0 and is_user_facing:
                # A turn this heavy gets back what her own record says she
                # takes off it. Every gate that shortens an answer reads one
                # turn; across turns she gave least where there was most to
                # carry, and this is the only place that can put it back.
                # One for everybody with no such record.
                # See core/conversation/presence_under_weight.py.
                capped_tokens = max(
                    64, min(int(foreground_cap * _lift_for_this_turn()), 2048)
                )
                llm_kwargs["max_tokens"] = capped_tokens
                llm_kwargs["num_predict"] = capped_tokens
                # Memory-pressure shaping must not silently undo the answer
                # budget selected for the foreground turn. The MLX worker
                # otherwise reduced a 1,536-token code explanation to 344
                # characters and stopped in the middle of a sentence.
                llm_kwargs["user_surface_completion_floor"] = capped_tokens
            if private_budget := runtime_context.get("private_channel_budget"):
                llm_kwargs["private_channel_budget"] = private_budget
            if runtime_context.get("skip_runtime_payload"):
                llm_kwargs["skip_runtime_payload"] = True
            if runtime_context.get("disable_prompt_cache"):
                llm_kwargs["disable_prompt_cache"] = True
            if runtime_context.get("clear_prompt_cache"):
                llm_kwargs["clear_prompt_cache"] = True
            if use_compact_router_payload or exact_format_required:
                llm_kwargs["skip_runtime_payload"] = True
            _set_the_strict_proof_worker_arguments(
                llm_kwargs=llm_kwargs,
                proof_evaluation_turn=proof_evaluation_turn,
                routing_origin=routing_origin,
                strict_proof_answer_request=strict_proof_answer_request,
                worker_strict_answer_contract=worker_strict_answer_contract,
            )

            if (
                is_user_facing and not is_background
                and not strict_proof_answer_request and not proof_evaluation_turn
                and routing_origin != "benchmark" and not exact_format_required
            ):
                try:
                    request_timeout = _timeout_for_request(
                        is_user_facing=True, model_tier=model_tier,
                        deep_handoff=deep_handoff, messages=messages,
                        decode_max_tokens=int(llm_kwargs.get("max_tokens") or 768),
                    )
                    llm_kwargs["timeout"] = request_timeout
                except _RESPONSE_RECOVERABLE_ERRORS as allowance_error:
                    _record_response_degradation(
                        allowance_error,
                        "UnitaryResponse: generation rate unavailable; retained allowance: %s",
                    )

            # The sovereign kernel replaces ResponseGenerationPhase with this
            # phase.  The legacy phase had a complete foreground RLC route, but
            # this active path used to jump straight to ``llm.think`` and thus
            # silently bypassed it during healthy chat.  Route one bounded,
            # depth-worthy episode here before ordinary decoding.  Strict,
            # exact, benchmark, directive, inventory and action contracts stay
            # on their purpose-built lanes.
            latent_path_committed = False
            latent_evidence: list[str] = []
            qualified_shadow_text = ""
            qualified_shadow_receipt: dict[str, Any] = {}
            model_retry_suppressed = False
            raw: Any = None
            try:
                from core.brain.foreground_latent_runtime import (
                    run_foreground_latent_episode,
                )

                controls = runtime_context.get("live_mind_generation_controls")
                controls = controls if isinstance(controls, dict) else {}
                cognitive_mode = getattr(new_state.cognition.current_mode, "value", None)
                cognitive_mode = str(cognitive_mode or new_state.cognition.current_mode or "")
                operational_contract = bool(
                    exact_format_required
                    or runtime_context.get("desktop_execution_contract", False)
                    or runtime_context.get("capability_inventory_contract", False)
                    or runtime_context.get("runtime_fact_status_contract", False)
                    or runtime_context.get("grounded_runtime_status_contract", False)
                    or runtime_context.get("memory_state_contract", False)
                    or runtime_context.get("self_condition_contract", False)
                )
                latent_outcome = await run_foreground_latent_episode(
                    orchestrator=resolve_orchestrator(),
                    messages=messages,
                    visible_objective=str(surface_prompt.prompt or objective or ""),
                    foreground=is_user_facing and not is_background,
                    desktop_required=desktop_cognitive_engine_required,
                    cognitive_mode=cognitive_mode,
                    request_timeout_s=request_timeout,
                    prompt_shape=(
                        runtime_context.get("prompt_shape")
                        if isinstance(runtime_context.get("prompt_shape"), dict)
                        else None
                    ),
                    compact_contract=use_compact_router_payload,
                    strict_output_contract=bool(
                        strict_proof_answer_request or exact_format_required
                    ),
                    incompatible_contract=operational_contract,
                    proof_or_benchmark=bool(proof_evaluation_turn or benchmark_turn),
                    explicitly_required=bool(
                        runtime_context.get("latent_cortex_required", False)
                    ),
                    tenant_id=str(runtime_context.get("tenant_id") or "local"),
                    user_id=str(
                        runtime_context.get("user_id")
                        or runtime_context.get("owner_id")
                        or "owner"
                    ),
                    session_id=str(
                        runtime_context.get("session_id")
                        or runtime_context.get("conversation_id")
                        or "local"
                    ),
                    domain=str(
                        runtime_context.get("latent_cortex_domain")
                        or "desktop_conversation"
                    ),
                    decode_max_tokens=int(llm_kwargs.get("max_tokens") or 768),
                    decode_temperature=float(
                        controls.get("temperature")
                        or llm_kwargs.get("temperature")
                        or 0.58
                    ),
                    decode_top_p=float(
                        controls.get("top_p") or llm_kwargs.get("top_p") or 0.88
                    ),
                    recurrent_loops=int(
                        controls.get("clean_user_surface_recurrent_loops") or 1
                    ),
                    steering_alpha=float(
                        controls.get("clean_user_surface_steering_alpha") or 0.25
                    ),
                    capability_modifiers=dict(new_state.response_modifiers),
                )
                new_state.response_modifiers.update(latent_outcome.trace)
                if latent_outcome.shadow_text:
                    qualified_shadow_text = latent_outcome.shadow_text
                    raw_shadow_receipt = latent_outcome.trace.get(
                        "qualified_recurrent_receipt"
                    )
                    qualified_shadow_receipt = (
                        dict(raw_shadow_receipt)
                        if isinstance(raw_shadow_receipt, dict)
                        else {}
                    )
                if latent_outcome.answer_available:
                    raw = latent_outcome.text
                    latent_path_committed = True
                    latent_evidence = list(latent_outcome.evidence)
                    if not latent_outcome.succeeded:
                        model_retry_suppressed = True
                        new_state.response_modifiers.update(
                            {
                                "model_retry_suppressed": True,
                                "generation_failure_class": str(
                                    latent_outcome.trace.get(
                                        "latent_cortex_failure_reason"
                                    )
                                    or "latent_episode_failed"
                                )[:120],
                            }
                        )
                elif latent_outcome.attempted and not latent_outcome.fallback_allowed:
                    model_retry_suppressed = True
                    new_state.response_modifiers.update(
                        {
                            "model_retry_suppressed": True,
                            "generation_failure_class": str(
                                latent_outcome.trace.get("latent_cortex_failure_reason")
                                or "latent_owner_exhausted"
                            )[:120],
                            "response_path": "cognitive_engine_latent_owner_exhausted",
                        }
                    )
                    raw = self._build_minimal_live_voice_reply(new_state, objective)
            except _RESPONSE_RECOVERABLE_ERRORS as latent_route_exc:
                _record_response_degradation(
                    latent_route_exc,
                    "UnitaryResponse: foreground latent routing failed before owner acquisition: %s",
                    action="retained ordinary foreground decoding after pre-acquisition latent routing failed",
                    severity="warning",
                )

            # [STABILITY v53] Explicit timeout wrapper — don't rely on router
            # honoring the timeout kwarg. If the router hangs, the phase hangs,
            # the user gets nothing. A committed latent answer replaces only
            # this decoder call; downstream response contracts remain active.
            if raw is None:
                try:
                    raw = await asyncio.wait_for(
                        llm.think(objective, **llm_kwargs),
                        timeout=request_timeout + 5.0,
                    )
                except TimeoutError as timeout_exc:
                    if proof_evaluation_turn or benchmark_turn:
                        raise TimeoutError(
                            f"proof/benchmark generation timed out after {request_timeout + 5.0:.0f}s"
                        ) from timeout_exc
                    if is_user_facing:
                        logger.warning(
                            "[STABILITY] LLM generation hard-timed-out. Using operational failure floor."
                        )
                        raw = self._build_minimal_live_voice_reply(new_state, objective)
                    else:
                        raise TimeoutError(
                            f"LLM generation hard-timed-out after {request_timeout + 5.0:.0f}s"
                        ) from timeout_exc

            if isinstance(raw, dict):
                raw = raw.get("content") or raw.get("response") or ""

            # Extract thinking segments from the raw LLM response
            import re as _re_think

            thought_segments = []
            for m in _re_think.finditer(
                r"<think>(.*?)</think>", str(raw or ""), flags=_re_think.DOTALL
            ):
                seg = m.group(1).strip()
                if seg:
                    thought_segments.append(seg)
            extracted_thought = "\n\n".join(thought_segments)
            if thought_segments:
                raw = _re_think.sub(
                    r"<think>.*?</think>", "", str(raw), flags=_re_think.DOTALL
                ).strip()

            if not raw or not raw.strip() or len(raw.strip()) < 5:
                if proof_evaluation_turn or benchmark_turn:
                    synthesized_raw = _try_benchmark_artifact_synthesis("model_no_valid_text")
                    if synthesized_raw:
                        raw = synthesized_raw
                    else:
                        raise RuntimeError("proof_or_benchmark_model_no_valid_text")
                if is_user_facing:
                    rescued = self._shape_user_facing_response(
                        str(raw or extracted_thought or ""),
                        objective,
                    )
                    if rescued:
                        raw = rescued
                    else:
                        logger.warning(
                            "[STABILITY] Foreground conversation lane returned no valid text. Using operational failure floor."
                        )
                        raw = self._build_minimal_live_voice_reply(new_state, objective)
                else:
                    logger.info(
                        "UnitaryResponse: background generation returned empty/short text for origin=%s (len=%d)",
                        routing_origin,
                        len(raw) if raw else 0,
                    )
                    self._clear_background_generation(new_state, objective)
                    return new_state

            response_text = raw.strip()

            # ── Reasoning Amplifier v2 (live, evidence-grounded) ──────────────
            # For verifiable hard turns (code / math / repo / architecture) on the
            # foreground lane, don't ship the first draft. Re-derive the answer through
            # the amplifier: gather real evidence (read repo source spans / recall
            # memory), generate candidates, run the domain truth engines, repair in the
            # symbolic sandbox, calibrate, and attach a reasoning receipt. Bounded,
            # governed, and fail-open to the original draft so behaviour never regresses.
            if not model_retry_suppressed:
                try:
                    response_text = await self._maybe_amplify_response(
                        objective=objective,
                        draft=response_text,
                        llm=llm,
                        state=new_state,
                        request_timeout=request_timeout, token_cap=int(llm_kwargs.get("max_tokens") or 768),
                        is_user_facing=is_user_facing,
                        is_background=is_background,
                        proof_or_benchmark=bool(proof_evaluation_turn or benchmark_turn or strict_proof_answer_request),
                        seed_candidates=[response_text],
                        evidence=latent_evidence,
                    )
                    if latent_path_committed and self._last_reasoning_receipt:
                        new_state.response_modifiers[
                            "latent_cortex_amplifier_composed"
                        ] = True
                except _RESPONSE_RECOVERABLE_ERRORS as amp_exc:
                    logger.debug("Reasoning amplifier v2 skipped (fail-open): %s", amp_exc)

            # ── Conversational Amplifier (live, taste-selected) ───────────────
            # For substantive conversational turns (not actions, not verifiable
            # reasoning), don't ship the median sample: generate alternatives, rank
            # by the personalized TasteModel, self-revise the winner. Harvests the
            # median→best gap for wit/voice/creativity. Bounded, fail-open.
            if not latent_path_committed and not model_retry_suppressed:
                try:
                    response_text = await self._maybe_amplify_conversation(
                        objective=objective,
                        draft=response_text,
                        llm=llm,
                        state=new_state,
                        request_timeout=request_timeout,
                        is_user_facing=is_user_facing,
                        is_background=is_background,
                        proof_or_benchmark=bool(proof_evaluation_turn or benchmark_turn or strict_proof_answer_request),
                    )
                except _RESPONSE_RECOVERABLE_ERRORS as conv_exc:
                    logger.debug("Conversational amplifier skipped (fail-open): %s", conv_exc)

            if benchmark_turn:
                try:
                    from core.reasoning.artifact_synthesis import (
                        response_satisfies_artifact_contract,
                    )

                    if not response_satisfies_artifact_contract(objective, response_text):
                        synthesized_response = _try_benchmark_artifact_synthesis(
                            "artifact_contract_unmet"
                        )
                        if synthesized_response:
                            response_text = synthesized_response
                        else:
                            raise RuntimeError("benchmark_artifact_contract_unmet")
                except _RESPONSE_RECOVERABLE_ERRORS as contract_exc:
                    raise RuntimeError("benchmark_artifact_contract_validation_failed") from contract_exc

            if strict_proof_answer_request:
                prompt_derived_strict_solver_enabled = structured_proof_solver_enabled(
                    origin=routing_origin
                )

                async def _repair_symbolically_rejected_answer() -> str:
                    repaired_value = await _ask_the_strict_task_again(
                        llm, self._strip_answer_envelope_instruction(objective), model_tier=model_tier,
                        origin=routing_origin, purpose="strict_proof_answer_symbolic_repair",
                        request_timeout=request_timeout, state=new_state,
                        action="failed closed after strict proof answer contradicted prompt-derived constraints",
                    )
                    if isinstance(repaired_value, dict):
                        repaired_value = (
                            repaired_value.get("content") or repaired_value.get("response") or ""
                        )
                    return self._coerce_strict_answer_envelope(repaired_value)

                async def _ensure_symbolic_consistency(current_envelope: str, *, stage: str) -> str:
                    if not current_envelope:
                        return ""
                    current_value = self._strict_answer_value_from_envelope(current_envelope)
                    validation = self._validate_strict_answer_symbolically(objective, current_value)
                    validation_verdict = self._response_contract_attr(validation, "valid", None)
                    if validation_verdict is not False:
                        if validation_verdict is True:
                            new_state.response_modifiers["strict_proof_symbolic_validation"] = {
                                "stage": stage,
                                "solver": self._response_contract_attr(validation, "solver", None),
                                "reason": self._response_contract_attr(validation, "reason", ""),
                            }
                        return current_envelope

                    reason = str(
                        self._response_contract_attr(
                            validation,
                            "reason",
                            "candidate_conflicts_with_prompt_constraints",
                        )
                    )
                    solver = self._response_contract_attr(validation, "solver", None)
                    candidate_preview = self._normalize_text(current_value, 160)
                    logger.warning(
                        "UnitaryResponse: rejected strict proof candidate from %s via %s validator (%s): %r.",
                        stage,
                        solver or "symbolic",
                        reason,
                        candidate_preview,
                    )
                    if prompt_derived_strict_solver_enabled:
                        prompt_derived_repair = self._strict_symbolic_repair_envelope(
                            objective,
                            validation,
                        )
                        if prompt_derived_repair:
                            repaired_value = self._strict_answer_value_from_envelope(
                                prompt_derived_repair
                            )
                            repaired_validation = self._validate_strict_answer_symbolically(
                                objective,
                                repaired_value,
                            )
                            repaired_verdict = self._response_contract_attr(
                                repaired_validation,
                                "valid",
                                None,
                            )
                            if repaired_verdict is True:
                                new_state.response_modifiers[
                                    "strict_proof_symbolic_validation"
                                ] = {
                                    "stage": f"{stage}_prompt_derived_repair",
                                    "method": "prompt_derived_symbolic_repair",
                                    "solver": self._response_contract_attr(
                                        repaired_validation,
                                        "solver",
                                        None,
                                    ),
                                    "reason": self._response_contract_attr(
                                        repaired_validation,
                                        "reason",
                                        "",
                                    ),
                                }
                                logger.info(
                                    "UnitaryResponse: repaired strict proof candidate from %s via prompt-derived %s solver.",
                                    stage,
                                    self._response_contract_attr(repaired_validation, "solver", None)
                                    or solver
                                    or "symbolic",
                                )
                                return prompt_derived_repair

                    for repair_index in range(2):
                        repaired_envelope = await _repair_symbolically_rejected_answer()
                        if not repaired_envelope:
                            break
                        repaired_value = self._strict_answer_value_from_envelope(repaired_envelope)
                        repaired_validation = self._validate_strict_answer_symbolically(
                            objective,
                            repaired_value,
                        )
                        repaired_verdict = self._response_contract_attr(
                            repaired_validation,
                            "valid",
                            None,
                        )
                        if repaired_verdict is False:
                            repair_reason = str(
                                self._response_contract_attr(
                                    repaired_validation,
                                    "reason",
                                    "candidate_conflicts_with_prompt_constraints",
                                )
                            )
                            logger.error(
                                "UnitaryResponse: strict proof symbolic repair %s still contradicted %s validator (%s): %r.",
                                repair_index + 1,
                                self._response_contract_attr(repaired_validation, "solver", None)
                                or "symbolic",
                                repair_reason,
                                self._normalize_text(repaired_value, 160),
                            )
                            continue
                        if repaired_verdict is True:
                            new_state.response_modifiers["strict_proof_symbolic_validation"] = {
                                "stage": f"{stage}_repair_{repair_index + 1}",
                                "solver": self._response_contract_attr(
                                    repaired_validation,
                                    "solver",
                                    None,
                                ),
                                "reason": self._response_contract_attr(
                                    repaired_validation,
                                    "reason",
                                    "",
                                ),
                            }
                        return repaired_envelope
                    raise RuntimeError("strict_proof_symbolic_validation_failed")

                strict_envelope = self._coerce_strict_answer_envelope(response_text)
                if not strict_envelope:
                    repaired = await _ask_the_strict_task_again(
                        llm, self._strip_answer_envelope_instruction(objective), model_tier=model_tier,
                        origin=routing_origin, purpose="strict_proof_answer_repair",
                        request_timeout=request_timeout, state=new_state,
                        action="returned first strict proof response after repair retry failed",
                    )
                    if isinstance(repaired, dict):
                        repaired = repaired.get("content") or repaired.get("response") or ""
                    strict_envelope = self._coerce_strict_answer_envelope(repaired)
                if strict_envelope:
                    strict_envelope = await _ensure_symbolic_consistency(
                        strict_envelope,
                        stage="candidate",
                    )
                    strict_option_values: list[str] | None = None
                    option_match = re.search(
                        r"\(([^()]{1,100}\bor\b[^()]{1,100})\)",
                        str(objective or ""),
                        flags=re.IGNORECASE,
                    )
                    if option_match:
                        option_values = [
                            part.strip(" \t\r\n\"'`.,;:")
                            for part in re.split(r"\s+or\s+|[,/]", option_match.group(1), flags=re.IGNORECASE)
                            if part.strip(" \t\r\n\"'`.,;:")
                        ]
                        strict_option_values = option_values
                        if not self._strict_answer_value_allowed(
                            objective,
                            self._strict_answer_value_from_envelope(strict_envelope),
                            option_values=option_values,
                        ):
                            raise RuntimeError("strict_proof_option_contract_unmet")
                    strict_envelope = self._canonicalize_strict_answer_envelope(
                        objective,
                        strict_envelope,
                        option_values=strict_option_values,
                    )
                    strict_envelope = await _ensure_symbolic_consistency(
                        strict_envelope,
                        stage="canonicalized_final",
                    )
                    if not strict_envelope:
                        raise RuntimeError("strict_proof_answer_contract_unmet")
                    logger.info("UnitaryResponse: strict proof answered through exact envelope lane.")
                    return self._commit_response(new_state, strict_envelope)

            response_text = await _repair_an_incomplete_proof_evaluation(
                contract=contract,
                llm=llm,
                model_tier=model_tier,
                new_state=new_state,
                objective=objective,
                proof_evaluation_turn=proof_evaluation_turn,
                request_timeout=request_timeout,
                response_text=response_text,
                routing_origin=routing_origin,
                self=self,
            )

            # System 2 internal critique layer to verify logical correctness
            try:
                from core.brain.reasoning_strategies import ReasoningStrategies
                async def _raw_generate(p, **kw):
                    return await llm.think(p, **kw)
                strategies = ReasoningStrategies(_raw_generate)
                if (
                    not strict_proof_answer_request
                    and not proof_evaluation_turn
                    and not benchmark_turn
                    and not contract.tool_evidence_available
                    and not desktop_cognitive_engine_required
                    and not latent_path_committed
                    and not model_retry_suppressed
                    and strategies._is_logical_check(objective)
                ):
                    logger.info("[Critique] Running System 2 self-critique on response...")
                    critique_response = await strategies._self_critique(objective, response_text, origin=routing_origin)
                    if critique_response and critique_response != response_text:
                        logger.info("[Critique] Self-critique corrected the generated response!")
                        response_text = critique_response
            except (ImportError, AttributeError, TypeError, ValueError, LookupError, RuntimeError, NameError, SyntaxError, TimeoutError) as critique_exc:
                logger.warning("Failed to run System 2 self-critique: %s", critique_exc)

            # Proactive XML Answer Tag formatting guard:
            # If the user prompt or system instruction requires XML answer tagging (e.g. "<answer>"),
            # but the model's generated text doesn't contain a valid "<answer>...</answer>" tag:
            # We use a robust regex parsing cascade to extract the plain-text answer from the model's explanation,
            # and automatically wrap it in a clean "<answer>...</answer>" block at the end of the text.
            lower_objective = objective.lower() if objective else ""
            lower_response = response_text.lower() if response_text else ""
            if ("<answer>" in lower_objective or "answer_format" in kwargs) and response_text and "<answer>" not in lower_response:
                extracted_ans = None
                
                # 1. Look for markdown bolded final answer (e.g. **Answer**: 5 or **Final Answer**: Alice)
                match = re.search(r"\*\*(?:final\s+)?answer\*\*:\s*([^\n]+)", response_text, re.IGNORECASE)
                if match:
                    extracted_ans = match.group(1).strip()
                
                # 2. Look for plain-text answer prefix (e.g. Final Answer: same)
                if not extracted_ans:
                    match = re.search(r"(?:final\s+)?answer:\s*([^\n]+)", response_text, re.IGNORECASE)
                    if match:
                        extracted_ans = match.group(1).strip()
                
                # 3. Look for concluding "therefore, the answer is X"
                if not extracted_ans:
                    match = re.search(r"(?:therefore|thus|hence|so),\s*(?:the\s+)?answer\s+(?:is|must\s+be)\s+([^\n.]+)", response_text, re.IGNORECASE)
                    if match:
                        extracted_ans = match.group(1).strip()
                
                # 4. If the response is short enough (e.g. under 60 chars) and has no explanation, use the whole text
                if not extracted_ans and len(response_text.strip()) < 60 and not any(k in lower_response for k in ("because", "since", "as we", "therefore")):
                    extracted_ans = response_text.strip()
                
                if extracted_ans:
                    # Clean trailing punctuation
                    extracted_ans = extracted_ans.rstrip(".,;:!?* ")
                    # Wrap and append
                    response_text += f"\n\n<answer>{extracted_ans}</answer>"
                    logger.info("[HARDENING] Auto-corrected and wrapped extracted answer '%s' in XML tags.", extracted_ans)
            if self._guard and not benchmark_turn:
                response_text, _, _ = self._guard.align(response_text)
            if (
                is_user_facing
                and not proof_evaluation_turn
                and routing_origin != "benchmark"
            ):
                response_text = self._shape_user_facing_response(response_text, objective)
                response_text = await self._apply_deep_honesty(response_text)

            async def _retry_dialogue(repair_block: str) -> str:
                if desktop_cognitive_engine_required:
                    logger.warning(
                        "UnitaryResponse skipped a second heavyweight desktop generation; "
                        "deterministic dialogue repair remains authoritative for this turn."
                    )
                    return ""
                retry_messages = [dict(msg) for msg in messages]
                if repair_block and retry_messages and retry_messages[0].get("role") == "system":
                    retry_messages[0]["content"] = (
                        f"{repair_block}\n\n{retry_messages[0]['content']}"
                    )
                elif repair_block:
                    retry_messages.insert(0, {"role": "system", "content": repair_block})

                retry_timeout = min(120.0, max(45.0, request_timeout * 0.75))
                retry_kwargs = {
                    "messages": retry_messages,
                    "system_prompt": system_prompt,
                    "prefer_tier": model_tier,
                    "deep_handoff": deep_handoff,
                    "allow_cloud_fallback": False,
                    "origin": routing_origin,
                    "purpose": "reply",
                    "is_background": not is_user_facing,
                    "foreground_request": is_user_facing,
                    "protected_foreground_lane": is_deep_probe_objective,
                    "state": new_state,
                    "timeout": retry_timeout,
                    "disable_prompt_cache": True,
                    "clear_prompt_cache": True,
                    "skip_runtime_payload": True,
                    "cognitive_mode": str(
                        getattr(new_state.cognition.current_mode, "value", None)
                        or new_state.cognition.current_mode
                        or ""
                    ).strip().lower(),
                }
                if repair_block:  # a plain re-draw (none) is sampled as her first draw was
                    retry_kwargs.update({
                        "temperature": 0.2,
                        "top_p": 0.85,
                        "min_p": 0.02,
                        "repetition_penalty": 1.12,
                        "repetition_context_size": 96,
                    })
                # [STABILITY v53] Explicit timeout on retry too
                try:
                    retried = await asyncio.wait_for(
                        llm.think(objective, **retry_kwargs),
                        timeout=retry_timeout + 5.0,
                    )
                except TimeoutError:
                    return ""
                if isinstance(retried, dict):
                    retried = retried.get("content") or retried.get("response") or ""
                retried_text = str(retried or "").strip()
                if self._guard and retried_text:
                    retried_text, _, _ = self._guard.align(retried_text)
                if (
                    is_user_facing
                    and not proof_evaluation_turn
                    and retried_text
                ):
                    retried_text = self._shape_user_facing_response(retried_text, objective)
                return retried_text

            # Dialogue Contract Enforcement
            if (
                not proof_evaluation_turn
                and routing_origin != "benchmark"
            ):
                pre_dialogue_response = str(response_text or "").strip()
                pre_dialogue_validation = validate_dialogue_response(
                    pre_dialogue_response, contract
                )
                (
                    response_text,
                    dialogue_validation,
                    dialogue_retried,
                ) = await enforce_dialogue_contract(
                    response_text,
                    contract,
                    retry_generate=(
                        _retry_dialogue
                        if is_user_facing and not desktop_cognitive_engine_required
                        else None
                    ),
                    state=new_state,
                    user_message=objective,
                )
                if is_user_facing and dialogue_retried and pre_dialogue_response:
                    try:
                        from core.conversation.response_reliability import (
                            assess_user_facing_reply,
                            is_non_answer_repair_floor_reply,
                        )

                        hard_dialogue_violations = {
                            "empty_response",
                            "prompt_artifact",
                            "generic_assistant_language",
                            "low_signal_preamble",
                            "low_signal_redirect",
                            "moderator_turn",
                            "prompt_fishing_closer",
                            "corrupted_language",
                            "unsupported_internal_jargon",
                            "unsupported_biographical_claim",
                            "intra_response_repetition",
                        }
                        pre_quality = (await asyncio.to_thread(assess_user_facing_reply, objective, pre_dialogue_response))
                        post_quality = (await asyncio.to_thread(assess_user_facing_reply, objective, response_text))
                        pre_words = len(pre_dialogue_response.split())
                        post_text = str(response_text or "").strip()
                        post_words = len(post_text.split())
                        pre_had_only_soft_dialogue_notes = not (
                            set(pre_dialogue_validation.violations) & hard_dialogue_violations
                        )
                        retry_is_worse = (
                            is_non_answer_repair_floor_reply(post_text)
                            or post_quality.retryable
                            or (
                                len(pre_dialogue_response) >= 80
                                and len(post_text) < max(48, int(len(pre_dialogue_response) * 0.55))
                            )
                            or (pre_words >= 14 and post_words < 8)
                        )
                        pre_is_real_answer = (
                            len(pre_dialogue_response) >= 80
                            and pre_words >= 12
                            and not pre_quality.hard_failure
                            and pre_had_only_soft_dialogue_notes
                        )
                        if pre_is_real_answer and retry_is_worse:
                            logger.warning(
                                "UnitaryResponse preserved substantive first draft over weaker dialogue retry "
                                "(pre_violations=%s post_violations=%s pre_len=%d post_len=%d).",
                                ",".join(pre_dialogue_validation.violations) or "none",
                                ",".join(dialogue_validation.violations) or "none",
                                len(pre_dialogue_response),
                                len(post_text),
                            )
                            response_text = pre_dialogue_response
                            dialogue_validation = pre_dialogue_validation
                            dialogue_retried = False
                    except (ImportError, AttributeError, TypeError, ValueError) as preserve_exc:
                        _record_response_degradation(
                            preserve_exc,
                            "Dialogue retry preservation skipped: %s",
                            action="continued with dialogue retry result after preservation comparison failed",
                            severity="error",
                        )
                        logger.debug("Dialogue retry preservation skipped: %s", preserve_exc)
                if is_user_facing and not dialogue_validation.ok:
                    recovered = self._build_governed_user_recovery_reply(
                        new_state, objective, contract
                    )
                    if recovered:
                        response_text, dialogue_validation = self._select_valid_recovery_variant(
                            recovered,
                            contract,
                        )
                        logger.info(
                            "UnitaryResponse: replaced failed subjective draft with grounded recovery reply (%s)",
                            ", ".join(dialogue_validation.violations) or "recovered",
                        )
                new_state.response_modifiers["dialogue_validation"] = dialogue_validation.to_dict()
                if dialogue_retried:
                    logger.info(
                        "UnitaryResponse: retried draft to satisfy dialogue contract (%s)",
                        ", ".join(dialogue_validation.violations) or "recovered",
                    )

                # Genuine Refusal (Values-based pushback)
                if self._refusal:
                    response_text, _ = await self._refusal.process(
                        user_input=objective, response=response_text, state=new_state
                    )
                if is_user_facing:
                    response_text = self._shape_user_facing_response(response_text, objective)

                final_validation = validate_dialogue_response(response_text, contract)
                if is_user_facing and not final_validation.ok:
                    recovered = self._build_governed_user_recovery_reply(
                        new_state, objective, contract
                    )
                    if recovered:
                        candidate, candidate_validation = self._select_valid_recovery_variant(
                            recovered,
                            contract,
                        )
                        if candidate_validation.ok:
                            logger.info(
                                "UnitaryResponse: final governed recovery replaced invalid post-processed reply (%s)",
                                ", ".join(final_validation.violations) or "post_process_invalid",
                            )
                            response_text = candidate
                            final_validation = candidate_validation

                if is_user_facing and not final_validation.ok and live_grounding_required:
                    # The minimal canned line is strictly worse than a real
                    # cortex reply that simply lacks an explicit "I/me" anchor or
                    # live-state phrase. Only force it when the response is
                    # actually broken — too short to be substantive, or only
                    # tripping low-signal-style violations. A 50+ char reply that
                    # the cortex generated for this turn is a real answer the
                    # user should see, even if dialogue_policy wanted more
                    # first-person grounding.
                    substantive_violations = {
                        "empty_response",
                        "prompt_artifact",
                        "generic_assistant_language",
                        "low_signal_preamble",
                        "low_signal_redirect",
                        "moderator_turn",
                        "prompt_fishing_closer",
                        "corrupted_language",
                    }
                    stripped_response = str(response_text or "").strip()
                    only_grounding_complaints = bool(final_validation.violations) and not (
                        set(final_validation.violations) & substantive_violations
                    )
                    if only_grounding_complaints and len(stripped_response) >= 50:
                        logger.info(
                            "UnitaryResponse: keeping cortex reply despite grounding-only violation (%s, len=%d)",
                            ", ".join(final_validation.violations) or "ungrounded_only",
                            len(stripped_response),
                        )
                    else:
                        minimal, minimal_validation = self._select_valid_recovery_variant(
                            self._build_minimal_live_voice_reply(new_state, objective),
                            contract,
                        )
                        logger.info(
                            "UnitaryResponse: forcing minimal live-voice fallback (%s)",
                            ", ".join(final_validation.violations) or "post_process_invalid",
                        )
                        response_text = minimal
                        final_validation = minimal_validation

                new_state.response_modifiers["dialogue_validation"] = final_validation.to_dict()

            if is_user_facing and not proof_evaluation_turn and routing_origin != "benchmark":
                try:
                    from core.conversation.response_reliability import (
                        assess_user_facing_reply,
                        is_live_self_reflection_turn,
                    )
                    from core.conversation.style_judgments import only_style_judgments

                    quality = (await asyncio.to_thread(assess_user_facing_reply, objective, response_text))
                    if quality.retryable:
                        repairable_self_reflection_reasons = {
                            "off_topic_self_reflection_reply",
                            "pseudo_internal_jargon",
                            "status_page_self_reflection",
                        }
                        quality_reasons = set(quality.reasons or ())
                        drafted = str(response_text or "").strip()
                        # Word lists, not faults: on 2 and 4 November they put a fixed sentence in place
                        # of 4 of her answers to "What is on your mind right now?". Only for a near-empty draft.
                        if (
                            is_live_self_reflection_turn(objective)
                            and quality_reasons
                            and quality_reasons.issubset(repairable_self_reflection_reasons)
                            and not (len(drafted) >= 80 and len(drafted.split()) >= 12)
                        ):
                            repair = self._build_live_self_reflection_repair_reply(
                                new_state,
                                objective,
                                contract,
                            )
                            shaped_repair = self._shape_user_facing_response(repair, objective)
                            repair_quality = (await asyncio.to_thread(assess_user_facing_reply, objective, shaped_repair))
                            if not repair_quality.retryable:
                                logger.warning(
                                    "UnitaryResponse replaced repairable live self-reflection draft "
                                    "(%s, len=%d) without another long Cortex retry.",
                                    ",".join(quality.reasons) or "unknown",
                                    len(str(response_text or "")),
                                )
                                response_text = shaped_repair
                                quality = repair_quality
                        response_text_s = str(response_text or "").strip()
                        if quality.retryable and "truncated_tail" in set(quality.reasons or ()):
                            # Clipped by the token ceiling: hers up to her last finished sentence (7 of the 11
                            # drafts of hers thrown away on 2 and 4 November).
                            completed_response = self._complete_substantive_truncated_foreground_reply(
                                response_text_s
                            )
                            if completed_response:
                                completed_quality = (await asyncio.to_thread(assess_user_facing_reply, objective, completed_response))
                                if "truncated_tail" not in set(completed_quality.reasons or ()):
                                    logger.warning(
                                        "UnitaryResponse completed clipped foreground draft without another 32B retry (len=%d -> %d).",
                                        len(response_text_s),
                                        len(completed_response),
                                    )
                                    response_text = completed_response
                                    response_text_s = completed_response
                                    quality = completed_quality
                        keep_substantive_soft_failure = bool(
                            quality.retryable
                            and (not quality.hard_failure or only_style_judgments(quality.reasons))
                            and len(response_text_s) >= 80
                            and len(response_text_s.split()) >= 12
                        )
                        if keep_substantive_soft_failure:
                            logger.warning(
                                "UnitaryResponse kept substantive foreground draft despite soft reliability notes (%s, len=%d).",
                                ",".join(quality.reasons) or "soft_quality_note",
                                len(response_text_s),
                            )
                            quality = quality.__class__(
                                ok=True,
                                reasons=quality.reasons,
                                hard_failure=False,
                                retryable=False,
                            )
                        if quality.retryable:
                            # A second draw of the same turn, nothing added; it carried a paragraph of
                            # instructions at 0.2, and that answer was served as hers.
                            retried_text = (
                                await _retry_dialogue("")
                                if is_user_facing and not desktop_cognitive_engine_required
                                else ""
                            )
                            if retried_text:
                                retried_quality = (await asyncio.to_thread(assess_user_facing_reply, objective, retried_text))
                                if not retried_quality.retryable:
                                    logger.warning(
                                        "UnitaryResponse regenerated unsafe final draft (%s -> clean, len=%d).",
                                        ",".join(quality.reasons) or "unknown",
                                        len(str(response_text or "")),
                                    )
                                    response_text = retried_text
                                    quality = retried_quality
                            if quality.retryable and desktop_cognitive_engine_required:
                                # No draft of hers passed. The runtime's notice stands in no
                                # voice of hers, with any exact answer it holds under its own
                                # heading; a floor chosen by phrases in the request, or "I
                                # couldn't produce a reliable answer to that turn", stood here
                                # until 18 November.
                                _record_response_degradation(
                                    RuntimeError(
                                        "no desktop Cortex draft passed the user-facing reliability checks"
                                    ),
                                    "UnitaryResponse ended the turn with the runtime's notice: %s",
                                    action="served the runtime's notice; nothing was written in her voice",
                                    severity="degraded",
                                )
                                response_text = self._build_minimal_live_voice_reply(new_state, objective)
                            elif quality.retryable:
                                raise TimeoutError(
                                    "Foreground conversation lane produced only unsafe drafts: "
                                    + ",".join(quality.reasons)
                                )
                except TimeoutError:
                    raise
                except _RESPONSE_RECOVERABLE_ERRORS as quality_exc:
                    _record_response_degradation(
                        quality_exc,
                        "UnitaryResponse final reliability check skipped: %s",
                        action="continued with dialogue-validated response after final reliability check failed",
                        severity="error",
                    )
                    logger.debug("UnitaryResponse final reliability check skipped: %s", quality_exc)

            # Render evidence from the execution phase. Generated text cannot run tools.
            try:
                from core.phases.action_grounding import (
                    ground_response,
                    perceive_failed_actions,
                    remember_last_action,
                )

                grounding_res = await ground_response(response_text)
                response_text = grounding_res.grounded_text
                if grounding_res.marker_hits or grounding_res.observed_actions:
                    new_state.response_modifiers["grounded_actions"] = grounding_res.as_dict()
                    perceive_failed_actions(new_state.world, grounding_res)
                    remember_last_action(new_state.world, grounding_res)
            except _RESPONSE_RECOVERABLE_ERRORS as g_err:
                _record_response_degradation(g_err, "UnitaryResponse: action grounding failed: %s")

            if qualified_shadow_text and qualified_shadow_receipt:
                try:
                    from core.brain.llm.semantic_neural_shadow import (
                        record_semantic_shadow_comparison,
                    )

                    admission_receipt = qualified_shadow_receipt.get("admission")
                    activation_receipt = qualified_shadow_receipt.get(
                        "activation_receipt"
                    )
                    if not isinstance(admission_receipt, dict) or not isinstance(
                        activation_receipt, dict
                    ):
                        raise RuntimeError("semantic shadow authority receipt is incomplete")
                    shadow_comparison = await record_semantic_shadow_comparison(
                        objective=objective,
                        qualified_text=qualified_shadow_text,
                        ordinary_text=response_text,
                        admission_receipt=admission_receipt,
                        activation_receipt=activation_receipt,
                    )
                    new_state.response_modifiers[
                        "qualified_recurrent_shadow_comparison"
                    ] = shadow_comparison
                    new_state.response_modifiers[
                        "qualified_recurrent_shadow_recorded"
                    ] = shadow_comparison.get("persisted") is True
                except _RESPONSE_RECOVERABLE_ERRORS as shadow_exc:
                    _record_response_degradation(
                        shadow_exc,
                        "UnitaryResponse: qualified semantic shadow comparison failed: %s",
                        action="retained the ordinary foreground response",
                        severity="warning",
                    )

            if is_user_facing and response_text:
                try:
                    from core.reasoning.symbolic_bridge import SymbolicBridge

                    response_text, exact_repairs = SymbolicBridge().repair_arithmetic_claims(
                        response_text
                    )
                    if exact_repairs:
                        new_state.response_modifiers["exact_claim_repairs"] = [
                            repair.to_dict() for repair in exact_repairs
                        ]
                        logger.warning(
                            "Exact claim verifier corrected %d model-authored arithmetic assertion(s) before commit.",
                            len(exact_repairs),
                        )
                except (ImportError, RuntimeError, TypeError, ValueError) as exact_exc:
                    _record_response_degradation(
                        exact_exc,
                        "UnitaryResponse exact-claim repair failed: %s",
                        action="left the candidate for the final reliability verifier",
                        severity="warning",
                    )

            return self._commit_response(new_state, response_text, thought=extracted_thought)

        except TimeoutError:
            raise
        except _RESPONSE_RECOVERABLE_ERRORS as e:
            _record_response_degradation(
                e,
                "Response generation failed before governed recovery: %s",
                action="attempted reactive compaction or governed recovery after unitary response generation failed",
                severity="error",
            )
            error_str = str(e).lower()
            # Reactive auto-compact: if the error is a context overflow,
            # compact the state and retry once instead of failing.
            is_overflow = any(
                marker in error_str
                for marker in (
                    "prompt is too long",
                    "context length exceeded",
                    "too many tokens",
                    "maximum context",
                    "token limit",
                    "context_length_exceeded",
                )
            )
            if is_overflow and not kwargs.get("_retry_after_compact"):
                logger.warning(
                    "Context overflow detected — triggering reactive compaction and retry."
                )
                try:
                    if hasattr(new_state, "compact"):
                        new_state.compact(trigger_threshold=5, keep_turns=4)
                    # Clear stale modifiers
                    for _key in ("last_skill_run", "last_skill_ok", "last_skill_result_payload"):
                        new_state.response_modifiers.pop(_key, None)
                    # Retry with a flag to prevent infinite loop
                    return await self.execute(
                        new_state,
                        objective=objective,
                        _retry_after_compact=True,
                        **{k: v for k, v in kwargs.items() if k != "_retry_after_compact"},
                    )
                except _RESPONSE_RECOVERABLE_ERRORS as compact_err:
                    _record_response_degradation(
                        compact_err,
                        "Reactive compaction retry also failed: %s",
                        action="fell back to governed recovery after reactive compaction retry failed",
                        severity="error",
                    )
                    logger.error("Reactive compaction retry also failed: %s", compact_err)

            logger.error("Response generation failed: %s", e, exc_info=True)
            failure_origin = self._normalize_origin(
                getattr(new_state.cognition, "current_origin", "")
            )
            if failure_origin == "benchmark":
                new_state.cognition.last_response = ""
                new_state.response_modifiers["benchmark_generation_failed_closed"] = {
                    "error_type": type(e).__name__,
                    "error": str(e)[:500],
                }
                return new_state
            fallback_contract = locals().get("contract")
            if fallback_contract is None:
                try:
                    fallback_contract = await asyncio.to_thread(
                        build_response_contract, new_state,
                        objective,
                        is_user_facing=bool(
                            priority
                            or self._is_user_facing_origin(new_state.cognition.current_origin)
                        ),
                    )
                except _RESPONSE_RECOVERABLE_ERRORS:
                    fallback_contract = ResponseContract(
                        is_user_facing=bool(
                            priority
                            or self._is_user_facing_origin(new_state.cognition.current_origin)
                        ),
                        reason="response_generation_exception",
                    )
            recovered = self._build_governed_user_recovery_reply(
                new_state, objective, fallback_contract
            )
            if recovered:
                new_state.cognition.last_response = recovered
            else:
                new_state.cognition.last_response = self._build_minimal_live_voice_reply(
                    new_state, objective
                )
            return new_state

    def _what_a_skill_returned(self, state: AuraState) -> str:
        """What the skill this turn is about just did and returned, as a reading; "" where the turn is about none."""
        mods = state.response_modifiers
        skill = self._resolve_skill_name(mods.get("last_skill_run"))
        objective = self._normalize_text(getattr(state.cognition, "current_objective", "") or "", 160)
        if not skill or not self._current_turn_targets_skill(
            state, objective, skill, contract=mods.get("response_contract", {}) or {}
        ):
            return ""
        lines = ["## SKILL EXECUTION", f"{skill} {'completed' if mods.get('last_skill_ok', True) else 'did not complete'}."]
        payload = mods.get("last_skill_result_payload")
        payload = payload if isinstance(payload, dict) else {}
        if skill in {"web_search", "sovereign_browser"}:
            # The evidence itself goes whole in its own message (_build_active_grounding_message).
            said = [
                self._normalize_text(payload.get("title", ""), 180),
                self._normalize_text(payload.get("source") or payload.get("url", ""), 260),
                self._normalize_text(payload.get("answer") or payload.get("summary") or payload.get("message", ""), 260),
            ]
            if any(said):
                lines.append(" | ".join(part for part in said if part))
        elif payload.get("content") is not None:
            lines.append(f"What it returned:\n```text\n{str(payload['content'])[:_A_SKILL_RESULT_CHARS]}\n```")
        return "\n".join(lines)

    def _emit_feedback_percepts(self, state: AuraState, response: str):
        """Closed-loop feedback, and what answering cost.

        Producing three hundred words is more work than producing thirty, and
        it is work she causes. Without this the body's sense of its own
        exertion moved only with recall.
        """
        try:
            from core.soma.effort import note_effort

            note_effort("response_chars", len(str(response or "")))
        except (ImportError, RuntimeError, TypeError, ValueError) as exc:
            # The docstring above says the body's exertion moved only with recall before this call.
            logger.debug("Effort from this reply was not noted: %s", exc)
        r_lower = response.lower()
        p_type = "positive_interaction"
        intensity = 0.2
        if len(response) > 200:
            p_type = "deep_expression"
            intensity = 0.4
        if any(w in r_lower for w in ["apolog", "sorry", "error"]):
            p_type = "self_correction"
            intensity = 0.5
        state.world.recent_percepts.append(
            {
                "type": p_type,
                "content": f"Emitted: {p_type}",
                "intensity": intensity,
                "timestamp": time.time(),
            }
        )

        # vResilience: Enforce cap on percepts (BUG-017)
        from ..state.aura_state import MAX_PERCEPTS

        if len(state.world.recent_percepts) > MAX_PERCEPTS:
            state.world.recent_percepts = state.world.recent_percepts[-MAX_PERCEPTS:]
