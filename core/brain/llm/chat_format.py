from __future__ import annotations

import hashlib as _hashlib
import json
import logging
import re
from collections.abc import Iterable, Mapping
from os.path import commonprefix
from typing import Any, NamedTuple

from core.brain.llm.context_budget import split_on_volatility
from core.utils.words_not_markup import as_words, messages_as_words, only_words

logger = logging.getLogger("Aura.ChatFormat")

_ROLE_ALIASES = {
    "assistant": "assistant",
    "runtime_evidence": "runtime_evidence",
    "system": "system",
    "tool": "user",
    "developer": "system",
    "model": "assistant",
}

#: The formatter writes nothing of its own. It added an identity rule to the
#: first system message, and a whole system message when there was none, so a
#: turn the gate had cleared of system text was told who to be all the same.
#: Kept as a name because older callers still measure against it.
_IDENTITY_GUARD = ""


def _normalize_role(role: str | None) -> str:
    normalized = str(role or "user").strip().lower()
    return _ROLE_ALIASES.get(normalized, "user")


# ── Reasoning-mode control ───────────────────────────────────────────────
#
# Qwen3.5 and its generation emit a visible chain of thought unless the chat
# template is rendered with enable_thinking=False. Measured on the brainstem
# candidate 12 Aug 2026, same prompt, same weights:
#
#     default                    "Thinking Process:\n\n1.  **Analyze the..."
#     enable_thinking=False      "BRAINSTEM OK"
#
# That matters most exactly where it is least wanted: the Brainstem tier is
# the background/reflex lane with an 8,000-token budget, so a model that
# spends its window narrating its own reasoning has a smaller effective
# budget than the one it replaced. Passing the flag is not a style
# preference, it is what makes a reasoning model usable as a fast tier.
#
# Qwen2.5-era tokenizers reject the kwarg outright, so it is passed only when
# the template actually references it — never speculatively.


#: Per-template memo. The probe below is deterministic for a given template,
#: so it runs once per distinct template, not once per render.
_THINKING_SUPPORT: dict[str, bool] = {}
_THINKING_PROBE = [{"role": "user", "content": "probe"}]

# Chat templates disagree about the wire type of function arguments. Qwen2.5
# templates accepted the OpenAI-style JSON string; Qwen3.5 iterates the value
# with Jinja's ``items`` filter and therefore requires a mapping. Geometry and
# model-family names cannot establish that contract, so probe the active
# tokenizer once and adapt only at its serialization boundary.
_TOOL_ARGUMENT_MODE: dict[str, str] = {}
_RUNTIME_EVIDENCE_ROLE_MODE: dict[str, str] = {}
#: Whether a template leaves evidence that comes first outside any turn, by the template's own digest.
_EVIDENCE_FIRST_IS_UNOPENED: dict[str, bool] = {}
_TOOL_ARGUMENT_PROBE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "aura_probe",
            "description": "Probe the tokenizer's tool transcript contract.",
            "parameters": {
                "type": "object",
                "properties": {"value": {"type": "string"}},
                "required": ["value"],
            },
        },
    }
]


def _tool_argument_mode(tokenizer: object) -> str:
    """Return the argument representation the active template demonstrates."""

    template = getattr(tokenizer, "chat_template", None)
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not isinstance(template, str) or not template or not callable(apply):
        return "preserve"

    key = _hashlib.sha256(template.encode("utf-8", "replace")).hexdigest()
    cached = _TOOL_ARGUMENT_MODE.get(key)
    if cached is not None:
        return cached

    def _renders(arguments: object) -> bool:
        messages = [
            {"role": "user", "content": "probe"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_probe",
                        "type": "function",
                        "function": {
                            "name": "aura_probe",
                            "arguments": arguments,
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_probe",
                "name": "aura_probe",
                "content": '{"ok":true}',
            },
        ]
        try:
            apply(
                messages,
                tools=_TOOL_ARGUMENT_PROBE_TOOLS,
                add_generation_prompt=True,
                tokenize=False,
            )
        except Exception as exc:  # noqa: BLE001 — reviewed: see below
            # Deliberately broad, and this is the whole point of the probe. A
            # chat template is Jinja written by whoever packaged the model, so
            # a template that cannot render tool calls raises whatever its
            # author's code raises. Narrowing this would turn "this tokenizer
            # does not support the shape" into a crash on the model-load path.
            # Logged rather than silent, because a tokenizer failing every
            # probe reads identically to one that supports nothing.
            logger.debug("tool-argument probe did not render: %s", exc)
            return False
        return True

    mapping_works = _renders({"value": "probe"})
    string_works = _renders('{"value":"probe"}')
    if mapping_works:
        mode = "mapping"
    elif string_works:
        mode = "json_string"
    else:
        mode = "preserve"
    _TOOL_ARGUMENT_MODE[key] = mode
    return mode


def normalize_tool_transcript_for_template(
    tokenizer: object,
    messages: object,
) -> object:
    """Adapt canonical tool arguments to the active template without mutation.

    Aura's internal transcript uses mappings because that is the typed value
    the executor consumed. A legacy tokenizer may require a JSON string on its
    wire; a current tokenizer may require the mapping itself. Only messages
    containing affected calls are copied.
    """

    if not isinstance(messages, (list, tuple)) or not messages:
        return messages
    mode = _tool_argument_mode(tokenizer)
    if mode == "preserve":
        return messages

    normalized = list(messages)
    changed = False
    for message_index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        calls = message.get("tool_calls")
        if not isinstance(calls, (list, tuple)):
            continue
        normalized_calls = list(calls)
        message_changed = False
        for call_index, call in enumerate(calls):
            if not isinstance(call, dict):
                continue
            function = call.get("function")
            if not isinstance(function, dict) or "arguments" not in function:
                continue
            arguments = function.get("arguments")
            replacement: object = arguments
            if mode == "mapping" and isinstance(arguments, str):
                try:
                    decoded = json.loads(arguments)
                except json.JSONDecodeError as exc:
                    raise ValueError("tool-call arguments are not valid JSON") from exc
                if not isinstance(decoded, dict):
                    raise ValueError("tool-call arguments must decode to an object")
                replacement = decoded
            elif mode == "json_string" and isinstance(arguments, Mapping):
                replacement = json.dumps(
                    dict(arguments),
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
            if replacement is arguments:
                continue
            normalized_function = dict(function)
            normalized_function["arguments"] = replacement
            normalized_call = dict(call)
            normalized_call["function"] = normalized_function
            normalized_calls[call_index] = normalized_call
            message_changed = True
        if message_changed:
            normalized_message = dict(message)
            normalized_message["tool_calls"] = normalized_calls
            normalized[message_index] = normalized_message
            changed = True
    return normalized if changed else messages


def _runtime_evidence_role_mode(tokenizer: object) -> str:
    """Return the wire role the active template proves it can distinguish."""

    template = getattr(tokenizer, "chat_template", None)
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not isinstance(template, str) or not template or not callable(apply):
        return "user"

    key = _hashlib.sha256(template.encode("utf-8", "replace")).hexdigest()
    cached = _RUNTIME_EVIDENCE_ROLE_MODE.get(key)
    if cached is not None:
        return cached

    def _render(role: str) -> str | None:
        messages = [
            {"role": "system", "content": "authority"},
            {"role": "user", "content": "question one"},
            {"role": "assistant", "content": "answer one"},
            {"role": role, "content": "AURA_RUNTIME_EVIDENCE_PROBE"},
            {"role": "user", "content": "question two"},
        ]
        try:
            return str(
                apply(
                    messages,
                    add_generation_prompt=True,
                    tokenize=False,
                )
            )
        except Exception as exc:  # noqa: BLE001 - third-party Jinja is untyped
            logger.debug("runtime-evidence role probe did not render: %s", exc)
            return None

    native_tool = _render("tool")
    user_fallback = _render("user")
    if (
        native_tool is not None
        and user_fallback is not None
        and native_tool != user_fallback
        and "AURA_RUNTIME_EVIDENCE_PROBE" in native_tool
    ):
        mode = "tool"
    else:
        mode = "user"
    _RUNTIME_EVIDENCE_ROLE_MODE[key] = mode
    return mode


def _evidence_first_is_unopened(tokenizer: object) -> bool:
    """Whether this template opens a turn for evidence only when something stands before it.

    The resident 27B's template writes the marker that opens a tool result's turn after looking at the message before it. With
    no message before it, nothing is written, and what she is given to go on begins outside any turn. An empty system message
    is that message before it, and renders as nothing. LIVE 21 December 2026, on every question that opened a conversation.
    """

    template = getattr(tokenizer, "chat_template", None)
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not isinstance(template, str) or not template or not callable(apply):
        return False
    key = _hashlib.sha256(template.encode("utf-8", "replace")).hexdigest()
    if key in _EVIDENCE_FIRST_IS_UNOPENED:
        return _EVIDENCE_FIRST_IS_UNOPENED[key]

    evidence = "AURA_RUNTIME_EVIDENCE_PROBE"

    def _before_it(*system: str) -> str | None:
        messages = [*({"role": "system", "content": said} for said in system),
                    {"role": "tool", "content": evidence}, {"role": "user", "content": "question"}]
        try:
            head, found, _ = str(apply(messages, add_generation_prompt=True, tokenize=False)).partition(evidence)
        except Exception as exc:  # noqa: BLE001 - third-party Jinja is untyped
            logger.debug("evidence-first probe did not render: %s", exc)
            return None
        return head if found else None

    alone, spaced, after = _before_it(), _before_it(""), _before_it("AURA_AUTHORITY_PROBE")
    unopened = False
    if alone is not None and spaced is not None and after is not None:
        # A template may write something of its own ahead of every transcript, so only what the two do not share is compared.
        shared = len(commonprefix([alone, spaced]))
        opening = spaced[shared:]
        unopened = (len(opening) > len(alone) - shared and opening.endswith(alone[shared:])
                    and after.partition("AURA_AUTHORITY_PROBE")[2].endswith(opening))
    _EVIDENCE_FIRST_IS_UNOPENED[key] = unopened
    return unopened


def normalize_runtime_evidence_for_template(
    tokenizer: object,
    messages: object,
) -> object:
    """Map Aura's typed evidence role to the active model's proven wire role."""

    if not isinstance(messages, (list, tuple)) or not messages:
        return messages
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    if not any(
        isinstance(message, dict)
        and str(message.get("role") or "").strip().lower() == RUNTIME_EVIDENCE_ROLE
        for message in messages
    ):
        return messages

    wire_role = _runtime_evidence_role_mode(tokenizer)
    normalized = list(messages)
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if str(message.get("role") or "").strip().lower() != RUNTIME_EVIDENCE_ROLE:
            continue
        converted = dict(message)
        converted["role"] = wire_role
        normalized[index] = converted
    first = normalized[0]
    if isinstance(first, dict) and first.get("role") == "tool" and _evidence_first_is_unopened(tokenizer):
        return [{"role": "system", "content": ""}, *normalized]
    return normalized


#: What a chat template is entitled to see. Anything else is Aura's own
#: vocabulary and has to be mapped before it reaches one.
_WIRE_ROLES = frozenset({"system", "user", "assistant", "tool"})


def _wire_roles(messages: object) -> object:
    """Aura's role names, as the four a chat template understands.

    ``_ROLE_ALIASES`` has held this mapping for a long time and only
    ``_normalize_role`` read it, which is the ChatML assembler rather than the
    render path — so "developer" and "model" reached templates that raise on
    them. The typed evidence role passes through untouched; the adapter after
    this one decides its wire role from what the template proves it can
    distinguish.
    """

    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    if not isinstance(messages, (list, tuple)) or not messages:
        return messages
    prepared = list(messages)
    changed = False
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            continue
        role = str(message.get("role") or "user").strip().lower()
        if role in _WIRE_ROLES or role == RUNTIME_EVIDENCE_ROLE:
            continue
        converted = dict(message)
        converted["role"] = _normalize_role(role)
        prepared[index] = converted
        changed = True
    return prepared if changed else messages


def for_this_template(tokenizer: object, messages: object) -> object:
    """Aura's transcript in the roles this template has proved it accepts.

    Three adaptations have to happen before a transcript reaches a chat
    template, and every one of them exists because a template raised rather
    than coped: one system block at the front, the typed evidence role mapped
    to a wire role the template distinguishes, and tool arguments in the shape
    the template iterates. They were written out together at four call sites
    in this module and at none of the render sites outside it.

    LIVE, 2026-09-07: the latent-cortex engine called ``system_first`` and then
    rendered the result directly. ``system_first`` is where a second system
    message BECOMES a ``runtime_evidence`` message, and the resident 27B's
    template raises "Unexpected message role" on that role — so the one call
    that prepared the transcript was also the one that made it unrenderable.
    Warmup failed on every boot with ``warmup_readiness_no_text``, classified
    foreground_blocking.

    What a message says is made words before any of that (core/utils/words_not_markup.py), so nothing she reads can end
    its turn and open another. Call this instead of composing them by hand.
    ``tests/test_one_way_to_render_a_transcript.py`` fails when a render site
    passes anything else.
    """

    return normalize_tool_transcript_for_template(
        tokenizer,
        normalize_runtime_evidence_for_template(
            tokenizer, system_first(_wire_roles(messages_as_words(tokenizer, messages)))
        ),
    )


def template_supports_thinking(tokenizer: object) -> bool:
    """Whether ``enable_thinking`` DEMONSTRABLY changes this template's output.

    Three ways this can go wrong, and only the third is obvious:

    1. The tokenizer raises on the unknown kwarg. Caught, reported False.
    2. The tokenizer ACCEPTS the kwarg and silently ignores it — many do,
       because Jinja templates simply never reference undefined variables.
       Nothing raises. The prompt is unchanged. The caller believes it
       suppressed reasoning and gets a chain of thought anyway.
    3. The template does not mention it at all.

    A substring check on the template source catches (3) and misses (2), and
    (2) is the dangerous one: a failed suppression that looks successful is
    exactly the defect class this codebase keeps finding. So this does not
    ask whether the template mentions the flag — it renders the same messages
    both ways and checks that the output actually differs. A flag that
    changes nothing is reported as unsupported and recorded, never assumed.
    """
    template = getattr(tokenizer, "chat_template", None)
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not isinstance(template, str) or not template or not callable(apply):
        return False

    key = _hashlib.sha256(template.encode("utf-8", "replace")).hexdigest()
    cached = _THINKING_SUPPORT.get(key)
    if cached is not None:
        return cached

    def _render(flag: bool) -> str | None:
        try:
            return str(
                apply(
                    _THINKING_PROBE,
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=flag,
                )
            )
        # not a failure: a probe that refuses has answered the question this asks.
        except (TypeError, ValueError, KeyError, RuntimeError, AttributeError):
            return None

    with_thinking = _render(True)
    without_thinking = _render(False)

    if with_thinking is None or without_thinking is None:
        # Case 1: the kwarg is rejected outright. Honest and harmless — the
        # caller simply gets the model's default. Not a degradation.
        supported = False
    elif with_thinking == without_thinking:
        # Case 2: accepted and inert — Jinja never raises on an undefined
        # variable, so the kwarg lands and does nothing.
        #
        # Whether that is a DEFECT depends on what the template claimed.
        # A Qwen2.5-era template never mentions the flag and has no thinking
        # mode to suppress: inert is simply correct, and warning on every
        # load of those models would be noise on a fail-closed subsystem.
        # A template that DOES reference enable_thinking and still renders
        # identically is broken — it advertises a control it does not honour,
        # and every caller suppressing reasoning is silently getting none.
        supported = False
        if "enable_thinking" in template:
            _record_inert_thinking_flag(template)
    else:
        supported = True

    _THINKING_SUPPORT[key] = supported
    return supported


_REASONING_EFFORT_SUPPORT: dict[str, bool] = {}

#: What the resident template accepts. Read from the template's own guard:
#: "Supported types are xhigh (default), medium, and low."
REASONING_EFFORTS = ("low", "medium", "xhigh")


def template_supports_reasoning_effort(tokenizer: object) -> bool:
    """Whether ``reasoning_effort`` DEMONSTRABLY changes this template's output.

    The same question as ``template_supports_thinking`` and the same method:
    render one transcript at two settings and require the bytes to differ. The
    Qwen3.8 template sets ``reasoning_effort`` to ``xhigh`` when nothing passes
    it, and writes "Reasoning effort is set to xhigh. Please think carefully
    through the task..." into the system block of every thinking render — the
    model's own control surface, which nothing here had ever driven. A
    template that accepts the kwarg and renders the same either way is inert
    and reported as unsupported.
    """
    template = getattr(tokenizer, "chat_template", None)
    apply = getattr(tokenizer, "apply_chat_template", None)
    if not isinstance(template, str) or not template or not callable(apply):
        return False

    key = _hashlib.sha256(template.encode("utf-8", "replace")).hexdigest()
    cached = _REASONING_EFFORT_SUPPORT.get(key)
    if cached is not None:
        return cached

    def _render(effort: str) -> str | None:
        try:
            return str(
                apply(
                    _THINKING_PROBE,
                    add_generation_prompt=True,
                    tokenize=False,
                    enable_thinking=True,
                    reasoning_effort=effort,
                )
            )
        # not a failure: a probe that refuses has answered the question this asks.
        except (TypeError, ValueError, KeyError, RuntimeError, AttributeError):
            return None

    brief = _render("low")
    careful = _render("xhigh")
    supported = brief is not None and careful is not None and brief != careful
    _REASONING_EFFORT_SUPPORT[key] = supported
    return supported


def reasoning_effort_for_generation(
    *,
    cognitive_mode: object = None,
    thinking: bool | None = None,
) -> str | None:
    """How hard the private channel should work, in the template's own words.

    The template renders ``low`` and ``xhigh`` as a sentence at the HEAD of
    the system message, and a turn with the channel closed renders nothing
    there. The head is the start of the prompt cache's prefix, and the
    resident cache can only reuse a strict prefix. Measured live 2026-09-15:
    turn one, channel closed, retained 10,730 tokens; turn two, a fast mode
    with the channel open and ``low`` rendered, matched 0 of them and
    re-read 10,620 tokens — 271 seconds on that host — because the first
    sentence differed. ``medium`` renders no sentence, so a turn with the
    channel open shares its head with one that had it closed. The mode's
    depth reaches the model through whether the channel is open; the effort
    sentence stays out of the prefix until it is measured to be worth what
    it costs.

    None leaves the model's default alone, which for an open channel is
    ``xhigh`` and a sentence — the reason a value is always returned here.
    """
    del cognitive_mode
    if thinking is False:
        return None
    return "medium"


def _record_inert_thinking_flag(template: str) -> None:
    """A template ADVERTISED ``enable_thinking`` and then ignored it.

    Only called when the template references the flag, so this is always a
    broken control rather than an older model that never had one.
    """
    try:
        from core.runtime.errors import record_degradation

        record_degradation(
            "chat_format.thinking_control",
            RuntimeError(
                "chat template accepted enable_thinking but rendered "
                "identical output with and without it; reasoning-mode "
                "suppression is INERT for this model"
            ),
            action="treated the model as not supporting thinking control; "
                   "fast lanes will emit chain-of-thought and consume budget",
            severity="warning",
        )
    except Exception as exc:  # noqa: BLE001 - a probe must never break a render
        # Rendering must remain available when telemetry is impaired, but the
        # telemetry failure itself must remain observable. A silent pass made
        # the broken reasoning-mode control and the broken recorder look the
        # same from operations.
        logger.warning(
            "Unable to record inert chat-template thinking control: %s",
            exc,
            exc_info=True,
        )



def _raw_role(message: object) -> str:
    """The role as written, before any mapping onto a template's vocabulary.

    `_message_role` answers "what will the template call this", which folds
    "tool" into "user". Anything asking which message is the PERSON's needs
    the role as written.
    """

    if isinstance(message, dict):
        return str(message.get("role") or "").strip().lower()
    return str(getattr(message, "role", "") or "").strip().lower()


def _message_role(message: object) -> str:
    if isinstance(message, dict):
        return _normalize_role(message.get("role"))
    return _normalize_role(getattr(message, "role", ""))


def _message_content(message: object) -> object:
    if isinstance(message, dict):
        return message.get("content")
    return getattr(message, "content", "")


def _merged_system_content(messages: list[object]) -> object:
    contents = [_message_content(message) for message in messages]
    if all(content is None or isinstance(content, str) for content in contents):
        return "\n\n".join(
            str(content).strip()
            for content in contents
            if str(content or "").strip()
        )

    blocks: list[object] = []
    for content in contents:
        if content is None:
            continue
        if isinstance(content, str):
            if content.strip():
                blocks.append({"type": "text", "text": content})
        elif isinstance(content, (list, tuple)):
            blocks.extend(content)
        else:
            blocks.append(content)
    return blocks


def system_first(messages: object) -> object:
    """Return a transcript with one canonical system block at index zero.

    Chat templates disagree about where a system message may appear, and some
    raise rather than cope: "System message must be at the beginning." That
    exception surfaces inside the worker process, kills it mid-generation,
    trips the crash-loop breaker, and takes the whole model lane down with it.

    LIVE 2026-08-19: a system message arriving second ended a game she was
    playing and answered the person with "I couldn't get to an answer I'd
    stand behind."

    A misordered list is a caller's mistake, and the cost of it should be a
    normalized transcript rather than a dead model. Some templates reject a
    second system message even when every system message is at the front, and
    many do not recognize the provider-neutral ``developer`` role. Authority
    messages are therefore coalesced in original order into one system block;
    all non-authority messages keep their original order.
    """
    if not isinstance(messages, (list, tuple)) or not messages:
        return messages
    from core.utils.injected_blocks import (
        RUNTIME_EVIDENCE_ROLE,
        is_stamped_grounding,
        stamp_grounding,
    )

    prepared = list(messages)
    first_system_seen = False
    changed = False
    for index, message in enumerate(messages):
        if _message_role(message) != "system":
            continue
        if not first_system_seen:
            first_system_seen = True
            continue
        if isinstance(message, dict) and is_stamped_grounding(message):
            evidence = dict(message)
            evidence["role"] = RUNTIME_EVIDENCE_ROLE
            prepared[index] = evidence
            changed = True

    source = prepared if changed else messages
    system: list[object] = []
    rest: list[object] = []
    for message in source:
        (system if _message_role(message) == "system" else rest).append(message)
    if not system:
        return messages

    if len(system) == 1 and not isinstance(system[0], dict):
        raw_role = str(getattr(system[0], "role", "") or "").strip().lower()
        if raw_role == "system":
            if system[0] is source[0]:
                return source
            return [system[0], *rest]

    if (
        len(system) == 1
        and system[0] is source[0]
        and isinstance(system[0], dict)
        and str(system[0].get("role") or "").strip().lower() == "system"
    ):
        return source

    first = system[0]
    canonical = dict(first) if isinstance(first, dict) else {}
    canonical["role"] = "system"
    merged = _merged_system_content(system)
    canonical["content"] = merged

    # Merging every authority message into one is what the chat templates
    # require. Merging a PER-TURN section into it is what made the merged
    # message a different token sequence on every turn, so a conversation
    # could never reuse its own KV prefix. Measured live 2026-09-07: a stable
    # head plus `## LIVE TONE` — mood and tone, new each turn — still gave
    # `matched 0` of 1,866 tokens and 12.2s of prefill on a 16s turn.
    #
    # The volatility of each section is already declared. What governs this
    # turn travels with this turn, immediately before the person's message,
    # where it is still read and no longer costs the prefix.
    tail = ""
    if isinstance(merged, str):
        head, tail = split_on_volatility(merged)
        if tail:
            canonical["content"] = head
    logger.info(
        "Canonicalized %d authority message(s) at the front of a %d-message "
        "conversation%s.",
        len(system),
        len(source),
        f"; {len(tail)} chars of per-turn sections moved beside the turn" if tail else "",
    )
    if not tail:
        return [canonical, *rest]

    turn_state = stamp_grounding({
        "role": "system",
        "content": tail,
        "metadata": {"type": "turn_state", "volatility": "per_turn"},
    })
    turn_state["role"] = RUNTIME_EVIDENCE_ROLE
    insert_at = len(rest)
    for index in range(len(rest) - 1, -1, -1):
        # The RAW role, not the wire role. `_message_role` maps "tool" onto
        # "user", which is right for a template that has no tool role and
        # wrong for finding the person's turn: in a tool loop it found the
        # last TOOL RESULT and anchored the per-turn block in front of it,
        # between an assistant's call and the result of that call.
        if _raw_role(rest[index]) == "user":
            insert_at = index
            break
    # Before the person's message when that is the last thing said, and after
    # everything when it is not.
    #
    # A tool loop appends an assistant call and a tool result per step, all of
    # them AFTER the user's turn. Anchoring the per-turn block before that turn
    # therefore puts a block that changes every step in front of everything the
    # loop appends, so no step can reuse the step before it — on a model whose
    # cache cannot be trimmed, that is a full re-prefill each time.
    #
    # LIVE, 2026-09-07: five steps reading one file, prefilling 3,735 then
    # 5,166 then 6,611 then 8,056 then 9,502 tokens, 40s to 83s to first
    # token, and the turn's 178.8-second budget gone.
    #
    # Last is still "immediately before the answer", which is what the
    # placement is for. The plain case is unchanged: with nothing after the
    # user's message, before it and at the end are the same place.
    #
    # Except after an open answer. A continuation ends on her own unfinished
    # reply, and nothing may follow it: a block placed after it made the
    # template close the reply and the continuation render refused it. LIVE
    # 2026-10-06, the Bam and Kobe turn's continuation fell back to a plain
    # "System:" prompt instead of her own template.
    something_follows_the_turn = insert_at < len(rest) - 1
    ends_on_her_open_answer = _raw_role(rest[-1]) == "assistant"
    if something_follows_the_turn and not ends_on_her_open_answer:
        return [canonical, *rest, turn_state]
    return [canonical, *rest[:insert_at], turn_state, *rest[insert_at:]]


def _reasoning_effort_kwargs(tokenizer: object, effort: str | None) -> dict[str, str]:
    """The kwarg to pass, or nothing: an effort the template cannot honour is
    left out rather than raised on, and one it has never heard of is a caller
    error worth a ValueError before the template raises its own."""
    if effort is None:
        return {}
    chosen = str(effort).strip().lower()
    if chosen not in REASONING_EFFORTS:
        raise ValueError(
            f"reasoning_effort {effort!r} is not one of {', '.join(REASONING_EFFORTS)}"
        )
    if not template_supports_reasoning_effort(tokenizer):
        return {}
    return {"reasoning_effort": chosen}


def render_chat_template(
    tokenizer: object,
    messages: object,
    *,
    tools: object = None,
    add_generation_prompt: bool = True,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Render a chat template, applying reasoning control when supported.

    ``enable_thinking=None`` leaves the model's own default alone, and so does
    ``reasoning_effort=None``. Raises whatever the tokenizer raises — callers
    already distinguish a tool-schema failure (which must not degrade to
    prose) from a plain one.
    """
    apply = tokenizer.apply_chat_template
    kwargs = {
        "tools": only_words(tools),
        "add_generation_prompt": add_generation_prompt,
        "tokenize": False,
    }
    if enable_thinking is not None and template_supports_thinking(tokenizer):
        kwargs["enable_thinking"] = bool(enable_thinking)
    kwargs.update(_reasoning_effort_kwargs(tokenizer, reasoning_effort))
    return str(
        apply(
            for_this_template(tokenizer, messages),
            **kwargs,
        )
    )


def conversation_append_messages(messages: object) -> list[dict[str, Any]]:
    """Return only the new evidence and user turn after cached dialogue.

    Exact conversation resume already owns the rendered transcript through the
    previous assistant answer. Re-rendering that history defeats the cache and
    risks diverging from the bytes it contains. A resumable turn therefore has
    one narrow shape: zero or more runtime-evidence records followed by one
    user message. Anything else falls back to the ordinary full renderer.
    """

    canonical = system_first(messages)
    if not isinstance(canonical, (list, tuple)) or not canonical:
        raise ValueError("conversation transcript must be a non-empty sequence")
    last_assistant = -1
    for index, message in enumerate(canonical):
        if _message_role(message) == "assistant":
            last_assistant = index
    if last_assistant < 0:
        raise ValueError("conversation resume requires a prior assistant turn")

    suffix = canonical[last_assistant + 1 :]
    if not suffix:
        raise ValueError("conversation resume requires a new user turn")
    normalized: list[dict[str, Any]] = []
    user_count = 0
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    for index, message in enumerate(suffix):
        if not isinstance(message, dict):
            raise ValueError("conversation append messages must contain mappings")
        role = str(message.get("role") or "").strip().lower()
        if role == "user":
            user_count += 1
            if index != len(suffix) - 1:
                raise ValueError("conversation append user message must be final")
        elif role not in {RUNTIME_EVIDENCE_ROLE, "tool"}:
            raise ValueError(f"unsupported conversation append role: {role or 'empty'}")
        normalized.append(dict(message))
    if user_count != 1:
        raise ValueError("conversation append requires exactly one user message")
    return normalized


def conversation_resume_context_digest(
    tokenizer: object,
    messages: object,
    *,
    tools: object = None,
    enable_thinking: bool | None = None,
) -> str:
    """Bind resumable KV state to the wire format required to append safely.

    The bearer capability itself selects an exact, process-local completed
    conversation whose authority text is already inside its KV state.  Binding
    the capability a second time to the *next* phase's reconstructed system
    prose made a FAST turn impossible to continue through the full response
    phase: both phases enforce Aura's authority, but assemble different dynamic
    evidence blocks.  Thinking mode is likewise a property of the new answer,
    not of the completed prefix.

    Template, evidence-role and tool-schema compatibility remain bound because
    they determine the bytes that may legally follow the cached transcript.
    Model/process/surface/session/principal ownership is enforced by the cache
    key and the route's one-use capability store.
    """

    canonical = system_first(messages)
    if not isinstance(canonical, (list, tuple)) or not canonical:
        raise ValueError("conversation transcript must be a non-empty sequence")
    template = str(getattr(tokenizer, "chat_template", "") or "")
    material = {
        "evidence_wire_role": _runtime_evidence_role_mode(tokenizer),
        "template_sha256": _hashlib.sha256(
            template.encode("utf-8", "replace")
        ).hexdigest(),
        "tools": only_words(tools),
    }
    encoded = json.dumps(
        material,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8", "replace")
    return _hashlib.sha256(encoded).hexdigest()


def render_chat_append_template(
    tokenizer: object,
    append_messages: object,
    *,
    tools: object = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Render the native close-and-append boundary for a completed chat cache.

    Some thinking templates deliberately rewrite an older assistant message by
    removing its private reasoning envelope once a later user turn exists. The
    live cache contains the actual generated envelope, so requiring a complete
    re-rendered transcript to share that prefix makes valid continuation
    impossible. What must remain stable is narrower: the bytes *after* the
    assistant's visible content, including its end token, followed by the new
    turn.

    The returned boundary intentionally starts with the assistant end token.
    The cache consumer compares that token with the exact generated final token,
    rewinds the cache by one, and replays it once beside the rest of this
    boundary. That preserves template-required whitespace without duplicating
    the end token or guessing model-specific delimiters.
    """

    if not isinstance(append_messages, (list, tuple)) or not append_messages:
        raise ValueError("append messages must be a non-empty sequence")
    append = [dict(message) for message in append_messages if isinstance(message, dict)]
    if len(append) != len(append_messages):
        raise ValueError("append messages must contain mappings")

    anchor = [
        {"role": "system", "content": "AURA_APPEND_ANCHOR_AUTHORITY"},
        {"role": "user", "content": "AURA_APPEND_ANCHOR_USER"},
        {"role": "assistant", "content": "AURA_APPEND_ANCHOR_ASSISTANT"},
    ]
    apply = tokenizer.apply_chat_template
    shared_kwargs = {"tools": only_words(tools), "tokenize": False}
    if enable_thinking is not None and template_supports_thinking(tokenizer):
        shared_kwargs["enable_thinking"] = bool(enable_thinking)
    shared_kwargs.update(_reasoning_effort_kwargs(tokenizer, reasoning_effort))

    def _wire(value: object) -> object:
        return for_this_template(tokenizer, value)

    rendered_anchor = str(
        apply(
            _wire(anchor),
            add_generation_prompt=False,
            **shared_kwargs,
        )
    )
    rendered_full = str(
        apply(
            _wire([*anchor, *append]),
            add_generation_prompt=True,
            **shared_kwargs,
        )
    )
    marker = anchor[-1]["content"]
    if rendered_anchor.count(marker) != 1 or rendered_full.count(marker) != 1:
        raise ValueError("chat template did not preserve the assistant boundary marker")
    anchor_after = rendered_anchor.split(marker, 1)[1]
    full_after = rendered_full.split(marker, 1)[1]
    if not anchor_after or not full_after.startswith(anchor_after):
        raise ValueError("chat template changed the completed assistant boundary")
    boundary = full_after
    if boundary == anchor_after:
        raise ValueError("chat template produced an empty conversation append")

    # The close must tokenize independently at the front of the larger
    # boundary. Otherwise the first append token is a merge spanning the end
    # token and the next turn, and it cannot equal the final token already in
    # the cache. The worker performs the final equality check against that
    # actual generated token before touching cache state.
    encode = getattr(tokenizer, "encode", None)
    if callable(encode):
        close_tokens = [int(token) for token in encode(anchor_after)]
        boundary_tokens = [int(token) for token in encode(boundary)]
        if not close_tokens or boundary_tokens[: len(close_tokens)] != close_tokens:
            raise ValueError(
                "chat tokenizer merged across the completed-transcript boundary"
            )
    return boundary


def render_chat_continuation_template(
    tokenizer: object,
    messages: object,
    *,
    tools: object = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
) -> str:
    """Render a transcript whose final assistant message is an open prefix.

    A continuation is a decoding boundary, not another instruction turn. The
    ordinary template closes the final assistant message and opens a new one;
    that makes the model regenerate instead of continuing. Prefer the native
    continue_final_message contract and verify the resulting prompt ends in
    the supplied prefix. Older tokenizers get a conservative suffix trim only
    when their rendered transcript contains that prefix verbatim.
    """

    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError("continuation messages must be a non-empty sequence")
    final = messages[-1]
    if not isinstance(final, dict) or _normalize_role(final.get("role")) != "assistant":
        raise ValueError("continuation transcript must end with an assistant message")
    messages = messages_as_words(tokenizer, messages)
    partial = str(messages[-1].get("content") or "")
    if not partial:
        raise ValueError("continuation assistant prefix must be non-empty")

    apply = tokenizer.apply_chat_template
    kwargs = {
        "tools": only_words(tools),
        "add_generation_prompt": False,
        "tokenize": False,
        "continue_final_message": True,
    }
    if enable_thinking is not None and template_supports_thinking(tokenizer):
        kwargs["enable_thinking"] = bool(enable_thinking)
    kwargs.update(_reasoning_effort_kwargs(tokenizer, reasoning_effort))
    try:
        rendered = str(
            apply(
                for_this_template(tokenizer, messages),
                **kwargs,
            )
        )
    except (TypeError, ValueError, KeyError, RuntimeError, AttributeError) as exc:
        fallback_kwargs = {
            "tools": only_words(tools),
            "add_generation_prompt": False,
            "tokenize": False,
        }
        if enable_thinking is not None and template_supports_thinking(tokenizer):
            fallback_kwargs["enable_thinking"] = bool(enable_thinking)
        fallback_kwargs.update(_reasoning_effort_kwargs(tokenizer, reasoning_effort))
        rendered = str(
            apply(
                for_this_template(tokenizer, messages),
                **fallback_kwargs,
            )
        )
        prefix_end = rendered.rfind(partial)
        if prefix_end < 0:
            # Chained to the render that sent us down the fallback: without it
            # the caller sees "prefix not preserved" and never learns which
            # template argument the tokenizer refused in the first place.
            raise ValueError(
                "chat template did not preserve the continuation prefix"
            ) from exc
        rendered = rendered[: prefix_end + len(partial)]

    # Some native templates trim their final-message marker, causing the
    # tokenizer's continuation implementation to rstrip the prefix as well.
    # Restore only those exact trailing bytes, never transformed content.
    stripped_partial = partial.rstrip()
    if (
        not rendered.endswith(partial)
        and stripped_partial
        and len(stripped_partial) < len(partial)
        and rendered.endswith(stripped_partial)
    ):
        rendered += partial[len(stripped_partial):]
    if not rendered.endswith(partial):
        raise ValueError("chat continuation template closed or transformed the assistant prefix")
    return rendered


def _leaves_its_channel_open(text: str, tokenizer: object) -> bool:
    """Whether ``text`` opens the model's private channel and does not close it, by the tokenizer's own markers."""
    opens = getattr(tokenizer, "think_start", None) or "<think>"
    closes = getattr(tokenizer, "think_end", None) or "</think>"
    return text.rfind(str(opens)) > text.rfind(str(closes))


def _the_generation_prompt_opens_the_channel(
    tokenizer: object,
    messages: object,
    prompt: str,
    *,
    tools: object,
    enable_thinking: bool | None,
    reasoning_effort: str | None,
) -> bool | None:
    """Whether the turn the template opened for her begins inside her private channel, read from what it appended.

    What the turn asked for is not the answer. Asked for nothing, her template opens the channel anyway: LIVE 17
    November 2026, 22:35, her tool loop logged "Native thinking None" over a prompt ending "<think>\\n". The
    channel had no bound, nothing split it, and the 456 tokens of her working ("Let me parse this. The user is
    saying: ...") came back as her reply. Where the appended part cannot be isolated, the request stands.
    """
    try:
        before = render_chat_template(
            tokenizer,
            messages,
            tools=tools,
            add_generation_prompt=False,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
    except (TypeError, ValueError, KeyError, RuntimeError, AttributeError) as exc:
        logger.debug("The turn's opening could not be isolated (%s); the request stands", exc)
        return enable_thinking
    if not prompt.startswith(before) or len(prompt) == len(before):
        return enable_thinking
    return _leaves_its_channel_open(prompt[len(before):], tokenizer)


def render_where_the_decode_begins(
    tokenizer: object,
    messages: object,
    *,
    tools: object = None,
    enable_thinking: bool | None = None,
    reasoning_effort: str | None = None,
    continuation: bool = False,
) -> tuple[str, bool | None]:
    """The prompt for a generation, and whether its decode begins inside the private channel.

    A continuation's decode begins where its assistant prefix ends: in the reply, unless the prefix itself
    opened the channel and left it open. Whether the template may think is a different question; the
    decode loop reads this answer to know which channel its first token is in. LIVE 16 November 2026,
    22:17: her reply was cut at "if 10:15 PM shouldn't be a", and its continuation ran with the channel
    taken as open. The 12 tokens that finished her sentence were read as private reasoning and dropped,
    the loop asked her for an answer it thought she had not begun, and she wrote the whole reply again
    after the cut.
    """
    if not continuation:
        prompt = render_chat_template(
            tokenizer,
            messages,
            tools=tools,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
        return prompt, _the_generation_prompt_opens_the_channel(
            tokenizer, messages, prompt, tools=tools, enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
        )
    prompt = render_chat_continuation_template(
        tokenizer, messages, tools=tools, enable_thinking=enable_thinking, reasoning_effort=reasoning_effort,
    )
    prefix = str(messages[-1].get("content") or "")  # type: ignore[index]  # checked by the render above
    return prompt, bool(enable_thinking) and _leaves_its_channel_open(prefix, tokenizer)


def normalize_chat_continuation_messages(
    messages: object,
    assistant_prefix: object,
) -> list[dict[str, Any]]:
    """Bind typed continuation state to the transcript reaching the model.

    Retries may rebuild the surrounding messages, but they may not silently
    turn an open assistant prefix back into a user-ended transcript. Normalize
    at the worker boundary, after upstream transforms, and never mutate the
    caller-owned message list.
    """

    partial = str(assistant_prefix or "")
    if not partial:
        raise ValueError("continuation assistant prefix must be non-empty")
    if not isinstance(messages, (list, tuple)) or not messages:
        raise ValueError("continuation messages must be a non-empty sequence")

    normalized: list[dict[str, Any]] = []
    for message in messages:
        if not isinstance(message, dict):
            raise ValueError("continuation messages must contain mappings")
        normalized.append(dict(message))

    if _normalize_role(normalized[-1].get("role")) == "assistant":
        normalized[-1]["role"] = "assistant"
        normalized[-1]["content"] = partial
    else:
        normalized.append({"role": "assistant", "content": partial})
    return normalized


def thinking_enabled_for_model(model_name: str | None) -> bool | None:
    """Reasoning-mode policy per lane. None means 'use the model's default'.

    Only the fast lanes are pinned. The Brainstem (background/reflex) and the
    1.5B Reflex fallback exist to answer quickly inside small budgets; the
    Cortex and Solver are where deliberation is the point, and they keep
    whatever the artifact ships with.
    """
    name = str(model_name or "").strip().lower()
    if not name:
        return None
    # Size labels are tokens, not substrings. ``7b in 27b`` is true, which
    # silently assigned every 27B cortex to the 7B fast policy.
    fast_size = re.search(r"(?<![0-9.])(?:1\.5|7|9)b(?![0-9])", name)
    if "brainstem" in name or fast_size is not None:
        return False
    # The lane, not the size label: the brainstem is a 27B now (Ternary
    # Bonsai 2, 2026-09-20), and a 27B label is what the cortex wears too.
    # Ask the registry which artifact holds the lane.
    if _is_the_brainstem_artifact(name):
        return False
    return None


def _is_the_brainstem_artifact(name: str) -> bool:
    """Whether ``name`` (a model name or path, lowercased) is the brainstem's artifact."""
    try:
        from core.brain.llm.model_registry import BRAINSTEM_MODEL
    # not a failure: the module is optional here, and its absence is the answer.
    except ImportError:  # pragma: no cover - the registry is always importable here
        return False
    artifact = str(BRAINSTEM_MODEL or "").strip().lower()
    if not artifact:
        return False
    tail = name.rstrip("/").rsplit("/", 1)[-1]
    return tail == artifact or name == artifact


_NON_THINKING_COGNITIVE_MODES = frozenset(
    {"reactive", "dormant", "fast", "quick"}
)
_THINKING_COGNITIVE_MODES = frozenset(
    {
        "deliberate",
        "dreaming",
        "slow",
        "deep",
        "reflective",
        "critical",
        "creative",
    }
)


def thinking_enabled_for_request(
    model_name: str | None,
    *,
    cognitive_mode: object = None,
) -> bool | None:
    """Select native reasoning from Aura's typed cognitive lane.

    CognitiveRouting and CognitiveEngine already select the computation. This
    carries that decision into tokenization without classifying prompt text or
    changing the content shown to the model. A fast-role model remains
    non-thinking even if a caller requests deliberation; role ownership wins.
    Unknown or absent modes preserve the prior artifact policy.
    """

    model_policy = thinking_enabled_for_model(model_name)
    if model_policy is False:
        return False

    mode = str(cognitive_mode or "").strip().lower()
    if mode in _NON_THINKING_COGNITIVE_MODES:
        return False
    if mode in _THINKING_COGNITIVE_MODES:
        return True
    return model_policy


def thinking_enabled_for_generation(
    model_name: str | None,
    *,
    cognitive_mode: object = None,
    final_user_surface: bool = False,
    answer_is_derived_here: bool = False,
) -> bool | None:
    """Resolve native thinking for the generation role, not only its depth.

    A clean user-surface job is the render stage of Aura's cognitive turn.
    CognitiveEngine, recurrence, retrieval, and the other reasoning owners
    have already selected the computation that reaches it. Opening a second
    private-thinking channel here makes that stream compete with the answer
    for the same deadline and token budget.

    The tokenizer's native ``enable_thinking=False`` contract closes that
    channel before decoding. This is typed execution-role control, not a text
    instruction, and templates that do not support it remain unchanged.

    That reasoning holds while the premise does: the answer was settled
    upstream and this stage renders it. Where no phase settled it — a rule to
    infer, an order to work out, a quantity nothing has computed — this stage
    is where the answer gets made, and a reasoning model does the reasoning
    either way. Closing the channel does not save the deadline then; it moves
    the search into the answer.

    LIVE, 2026-08-27: "45 becomes 15. 28 becomes 14. 66 becomes 22. What does
    91 become?" was answered four times, each time with the model's search
    visible in the reply and each time cut off before a conclusion: ratios,
    then digit sums, then digit parity, then the budget was gone. The private
    channel had been closed, so all of that arrived where the answer belonged.
    """

    if final_user_surface and not answer_is_derived_here:
        return False
    resolved = thinking_enabled_for_request(
        model_name,
        cognitive_mode=cognitive_mode,
    )
    # A False here has two very different authors, and treating them alike
    # forced a private channel onto a model pinned shut. Ask the same question
    # with no mode: if the model would think when nothing asked it to be fast,
    # the mode is what closed the channel and may be overruled below. If the
    # model says no on its own — the pinned fast lane, a template with no
    # channel — that is not a depth setting and stands.
    model_would_think = thinking_enabled_for_request(model_name) is not False
    if answer_is_derived_here and resolved is not True and model_would_think:
        # The mode says how deep to think. It does not say WHERE.
        #
        # `fast` resolves to False, and on a turn whose answer is worked out
        # in this call that does not buy a shorter turn — it moves the search
        # out of the private channel and into the reply. LIVE, 2026-09-08:
        # "Native thinking False (surface=True floor=1024 mode=fast)", and the
        # visible draft began "We need answer user's question. Need", was
        # rejected as an internal prompt leak, and the person was told the
        # runtime could not get to an answer.
        #
        # Affordable to open because the channel is bounded now: it takes half
        # of the same budget the answer is written from and the decoder closes
        # it there (core/brain/llm/a_bounded_private_channel.py). Before that
        # bound this branch would have been a way to spend a whole turn
        # thinking, which is why it waited for one.
        return True
    if answer_is_derived_here and resolved is None:
        # None means "whatever the artifact ships with", and every consumer
        # downstream reads ``native_thinking is True``. So an unresolved
        # request becomes a decoded private channel that nothing is told to
        # split: the marker is authoritative, but when the budget runs out
        # before ``</think>`` there is no marker, and the whole private
        # channel is handed over as the answer.
        #
        # LIVE, 2026-08-27: "We need answer user's puzzle. Need use tool?
        # User asks sequence: 45->15 ..." reached the surface validator, which
        # rejected it, correctly, as an internal prompt leak. The turn had
        # asked for the model's default and nobody resolved what that was.
        #
        # A turn where the answer is made here is asked explicitly. Then the
        # splitter is told the truth, the reserve covers the channel, and a
        # generation that ends mid-thought reports no surface instead of
        # publishing the thinking.
        return True
    return resolved


def answer_is_derived_for_generation(
    *,
    completion_floor: object,
    budget_tokens: object,
    model_name: str | None = None,
    seconds_remaining: object = 0.0,
) -> bool:
    """Whether this model call owns unresolved answer computation.

    This decision used to live only inside the worker, after the answer clock
    had already priced the call. The clock therefore paid for private thinking
    on calls where the worker would explicitly disable it. Keeping the typed
    decision here lets admission and execution resolve the same generation
    role without inspecting or modifying prompt text.
    """

    try:
        from core.brain.llm.a_bounded_private_channel import the_channel_budget_for
        from core.runtime.structured_input import A_CLOSED_QUESTIONS_FLOOR

        floor = int(completion_floor or 0)
        budget = int(budget_tokens or 0)
        remaining = float(seconds_remaining or 0.0)
    except (ImportError, TypeError, ValueError) as exc:
        logger.debug(
            "%s unavailable (%s: %s); the private-channel budget is not applied to this turn",
            "the_channel_budget_for",
            type(exc).__name__,
            exc,
        )
        return False
    # Whether the answer is worked out here is a property of the REQUEST. A
    # closed question answered once carries the base floor; anything above it
    # is work the request named and nothing upstream has done.
    if floor <= A_CLOSED_QUESTIONS_FLOOR:
        return False
    # This is the role question and only the role question. It used to be
    # vetoed by affordability — "zero is a real answer, meaning this turn
    # cannot afford to think privately and nothing should open the channel"
    # — on the premise that a shut channel costs nothing. It costs the turn:
    # the model reasons either way, and shut, it reasons in the reply and
    # spends the whole budget there (LIVE, 2026-08-27 and 2026-09-15). The
    # channel's size is the owner's question, asked with the clock, and it
    # answers with a bound the decoder holds rather than with a veto.
    if remaining <= 0.0 or budget <= 0:
        return True
    return (
        the_channel_budget_for(
            max_tokens=budget,
            seconds_left=remaining,
            answer_floor=floor,
            model=str(model_name or ""),
        )
        > 0
    )


class NativeThinkingChannels(NamedTuple):
    reasoning: str
    surface: str
    boundary_closed: bool


def split_native_thinking_generation(
    generated_text: object,
    *,
    native_thinking: bool,
) -> NativeThinkingChannels:
    """Split a continuation of a template-opened native thinking channel.

    Qwen's thinking template ends the prompt with ``<think>\n``. The opening
    marker is absent from generated text; only the eventual ``</think>`` is
    emitted. Until that typed boundary arrives, no generated byte belongs to
    the user surface.
    """

    text = str(generated_text or "")
    close_marker = "</think>"
    boundary = text.find(close_marker)
    # A tokenizer can accept ``enable_thinking=False`` yet still leave the
    # assistant turn inside its native thinking channel.  In that case the
    # opening tag belongs to the rendered prompt, not the generated bytes, so
    # the first evidence available to the worker is the closing marker.  The
    # marker is authoritative regardless of the requested mode: bytes before
    # it are private-channel bytes and must never become the user surface.
    if boundary >= 0:
        reasoning = text[:boundary].removeprefix("<think>").strip()
        surface = text[boundary + len(close_marker) :].lstrip("\r\n")
        reasoning, surface = _the_thoughts_own_end(reasoning, surface)
        return NativeThinkingChannels(reasoning, surface, True)

    # A template that leaves the channel to the model has it write the opening tag itself. LIVE 23 December 2026 a small
    # model opened it so, ran out of tokens in it, and 399 characters of its working were sent as her reply.
    if not native_thinking and not text.lstrip().startswith("<think>"):
        return NativeThinkingChannels("", text, True)

    reasoning = text.lstrip().removeprefix("<think>").lstrip("\r\n")
    return NativeThinkingChannels(reasoning, "", False)


#: A reply that opens by going on with a sentence: a lowercase word, or a comma, a colon, a closing bracket or a dash.
_GOES_ON_WITH_A_SENTENCE = re.compile(r"^(?:[a-z]|[,;:)\]\u2014\u2013-]\s)")
_A_SENTENCE_ENDS = re.compile(r"[.!?\u2026][\"'\u201d\u2019)*_]*(?:\s+|$)")


def _the_thoughts_own_end(reasoning: str, surface: str) -> tuple[str, str]:
    """The private channel and the reply, with the end of a sentence the private channel was closed in the middle of
    given back to it. The decoder closes the channel at its budget whatever the model was saying there, and the model
    finishes that sentence after the close: LIVE 22 October 2026 a remark of hers began "move here: it's been building
    this long, careful, empathetic tour". A reply that starts a sentence of its own, or has nothing after the end of the
    one it goes on with, is left as it is."""
    if not reasoning or _A_SENTENCE_ENDS.search(reasoning[-3:] + " ") or not _GOES_ON_WITH_A_SENTENCE.match(surface):
        return reasoning, surface
    end = _A_SENTENCE_ENDS.search(surface)
    if end is None or not surface[end.end():].strip():
        return reasoning, surface
    return f"{reasoning} {surface[:end.end()].strip()}", surface[end.end():].lstrip()


def _uses_grok_chat_template(model_name: str | None) -> bool:
    return "grok" in str(model_name or "").strip().lower()


def _format_grok_messages(
    messages: Iterable[dict[str, str]],
    *,
    require_json: bool = False,
) -> str:
    prompt_parts: list[str] = []

    for message in messages:
        content = str(message.get("content", "") or "").strip()
        if not content:
            continue
        role = _normalize_role(message.get("role"))
        if role == "system":
            label = "System"
        elif role == "assistant":
            label = "Assistant"
        else:
            label = "Human"
        prompt_parts.append(f"{label}: {as_words(content)}<|separator|>\n\n")

    prompt_parts.append("Assistant:")
    if require_json:
        prompt_parts.append("\n```json\n{\n")
    return "".join(prompt_parts)


def chatml_prompt_chars(system_prompt: str, messages: Iterable[dict[str, Any]]) -> int:
    """What :func:`format_chatml_messages` will make of these, in characters.

    The prompt fitter budgets message content; the client measures the
    rendered prompt against its prefill ceiling. The difference is the
    markup — a role header and a close per message, the assistant opener,
    the identity guard — and on 2026-09-16 it was 3,547 characters: a
    47,224-char plan the fitter passed became a 50,771-char prompt the
    client cut. The same arithmetic on both sides, from one place.
    """
    total = 0
    rendered = list(messages)
    if system_prompt and not any(
        _normalize_role(m.get("role")) == "system" for m in rendered if isinstance(m, dict)
    ):
        rendered = [{"role": "system", "content": str(system_prompt)}, *rendered]
    for message in rendered:
        if not isinstance(message, dict):
            continue
        content = str(message.get("content", "") or "").strip()
        if not content:
            continue
        role = _normalize_role(message.get("role"))
        total += len(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    total += len("<|im_start|>assistant\n")
    return total


def format_chatml_messages(
    messages: Iterable[dict[str, str]],
    *,
    require_json: bool = False,
    model_name: str | None = None,
) -> str:
    """Serialize messages using the ChatML/Qwen instruct format."""
    if _uses_grok_chat_template(model_name):
        return _format_grok_messages(messages, require_json=require_json)

    prompt_parts: list[str] = []

    for message in messages:
        content = str(message.get("content", "") or "").strip()
        if not content:
            continue
        role = _normalize_role(message.get("role"))
        prompt_parts.append(f"<|im_start|>{role}\n{as_words(content)}<|im_end|>\n")

    prompt_parts.append("<|im_start|>assistant\n")
    if require_json:
        prompt_parts.append("```json\n{\n")

    return "".join(prompt_parts)


def format_chatml_prompt(
    prompt: str,
    system_prompt: str | None = None,
    *,
    model_name: str | None = None,
) -> str:
    messages: list[dict[str, str]] = []
    if system_prompt and str(system_prompt).strip():
        messages.append({"role": "system", "content": str(system_prompt).strip()})
    messages.append({"role": "user", "content": str(prompt or "")})
    return format_chatml_messages(messages, model_name=model_name)
