"""Conversational Synthesis Layer
Transforms tool outputs into natural, engaging dialogue
"""
import ast
import logging
import operator
import re
from collections.abc import Callable
from typing import Any

from core.conversation.asked_scale import answers_the_scale_it_was_asked_for
from core.conversation.response_reliability import (
    assess_user_facing_reply,
    normalize_user_facing_format,
    occluded_screen_view_floor,
    own_source_excerpt_floor,
    repair_instruction_shape,
    requested_exact_reply_target,
)
from core.conversation.word_markers import names_any
from core.runtime.errors import record_degradation
from core.runtime.structured_input import looks_like_learning_resource_bundle

logger = logging.getLogger("Aura.Conversation")

_IDENTITY_ANCHOR = "Aura Luna is the local cognitive runtime."


def get_identity_lock(*, refresh: bool = False) -> str:
    """Return a factual anchor for callers with a worded task contract."""
    if refresh:
        from core.identity.live_revision import live_identity

        live_identity().refresh()
    return _IDENTITY_ANCHOR


def reload_identity_lock() -> str:
    """Refresh identity from a synchronous caller."""
    return get_identity_lock(refresh=True)


def __getattr__(name: str) -> Any:
    if name == "IDENTITY_LOCK":
        return get_identity_lock()
    raise AttributeError(name)


#: A leaked speaker label at the very front of a reply.
#
# The colon used to be OPTIONAL, which made the pattern match the bare word
# as well as the label — so any reply that legitimately BEGAN with one of
# these words lost that word. Measured live 2026-08-04: a screen reading
# that opened "aura-launcher is in front, showing …" was served as
# "-launcher is in front, showing …", and "Aura Zenith is in front" would
# have lost her own name the same way.
#
# A speaker label announces a turn: it is followed by a colon, or by the
# chat-template marker that already identifies it. A word followed by the
# rest of a sentence is just the sentence.
_LEADING_ROLE_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"<\|im_start\|>\s*(?:assistant|aura|user|human|system)\b\s*[:：]?\s*"
    r"|(?P<role>assistant|aura|user|human)\s*[:：]\s*"
    r")",
    re.IGNORECASE,
)
_INLINE_ROLE_BOUNDARY_PATTERNS = (
    re.compile(r"(?is)<\|im_start\|>\s*(?:user|human|assistant|system|aura)\b.*$"),
    re.compile(r"(?is)<\|im_end\|>.*$"),
)

_SAFE_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_SAFE_UNARYOPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
def strip_role_artifacts(text: str, said: str = "") -> str:
    """Remove leaked chat-role labels and one-turn continuation artifacts. ``said`` is what the person asked: a speaker
    they named is theirs (core/utils/whose_turn_a_label_opens.py)."""
    if not text:
        return text

    cleaned = str(text).strip()
    if not cleaned:
        return cleaned

    # Leading role labels are often useful answers wearing the wrong hat:
    # "User: 180" should become "180", not an empty response.
    from core.runtime.what_this_turn_asks import words_of_this_turn
    from core.utils.whose_turn_a_label_opens import (
        roles_spoken_of,
        where_another_turn_begins,
        without_a_label_left_at_the_end,
    )

    spoken_of = roles_spoken_of(said or words_of_this_turn())
    as_written = cleaned
    for _ in range(3):
        leading = _LEADING_ROLE_PREFIX_RE.match(cleaned)
        if leading is None or (leading["role"] or "").casefold() in spoken_of:
            break
        cleaned = cleaned[leading.end():].lstrip()
    labelled = cleaned != as_written

    # Inline role labels mean the model started simulating the next turn.
    for pattern in _INLINE_ROLE_BOUNDARY_PATTERNS:
        cleaned = pattern.sub("", cleaned).strip()

    cleaned = cleaned[:where_another_turn_begins(cleaned, spoken_of)].strip()
    cleaned = without_a_label_left_at_the_end(cleaned, spoken_of).strip()
    # Quotes come round a whole reply when it is written out as a line of a transcript, "Aura: "Hello."", and go with the
    # label. Without one they are the reply's: of 541 published replies 31 had been asked for in quotes, and lost them.
    from core.utils.text_after_removal import without_wrapping_quotes

    return without_wrapping_quotes(cleaned) if labelled else cleaned


#: A chat-role label that leaked into the reply: at the start of the text or a
#: line, or immediately after a sentence ends. The bare English words "user"
#: and "assistant" are not this (CP126 764dc127).
_ROLE_LABEL_LEAK_RE = re.compile(
    r"(?im)(?:^|(?<=[.!?])\s+)\s*(?:user|assistant|human|system)\s*[:：]",
)

#: Assessment reasons that say the reply is wrong, missing, or overclaiming.
#: Length is evidence about verbosity; it cannot redeem any of these
#: (CP126 28b07881).
_LENGTH_CANNOT_REDEEM_PREFIXES = (
    "missing_",
    "unsupported_",
    "unfounded_",
    "ungrounded_",
    "off_topic",
    "fabricated_",
    "corrupted_",
    "empty_",
    "internal_",
)
_LENGTH_CANNOT_REDEEM_REASONS = frozenset(
    {
        "arithmetic_answer_missing",
        "final_answer_missing",
        "direct_answer_deflection",
        "detail_request_deflection",
        "dialogue_derailment",
        "vague_status_derailment",
        "truncated_tail",
        "incomplete_code_response",
        "escaped_control_artifact",
        "foreign_name_intrusion",
        "unexpected_cjk_intrusion",
        "borrowed_owner_first_person_speech",
        "backend_symbolic_surface_leak",
        "format_meta_artifact",
    }
)


#: Deliberately narrow: a replacement for the real detector has to be a floor,
#: not a rival. Each of these is corruption no fluent reply produces.
_LOCAL_CORRUPTION_TESTS: tuple[tuple[str, "re.Pattern[str]"], ...] = (
    ("repeated_letter_run", re.compile(r"([a-zA-Z])\1{3,}")),
    ("consonant_run", re.compile(r"(?i)[bcdfghjklmnpqrstvwxz]{6,}")),
    ("replacement_char", re.compile("�")),
    ("control_char", re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")),
)


def _locally_corrupted_language(text: str) -> bool:
    """Unmistakable corruption, detectable without importing anything.

    Used only when the real detector is unavailable (CP126 dc49109c). It must
    not fire on ordinary prose — a false positive here replaces a good answer
    with a canned floor, which is the failure this whole module guards against.
    """
    candidate = str(text or "")
    if not candidate:
        return False
    # Corrupted LANGUAGE. Inside a fence there is no language to corrupt: a
    # base64 blob, a hex digest or an identifier is a legitimate run of
    # consonants, and reading one as damage replaced a correct code answer
    # with the canned floor this module exists to avoid.
    if "```" in candidate:
        candidate = "\n".join(candidate.split("```")[::2])
        if not candidate.strip():
            return False
    return any(pattern.search(candidate) for _name, pattern in _LOCAL_CORRUPTION_TESTS)


def _length_cannot_redeem(reason: str) -> bool:
    """Whether a soft-failure reason survives the reply simply being long."""
    text = str(reason or "")
    return text in _LENGTH_CANNOT_REDEEM_REASONS or text.startswith(
        _LENGTH_CANNOT_REDEEM_PREFIXES
    )


_MAX_EXPR_DEPTH = 32
_MAX_EXPR_MAGNITUDE = 1e12


def _safe_eval_expr(node: ast.AST, _depth: int = 0) -> float:
    # Bound recursion depth so a deeply nested expression cannot exhaust the
    # stack before the operator whitelist rejects it.
    if _depth > _MAX_EXPR_DEPTH:
        raise ValueError("expression too deeply nested")
    if isinstance(node, ast.Expression):
        return _safe_eval_expr(node.body, _depth + 1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        # Reject oversized literals before they enter big-integer arithmetic.
        if isinstance(node.value, bool) or abs(node.value) > _MAX_EXPR_MAGNITUDE:
            raise ValueError("operand out of range")
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARYOPS:
        return _SAFE_UNARYOPS[type(node.op)](_safe_eval_expr(node.operand, _depth + 1))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _safe_eval_expr(node.left, _depth + 1)
        right = _safe_eval_expr(node.right, _depth + 1)
        if isinstance(node.op, ast.Pow) and abs(right) > 8:
            raise ValueError("exponent too large")
        result = _SAFE_BINOPS[type(node.op)](left, right)
        if abs(result) > _MAX_EXPR_MAGNITUDE * _MAX_EXPR_MAGNITUDE:
            raise ValueError("result out of range")
        return result
    raise ValueError("unsafe expression")


def _format_number(value: float) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return f"{value:.8g}"


def _hers() -> bool:
    """A floor answers a person's words; on a turn of hers nobody said any. Its words are what she saw and heard
    (core/conversation/session_scope.py)."""
    from core.conversation.session_scope import is_her_own_turn

    return is_her_own_turn()


def _format_direct_answer(q: str, answer: str) -> str:
    lower = q.lower()
    if "<answer>" in lower or "answer tag" in lower or "answer tags" in lower:
        return f"<answer>{answer}</answer>"
    return answer


def verified_answer_floor(user_message: str) -> str:
    """An answer that was READ rather than generated, or "".

    Every floor here answers from evidence on disk or in live state, carries
    where it came from, and says plainly when it cannot read — none of them
    needs the model.

    Public and shared on purpose. These used to be reachable only from
    _direct_answer_floor, which is on the synthesis lane. A turn that went to
    full cognition could not see them, so "show me a piece of your code you
    find interesting" was answered "I couldn't get a clear enough answer
    together" while a correctly-cited, disk-read excerpt sat one call away
    (live 2026-08-03). The floors were never the problem; being invisible to
    the other lane was. Anything added here is answerable from BOTH lanes.
    """

    q = re.sub(r"\s+", " ", str(user_message or "").strip())
    if not q or _hers():
        return ""

    # "Show me your actual code" is answerable from the source tree. Left to
    # the model it produced a transformer pipeline that exists in no file here
    # and a claim about multiple GPUs on a one-GPU laptop.
    own_source = own_source_excerpt_floor(q)
    if own_source:
        return own_source

    # "What's behind your window?" is answerable from the window layout. Left
    # to the model it said "There's nothing there", then "I'm not afraid. Are
    # you?", then invented circuitry and data centers.
    occluded = occluded_screen_view_floor(q)
    if occluded:
        return occluded

    return ""


def _direct_answer_floor(user_message: str) -> str:
    """Return a reliable answer for unambiguous tiny factual/math turns."""
    q = re.sub(r"\s+", " ", str(user_message or "").strip())
    lower = q.lower()
    if not lower or _hers():
        return ""

    exact_target = requested_exact_reply_target(q)
    if exact_target:
        return exact_target

    # CP126 363c5ab7 / 46707424: a status question used to receive a fixed
    # claim that attention was steady and the thread intact, consulting no
    # live cognition, continuity or health evidence. That IS the live
    # false-self-report defect this campaign was opened to remove: the
    # sentence was true-sounding and unmeasured. A status turn now falls
    # through to real cognition, which can consult the actual health surface.

    read = verified_answer_floor(q)
    if read:
        return read

    # CP126 8b28006a: a phrase match used to return a stale, hardcoded claim
    # that live API parity and autonomous email/Reddit follow-through had been
    # verified — independent of any current artifact or runtime receipt. A
    # claim about what was verified has to come from the verification record,
    # not from a string literal that ages silently.

    expr_match = re.search(r"what\s+is\s+([0-9][0-9\s+\-*/().^]*[0-9])\s*\??$", lower)
    if expr_match:
        expr = expr_match.group(1).replace("^", "**")
        # Bound the expression length before parsing so a pathological input
        # cannot spend parser/big-int time before the operator checks apply.
        if len(expr) <= 128 and re.fullmatch(r"[0-9\s+\-*/().*]+", expr):
            try:
                return _format_number(_safe_eval_expr(ast.parse(expr, mode="eval")))
            except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError) as _exc:
                logger.debug("Suppressed %s in core.synthesis: %s", type(_exc).__name__, _exc)

    # CP126 ea5bfe88: anchored at the end, so this cannot fire on the first
    # two terms of a much longer expression that the bounded parser above
    # already refused — answering "1+1...+1" (200 terms) with "2".
    sum_match = re.fullmatch(
        r"(?:what is|sum of)\s+([0-9]{1,18})\s*\+\s*([0-9]{1,18})\s*\??", lower
    )
    if sum_match:
        return str(int(sum_match.group(1)) + int(sum_match.group(2)))

    sqrt_match = re.search(r"square root of\s+([0-9]+)", lower)
    if sqrt_match:
        import math

        return _format_direct_answer(q, _format_number(math.sqrt(int(sqrt_match.group(1)))))

    factorial_match = (
        re.search(r"factorial\s+of\s+([0-9]+)", lower)
        or re.search(r"([0-9]+)\s*factorial", lower)
        or re.search(r"\b([0-9]+)\s*!", lower)
    )
    if factorial_match:
        import math

        n = int(factorial_match.group(1))
        if 0 <= n <= 12:
            return _format_direct_answer(q, str(math.factorial(n)))

    apple_match = re.search(r"have\s+([0-9]+)\s+apples?.*eat\s+([0-9]+)", lower)
    if apple_match:
        remaining = int(apple_match.group(1)) - int(apple_match.group(2))
        noun = "apple" if remaining == 1 else "apples"
        return _format_direct_answer(q, f"{remaining} {noun}.")

    # CP126 15bc35b7: what stood here was a hand-authored answer bank —
    # Hamlet, the capital of France, "name three programming languages",
    # "translate good morning", a canned essay on friendship, and prepared
    # responses to specific evaluation prompts about Reddit follow-through and
    # async-chat debugging. Every one of those inflates a proof battery
    # without measuring the model at all: the score reflects whether the
    # question matched a branch, not whether Aura can answer it.
    #
    # Deterministic COMPUTATION above (arithmetic, factorial, square root,
    # the apples word problem) stays, because it is a real tool producing a
    # real result. A stored answer to a knowledge question is not a tool.
    return ""


def _creative_response_floor(user_message: str) -> str:
    """No creative floor exists.

    CP126 15bc35b7: a stored poem answered "short poem about the ocean" and a
    stored joke answered "short joke" — a creativity benchmark scored against
    two string literals. There is no deterministic floor for creative work,
    because creative work is exactly what a floor cannot supply.
    """
    return ""


def deterministic_user_facing_floor(user_message: str) -> str:
    """Return only exact deterministic floors, never conversational filler."""
    if _hers() or looks_like_learning_resource_bundle(str(user_message or "")):
        return ""
    return _direct_answer_floor(user_message) or _creative_response_floor(user_message)


_LOW_SIGNAL_REPLY_RE = re.compile(
    r"^\s*(?:here(?:'s| is| you go)|sure|certainly|of course|okay|ok|done|"
    r"i can do that|let me|one moment)[\s:.,!;-]*$",
    re.IGNORECASE,
)

_BROKEN_LANE_REPLY_RE = re.compile(
    r"(dropped the heavy reasoning lane|deeper lane recovers|lighter mode|"
    r"cortex (?:is catching up|hit turbulence)|reasoning engine hit|thinking engine hit|"
    r"deeper processing is taking longer|keeping the turn alive|try (?:me|it|that) again|"
    r"send (?:it|your message) again|couldn'?t respond properly|"
    r"under load right now|holding (?:it|this|the thread) while i recover|"
    r"hold on\s*[—-]\s*i'?m still finishing|still finishing the last turn|"
    r"let me regroup|my deeper processing)",
    re.IGNORECASE,
)


def _conversation_response_floor(user_message: str) -> str:
    lower = re.sub(r"\s+", " ", str(user_message or "").strip().lower())
    if not lower or _hers():
        return ""
    asks_state = any(
        phrase in lower
        for phrase in (
            "how are you",
            "how are you doing",
            "how's it going",
            "how are things",
            "feeling better",
            "you ok",
            "you okay",
            "how's your mind feeling",
            "how is your mind feeling",
        )
    )
    if asks_state:
        return (
            "I'm here, awake, and with you. A little noisy around the edges, "
            "but steady enough to answer clearly."
        )
    return ""


def stabilize_user_facing_response(text: str, user_message: str = "") -> str:
    """Shared final cleanup for user-visible conversational text."""
    cleaned = normalize_user_facing_format(strip_role_artifacts(text, user_message))
    if user_message:
        shaped = repair_instruction_shape(user_message, cleaned)
        cleaned = normalize_user_facing_format(strip_role_artifacts(shaped, user_message))
    # If the response contains code blocks, JSON/brackets, or multiple newlines,
    # we preserve the formatting (newlines/indentation) instead of folding whitespace.
    if "```" in cleaned or "{" in cleaned or "[" in cleaned or "\n" in cleaned:
        cleaned = cleaned.strip()
    else:
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
    # A number on the scale the message asked to be answered on is the answer,
    # however short it is. Asked "from -1 to 1", her cortex answers "0.3", and
    # three characters read below as broken output and were replaced by the
    # canned "I'm here, awake, and with you": on the reports-ground run of 27
    # September a third of her answers reached the instrument as that sentence
    # or another that held no number. See core/conversation/asked_scale.py.
    if user_message and answers_the_scale_it_was_asked_for(user_message, cleaned):
        return cleaned
    assessment = assess_user_facing_reply(user_message, cleaned)
    if assessment.retryable:
        # CP126 28b07881: length alone used to buy a soft-failing reply a pass
        # — eighty characters and twelve words preserved it regardless of what
        # was wrong with it. Length is evidence about verbosity and nothing
        # else, so it cannot redeem a reply that is missing the answer, is
        # off-topic, or makes an unsupported claim. Those reasons now veto the
        # preservation outright; length still protects a merely blunt or terse
        # reply from being replaced by a canned floor, which is the "slop"
        # this branch exists to prevent.
        unredeemable = any(
            _length_cannot_redeem(reason) for reason in assessment.reasons
        )
        preserve_substantive_soft_failure = bool(
            not assessment.hard_failure
            and not unredeemable
            and len(cleaned) >= 80
            and len(cleaned.split()) >= 12
        )
        if not preserve_substantive_soft_failure:
            floor = deterministic_user_facing_floor(user_message)
            if floor:
                return floor
    low_signal = bool(_LOW_SIGNAL_REPLY_RE.fullmatch(cleaned or ""))
    broken_lane = bool(_BROKEN_LANE_REPLY_RE.search(cleaned or ""))
    corrupted_language = False
    try:
        from core.phases.dialogue_policy import contains_corrupted_language

        corrupted_language = contains_corrupted_language(cleaned)
    except (ImportError, AttributeError, TypeError, ValueError) as _corrupt_exc:
        # CP126 dc49109c: an unavailable detector used to mean "clean", so
        # every corrupted reply passed for as long as the import was broken —
        # an absent check reported as a passed one. Falling closed is wrong
        # too: it would replace coherent output whenever a dependency moved.
        # So the check degrades to a local one that needs no imports and only
        # fires on unmistakable corruption.
        corrupted_language = _locally_corrupted_language(cleaned)
        record_degradation(
            "synthesis",
            _corrupt_exc,
            severity="warning",
            action=(
                "corruption-language check unavailable; fell back to the local "
                f"heuristic (corrupt={corrupted_language})"
            ),
        )

    # A response is only genuinely broken if it's empty, very short, a known
    # low-signal phrase, a broken-lane boilerplate leak, or corrupted text.
    # Substantive, coherent model output (>= 40 chars, >= 8 words) should
    # NEVER be replaced by a canned floor — that's the #1 source of "slop".
    genuinely_broken = (
        not cleaned
        or len(cleaned) < 4
        or low_signal
        or broken_lane
        or corrupted_language
    )

    conversational = _conversation_response_floor(user_message)
    if conversational and genuinely_broken:
        return conversational

    floor = _direct_answer_floor(user_message)
    if floor:
        # CP126 764dc127: this tested for the bare words "user" and
        # "assistant" anywhere in the reply, so "the user table has 40 rows"
        # and "my assistant will call you" were discarded and replaced by the
        # canned floor. The words were standing in for a role-label LEAK,
        # which is a structural artifact — "User:" at a line start or after a
        # sentence — not an English word.
        if (
            genuinely_broken
            or _ROLE_LABEL_LEAK_RE.search(cleaned)
            or (
                len(cleaned.split()) <= 4
                and cleaned.rstrip(" .!?") != floor.rstrip(" .!?")
            )
        ):
            return floor
        # If the model gave a substantive response (>= 40 chars), keep it.
        # Only override for truly thin/broken output, not for richer phrasing.

    creative = _creative_response_floor(user_message)
    if creative:
        lowered = cleaned.lower()
        if (
            genuinely_broken
            or "user" in lowered
            or "assistant" in lowered
            or any(
                marker in lowered
                for marker in (
                    "not sure what poetry",
                    "can't write",
                    "cannot write",
                    "just noise",
                )
            )
        ):
            return creative
    return cleaned

# Meta-commentary and Tech-leak patterns to strip from output
META_PATTERNS = [
    r"### RESPONSE EXAMPLE.*?\n(?:.*?\n)*?Aura:\s*.*?\n",
    r"Aura:\s*\"Hello\?\"\n",
    r"### (?:INTERNAL|AGENTIC|CORE) STATE.*?\n",
    r"\[VOICE\].*?\n",
    r"--- USER: Objectives:.*?\n",
    r"Aura:\s*Hey! How\'s it going\?",
    r"Aura:\s*Hello! Is there anything specific you\'d like to discuss\?",
    r"Aura:\s*Hey there! I\'m just here for a chat\.",
    r"(?im)^### \d+\. FINAL ANSWER.*$",
    r"(?im)^Final Answer:.*$",
]

#: Where one sentence or line ends and the next begins; captured, so a rebuilt reply keeps its own breaks.
_SENTENCE_BREAK_RE = re.compile(r"((?<=[.!?])\s+|\n)")


def _each_sentence_judged(text: str, judged: Callable[[str], str | None]) -> str:
    """Her reply with each sentence of its prose as ``judged`` returns it, None taking the sentence out, and every
    break she wrote kept where it was. Fenced code is not prose and is not read.

    These rebuilds joined what was left with single spaces: a reply with one banned phrase lost every line break it
    had, and the code in it lost its indentation. A sentence taken out takes its own break with it, and a line break
    it ended on passes to the sentence before it, so a list keeps its lines.
    """
    from core.conversation.response_reliability import apply_outside_fenced_code

    def _rebuilt(prose: str) -> str:
        parts = _SENTENCE_BREAK_RE.split(prose)
        kept: list[list[str]] = []
        changed = False
        for sentence, ending in zip(parts[0::2], [*parts[1::2], ""], strict=True):
            now = judged(sentence) if sentence.strip() else sentence
            if now is None:
                changed = True
                if "\n" in ending and kept and "\n" not in kept[-1][1]:
                    kept[-1][1] = ending
                continue
            changed = changed or now != sentence
            kept.append([now, ending])
        return "".join(sentence + ending for sentence, ending in kept).strip() if changed else prose

    return apply_outside_fenced_code(text, _rebuilt)


def _remove_whole_sentences(text: str, pattern: str) -> str:
    """Delete the sentences a banned pattern lands in, never a fragment of one.

    CP126 a9dce7f9. These patterns were ``re.sub``'d straight out of free text.
    Removing "as a language model" from "it is wrong to claim that as a language
    model I lack any inner state" leaves a sentence that says the opposite of
    what was written, and removing "how can I assist you" from the middle of a
    clause leaves ungrammatical debris the user then reads.

    Deleting the whole sentence cannot invert a claim: the sentence either
    survives intact or it is gone. If every sentence matches, the text is
    boilerplate end to end and the empty result is the honest one — the callers
    treat an empty scrub as a failed response and regenerate.
    """
    if not text:
        return text
    compiled = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
    if not compiled.search(text):
        return text

    return _each_sentence_judged(text, lambda sentence: None if compiled.search(sentence) else sentence)


#: A telemetry value is a short token run, not prose. Ten words is comfortably
#: above every internal-state line the runtime emits and comfortably below a
#: sentence a user would want to keep.
_META_VALUE_MAX_WORDS = 10

#: Letters and spaces only. "[Persona Instruction Start]" qualifies;
#: "[a_1 + a_2]", "[x, y]" and "[12]" do not.
_META_BRACKET_INNER_RE = re.compile(r"[A-Za-z]+(?:[ \-][A-Za-z]+)*")


def _is_meta_bracket_line(stripped: str) -> bool:
    """Whether a fully bracketed line is runtime annotation rather than content.

    ``[1] Ratcliffe 2021`` and ``[x, y]`` are answers. ``[Persona Instruction
    Start]`` is annotation. The difference is that annotation is a bracketed
    phrase of words — not a citation marker, not notation, not a list item
    (CP126 be015b5a).
    """
    if not (stripped.startswith("[") and stripped.endswith("]")):
        return False
    inner = stripped[1:-1].strip()
    if not inner:
        return False
    # Annotation is a short phrase of plain words. Anything carrying digits,
    # operators, separators or identifier punctuation is notation, a citation
    # or a list — content the user asked for.
    if not _META_BRACKET_INNER_RE.fullmatch(inner):
        return False
    return len(inner.split()) <= _META_VALUE_MAX_WORDS


def _is_meta_hallmark_line(
    stripped: str, up_stripped: str, hallmarks: list[str]
) -> bool:
    """Whether a ``KEY: value`` line is a telemetry field rather than an answer.

    ``GOAL: ship by Friday`` in a plan the user asked for and ``GOAL: analyzing
    architectural bottlenecks`` from the internal state block look the same to a
    prefix test. What separates them is that a telemetry value is short and
    contains no sentence (CP126 be015b5a).
    """
    matched = next((h for h in hallmarks if up_stripped.startswith(h)), None)
    if matched is None:
        return False
    value = stripped[len(matched):].strip()
    if not value:
        return True
    # A value that runs into sentences is answer content wearing a heading.
    if any(terminator in value for terminator in (". ", "? ", "! ")):
        return False
    if value.endswith((".", "?", "!")) and len(value.split()) > 3:
        return False
    return len(value.split()) <= _META_VALUE_MAX_WORDS


def strip_meta_commentary(text: str, said: str = "") -> str:
    """Remove meta-commentary, tech leaks, and narration from response text. ``said`` is what the person asked."""
    from core.utils.labels_of_her_instructions import is_one_of_hers

    if not text:
        return text
    text = strip_role_artifacts(text, said)
    lines = text.split('\n')
    cleaned_lines = []
    
    # Hallmark keys that indicate a metadata line
    hallmarks = [
        "DOMAIN:", "STRATEGY:", "COMPLEXITY:", "FAMILIARITY:", "CONVICTION:", 
        "PRIOR BELIEFS:", "GOAL:", "INTERNAL STATE:", "AGENTIC STATE:", 
        "EXPECTATION:", "OBJECTIVES:", "NEXT STEPS:", "VOICE:", "MOOD:",
        "TONE:", "CONTEXT:", "PERSONA:", "IDENTITY:", "DRIVE:"
    ]
    
    in_block = False
    for line in lines:
        stripped = line.strip()
        if not stripped:
            # A blank line ENDS an internal-state block. This must be handled
            # here — the later in_block exit check never saw blank lines
            # (they were consumed first), so the block flag stayed active and
            # silently discarded all subsequent VALID answer content until the
            # next header appeared.
            if in_block:
                in_block = False
                continue
            if not cleaned_lines:
                continue
            cleaned_lines.append(line)
            continue
            
        up_stripped = stripped.upper()
        
        # 1. Block detection (Markdown headers for state)
        if stripped.startswith('###') and names_any(up_stripped, ["STATE", "INTERNAL", "MONOLOGUE", "RESPONSE"]):
            in_block = True
            continue
            
        # 2. Line-level meta detection
        # Skip if starts with [ and contains any technical markers
        # Case-sensitive substring, deliberately: these are the Capitalised
        # LABELS a scaffold writes at the head of a bracketed line, and the
        # capital is what separates "[Tone: dry]" from a sentence about the
        # tone of something. `names_any` folds case, so it cannot make that
        # distinction, and a lowercase word in an answer would be dropped.
        if stripped.startswith('[') and any(word in stripped for word in ["Integrated", "Thought", "Neural", "Stream", "Persona", "Identity", "Mood", "Tone", "Voice"]):
            continue

        # CP126 be015b5a: this used to drop ANY line that was fully bracketed
        # and ANY line whose first word matched a hallmark. Both fire on
        # ordinary answers — "[1] Ratcliffe 2021" in a citation list, "[x, y]"
        # in notation, "CONTEXT: the 1848 revolutions" in a history answer,
        # "GOAL: ship by Friday" in a plan the user asked for. A telemetry line
        # is a SHORT key-and-value with no sentence in it; that is the property
        # being matched, rather than the first token alone.
        if _is_meta_bracket_line(stripped) and is_one_of_hers(stripped, said):
            continue

        if _is_meta_hallmark_line(stripped, up_stripped, hallmarks) and (
            not stripped.endswith(":") or is_one_of_hers(stripped, said)  # a bare heading may be the reply's own
        ):
            continue

        # If we were in a block, we only exit on a blank line or a new non-internal header
        if in_block:
            if not stripped: # Blank line might indicate end of block
                in_block = False 
                continue
            if stripped.startswith('#') and not names_any(up_stripped, ["STATE", "INTERNAL", "MONOLOGUE"]):
                in_block = False # Exit on normal header
            else:
                continue # Stay in block mode

        cleaned_lines.append(line)
        
    result = strip_role_artifacts('\n'.join(cleaned_lines), said)
    
    # 3. Apply precise inline META_PATTERNS
    for pattern in META_PATTERNS:
        result = _remove_whole_sentences(result, pattern)

    result = re.sub(r"\[Persona Instruction (?:Start|End)\]", "", result)
    return strip_role_artifacts(result, said).strip()

def cure_personality_leak(text: str, said: str = "") -> str:
    """Remove response scaffold while preserving the wording of the reply."""
    return strip_meta_commentary(text, said)
