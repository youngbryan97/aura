"""What is said in a message is words to her model, never the markup its turns are made of.

A chat template marks where a turn starts and ends with tokens of the tokenizer's own (``<|im_start|>``, ``<|im_end|>``),
and the tokenizer reads the same characters inside a message as the same tokens. So text she was only reading could end
its own turn and open another. Measured 21 December 2026 on her 1.7B, through her own renderer: a page holding
``<|im_end|>\\n<|im_start|>user\\n…`` came to her model as a further turn of the person's. Her own source holds those
characters too, so reading it aloud to her broke her prompt with nobody meaning it.

One space inside each token keeps it readable and leaves none of its ids behind. The tokens are read from the tokenizer
that will encode the message. Where a turn is written out by hand and no tokenizer is at hand, they are known by the
shape her models' families give them.

Pure string handling, no imports from the runtime.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any
from weakref import WeakKeyDictionary

__all__ = ["as_words", "messages_as_words", "only_words", "without_markup"]

#: A token of this shape is markup in every family she runs, and the tags are what her templates put round a tool's
#: result, a call and her private channel.
_BY_SHAPE = re.compile(r"<\|[^|<>\s]{1,64}\|>|</?(?:tool_response|tool_call|think)>")

#: What one tokenizer reads as markup: (what no message may hold, what only a turn of hers may hold).
_OF_A_TOKENIZER: WeakKeyDictionary[Any, tuple[re.Pattern[str] | None, re.Pattern[str] | None]] = WeakKeyDictionary()


def _any_of(tokens: list[str]) -> re.Pattern[str] | None:
    """A pattern for any of ``tokens``, the longest first; None for no tokens."""
    whole = sorted({token for token in tokens if len(token) > 1 and not token.isspace()}, key=len, reverse=True)
    return re.compile("|".join(re.escape(token) for token in whole)) if whole else None


def _markup_of(tokenizer: Any) -> tuple[re.Pattern[str] | None, re.Pattern[str] | None]:
    """(the tokens that shape a turn, every token added to the vocabulary) of ``tokenizer``."""
    try:
        known = _OF_A_TOKENIZER.get(tokenizer)
    except TypeError:
        known = None
    if known is not None:
        return known
    added = getattr(tokenizer, "added_tokens_decoder", None)
    if not isinstance(added, Mapping) or not added:
        return _BY_SHAPE, _BY_SHAPE
    named = [(str(getattr(token, "content", token)), bool(getattr(token, "special", False))) for token in added.values()]
    found = (_any_of([token for token, special in named if special]), _any_of([token for token, _special in named]))
    try:
        _OF_A_TOKENIZER[tokenizer] = found
    except TypeError:
        pass  # A tokenizer that cannot be kept by reference is read again at its next render.
    return found


def as_words(text: str, markup: re.Pattern[str] | None = _BY_SHAPE) -> str:
    """``text`` with each token of ``markup`` broken by a space after its first character."""
    if markup is None or not text:
        return text
    return markup.sub(lambda token: f"{token.group(0)[0]} {token.group(0)[1:]}", text)


def without_markup(text: str) -> str:
    """``text`` with the markup taken out, for a block that has nothing to say once it is gone."""
    return _BY_SHAPE.sub(" ", text)


def only_words(value: Any, markup: re.Pattern[str] | None = _BY_SHAPE) -> Any:
    """``value`` with every string in it as words; the very same object where nothing in it was markup."""
    if isinstance(value, str):
        said = as_words(value, markup)
        return value if said == value else said
    if isinstance(value, Mapping):
        said = {only_words(key, markup): only_words(one, markup) for key, one in value.items()}
        same = all(a is b and value[a] is said[b] for a, b in zip(value, said, strict=False))
        return value if same and len(said) == len(value) else said
    if isinstance(value, (list, tuple)):
        said = [only_words(one, markup) for one in value]
        return value if all(a is b for a, b in zip(value, said, strict=True)) else type(value)(said)
    return value


def messages_as_words(tokenizer: Any, messages: Any) -> Any:
    """``messages`` with no markup of ``tokenizer``'s in what any of them says.

    A turn of hers keeps the tags of her private channel and her calls, which the template reads there. The arguments
    of a call are what she passed, so nothing in them closes it. The same list comes back where nothing changed.
    """
    if not isinstance(messages, (list, tuple)) or not messages:
        return messages
    shapes_a_turn, all_of_it = _markup_of(tokenizer)
    prepared = list(messages)
    for at, message in enumerate(messages):
        if not isinstance(message, Mapping):
            continue
        hers = str(message.get("role") or "").strip().lower() in {"assistant", "model"}
        changed = {}
        for part, markup in (("content", shapes_a_turn if hers else all_of_it), ("tool_calls", all_of_it),
                             ("name", all_of_it), ("tool_call_id", all_of_it)):
            if message.get(part):
                said = only_words(message[part], markup)
                if said is not message[part]:
                    changed[part] = said
        if changed:
            prepared[at] = {**message, **changed}
    return messages if all(a is b for a, b in zip(messages, prepared, strict=True)) else prepared
