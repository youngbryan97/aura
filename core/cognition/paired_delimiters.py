"""Recognize and complete prefixes of nested, declared delimiter pairs."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

_Token = Annotated[str, Field(min_length=1, max_length=64)]
_BRACKETS = {"(": ")", "[": "]", "{": "}"}
_WRITTEN = re.compile(
    r'(?:please )?(?:complete|close) (?:the )?(?:brackets|delimiters) in (?:`([()\[\]{} ]+)`|"([()\[\]{} ]+)")[.!?]?',
    re.IGNORECASE,
)


class PairedDelimiters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    tokens: list[_Token] = Field(max_length=4096)
    pairs: dict[_Token, _Token] = Field(default_factory=lambda: dict(_BRACKETS), min_length=1, max_length=32)

    @model_validator(mode="after")
    def unique_roles(self) -> PairedDelimiters:
        if self.pairs.keys() & self.pairs.values() or len(set(self.pairs.values())) != len(self.pairs):
            raise ValueError("each declared delimiter needs one unique role and partner")
        return self


def read_paired_delimiters(said: str) -> dict[str, Any] | None:
    match = _WRITTEN.fullmatch(said.strip())
    if match is None:
        return None
    return {"tokens": [token for token in (match[1] or match[2]) if token != " "]}


def complete_delimiter_prefix(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Check a token stream in one pass, retaining the first obstruction or exact suffix."""
    request = PairedDelimiters.model_validate({key: value for key, value in given.items() if key != "within_s"})
    asked = "complete the nested delimiters"
    stack: list[str] = []
    for position, token in enumerate(request.tokens, start=1):
        if token in request.pairs:
            stack.append(request.pairs[token])
        elif stack and token == stack[-1]:
            stack.pop()
        else:
            expected = stack[-1] if stack else None
            method = f"Token {position} is {json.dumps(token)}."
            method += (f" The current opening token requires {json.dumps(expected)}."
                       if expected is not None else " No closing token was due.")
            return asked, "a prefix that cannot be completed by appending tokens", method, {
                "status": "refuted", "position": position, "token": token, "expected": expected,
            }
    suffix = stack[::-1]
    if not suffix:
        return asked, "an already balanced sequence", "Each opener matched its innermost closer.", {
            "status": "proved", "checked_tokens": len(request.tokens), "suffix": suffix,
        }
    rendered = json.dumps(suffix, ensure_ascii=False)
    return asked, "a unique shortest completion", (
        f"Append these tokens in order. {rendered} Each remaining opener requires its own closer."
    ), {"status": "proved", "checked_tokens": len(request.tokens), "suffix": suffix}
