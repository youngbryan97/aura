"""Recognize and complete prefixes of nested, declared delimiter pairs."""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from itertools import chain
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

_Token = Annotated[str, Field(min_length=1, max_length=64)]
_BRACKETS = {"(": ")", "[": "]", "{": "}"}
_WRITTEN = re.compile(
    r'(?:please )?(?:complete|close) (?:the )?(?:brackets|delimiters) in (?:`([()\[\]{} ]+)`|"([()\[\]{} ]+)")[.!?]?',
    re.IGNORECASE,
)


class StackCheckpoint(BaseModel):
    """A recorded stack and optional copy of the input since the previous checkpoint."""

    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    consumed: int = Field(ge=0, le=4096)
    stack: list[_Token] = Field(max_length=4096)
    copied: list[_Token] | None = Field(default=None, max_length=4096)


class PairedDelimiters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, frozen=True)

    tokens: list[_Token] = Field(max_length=4096)
    pairs: dict[_Token, _Token] = Field(default_factory=lambda: dict(_BRACKETS), min_length=1, max_length=32)
    checkpoints: list[StackCheckpoint] | None = Field(default=None, min_length=1, max_length=4097)

    @model_validator(mode="after")
    def unique_roles(self) -> PairedDelimiters:
        if self.pairs.keys() & self.pairs.values() or len(set(self.pairs.values())) != len(self.pairs):
            raise ValueError("each declared delimiter needs one unique role and partner")
        if self.checkpoints is not None:
            positions = [row.consumed for row in self.checkpoints]
            if positions != sorted(positions) or positions[-1] > len(self.tokens):
                raise ValueError("stack checkpoints must follow the input order")
            if sum(len(row.stack) + len(row.copied or ()) for row in self.checkpoints) > 65_536:
                raise ValueError("stack checkpoints exceed the trace size limit")
        return self


def read_paired_delimiters(said: str) -> dict[str, Any] | None:
    match = _WRITTEN.fullmatch(said.strip())
    if match is None:
        return None
    return {"tokens": [token for token in (match[1] or match[2]) if token != " "]}


def complete_delimiter_prefix(given: Mapping[str, Any]) -> tuple[str, str, str, dict[str, Any]]:
    """Check a token stream in one pass, retaining the first obstruction or exact suffix."""
    request = PairedDelimiters.model_validate({key: value for key, value in given.items() if key != "within_s"})
    audited = request.checkpoints is not None
    asked = "audit the recorded delimiter stack" if audited else "complete the nested delimiters"
    stack: list[str] = []
    checkpoints = iter(enumerate(request.checkpoints or (), start=1))
    pending = next(checkpoints, None)
    previous = 0
    for position, token in enumerate(chain((None,), request.tokens)):
        expected = request.pairs[stack[-1]] if stack else None
        if token in request.pairs:
            stack.append(token)
        elif token is not None and stack and token == expected:
            stack.pop()
        elif token is not None:
            method = f"Token {position} is {json.dumps(token)}."
            method += (f" The current opening token requires {json.dumps(expected)}."
                       if expected is not None else " No closing token was due.")
            return asked, "a prefix that cannot be completed by appending tokens", method, {
                "status": "refuted", "position": position, "token": token, "expected": expected,
            }
        while pending is not None and pending[1].consumed == position:
            ordinal, claim = pending
            if claim.copied is not None:
                actual = request.tokens[previous:position]
                if claim.copied != actual:
                    return asked, f"an input discrepancy at checkpoint {ordinal}", (
                        f"The observed tokens between checkpoints are {json.dumps(actual)}."
                    ), {
                        "status": "refuted", "checkpoint": ordinal, "checked_tokens": position,
                        "reported_tokens": claim.copied, "actual_tokens": actual,
                    }
            if claim.stack != stack:
                return asked, f"a discrepancy at checkpoint {ordinal}", (
                    f"After {position} tokens the actual open stack is {json.dumps(stack)}."
                ), {
                    "status": "refuted", "checkpoint": ordinal, "checked_tokens": position,
                    "reported_stack": claim.stack, "actual_stack": stack,
                }
            previous = position
            pending = next(checkpoints, None)
    suffix = [request.pairs[opener] for opener in reversed(stack)]
    if audited:
        return asked, "a consistent set of checkpoints", (
            f"All recorded checkpoints match. The required closing suffix is {json.dumps(suffix)}."
        ), {"status": "proved", "checked_tokens": len(request.tokens), "suffix": suffix,
             "checked_checkpoints": len(request.checkpoints or ())}
    if not suffix:
        return asked, "an already balanced sequence", "Each opener matched its innermost closer.", {
            "status": "proved", "checked_tokens": len(request.tokens), "suffix": suffix,
        }
    rendered = json.dumps(suffix, ensure_ascii=False)
    return asked, "a unique shortest completion", (
        f"Append these tokens in order. {rendered} Each remaining opener requires its own closer."
    ), {"status": "proved", "checked_tokens": len(request.tokens), "suffix": suffix}
