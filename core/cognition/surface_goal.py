"""Typed observable surface conditions independent of an action policy."""
from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class VisibleTextGoal(BaseModel):
    """A requested exact text observation on the public surface."""
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["visible_text"]
    text: str = Field(min_length=1, max_length=512)

    @field_validator("text")
    @classmethod
    def nonempty_text(cls, value: str) -> str:
        if not (words := " ".join(value.split())):
            raise ValueError("The goal needs some visible text.")
        return words


class ControlStateGoal(BaseModel):
    """A requested Boolean state of a visibly identified native control."""
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["control_state"]
    role: Literal["checkbox", "radio", "option", "button"]
    name: str = Field(min_length=1, max_length=128)
    context: tuple[str, ...] = Field(default=(), max_length=8)
    state: bool

    @field_validator("context", mode="before")
    @classmethod
    def literal_groups(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    @field_validator("name")
    @classmethod
    def nonempty_name(cls, value: str) -> str:
        if not (name := " ".join(value.split())):
            raise ValueError("The goal needs a named visible control.")
        return name

    @field_validator("context")
    @classmethod
    def named_groups(cls, groups: tuple[str, ...]) -> tuple[str, ...]:
        normalized = tuple(" ".join(group.split()) for group in groups)
        if any(not group or len(group) > 128 for group in normalized):
            raise ValueError("The goal needs bounded named control groups.")
        return normalized


SurfaceGoal = Annotated[VisibleTextGoal | ControlStateGoal, Field(discriminator="kind")]
