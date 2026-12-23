"""Typed observable surface conditions independent of an action policy."""
from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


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


SurfaceCondition = Annotated[VisibleTextGoal | ControlStateGoal, Field(discriminator="kind")]


class AllSurfaceGoals(BaseModel):
    """Conditions that must hold in the same observation."""
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    kind: Literal["all"]
    conditions: tuple[SurfaceCondition, ...] = Field(min_length=2, max_length=8)

    @field_validator("conditions", mode="before")
    @classmethod
    def literal_conditions(cls, value: Any) -> Any:
        return tuple(value) if isinstance(value, list) else value

    @model_validator(mode="after")
    def consistent_states(self) -> AllSurfaceGoals:
        controls = {}
        for condition in self.conditions:
            if isinstance(condition, ControlStateGoal):
                key = condition.role, condition.name, condition.context
                if controls.setdefault(key, condition.state) != condition.state:
                    raise ValueError("The same control cannot be required to have opposing states.")
        return self


SurfaceGoal = Annotated[VisibleTextGoal | ControlStateGoal | AllSurfaceGoals, Field(discriminator="kind")]

# This grammar reads an explicitly supplied goal field. These relations
# describe the desired observation and carry no authority to operate a control.
_JOIN = re.compile(r"\s*(?:[.;]|,?\s+and\s+)\s*", re.IGNORECASE)
_PAGE_TEXT = re.compile(
    r"(?:(?:the\s+)?(?:page|screen|window)\s+(?:(?:should|must)\s+)?"
    r"(?:shows?|displays?)\s+|(?:show|display)\s+)(?P<text>@+)", re.IGNORECASE,
)
_CONTROL = re.compile(
    r"(?:the\s+)?(?:(?P<role1>check\s*box|radio(?:\s+button)?|option|button)\s+(?:labelled\s+|labeled\s+|named\s+)?"
    r"(?P<name1>@+)|(?P<name2>@+)\s+(?P<role2>check\s*box|radio(?:\s+button)?|option|button))"
    r"(?:\s+(?:under|in)\s+(?P<group>@+))?\s+"
    r"(?:(?P<negative_is>isn't)\s+|is\s+(?P<not_is>not\s+)?|"
    r"(?:should|must)(?P<negative_modal>n't|\s+not)?\s+be\s+)(?P<state>[a-z]+)", re.IGNORECASE,
)
_CONTROL_STATES = {
    "checkbox": {"checked": True, "unchecked": False, "on": True, "off": False},
    "radio": {"selected": True, "unselected": False, "checked": True, "unchecked": False},
    "option": {"selected": True, "unselected": False},
    "button": {"pressed": True, "unpressed": False},
}


def read_surface_goal(text: str) -> VisibleTextGoal | ControlStateGoal | AllSurfaceGoals:
    """Bind every clause and literal before checking any visible surface."""
    from core.language.typography import quotation_spans

    if not 0 < len(text) <= 4096:
        raise ValueError("The surface goal needs a bounded description.")
    quotes = quotation_spans(text)
    if not quotes:
        raise ValueError("Quote the exact visible text or control names.")
    literal = {span: text[span[0] + 1:span[1] - 1] for span in quotes}
    masked = list(text)
    for start, end in quotes:
        masked[start:end] = "@" * (end - start)
    grammar = "".join(masked).replace("’", "'").rstrip().removesuffix(".")
    # Split only outside literal spans. Preserve offsets into the supplied
    # words so a conjunction in a label cannot be read as a new condition.
    found = []
    used = set()
    start = 0
    for stop in [*list(_JOIN.finditer(grammar)), None]:
        end = stop.start() if stop else len(grammar)
        phrase = grammar[start:end]
        offset = start + len(phrase) - len(phrase.lstrip())
        phrase = phrase.strip()

        def take(match: re.Match[str], group: str) -> str:
            left, right = match.span(group)
            span = left + offset, right + offset
            if span not in literal or span in used:
                raise ValueError("A goal value needs one complete quoted span.")
            used.add(span)
            return literal[span]

        if match := _PAGE_TEXT.fullmatch(phrase):
            condition = VisibleTextGoal(kind="visible_text", text=take(match, "text"))
        elif match := _CONTROL.fullmatch(phrase):
            role_words = (match["role1"] or match["role2"]).lower().split()
            role = "checkbox" if role_words == ["check", "box"] else role_words[0]
            state = _CONTROL_STATES[role].get(match["state"].lower())
            if state is None:
                raise ValueError("That state cannot be read for the named type of control.")
            negative = any(match[part] for part in ("negative_is", "not_is", "negative_modal"))
            condition = ControlStateGoal(
                kind="control_state", role=role, name=take(match, "name1" if match["name1"] else "name2"),
                context=(take(match, "group"),) if match["group"] else (),
                state=not state if negative else state,
            )
        else:
            raise ValueError("Each goal clause must specify visible text or one named control state.")
        found.append(condition)
        if stop is not None:
            start = stop.end()
    if set(literal) != used:
        raise ValueError("The goal includes text with no bound role.")
    return found[0] if len(found) == 1 else AllSurfaceGoals(kind="all", conditions=tuple(found))
