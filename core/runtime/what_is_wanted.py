"""How a tool says what it is for, so that an ordinary request can be read as asking for it.

A form says two things in plain words. ``wanted`` has, for each thing the tool does, a sentence about what somebody wants when
they want it and the inputs that takes. ``asked_for`` has, for each of those inputs, the question it is the answer to. No verb
and no phrase of a request is listed anywhere: whether a request bears a sentence out, and which of its words answer a question,
is for a reader to say (core/cognition/reading_a_request.py).

    wanted_by: ClassVar[str] = "action"
    wanted: ClassVar[Mapping[str, Wanted]] = {"delete": Wanted("Someone wants a file deleted.", ("path",))}
    asked_for: ClassVar[Mapping[str, str]] = {"path": "Which file or folder is it done to?"}

A tool that does one thing has "" for its action and no ``wanted_by``. An input that is one of a few things has, in
``one_of``, a sentence for each of them instead of a question:

    one_of: ClassVar[Mapping[str, Mapping[Any, str]]] = {"entry_kind": {"file": "Someone wants only the files."}}

An input a person could state belongs here even where few do. What is not here cannot be noticed, so it would be dropped from
the request and the rest of it done.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from core.runtime.argument_types import ArgumentType

__all__ = ["Wanted", "one_of_few", "wants_of"]


@dataclass(frozen=True, slots=True)
class Wanted:
    """What somebody wants when they want one thing a tool does, the inputs it cannot do without, and those it may be given.

    ``sorts`` says what sort of thing an input is here, where that hangs on the action: what is opened may be an app or a file."""

    sentence: str
    needs: tuple[str, ...] = ()
    may: tuple[str, ...] = ()
    sorts: Mapping[str, ArgumentType] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not (self.sentence.startswith("Someone wants ") and self.sentence.endswith(".")):
            raise ValueError("what is wanted is a sentence that begins 'Someone wants'")
        if set(self.needs) & set(self.may):
            raise ValueError("an input is needed, or it may be given")
        if set(self.sorts) - set(self.takes):
            raise ValueError("a sort is said of an input that is not taken")

    @property
    def takes(self) -> tuple[str, ...]:
        return (*self.needs, *self.may)


def one_of_few(form: type) -> Mapping[str, Mapping[Any, str]]:
    """The inputs of ``form`` that are one of a few things, with the sentence for each of those."""
    return getattr(form, "one_of", {})


def wants_of(form: type) -> tuple[str, Mapping[str, Wanted], Mapping[str, str]]:
    """The field ``form`` keeps its action in, what it says is wanted for each, and the question each input answers.

    Nothing for a form that says neither. One that names an input it does not have, or that takes one with no question, is a
    mistake in the form."""
    wanted: Mapping[str, Wanted] = getattr(form, "wanted", {})
    asked: Mapping[str, str] = getattr(form, "asked_for", {})
    selector: str = getattr(form, "wanted_by", "")
    fields = getattr(form, "model_fields", {})
    takes = {name for one in wanted.values() for name in one.takes}
    if unknown := (takes | set(asked) | set(one_of_few(form)) | ({selector} if selector else set())) - set(fields):
        raise ValueError(f"{form.__name__} has no input called {', '.join(sorted(unknown))}")
    few = one_of_few(form)
    if both := set(few) & set(asked):
        raise ValueError(f"{form.__name__} has both a question and a few choices for {', '.join(sorted(both))}")
    if silent := takes - set(asked) - set(few):
        raise ValueError(f"{form.__name__} takes {', '.join(sorted(silent))} and does not say what question that answers")
    if bool(selector) == ("" in wanted) and wanted:
        raise ValueError(f"{form.__name__} has to name the field its actions are kept in, or have just one with no name")
    return selector, wanted, asked
