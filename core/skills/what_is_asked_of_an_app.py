"""What a request asks of each application it names: to be closed, or something she cannot be sure of.

Every application a request named got a step that opened it, whatever was asked of it. LIVE 13 December 2026 "Stop
playing and close En Croissant." brought En Croissant to the front, and her reply said it was closed.

A closing is read by the binder that reads every request put to her (``read_named_operation`` in
core/cognition/located_arguments.py), with the operations the terminal declares for an installed application, on the
whole request and on each act it asks of her. Where an application's name stands within what follows words of closing
that the binder does not confirm ("don't close Safari", "close Safari's window"), it is neither opened nor closed on
them. The verbs of closing are the ones the terminal declares.
"""
from __future__ import annotations

from collections.abc import Iterable


def _same_app(name: str, among: Iterable[str]) -> bool:
    from core.runtime.app_target_resolution import _normal_name

    return bool(_normal_name(name)) and _normal_name(name) in {_normal_name(other) for other in among}


def apps_asked_to_close(text: str) -> tuple[str, ...]:
    """The installed applications ``text`` asks her to close, as the binder confirms them, in the order asked."""
    from core.cognition.located_arguments import read_named_operation
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her
    from core.skills.sovereign_terminal import SovereignTerminalSkill, TerminalInput

    closing: list[str] = []
    for said in (str(text or ""), *(the_acts_asked_of_her(str(text or "")) or ())):
        bound, operation, _gap = read_named_operation(TerminalInput, said, SovereignTerminalSkill.resolve_command_operand)
        app = str((bound or {}).get("target") or "")
        if operation == "close_app" and app and not _same_app(app, closing):
            closing.append(app)
    return tuple(closing)


def _closing_verbs() -> frozenset[str]:
    """The verbs the terminal declares as closing an installed application."""
    from core.cognition.what_each_input_is import _argument_metadata
    from core.runtime.argument_types import NamedOperation
    from core.skills.sovereign_terminal import TerminalInput

    return frozenset(rule.predicate for info in TerminalInput.model_fields.values() for rule in _argument_metadata(info)
                     if isinstance(rule, NamedOperation) and rule.operation == "close_app")


def apps_after_words_of_closing(text: str) -> tuple[str, ...]:
    """What stands after a verb of closing in ``text``, confirmed or not: the words after it, and each act asked of her
    whose verb closes."""
    from core.language.what_she_is_asked_to_do import the_acts_asked_of_her, the_verbs_asked_of_her
    from core.runtime.os_automation_effects import _extract_action_targets

    words = str(text or "")
    closing = _closing_verbs()
    acts = the_acts_asked_of_her(words) or []
    verbs = the_verbs_asked_of_her(words) or []
    return (*_extract_action_targets(words, tuple(sorted(closing))),
            *(act for act, verb in zip(acts, verbs, strict=False) if verb in closing))


def what_is_asked_of(app: str, closing: Iterable[str], unsure: Iterable[str]) -> str:
    """"close" where ``app`` is among those asked to close, "" where its name stands within what follows words of
    closing the binder did not confirm, and "open" otherwise."""
    from core.runtime.app_target_resolution import _normal_name

    if _same_app(app, tuple(closing)):
        return "close"
    name = _normal_name(app)
    return "" if name and any(name in _normal_name(words) for words in unsure) else "open"
