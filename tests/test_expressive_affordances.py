"""Expressive realizers and the boundary between chat prose and action authority."""
from __future__ import annotations

import asyncio

from core.cognition.expressive_affordances import (
    Affordance,
    AffordanceRegistry,
    get_affordance_registry,
    sanitize_affordance_control_syntax,
)
from tests.chat_lane_support import chat_lane_source


def test_default_menu_lists_all_affordances():
    reg = get_affordance_registry()
    names = reg.names()
    for expected in (
        "show_sketch",
        "demonstrate_artifact",
        "request_media",
        "model_scenarios",
        "deep_examine",
    ):
        assert expected in names
    menu = reg.menu_text()
    # Framed as self-knowledge, not keyword triggers.
    assert "you decide" in menu.lower()
    assert "hands are available" in menu.lower()
    for name in names:
        assert f"⟦affordance:{name}" in menu


def test_parse_intents_extracts_name_and_args():
    reg = get_affordance_registry()
    text = (
        'Sure — let me show you what I mean. '
        '⟦affordance:show_sketch prompt="a brass astrolabe on dark wood"⟧ '
        'Does that match the thing you were picturing?'
    )
    intents = reg.parse_intents(text)
    assert len(intents) == 1
    assert intents[0].name == "show_sketch"
    assert intents[0].args["prompt"] == "a brass astrolabe on dark wood"


def test_unknown_affordance_tags_are_ignored():
    reg = get_affordance_registry()
    assert reg.parse_intents("⟦affordance:teleport target=\"moon\"⟧") == []


def test_strip_intents_leaves_clean_prose():
    reg = AffordanceRegistry()
    cleaned = reg.strip_intents("Here it is ⟦affordance:show_sketch prompt=\"x\"⟧ for you.")
    assert "affordance" not in cleaned
    assert "Here it is" in cleaned and "for you." in cleaned


def test_visibility_sanitizer_strips_unknown_and_malformed_controls():
    cases = (
        ("Before ⟦affordance:teleport target=moon⟧ after.", "Before after."),
        (
            'Before ⟦affordance:show_sketch prompt="an orca at sea" after.',
            "Before after.",
        ),
        (
            "Before [[affordance:show_sketch prompt=orca]] after.",
            "Before after.",
        ),
        (
            "Before <<affordance:show_sketch prompt=orca>> after.",
            "Before after.",
        ),
    )
    for raw, expected in cases:
        result = sanitize_affordance_control_syntax(raw)
        assert result.text == expected
        assert result.changed is True
        assert result.removed_controls == 1
        assert "affordance:" not in result.text.lower()


def test_visibility_sanitizer_preserves_plain_prose_and_brackets():
    raw = "A normal [square-bracketed] answer about affordances."
    result = sanitize_affordance_control_syntax(raw)
    assert result.text == raw
    assert result.changed is False
    assert result.removed_controls == 0


def test_realize_is_fail_open_on_realizer_error():
    reg = AffordanceRegistry()

    boom_calls = []

    async def _boom(_args, _ctx):
        boom_calls.append(1)
        raise RuntimeError("subsystem down")

    reg.register(Affordance(name="risky", when="test", realize=_boom))
    intent = reg.parse_intents("⟦affordance:risky⟧")[0]
    result = asyncio.run(reg.realize(intent))
    assert result["ok"] is False
    assert result["affordance"] == "risky"
    assert result["reason"].startswith("error:")


def test_request_media_needs_no_subsystem():
    """The know-to-ask affordance is pure intent — always available."""
    from core.cognition.affordance_realizers import realize_request_media

    result = asyncio.run(
        realize_request_media({"need": "a photo of the cabinet"}, {})
    )
    assert result["ok"] is True
    assert result["kind"] == "media_request"
    assert "photo of the cabinet" in result["spoken"]


def test_registry_is_extensible_without_routing_code():
    """Adding an affordance is one register() call — no new dispatch logic."""
    reg = AffordanceRegistry()
    calls = []

    async def _realize(args, ctx):
        calls.append(args)
        return {"ok": True, "echo": args.get("x")}

    reg.register(
        Affordance(name="novel_thing", when="whenever it fits", realize=_realize, args_hint='x="v"')
    )
    assert "novel_thing" in reg.menu_text()
    intent = reg.parse_intents('⟦affordance:novel_thing x="hello"⟧')[0]
    out = asyncio.run(reg.realize(intent))
    assert out["ok"] and out["echo"] == "hello"
    assert calls == [{"x": "hello"}]


def test_chat_lane_strips_a_registered_control_without_running_it(monkeypatch):
    from interface.routes.chat import _strip_unowned_affordance_controls

    async def unexpected(*args, **kwargs):
        raise AssertionError("reply text must never dispatch a realizer")

    monkeypatch.setattr(AffordanceRegistry, "realize", unexpected)
    clean = _strip_unowned_affordance_controls(
        'Look for a loose screw. ⟦affordance:request_media need="a photo of the hinge"⟧ '
        "Check the bracket too.",
    )
    assert clean == "Look for a loose screw. Check the bracket too."


def test_chat_lane_passes_through_plain_replies():
    from interface.routes.chat import _strip_unowned_affordance_controls

    assert _strip_unowned_affordance_controls("Just a normal answer.") == "Just a normal answer."


def test_chat_lane_strips_unknown_control_without_running_it():
    from interface.routes.chat import _strip_unowned_affordance_controls

    assert _strip_unowned_affordance_controls(
        "I can show that. ⟦affordance:unknown_machine target=desk⟧ Done.",
    ) == "I can show that. Done."


def test_model_scenarios_makes_preference_consistent_choice():
    """model_scenarios must model options, commit to one, and surface reasoning
    grounded in the subjective-choice engine (Bryan's preference-consistency ask)."""
    from core.cognition.affordance_realizers import realize_model_scenarios

    out = asyncio.run(
        realize_model_scenarios(
            {"options": "organize my notes vs play an experimental game"},
            {"last_user_message": "what should I do tonight"},
        )
    )
    assert out["ok"] is True
    assert out["kind"] == "scenario_model"
    assert len(out["options"]) == 2
    assert out["chosen"] in out["options"]
    # A real receipt was consulted: reasoning cites alignment scores.
    assert out["reasoning"]
    assert "alignment" in out["reasoning"].lower()
    assert "preference_override" in out  # the consistency signal is exposed
    assert out["chosen"] in out["spoken"]


def test_model_scenarios_needs_two_options():
    from core.cognition.affordance_realizers import realize_model_scenarios

    out = asyncio.run(realize_model_scenarios({"options": "just one thing"}, {}))
    assert out["ok"] is False
    assert out["reason"] == "need_two_options"


def test_chat_lane_has_no_execution_path_from_private_prose_controls():
    src = chat_lane_source()
    assert "_strip_unowned_affordance_controls(reply_text)" in src
    assert "AURA_EXPRESSIVE_AFFORDANCES" not in src
    assert ".parse_intents(reply_text)" not in src
    assert "_affordance_registry.realize(" not in src


def test_strip_before_gate_keeps_prose_topical():
    """A reply with an affordance tag, once stripped, reads as clean on-topic
    prose the quality gate accepts — not a raw-tag off-topic burst."""
    from core.cognition.expressive_affordances import get_affordance_registry
    from interface.routes import chat as chat_routes

    tagged = (
        "That sounds like a shelf bracket. "
        '⟦affordance:show_sketch prompt="an L-shaped steel shelf bracket"⟧ '
        "Does that match what you're picturing?"
    )
    clean = get_affordance_registry().strip_intents(tagged)
    assert "⟦affordance:" not in clean
    off_topic, _reason = chat_routes._evaluate_reply_topicality(
        "I have a broken metal thing that holds up a shelf", clean, recent_user_messages=[]
    )
    assert off_topic is False
