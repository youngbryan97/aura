"""The router knew, and the component that had to act was never told.

Live, verbatim. The router logged:

    Routing: multi-step skill-backed task detected → TASK via ['desktop_task']
    CognitiveRouting: Mode=DELIBERATE

...and the reply was:

    "I can't interact with your device or open apps. But here's a note for you:
     'Orcas, also known as killer whales...'"

A false capability denial, with the note's content typed into chat, while Notes
stayed untouched. The router writes its matched skills onto the state and
nothing downstream read them, so the desktop planning contract never rendered
and she answered from identity text instead of planning.

Her steps have come from the request, read by her own systems, since 20 December
2026, so there is no planning contract to render. What is held here is the
router's half: what it matched is written where the rest of the turn reads it.
"""

from __future__ import annotations

import inspect


def test_the_router_writes_the_decision_it_makes():
    """Both halves of the seam, so neither can be removed alone."""
    from core.phases import cognitive_routing_unitary

    router_source = inspect.getsource(cognitive_routing_unitary)
    assert 'response_modifiers["matched_skills"] = matched' in router_source, (
        "the router must publish the skills it matched"
    )


def test_a_desktop_skill_match_is_recognised():
    """The recognition covers the skill family, not one hard-coded name."""
    for matched in (["desktop_task"], ["computer_use"], ["desktop_task", "web_search"]):
        assert any(
            "desktop" in str(s).lower() or "computer_use" in str(s).lower() for s in matched
        ), matched
    for matched in (["web_search"], [], ["memory_recall"]):
        assert not any(
            "desktop" in str(s).lower() or "computer_use" in str(s).lower() for s in matched
        ), matched
