"""A look of hers is kept as hers for the sitting: what she says of her senses and what her record refutes both read it.

LIVE 28 November 2026, 12:58, asked "What color am I wearing?", her runtime took one picture through her camera and her
eyes read it as blue, which was right. In the same turn her model wrote "I can't see you right now — my camera is
switched off", from a line of her senses that said only the camera's switch. Two minutes later, asked how she had done
it with the camera off, she said she must have been guessing. Bryan: "coherence".
"""
from __future__ import annotations

import asyncio

import pytest

from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
from core.epistemics import what_her_record_refutes as refutes
from core.epistemics.what_her_record_refutes import what_her_record_refutes
from core.senses.her_looks import how_long_ago, looks_this_sitting, she_looked
from core.senses.turn_evidence import build_camera_turn_evidence

NOW = 1_000_000.0
COLOR = "What color am I wearing?"


@pytest.fixture(autouse=True)
def scoped_look_history():
    with bind_shared_past_scope(SharedPastScope("desktop", "owner", "owner")):
        yield


def test_a_look_is_kept_with_when_what_was_asked_and_what_she_saw():
    look = she_looked("camera", f"  {COLOR} ", ok=True, saw="Blue", at=NOW - 120)
    assert looks_this_sitting(NOW) == [look]
    assert look.said(NOW) == f'I looked through my camera 2 minutes ago, when asked "{COLOR}", and saw: Blue'
    failed = she_looked("camera", "What's on my desk?", ok=False, why_not="no picture came from the camera in time",
                        at=NOW - 30)
    assert failed.said(NOW) == ('I tried to look through my camera just now, when asked "What\'s on my desk?", and could '
                                "not: no picture came from the camera in time")


def test_the_looks_of_an_earlier_sitting_are_let_go():
    from core.conversation.sitting import A_SITTING_BREAKS_AFTER_S

    she_looked("camera", "earlier", ok=True, saw="a cup", at=NOW - A_SITTING_BREAKS_AFTER_S - 600)
    kept = she_looked("camera", COLOR, ok=True, saw="Blue", at=NOW - 60)
    assert looks_this_sitting(NOW) == [kept]
    assert looks_this_sitting(NOW + A_SITTING_BREAKS_AFTER_S + 1) == [], "a quiet that long ends the sitting"


@pytest.mark.parametrize(("seconds", "said"), [(5, "just now"), (75, "a minute ago"), (600, "10 minutes ago"),
                                               (3600, "an hour ago"), (3 * 3600, "3 hours ago")])
def test_how_long_ago_is_said_as_a_person_says_it(seconds, said):
    assert how_long_ago(NOW - seconds, NOW) == said


def _seeing(monkeypatch, *, frame, answer="Blue"):
    from core.senses import sight

    monkeypatch.setattr(sight, "sight_dependency_gap", lambda: "")
    monkeypatch.setattr(sight, "camera_enabled", lambda: False)
    monkeypatch.setattr(sight, "_record_canonical_camera_observation", lambda text: None)

    async def request_frame(*, timeout_s, explicit_user_consent):
        return frame

    monkeypatch.setattr(sight.get_capture_broker(), "request_frame", request_frame)

    class _Eyes:
        async def see_async(self, prompt, image):
            return answer

    monkeypatch.setattr("core.brain.llm.mlx_vision_client.get_vision_client", lambda: _Eyes())
    return sight


def test_a_look_through_her_camera_is_kept_as_hers(monkeypatch):
    from core.senses.sight import Frame

    sight = _seeing(monkeypatch, frame=Frame(data=b"\xff\xd8 a picture", captured_at=NOW))
    seen = asyncio.run(sight.look(COLOR, timeout_s=0.5, explicit_user_consent=True))
    assert seen.ok
    (look,) = looks_this_sitting(NOW + 10)
    assert (look.channel, look.asked, look.ok, look.saw, look.at) == ("camera", COLOR, True, "Blue", NOW)


def test_a_look_that_got_no_picture_is_kept_with_why(monkeypatch):
    sight = _seeing(monkeypatch, frame=None)
    assert asyncio.run(sight.look(COLOR, timeout_s=0.5, explicit_user_consent=True)).cause == "no_frame"
    (look,) = looks_this_sitting()
    assert not look.ok and look.why_not == "no picture came from the camera in time"


def test_what_she_is_told_of_her_camera_has_her_last_look(monkeypatch):
    from core.self.capability_ledger import _probe_camera

    monkeypatch.setattr("core.senses.sight.sight_dependency_gap", lambda: "")
    monkeypatch.setattr("core.senses.sight.camera_enabled", lambda: False)
    assert "looked" not in _probe_camera().summary
    she_looked("camera", COLOR, ok=True, saw="Blue.")
    camera = _probe_camera()
    assert camera.summary.startswith("I have a camera; it is switched off at the moment")
    assert camera.summary.endswith(f'I looked through my camera just now, when asked "{COLOR}", and saw: Blue.')
    assert camera.evidence["last_look"] and camera.usable_now is False


@pytest.mark.parametrize("scope", [
    SharedPastScope("separate-chat", "owner", "owner"),
    SharedPastScope("desktop", "guest", "owner"),
    SharedPastScope("desktop", "owner", "shared-room"),
])
def test_a_private_look_does_not_reach_another_scope(scope):
    from core.self.capability_ledger import _probe_camera

    look = she_looked("camera", COLOR, ok=True, saw="private fabric swatch")
    with bind_shared_past_scope(scope):
        assert looks_this_sitting() == []
        assert "private fabric swatch" not in _probe_camera().summary
        assert _probe_camera().evidence["last_look"] == ""
    assert looks_this_sitting() == [look]


DENIAL = "I did not look through my camera."


def test_the_current_camera_observation_refutes_a_bound_denial():
    observation = build_camera_turn_evidence(COLOR, ok=True, observation="Blue", observed_at=NOW)

    def inference_would_veto_every_sentence(*_args):
        pytest.fail("a model was asked to decide a sensor contradiction")

    sentences = [
        DENIAL,
        "No. Same hum, same quiet steadiness.",
        "Nothing’s off.",
        "You’re sensing something I’m not picking up on my end?",
        "I did not look through your camera.",
        "My camera is off now.",
        "I must have been guessing.",
        '"I did not look through my camera," you said.',
    ]
    refuted = what_her_record_refutes(
        sentences, [], asked=COLOR, read=inference_would_veto_every_sentence,
        observations=[observation], now=NOW,
    )
    assert [claim.sentence for claim in refuted] == [DENIAL]
    assert refuted[0].said() == "It is true that I looked through my camera (just now): Blue."


def test_an_observation_from_another_turn_can_inform_but_cannot_veto():
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody

    she_looked("camera", COLOR, ok=True, saw="Blue")
    observation = build_camera_turn_evidence(COLOR, ok=True, observation="Blue")
    with bind_turn_evidence_custody(session_id="desktop", turn_id="look") as custody:
        assert custody.record_sensory_evidence(observation)
        assert [claim.sentence for claim in refutes.sentences_her_record_refutes(DENIAL, COLOR)] == [DENIAL]
    with bind_turn_evidence_custody(session_id="desktop", turn_id="later"):
        assert refutes.sentences_her_record_refutes(DENIAL, COLOR) == []
    assert looks_this_sitting()[-1].saw == "Blue"


def test_a_failed_attempt_cannot_refute_a_denial():
    evidence = build_camera_turn_evidence(COLOR, ok=False, cause="no_frame", observed_at=NOW)
    assert what_her_record_refutes([DENIAL], [], observations=[evidence], now=NOW) == []


@pytest.mark.asyncio
async def test_recovery_delivery_checks_current_sensor_evidence_without_using_inference(monkeypatch):
    from core.conversation.turn_evidence_custody import bind_turn_evidence_custody
    from core.self import how_she_does_it
    from interface.routes.chat_reply_repair import _what_her_record_leaves

    def forbid_model(*_args, **_kwargs):
        pytest.fail("recovery delivery attempted to use an inference model")

    monkeypatch.setattr(refutes, "_reader", forbid_model)
    monkeypatch.setattr(how_she_does_it, "wrong_about_how", forbid_model)
    retained = "The fabric in view is blue."
    draft = f"{DENIAL} {retained}"
    observation = build_camera_turn_evidence(COLOR, ok=True, observation="Blue")
    trace = {}
    with bind_turn_evidence_custody(session_id="desktop", turn_id="recovered-vision") as custody:
        assert custody.append_receipt({"tool": "camera", "ok": True})
        assert custody.record_sensory_evidence(observation)
        assert await _what_her_record_leaves(COLOR, draft, trace, deterministic_only=True) == retained
        assert trace["text_mutations"][0]["deterministic"] is True
    with bind_turn_evidence_custody(session_id="desktop", turn_id="other-vision"):
        assert await _what_her_record_leaves(COLOR, draft, deterministic_only=True) == draft
