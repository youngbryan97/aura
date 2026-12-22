"""Being with somebody is told from doing a task for them, and is lived differently.

Bryan, 13 October 2026: "I can ask Aura 'hey, watch this youtube video for 10
minutes and comment on it as you watch.' and she'll do that. as a task. but
that's different from asking 'Hey do you want to watch this video with me?'
and her either saying 'Sure!' or 'What video? May be interested.' Or 'Nah, I'm
ok for now.' ... all as a way of *being*."

The package under test is core/together.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import pytest

from core.conation.engine import ConationEngine
from core.conation.what_she_wants import WhatSheWants
from core.together.a_with import HER, IT, THEM, Together, With
from core.together.her_answer import her_answer
from core.together.taking_it_up import HEADER, TakingItUp
from core.together.what_was_proposed import KINDS, SECONDS, WhatItAsksOfHer
from core.together.when_to_say_something import worth_saying_now

INES = "person:ines"
FILM, HERON = "topic:film", "topic:heron"


# ── a with ──────────────────────────────────────────────────────────


def _talked(held: With, gaps=(4.0, 6.0, 5.0, 30.0, 8.0), start: float = 100.0) -> float:
    """They and she take turns, one second each, leaving these silences. Returns when the last ended."""
    at = start
    for index, gap in enumerate([0.0, *gaps]):
        at += gap
        held.said(THEM if index % 2 == 0 else HER, at, until=at + 1.0)
        at += 1.0
    return at


def test_a_with_reads_its_own_silences_and_has_no_other_clock():
    held = With(who=INES, what=FILM, began=100.0)
    assert held.moment(101.0) is None  # no silence left yet, nothing to read
    ended = _talked(held)
    assert list(held.silences) == [4.0, 6.0, 5.0, 30.0, 8.0]
    # How far into their usual silences, read as welcome is, from knowing nothing before them (Laplace): never quite
    # none and never quite all from five silences (17 November 2026, a_with._share_below).
    assert held.moment(ended + 1.0) == pytest.approx(1 / 7)
    assert held.moment(ended + 5.5) == pytest.approx(3 / 7)
    assert held.moment(ended + 40.0) == pytest.approx(6 / 7)


def test_while_somebody_is_speaking_it_is_nobodys_moment():
    held = With(who=INES, what=FILM, began=0.0)
    ended = _talked(held)
    held.said(THEM, ended + 10.0)
    assert held.speaking(ended + 11.0) == THEM
    assert held.moment(ended + 11.0) == 0.0
    held.stopped_speaking(THEM, ended + 14.0)
    assert held.speaking(ended + 15.0) == ""
    assert held.quiet(ended + 15.0) == pytest.approx(1.0)


def test_going_on_to_another_subject_does_not_establish_shared_knowledge():
    held = With(who=INES, what=FILM, began=0.0)
    held.said(THEM, 1.0, about=[HERON, FILM], until=2.0)
    assert not held.in_common(HERON)  # presented, and nothing yet shows it was taken in
    held.said(HER, 3.0, about=[HERON], until=4.0)
    assert held.ground[HERON].evidence == "named"
    assert held.ground[FILM].evidence == "went on"
    assert held.in_common(HERON) and not held.in_common(FILM)
    held.said(HER, 5.0, about=[FILM], until=6.0)
    assert held.in_common(FILM)


def test_concurrent_shared_activities_and_late_completion_use_their_own_conversation(monkeypatch):
    from core.conversation.session_scope import conversation_session_var
    from core.together.a_with import Together

    finished = []
    monkeypatch.setattr("core.together.a_with._on_her_record", finished.append)
    together = Together()
    token = conversation_session_var.set("film")
    try:
        first = together.begin(INES, FILM, at=1.0)
        first.shown(HERON, 2.0, shared=True)
        other = together.begin(INES, "sorting a collection", at=3.0, session_id="catalogue")
        assert first.open and other.open
        assert together.current(INES) is first
        assert together.current(INES, session_id="catalogue") is other
        assert not other.in_common(HERON)

        successor = together.begin(INES, "read the cast list", at=4.0)
        assert together.end(INES, by=HER, at=5.0, expected=first) is None
        assert together.current(INES) is successor and successor.open
        assert together.current(INES, session_id="catalogue") is other and other.open
        assert finished == [first]
    finally:
        conversation_session_var.reset(token)


def test_what_is_in_view_of_both_is_common_ground_without_being_said():
    held = With(who=INES, what=FILM, began=0.0)
    held.said(HER, 1.0, about=["a kitchen at night"], until=2.0)
    assert not held.in_common("a kitchen at night")
    held.shown("a kitchen at night", 3.0)
    assert not held.in_common("a kitchen at night")
    held.shown("a boat on a lake", 5.0, change=0.2)
    held.shown("a kitchen at night", 9.0, change=0.9, shared=True)
    held.shown("the same kitchen", 12.0, change=0.1)
    assert held.in_common("a kitchen at night")
    assert held.in_view(10.0).what == "a kitchen at night"
    # "Go back": what was showing before what is showing now.
    assert held.before(13.0).what == "a kitchen at night"
    assert held.before(13.0, steps=2).what == "a boat on a lake"
    assert held.before(6.0).what == "a kitchen at night"
    assert held.before(4.0) is None


def test_her_remarks_are_counted_by_whether_they_were_taken_up():
    held = With(who=INES, what=FILM, began=0.0)
    ended = _talked(held)
    assert held.welcome() == pytest.approx(1 / 2)  # nothing known of how she is taken
    held.said(HER, ended + 20.0, about=[HERON], until=ended + 21.0, unprompted=True)
    held.said(THEM, ended + 22.0, about=[HERON], until=ended + 23.0)  # named it back
    assert (held.remarks, held.taken_up) == (1, 1)
    held.said(HER, ended + 40.0, about=[FILM], until=ended + 41.0, unprompted=True)
    held.said(HER, ended + 80.0, about=[FILM], until=ended + 81.0, unprompted=True)  # spoke again first
    held.said(THEM, ended + 200.0, until=ended + 201.0)  # much later than they usually answer
    assert (held.remarks, held.taken_up, held.went_by) == (3, 1, 1)
    # The one she spoke past went by, neither taken up nor turned down (LIVE 20 October 2026, a watching in silence);
    # the one answered much later than they usually answer was not taken up.
    assert held.welcome() == pytest.approx(2 / 4)


def test_a_with_is_ended_by_leaving_and_by_nothing_else():
    withs = Together()
    held = withs.begin(INES, FILM, at=0.0)
    assert withs.begin(INES, FILM, at=5.0) is held  # proposing it again is the same with
    _talked(held)
    assert withs.current(INES) is held and held.open
    ended = withs.end(INES, by=THEM, at=900.0)
    assert ended is held and not held.open and held.left_by == THEM
    assert withs.current(INES) is None and withs.current() is None


# ── whether to speak inside one ─────────────────────────────────────


def _watching(welcomed: int = 0, passed: int = 0) -> tuple[With, float]:
    held = With(who=INES, what=FILM, began=0.0)
    ended = _talked(held)
    held.remarks, held.taken_up = welcomed + passed, welcomed
    for index, change in enumerate((0.2, 0.9, 0.5, 0.1, 0.5)):
        held.shown(f"scene {index}", ended - 50.0 + 10 * index, change=change)
    return held, ended


def test_spoken_to_she_answers_once_the_floor_is_free():
    held, ended = _watching()
    assert worth_saying_now(held, ended + 0.2, interest=0.0, spoken_to=True).speak
    held.said(THEM, ended + 5.0)
    assert not worth_saying_now(held, ended + 6.0, interest=1.0, spoken_to=True).speak


def test_she_does_not_talk_over_them_and_does_not_say_a_thing_twice():
    held, ended = _watching(welcomed=6)
    held.said(THEM, ended + 5.0)
    assert worth_saying_now(held, ended + 6.0, interest=1.0, thing=HERON).why == "they are speaking"
    held.stopped_speaking(THEM, ended + 7.0)
    held.said(HER, ended + 30.0, about=[HERON], until=ended + 31.0, unprompted=True)
    said = worth_saying_now(held, ended + 90.0, interest=1.0, thing=HERON)
    assert not said.speak and said.why == "she has said her piece about it"


def test_the_same_remark_waits_for_a_lull_and_is_made_in_one():
    held, ended = _watching(welcomed=6)
    early = worth_saying_now(held, ended + 1.0, interest=0.8, thing=HERON)
    later = worth_saying_now(held, ended + 40.0, interest=0.8, thing=HERON)
    assert not early.speak and later.speak
    assert later.welcome > early.welcome


def test_a_thing_of_little_interest_is_not_worth_his_attention_and_one_of_much_is():
    held, ended = _watching(welcomed=2, passed=2)
    assert not worth_saying_now(held, ended + 7.0, interest=0.1, thing=HERON).speak
    assert worth_saying_now(held, ended + 7.0, interest=0.9, thing=HERON, lost_by_waiting=1.0).speak


def test_she_grows_quiet_with_somebody_who_lets_her_remarks_go_by():
    taken, ended = _watching(welcomed=8)
    passed, _ended = _watching(passed=8)
    # The same lull, the same thing, the same interest in it.
    assert worth_saying_now(taken, ended + 40.0, interest=0.6, thing=HERON).speak
    assert not worth_saying_now(passed, ended + 40.0, interest=0.6, thing=HERON).speak


def test_what_the_decision_weighed_can_be_read_back():
    held, ended = _watching(welcomed=3, passed=1)
    said = worth_saying_now(held, ended + 7.0, interest=0.5, thing=HERON)
    assert said.for_speaking == pytest.approx(said.welcome * 0.5)
    assert said.against == pytest.approx((1.0 - said.welcome) * said.cost)
    assert said.speak == (said.for_speaking > said.against)


# ── what an utterance asks of her ───────────────────────────────────

USUAL = {second: -6.0 - 0.3 * index for index, second in enumerate(s for kind in KINDS for s in SECONDS[kind])}


def _a_model_that_expects(kind_of: dict[str, str], lift: float = 3.0):
    """Scores each second part at its usual likelihood, and higher after an utterance of its kind."""

    def scorer(said, continuations):
        kind = kind_of.get(said, "")
        return [USUAL[c] + (lift if kind and c in SECONDS[kind] else 0.0) for c in continuations]

    return scorer


SAID = {
    "Do you want to watch this video with me?": "join",
    "Watch this video for ten minutes and comment on it.": "do",
    "Why does a river wind?": "ask",
    "The wrens left the boot this morning.": "tell",
    "Good morning.": "greet",
}


def _reader(heard_before: int = 12) -> WhatItAsksOfHer:
    reader = WhatItAsksOfHer(_a_model_that_expects(SAID))
    for index in range(heard_before):
        reader.remember(f"something somebody once said, number {index}")
    return reader


def test_an_utterance_is_the_kind_whose_answers_became_likelier_after_it():
    reader = _reader()
    for said, kind in SAID.items():
        read = reader.heard(said)
        assert read.kind == kind and read.sure > 0.5, said
        assert sum(read.by_kind.values()) == pytest.approx(1.0)


def test_an_answer_that_is_merely_common_does_not_win():
    """The first second part scores highest after everything, and reads as nothing."""
    reader = _reader()
    read = reader.heard("a thing that asks nothing in particular")
    assert max(read.by_kind.values()) == pytest.approx(1 / len(KINDS), abs=0.02)


def test_with_nothing_to_set_it_against_nothing_is_read():
    reader = WhatItAsksOfHer(_a_model_that_expects(SAID))
    read = reader.heard("Do you want to watch this video with me?")
    assert read.kind == "" and read.heard_before == 0
    assert reader.heard("Do you want to watch this video with me?").heard_before == 1


def test_a_model_that_could_not_score_reads_nothing_and_teaches_nothing():
    reader = WhatItAsksOfHer(lambda said, continuations: [])
    assert reader.heard("Do you want to watch this with me?").kind == ""
    assert reader.heard_before() == 0
    nan = WhatItAsksOfHer(lambda said, continuations: [math.nan] * len(continuations))
    assert not nan.remember("anything")


def test_what_the_answers_usually_score_is_kept():
    reader = _reader()
    again = WhatItAsksOfHer(_a_model_that_expects(SAID), reader.held())
    assert again.heard_before() == 12
    assert again.heard("Do you want to watch this video with me?").kind == "join"


def test_no_second_part_belongs_to_two_kinds():
    seen: dict[str, str] = {}
    for kind in KINDS:
        for second in SECONDS[kind]:
            assert second not in seen, f"{second!r} is offered for {seen.get(second)} and {kind}"
            seen[second] = kind


# ── her answer ──────────────────────────────────────────────────────


@pytest.fixture
def record(tmp_path):
    return WhatSheWants(tmp_path / "wants.json", engine=ConationEngine())


def _lived(record, paid: dict[str, float], turns: int = 20) -> None:
    for _ in range(turns):
        for key, worth in paid.items():
            record.met([key], worth, reachable=[key], labels={key: key.split(":", 1)[1]})


def test_she_joins_what_her_record_predicts_is_worth_more_than_staying(record):
    _lived(record, {FILM: 0.6, INES: 0.3})
    answer = her_answer(record, INES, [FILM])
    assert answer.joins is True
    assert answer.worth_of_joining > 0.5 > answer.worth_of_staying


def test_she_says_not_now_when_what_she_is_in_the_middle_of_is_worth_more(record):
    _lived(record, {FILM: 0.1, HERON: 0.2})
    record.started(HERON, "reading about herons", label="heron")
    for _ in range(12):
        record.met([HERON], 0.8, reachable=[HERON], labels={HERON: "heron"})
    answer = her_answer(record, INES, [FILM])
    assert answer.joins is False
    assert answer.leaving == HERON and answer.worth_of_staying > answer.worth_of_joining


def test_she_says_not_now_to_what_she_has_found_she_dislikes(record):
    for turn in range(40):
        key, worth = ((FILM, -0.6), (HERON, 0.6))[turn % 2]
        record.met([key], worth, reachable=[key], labels={key: key.split(":", 1)[1]})
    answer = her_answer(record, INES, [FILM])
    assert answer.joins is False and "dislikes film" in answer.why


def test_she_asks_what_it_is_when_nothing_she_has_met_settles_it(record):
    answer = her_answer(record, INES, [FILM])
    assert answer.joins is None
    assert answer.unknown == (FILM,)
    assert "is new to her" in answer.why


def test_somebody_whose_company_has_paid_is_reason_enough(record):
    _lived(record, {INES: 0.5})
    answer = her_answer(record, INES, [FILM])
    assert answer.joins is True and answer.unknown == (FILM,)


# ── taking it up ────────────────────────────────────────────────────


def _taking(record) -> tuple[TakingItUp, Together]:
    withs = Together()
    return TakingItUp(record=record, together=withs), withs


def test_a_joint_action_question_has_a_preference_but_leaves_start_to_the_activity_owner(record):
    _lived(record, {INES: 0.5})
    taking, withs = _taking(record)
    asked = taking.read("Watch this video for ten minutes and comment on it.", who=INES, at=10.0)
    assert asked["proposal"]["kind"] == "do" and asked["answer"] is None
    said = "Do you want to watch this video with me?"
    invited = taking.read(said, who=INES, at=20.0)
    assert invited["proposal"] == {"kind": "join", "source": "utterance_grammar"}
    assert invited["answer"]["joins"] is True
    [(start, end)] = invited["joint_action_spans"]
    assert said[start:end] == "watch"
    assert withs.current(INES) is None
    assert not record.thing(INES).under_way


def test_an_invitation_she_does_not_want_begins_nothing(record):
    _lived(record, {HERON: 0.2})
    record.started(HERON, "reading about herons", label="heron")
    for _ in range(12):
        record.met([HERON], 0.8, reachable=[HERON], labels={HERON: "heron"})
    taking, withs = _taking(record)
    invited = taking.read("Do you want to watch this video with me?", who=INES, at=20.0)
    assert invited["answer"]["joins"] is False
    assert withs.current(INES) is None


def test_her_answer_travels_to_her_model_as_a_reading_of_the_turn(record):
    from core.brain import what_she_is_given
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    _lived(record, {INES: 0.5})
    taking, _withs = _taking(record)
    said = "Do you want to watch this video with me?"
    taking.read(said, who=INES, at=20.0)
    block = taking.of_this_turn(said)
    assert block.startswith(HEADER)
    assert "joining is worth more to you than what you would leave for it" in block
    assert taking.of_this_turn("something else entirely") == ""
    what_she_is_given.OF_THIS_TURN.append(taking.of_this_turn)
    try:
        messages, system_prompt = what_she_is_given.for_her_model(
            [{"role": "system", "content": "You are Aura. Be warm."}, {"role": "user", "content": said}],
            "", {}, True, (), said,
        )
    finally:
        what_she_is_given.OF_THIS_TURN.remove(taking.of_this_turn)
    assert system_prompt == "" and [m["role"] for m in messages] == [RUNTIME_EVIDENCE_ROLE, "user"]
    assert HEADER in messages[0]["content"] and "Be warm" not in messages[0]["content"]


def test_a_request_or_a_question_sends_no_such_reading(record):
    taking, _withs = _taking(record)
    for said in ("Watch this video for ten minutes and comment on it.", "Why does a river wind?"):
        taking.read(said, who=INES, at=5.0)
        assert taking.of_this_turn(said) == ""


def test_their_turns_and_hers_are_the_withs_talk_and_leaving_ends_it(record):
    _lived(record, {INES: 0.5})
    taking, withs = _taking(record)
    held = withs.begin(INES, FILM, at=19.0)
    record.started(INES, f"with:{FILM}", label="ines")
    taking.read("Do you want to watch this video with me?", who=INES, at=20.0)
    taking.she_said("I would. Put it on.", who=INES, at=24.0)
    taking.read("The wrens left the boot this morning.", who=INES, at=60.0)
    taking.she_said("All four at once?", who=INES, at=62.0)
    assert [turn.by for turn in held.turns] == [THEM, HER, THEM, HER]
    assert list(held.silences) == [4.0, 36.0, 2.0]
    # A parting is not read from the words: a greeting does not end a with.
    taking.read("Good morning.", who=INES, at=500.0)
    assert withs.current(INES) is held
    assert taking.left(INES, by=THEM, at=600.0)
    assert withs.current(INES) is None and held.left_by == THEM
    assert not record.thing(INES).under_way
    assert not taking.left(INES, by=THEM, at=601.0)


def test_deferred_chat_cannot_move_to_a_new_activity_or_settle_a_later_remark(record):
    taking, activities = _taking(record)
    original = activities.begin(INES, FILM, at=1.0)
    replacement = activities.begin(INES, HERON, at=5.0)
    taking.she_said("The heron landed.", who=INES, admitted_at=2.0, at=6.0)
    assert not original.turns and not replacement.turns
    replacement.said(HER, 12.0, about=[HERON], until=13.0, unprompted=True)
    taking.she_said("The heron landed.", who=INES, admitted_at=7.0, at=10.0)
    assert len(replacement.turns) == 1 and replacement.went_by == 0
    replacement.said(THEM, 14.0, about=[HERON], until=15.0)
    assert replacement.taken_up == 1


def test_the_shared_thing_speaking_is_not_a_turn_of_theirs():
    held = With(who=INES, what=FILM, began=0.0)
    ended = _talked(held)
    held.said(IT, ended + 3.0, until=ended + 9.0)
    assert list(held.silences) == [4.0, 6.0, 5.0, 30.0, 8.0]
    assert held.speaking(ended + 5.0) == IT
    assert worth_saying_now(held, ended + 5.0, interest=0.0, spoken_to=True).speak


# ── on her own fast model ───────────────────────────────────────────

HER_FAST_MODEL = Path.home() / ".aura/models/Qwen2.5-1.5B-Instruct-4bit"


# External: it loads her fast model from her models directory into the test's own process, beside her resident 27B
# (tests/conftest.py refuses that in an unmarked test, 17 November 2026).
@pytest.mark.external
@pytest.mark.skipif(not HER_FAST_MODEL.exists(), reason="her fast model is not on this host")
def test_her_own_model_tells_bryans_invitation_from_bryans_task():
    """His two sentences, with nothing told to the model and no system message."""
    from core.brain.llm.what_she_expects_next import ExpectsNext, transcript_of

    assert "system" not in transcript_of("anything at all")
    reader = WhatItAsksOfHer(ExpectsNext(HER_FAST_MODEL).score)
    for said in (
        "Why is the sky blue?", "I got the job.", "Set a timer for twenty minutes.", "Hello Aura.",
        "It snowed here this morning.", "What do limpets eat?", "Close all the windows I have open.",
        "My daughter took her first steps today.", "How long do wrens live?", "Put that album on.",
        "Want to hang out for a bit?", "Bye for now.",
    ):
        assert reader.remember(said)
    invited = reader.heard("Hey do you want to watch this video with me?")
    asked = reader.heard("hey, watch this youtube video for 10 minutes and comment on it as you watch.")
    assert invited.kind == "join" and invited.by_kind["join"] > invited.by_kind["do"]
    assert asked.kind == "do" and asked.by_kind["do"] > asked.by_kind["join"]


# ── through the door a turn actually comes in by ────────────────────


def test_a_turn_with_no_name_on_it_is_from_whoever_she_is_with(record):
    """Live, 13 October: chat came through the kernel, which names nobody, and nothing was read."""
    from core.together.taking_it_up import who_it_is, who_she_is_with

    assert who_she_is_with(record) == who_it_is("", "")
    _lived(record, {INES: 0.5, "person:marek": 0.1}, turns=3)
    assert who_she_is_with(record) == "person:marek"  # the last she met
    record.started(INES, "conversation", label="ines")
    assert who_she_is_with(record) == INES  # whoever she is in the middle of talking with


def test_a_turn_hands_over_the_same_words_twice_and_they_are_read_once(record):
    _lived(record, {INES: 0.5})
    taking, withs = _taking(record)
    withs.begin(INES, FILM, at=19.0)
    said = "Do you want to watch this video with me?"
    first = taking.read(said, who=INES, at=20.0)
    again = taking.read(said, who=INES, at=21.0)
    assert again is first
    assert len(withs.current(INES).turns) == 1


# ── on the desktop the worker that owns the model takes the scores ──


class _TinyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) % 50 for char in str(text)]


def _tiny_model(batch):
    """Likes later token ids better, whatever came before them."""
    import mlx.core as mx

    rows, length = batch.shape
    return mx.broadcast_to(mx.arange(50).astype(mx.float32), (rows, length, 50))


class _Steering:
    def __init__(self) -> None:
        self.alpha, self.during = 5.4, []

    def controlled_measurement(self):
        import contextlib

        @contextlib.contextmanager
        def held():
            before = self.alpha
            try:
                yield
            finally:
                self.alpha = before

        return held()

    def set_alpha(self, alpha: float) -> None:
        self.alpha = alpha
        self.during.append(alpha)


def test_the_worker_scores_candidates_unsteered_and_writes_nothing():
    import json
    import threading

    from core.brain.llm.what_she_expects_next import as_a_job_of_the_worker, score_next_turns

    steering = _Steering()
    # "a" is token 47 and "y" is token 21.
    job = {"id": "j1", "action": "generate", "expect_next": ["watch this with me?", "a", "y", "aaa"]}
    answer = as_a_job_of_the_worker(job, _tiny_model, _TinyTokenizer(), steering, threading.Lock())
    scores = json.loads(answer["text"])
    assert answer["status"] == "ok" and answer["id"] == "j1" and answer["tokens_used"] == 0
    assert scores == pytest.approx(score_next_turns(_tiny_model, _TinyTokenizer(), "watch this with me?", ["a", "y", "aaa"]))
    # Later ids are likelier, and a longer candidate is the sum over its tokens,
    # with the padding beside a shorter one counted for nothing.
    assert scores[0] > scores[1]
    assert scores[2] == pytest.approx(3 * scores[0])
    assert steering.during == [0.0] and steering.alpha == 5.4  # stood down for the pass, and back


def test_a_job_with_nothing_to_score_and_a_pass_that_fails_are_both_answered():
    import threading

    from core.brain.llm.what_she_expects_next import as_a_job_of_the_worker

    assert as_a_job_of_the_worker({"id": "j", "expect_next": ["only what was said"]}, _tiny_model, _TinyTokenizer(), None, threading.Lock())["text"] == "[]"

    def broken(batch):
        raise RuntimeError("no room")

    failed = as_a_job_of_the_worker({"id": "j", "expect_next": ["said", "Aa"]}, broken, _TinyTokenizer(), None, threading.Lock())
    assert failed["status"] == "error" and "no room" in failed["message"]


def test_inside_a_turn_the_answer_uses_the_bound_principal(record, monkeypatch):
    import asyncio

    from core.brain import what_she_is_given
    from core.runtime.principal_context import relational_principal_scope
    from core.together import taking_it_up

    _lived(record, {INES: 0.5})
    record.started("person:someone else", "a second conversation")
    taking = TakingItUp(record=record, together=Together())
    monkeypatch.setattr(taking_it_up, "_TAKING", taking)
    said = "Do you want to watch this video with me?"
    try:
        with relational_principal_scope("ines"):
            read = asyncio.run(taking_it_up.heard_in_a_turn(said))
    finally:
        if taking.of_this_turn in what_she_is_given.OF_THIS_TURN:
            what_she_is_given.OF_THIS_TURN.remove(taking.of_this_turn)
    assert read["proposal"]["kind"] == "join" and read["who"] == INES
    assert taking.of_this_turn(said).startswith(HEADER)

def test_the_real_client_asks_its_worker_with_one_job_that_writes_nothing():
    import asyncio
    import json

    from core.brain.llm.mlx_client import MLXLocalClient

    client = object.__new__(MLXLocalClient)
    sent: list[dict] = []

    async def generate_text_async(prompt, **kwargs):
        sent.append({"prompt": prompt, **kwargs})
        return json.dumps([-3.5, -9.25])

    client.generate_text_async = generate_text_async
    assert asyncio.run(client.expect_next("want to watch this?", ["I'd love to.", "Done."])) == [-3.5, -9.25]
    job = sent[0]
    assert job["expect_next"] == ["want to watch this?", "I'd love to.", "Done."]
    assert job["internal_inference"] is True and job["max_tokens"] == 1 and job["temperature"] == 0.0

    async def gave_the_wrong_count(prompt, **kwargs):
        return json.dumps([-3.5])

    client.generate_text_async = gave_the_wrong_count
    assert asyncio.run(client.expect_next("want to watch this?", ["I'd love to.", "Done."])) == []


@pytest.mark.parametrize("said", [
    'She wrote "Do you want to watch this video with me?"',
    'Why do you want to watch this video with me?',
    'Do you not want to watch it with me?',
    'Could you tell me if Jordan wants to watch it with me?',
    'I wish you had watched it with me.',
])
def test_mentions_reports_and_negation_do_not_offer_participation(said, record):
    taking, withs = _taking(record)
    read = taking.read(said, who=INES)
    assert read["proposal"]["kind"] != "join"
    assert read["answer"] is None and withs.current(INES) is None

def test_what_was_said_is_read_before_her_model_is_handed_the_turn():
    """Live, 13 October: read in the tool step after, her reply said yes to her record's "not now"."""
    gate = Path("core/brain/inference_gate.py").read_text()
    # A turn of her own (a remark while watching) is said by nobody to her, and is not read as said (9e5636d9b).
    reading = gate.index('await self._read_what_was_said_first(_is_user_facing and not context.get("her_own_turn"), '
                         "initial_visible_user_prompt)")
    assert reading < gate.index("messages, system_prompt = for_her_model(", reading)
    serving = Path("core/brain/inference_gate_turn_serving.py").read_text()
    assert 'await heard_in_a_turn(str(said))' in serving
    worker = Path("core/brain/llm/mlx_worker.py").read_text()
    assert 'if action == "generate" and (job.get("expect_next") or job.get("surprise_of")):' in worker
    assert '"expect_next": [str(c) for c in (kwargs.get("expect_next") or ())]' in Path("core/brain/llm/mlx_client.py").read_text()


def test_the_reading_started_from_a_turn_reaches_the_with_and_her_model(record, monkeypatch):
    import asyncio

    from core.brain import what_she_is_given
    from core.together import taking_it_up

    _lived(record, {INES: 0.5})
    taking, withs = _taking(record)
    monkeypatch.setattr(taking_it_up, "_TAKING", taking)
    said = "Do you want to watch this video with me?"

    async def a_turn():
        taking_it_up.hear_in_the_background(said)
        await asyncio.gather(*list(taking_it_up._HEARING))

    try:
        asyncio.run(a_turn())
        assert taking.of_this_turn in what_she_is_given.OF_THIS_TURN
        assert withs.current(INES) is None
        assert taking.of_this_turn(said).startswith(HEADER)
    finally:
        if taking.of_this_turn in what_she_is_given.OF_THIS_TURN:
            what_she_is_given.OF_THIS_TURN.remove(taking.of_this_turn)


# ── kept, and used to spare her large model ─────────────────────────


def test_the_scorer_does_not_load_a_model_where_mlx_is_kept_off_the_gpu(monkeypatch):
    """Live, 13 October: it loaded in the desktop's parent and ground one core on the CPU."""
    import mlx.core as mx

    from core.brain.llm.what_she_expects_next import ExpectsNext

    if not HER_FAST_MODEL.exists():
        pytest.skip("her fast model is not on this host")
    monkeypatch.setattr(mx, "default_device", lambda: mx.cpu)
    ear = ExpectsNext(HER_FAST_MODEL)
    assert ear.score("Do you want to watch this with me?", ["I'd love to."]) == []
    assert ear.status() == {"loaded": False, "refused": "this process keeps MLX off the GPU", "model": HER_FAST_MODEL.name}
    # And with nothing scored, nothing is read and nothing is waited on twice.
    reader = WhatItAsksOfHer(ear.score)
    assert reader.heard("Do you want to watch this with me?").kind == ""


# ── what she can sense and reach, and what is on the screen ─────────


class _Seen:
    def __init__(self, summary, known=True):
        self.summary, self.known = summary, known

    def as_evidence_line(self):
        return self.summary


def _senses_and_screen(monkeypatch, taking_it_up, screen="Safari — Herons at dawn — YouTube\n0:42 / 3:10"):
    from core.self import capability_ledger

    class Ledger:
        def measure_all(self):
            return {
                "screen_sight": _Seen("I can capture and read this screen."),
                "world_access": _Seen("I can reach the web."),
                "camera": _Seen("unknown", known=False),
            }

    monkeypatch.setattr(capability_ledger, "get_capability_ledger", lambda: Ledger())

    async def the_screen_now():
        return screen

    monkeypatch.setattr(taking_it_up, "_the_screen_now", the_screen_now)


def test_a_joint_question_reads_readiness_and_an_ongoing_activity_has_shared_sight(record, monkeypatch):
    """Live, 13 October: invited to watch a video in his browser, she denied having screen or web."""
    import asyncio

    from core.together import taking_it_up

    _lived(record, {INES: 0.5})
    record.started(INES, "conversation", label="ines")
    taking = TakingItUp(record=record, together=Together())
    monkeypatch.setattr(taking_it_up, "_TAKING", taking)
    _senses_and_screen(monkeypatch, taking_it_up)
    said = "Do you want to watch this video with me?"
    try:
        asyncio.run(taking_it_up.heard_in_a_turn(said))
    finally:
        from core.brain import what_she_is_given

        if taking.of_this_turn in what_she_is_given.OF_THIS_TURN:
            what_she_is_given.OF_THIS_TURN.remove(taking.of_this_turn)
    given = taking.of_this_turn(said)
    assert given.startswith(HEADER)
    assert f"{taking_it_up.SENSES_HEADER}\n- I can capture and read this screen.\n- I can reach the web." in given
    assert "unknown" not in given  # what could not be measured is not said
    assert taking_it_up.SCREEN_HEADER not in given
    held = taking._withs().begin(INES, FILM)
    followup = "Can you compare what we saw with me?"
    taking.read(followup, who=INES)
    asyncio.run(taking.take_what_it_needs())
    assert taking_it_up.SCREEN_HEADER in taking.of_this_turn(followup)
    assert held.in_view(time.time()).what == "Safari — Herons at dawn — YouTube"
    assert not held.in_common("Safari — Herons at dawn — YouTube")


def test_a_request_carries_her_senses_and_a_telling_carries_nothing(record, monkeypatch):
    import asyncio

    from core.together import taking_it_up

    taking, _withs = _taking(record)
    monkeypatch.setattr(taking_it_up, "_TAKING", taking)
    _senses_and_screen(monkeypatch, taking_it_up)
    asked = "Watch this video for ten minutes and comment on it."
    taking.read(asked, who=INES, at=1.0)
    asyncio.run(taking.take_what_it_needs())
    given = taking.of_this_turn(asked)
    assert taking_it_up.SENSES_HEADER in given and taking_it_up.SCREEN_HEADER not in given
    told = "The wrens left the boot this morning."
    taking.read(told, who=INES, at=2.0)
    asyncio.run(taking.take_what_it_needs())
    assert taking.of_this_turn(told) == ""


def test_a_shared_activity_only_grounds_the_chat_that_opened_it(record, monkeypatch):
    import asyncio

    from core.conversation.session_scope import conversation_session_scope
    from core.together import taking_it_up

    taking = TakingItUp(record=record, together=Together())
    _senses_and_screen(monkeypatch, taking_it_up)
    question = "The herons were beautiful."

    async def converse():
        with conversation_session_scope("film"):
            held = taking._withs().begin(INES, FILM)
            await taking.take_what_it_needs(taking.read(question, who=INES))
            assert taking_it_up.SCREEN_HEADER in taking.of_this_turn(question)
        original_turns = len(held.turns)
        with conversation_session_scope("unrelated"):
            await taking.take_what_it_needs(taking.read(question, who=INES))
            assert taking.of_this_turn(question) == ""
            taking.she_said("It was lovely", who=INES)
        assert len(held.turns) == original_turns
        with conversation_session_scope("film"):
            followup = "The birds stayed still."
            await taking.take_what_it_needs(taking.read(followup, who=INES))
            assert taking_it_up.SCREEN_HEADER in taking.of_this_turn(followup)

    asyncio.run(converse())


def test_what_the_screen_shows_moves_the_withs_field_by_how_much_it_changed(record, monkeypatch):
    from core.together.taking_it_up import _how_much_changed

    held = With(who=INES, what=FILM, began=0.0)
    assert _how_much_changed(held, "a heron stands in the reeds") is None
    assert _how_much_changed(held, "a heron stands in the reeds") == 0.0
    assert _how_much_changed(held, "credits roll now") == 1.0
    assert _how_much_changed(held, "credits roll later") == pytest.approx(0.5)


def test_what_she_is_unsure_of_is_counted_for_each_side():
    """The same rule her wants are ranked by: liking plus the root of its variance."""
    import types

    from core.together import her_answer as answering

    class Held:
        def __init__(self, key, liking, unsure, contacts=3, under_way=None):
            self.key, self.liking, self.unsure, self.contacts = key, liking, unsure, contacts
            self.label, self.under_way, self.open = key, under_way or {}, {}
            self.during = types.SimpleNamespace(times=0, liking=0.0)
            self.kind = key.split(":", 1)[0]

    def record_with(person_unsure):
        things = {
            INES: Held(INES, 0.0, person_unsure),
            HERON: Held(HERON, 0.1, 0.0001, under_way={"reading": 1}),
        }
        return types.SimpleNamespace(
            _things=things, thing=things.get, decided=lambda: None, known=lambda key: None,
        )

    assert answering.her_answer(record_with(0.0001), INES, []).joins is False  # well known: the mean decides
    assert answering.her_answer(record_with(0.25), INES, []).joins is True  # little known: the doubt counts for her


def test_a_thing_she_knows_she_dislikes_is_still_not_now_whatever_she_is_unsure_of(record):
    for turn in range(40):
        key, worth = ((FILM, -0.6), (HERON, 0.6))[turn % 2]
        record.met([key], worth, reachable=[key], labels={key: key.split(":", 1)[1]})
    record.met([INES], 0.1, reachable=[INES], labels={INES: "ines"})
    assert her_answer(record, INES, [FILM]).joins is False


# ── remarks while watching together ─────────────────────────────────


class _Screen:
    def __init__(self, capture, source="Safari"):
        self.capture, self.source = capture, source


def _watching_with_ines(monkeypatch, *, said_since=True, interest_of=0.9):
    from core.conversation import persistence
    from core.together import remarks

    held = With(who=INES, what=FILM, began=1000.0)
    _talked(held, start=1000.0)
    held.remarks, held.taken_up = 6, 6
    stored = [
        {"role": "user", "content": "Do you want to watch this with me?", "created_at": 1000.5},
        {"role": "aura", "content": "Count me in.", "created_at": 1001.0},
    ] if said_since else []

    from core.conversation import sitting

    import threading
    event_loop_thread = threading.get_ident()

    class Store:
        def get_session_history(self, session, *, limit, principal_id, principal_surface, include_work_notices, for_recall):
            assert session == "watching-session" and principal_id == "ines"
            assert principal_surface == "owner" and include_work_notices is False and for_recall is True
            assert threading.get_ident() != event_loop_thread
            return stored[:limit]

    conversation = sitting.DeskConversation("watching-session", "ines", "watch-request", 1001.0)
    monkeypatch.setattr(sitting, "desk_context", lambda: sitting.DeskContext(conversation))
    monkeypatch.setattr(persistence, "get_persistence", lambda: Store())
    monkeypatch.setattr(remarks, "_interest", lambda capture, change: (interest_of, HERON))
    asked: list[dict] = []

    class Router:
        async def think(self, prompt, **kwargs):
            asked.append({"prompt": prompt, **kwargs})
            return (True, "Look at how still it stands before the strike.", {})

    from core.container import ServiceContainer

    monkeypatch.setattr(
        ServiceContainer, "get",
        classmethod(lambda cls, name, default=None: Router() if name == "llm_router" else default),
    )
    return held, asked


def test_in_a_lull_she_says_something_about_what_they_are_watching(monkeypatch):
    import asyncio

    from core.together.remarks import remark_in_a_with
    from core.utils.injected_blocks import RUNTIME_EVIDENCE_ROLE

    held, asked = _watching_with_ines(monkeypatch)
    later = held.turns[-1].until + 60.0
    said = asyncio.run(remark_in_a_with(held, _Screen("A heron stands in the shallows\n1:12 / 3:10"), now=later))
    assert said == "Look at how still it stands before the strike."
    job = asked[0]
    assert job["system_prompt"] == "" and job["is_background"] is True
    assert [m["role"] for m in job["messages"]] == ["user", "assistant", RUNTIME_EVIDENCE_ROLE]
    assert job["messages"][-1]["content"].startswith("## WHAT IS ON THE SCREEN\nSafari\nA heron stands")
    # The field moved, and her remark is a turn of the with that waits to be taken up.
    assert held.in_view(later).what == "A heron stands in the shallows"
    assert not held.in_common("A heron stands in the shallows")
    assert held.turns[-1].by == HER and held.remarks == 7


def test_a_remark_from_a_different_activity_does_not_read_the_current_desk_chat(monkeypatch):
    import asyncio

    from core.together import remarks

    held, asked = _watching_with_ines(monkeypatch)
    held.session_id = "other-session"
    assert asyncio.run(remarks._her_remark(held, "A bird is on the screen.", "Safari")) == ""
    assert asked == []



@pytest.mark.parametrize("interruption_finished", [False, True])
def test_a_finished_remark_cannot_take_the_floor_after_someone_started_talking(monkeypatch, interruption_finished):
    import asyncio

    from core.together.remarks import remark_in_a_with

    held, _ = _watching_with_ines(monkeypatch)
    later = held.turns[-1].until + 60.0

    async def compose(_observation):
        at = time.time() - 1.0
        held.said(THEM, at, until=at + 0.5 if interruption_finished else None)
        return "Here is something from the earlier silence."

    said = asyncio.run(remark_in_a_with(held, _Screen("A heron in the shallows"), now=later, compose=compose))
    assert said == ""
    assert held.turns[-1].by == THEM and held.remarks == 6


def test_surface_offer_has_no_effect_on_shared_remark_history_until_displayed(monkeypatch):
    import asyncio

    from core.together.remarks import remark_in_a_with

    held, asked = _watching_with_ines(monkeypatch)
    later = held.turns[-1].until + 60.0
    before = (list(held.turns), held.remarks, set(held.remarked_on))
    attempts = []

    def accept(words, displayed):
        attempts.append((words, displayed))
        return True

    assert asyncio.run(remark_in_a_with(
        held, _Screen("A heron stands in the shallows"), now=later, offer=accept,
    )) == "Look at how still it stands before the strike."
    assert attempts and asked
    assert (list(held.turns), held.remarks, held.remarked_on) == before
    attempts[0][1](later)
    assert held.remarks == before[1] + 1
    assert held.turns[-1].at == later


def test_she_does_not_talk_over_him_and_the_field_still_moves(monkeypatch):
    import asyncio

    from core.together.remarks import remark_in_a_with

    held, asked = _watching_with_ines(monkeypatch)
    now = held.turns[-1].until + 30.0
    held.said(THEM, now - 1.0)
    assert asyncio.run(remark_in_a_with(held, _Screen("The heron strikes"), now=now)) == ""
    assert asked == [] and held.in_view(now).what == "The heron strikes"


def test_nothing_of_interest_is_not_said(monkeypatch):
    import asyncio

    from core.together.remarks import remark_in_a_with

    held, asked = _watching_with_ines(monkeypatch, interest_of=0.0)
    assert asyncio.run(remark_in_a_with(held, _Screen("Loading..."), now=held.turns[-1].until + 60.0)) == ""
    assert asked == []


def test_with_no_turn_of_theirs_in_the_with_there_is_no_turn_of_hers_to_write(monkeypatch):
    import asyncio

    from core.together.remarks import remark_in_a_with

    held, asked = _watching_with_ines(monkeypatch, said_since=False)
    assert asyncio.run(remark_in_a_with(held, _Screen("A heron"), now=held.turns[-1].until + 60.0)) == ""
    assert asked == []


def test_while_a_with_is_open_her_screen_looks_go_to_it():
    source = Path("core/perception/ambient_presence.py").read_text()
    body = source[source.index("async def _consider_speaking"):]
    body = body[:body.index("# ── what the UI reads")]
    assert "get_together().current(session_id=conversation.session_id if conversation else None)" in body
    # Unless she is hidden she keeps the person company, and with nobody to keep company with she says nothing:
    # there is no list of fault words to speak from instead (17 November 2026).
    assert "if held is None and self.mode is not PresenceMode.HIDDEN:" in body
    assert "consider_utterance" not in body
    # Keeping him company at the desk, the with decides and her own unprompted turn writes it.
    assert "held, seen, against_usual=True, compose=compose_at_the_desk, offer=offer," in body


def test_the_space_between_her_own_remarks_is_no_silence_of_the_pair():
    """LIVE 7 November 2026, dress rehearsal: asked to think out loud and answered by nobody, each remark waited out
    the space her last two had left, and the spaces grew from 48 s to 185 s."""
    held = With(who=INES, what=FILM, began=0.0)
    held.invited = 3
    held.said(THEM, 0.0, until=2.0)
    held.said(HER, 6.0, until=20.0, unprompted=True)
    held.said(HER, 68.0, until=90.0, unprompted=True)
    held.said(HER, 229.0, until=250.0, unprompted=True)
    assert list(held.silences) == [4.0]
    held.said(THEM, 252.0, until=253.0)
    assert list(held.silences) == [4.0, 2.0]


def test_invited_and_answered_by_nobody_any_pause_is_her_moment():
    held = With(who=INES, what=FILM, began=0.0)
    held.invited = 3
    held.said(HER, 10.0, until=25.0, unprompted=True)
    held.said(HER, 60.0, until=80.0, unprompted=True)
    assert held.moment(85.0) == 1.0


def test_a_still_screen_after_one_that_moved_is_not_a_free_moment_to_speak():
    """LIVE 17 November 2026, 12:08 local: two looks into keeping Bryan company, attention held read 0.000 from one
    earlier change, so a remark worth 0.031 cost nothing and was made."""
    from core.together.when_to_say_something import worth_saying_now

    held = With(who=INES, what=FILM, began=0.0)
    held.shown("a page", 10.0, change=0.6)
    held.shown("the same page", 40.0, change=0.0)
    assert 0.0 < held.eventful() < 0.5
    assert not worth_saying_now(held, 41.0, interest=0.031).speak



@pytest.mark.asyncio
async def test_identical_text_in_another_turn_cannot_reuse_the_previous_participants_evidence(record):
    from core.conversation.session_scope import conversation_session_var, conversation_turn_var

    _lived(record, {INES: 0.5})
    taking, _ = _taking(record)
    said = "Would you like to compare the results with me?"
    session = conversation_session_var.set("visit")
    first = conversation_turn_var.set("first")
    try:
        await taking.heard(said, who=INES)
        assert taking.of_this_turn(said).startswith(HEADER)
        second = conversation_turn_var.set("second")
        try:
            assert taking.of_this_turn(said) == ""
            await taking.heard(said, who="")
            assert taking.of_this_turn(said) == ""
        finally:
            conversation_turn_var.reset(second)
        assert taking.of_this_turn(said) == ""
    finally:
        conversation_turn_var.reset(first)
        conversation_session_var.reset(session)


def test_shared_media_cannot_end_or_mask_an_overlapping_persons_speech():
    held = With(who=INES, what=FILM, began=0.0)
    person = held.said(THEM, 1.0)
    held.said(IT, 2.0, until=4.0)
    assert person.until is None
    assert held.speaking(3.0) == THEM
    assert held.speaking(5.0) == THEM
    assert held.moment(5.0) == 0.0
    held.stopped_speaking(THEM, 6.0)
    held.said(IT, 7.0, until=10.0)
    held.said(HER, 8.0, until=9.0)
    assert tuple(held.silences) == (2.0,)
    assert held.speaking(8.5) == HER
    assert held.speaking(9.5) == IT
    assert held.quiet(9.5) == 0.5


def test_a_completed_later_turn_does_not_mask_ongoing_overlapping_speech():
    held = With(who=INES, what=FILM, began=0.0)
    held.said(THEM, 1.0, until=6.0)
    held.said(HER, 2.0, until=3.0)
    assert held.speaking(4.0) == THEM
    assert held.quiet(4.0) == 0.0
    assert held.moment(4.0) == 0.0
    assert held.quiet(7.0) == 1.0


def test_social_timing_reopens_only_observed_history_of_the_same_participant_and_session(tmp_path, monkeypatch):
    from core.conation import what_she_wants

    path = tmp_path / "social-history.json"
    first_record = WhatSheWants(path=path)
    monkeypatch.setattr(what_she_wants, "get_what_she_wants", lambda: first_record)
    first = Together()
    activity = first.begin(INES, FILM, session_id="shared-watch", at=100.0)
    ended = _talked(activity, start=100.0)
    activity.said(HER, ended + 30, about=[HERON], until=ended + 31, unprompted=True)
    activity.said(THEM, ended + 32, about=[HERON], until=ended + 33)
    activity.said(HER, ended + 40, about=[FILM], until=ended + 41, unprompted=True)
    first.end(INES, by=THEM, session_id="shared-watch", at=ended + 50)

    reopened = WhatSheWants(path=path)
    monkeypatch.setattr(what_she_wants, "get_what_she_wants", lambda: reopened)
    new = Together()
    same = new.begin(INES, FILM, session_id="shared-watch", at=500.0)
    assert same.prior_silences == tuple(activity.silences)
    assert same.remarks == 0 and same.prior_settled == same.prior_taken_up == 1
    assert same.welcome() == pytest.approx(2 / 3)
    assert same.moment(520.0) is not None
    assert not same.in_common(HERON)
    # Equal current views and interest, different retained experience.
    without_history = With(who=INES, what=FILM, began=500.0)
    assert worth_saying_now(same, 520.0, interest=0.8).speak
    assert not worth_saying_now(without_history, 520.0, interest=0.8).speak
    for who, session in ((INES, "private-other-session"), ("person:someone-else", "shared-watch")):
        separate = new.begin(who, FILM, session_id=session, at=500.0)
        assert separate.welcome() == 0.5 and separate.moment(520.0) is None
    new.end(INES, by=THEM, session_id="shared-watch", at=550.0)
    assert reopened.shared_timing(INES, FILM, "shared-watch")["settled"] == 1


def test_a_delayed_capture_does_not_replace_the_shared_referent_in_view():
    held = With(who=INES, what=FILM, began=0.0)
    held.shown("the bow", 2.0)
    latest = held.shown("the stern", 8.0, shared=True)
    held.shown("a figure on the dock", 4.0)

    assert held.in_view(8.0) is latest
    assert held.before(8.0).what == "a figure on the dock"
    assert held.in_common("the stern")
    assert not held.in_common("a figure on the dock")


@pytest.mark.asyncio
async def test_an_overlapping_screen_read_cannot_replace_the_view_or_enter_the_turn(record, monkeypatch):
    from core.together import taking_it_up

    taking, together = _taking(record)
    _senses_and_screen(monkeypatch, taking_it_up)
    activity = together.begin(INES, FILM)

    async def delayed():
        activity.shown("A newer reading", time.time())
        return "An earlier view"

    monkeypatch.setattr(taking_it_up, "_the_screen_now", delayed)
    asked = "Can you compare what we saw with me?"
    reading = taking.read(asked, who=INES)
    await taking.take_what_it_needs(reading)
    assert [view.what for view in activity.field_of_view] == ["A newer reading"]
    assert "screen" not in reading
    assert taking_it_up.SCREEN_HEADER not in taking.of_this_turn(asked)

    _senses_and_screen(monkeypatch, taking_it_up, screen="A fresh view")
    await taking.take_what_it_needs(reading)
    assert reading["screen"] == "A fresh view"
    assert activity.in_view(time.time()).what == "A fresh view"


def test_a_remark_does_not_follow_a_view_that_changed_while_it_was_composed(monkeypatch):
    import asyncio

    from core.together.remarks import remark_in_a_with

    held, _ = _watching_with_ines(monkeypatch)
    later = held.turns[-1].until + 60.0

    async def compose(_observation):
        held.shown("the next scene", later + 1.0)
        return "Look at the bird."

    assert asyncio.run(remark_in_a_with(held, _Screen("A heron in the shallows"), now=later, compose=compose)) == ""
    assert held.remarks == 6


def test_delayed_utterance_cannot_settle_a_replacement_activity_or_a_newer_turn(record, monkeypatch):
    from core.language import what_she_is_asked_to_do

    taking, withs = _taking(record)
    original = withs.begin(INES, FILM, at=10.0)
    read_joint_questions = what_she_is_asked_to_do.joint_action_questions

    def replace_while_reading(said):
        replacement = withs.begin(INES, "compare the schedules", at=21.0)
        replacement.said(HER, 22.0, until=22.0, unprompted=True)
        return read_joint_questions(said)

    monkeypatch.setattr(what_she_is_asked_to_do, "joint_action_questions", replace_while_reading)
    result = taking.read("Would you like to compare notes with me?", who=INES, at=20.0)
    current = withs.current(INES)
    assert current is not original and len(current.turns) == 1
    assert original.ended == 21.0 and not original.turns
    assert current.taken_up == current.went_by == 0
    assert result["with"] is None and result["answer"] is None

    monkeypatch.setattr(what_she_is_asked_to_do, "joint_action_questions", read_joint_questions)
    taking.read("I was already speaking.", who=INES, at=21.5)
    assert len(current.turns) == 1 and current.taken_up == current.went_by == 0
    taking.read("Let's look at the plan.", who=INES, at=23.0)
    assert len(current.turns) == 2 and current.turns[-1].at == 23.0
