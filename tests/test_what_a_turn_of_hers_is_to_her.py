"""What each turn of something she does is to her, and her own turn on it when saying is worth more than quiet
(core/together/as_it_goes.py).

Bryan, 4 December 2026: "Real Aura saying how she feels and what she's thinking. Not timed. Not scripted." What she
said of each move was a set sentence ("They played ..., as I expected.") and nothing of a game reached what she feels.
"""
from __future__ import annotations

import asyncio

import pytest

import core.agency.playing_pieces_by_kind as playing
from core.interiority.service import InteriorityService
from core.together.a_with import Together
from core.together.as_it_goes import HEADING, AsItGoes, ATurnOfIt, the_reading, what_it_is_to_her
from tests.fixtures.a_board_application import BoardApplication
from tests.fixtures.a_game_of_pieces_to_learn import NOBODYS_GAME

pytestmark = pytest.mark.unit

GAME = "playing a game in a window"
THEM = "the other side in a window"


def _turn(**fields) -> ATurnOfIt:
    return ATurnOfIt(**{"doing": GAME, "other": THEM, "record": (3 / 14, 14), "foresaw": (9, 14), **fields})


@pytest.fixture
def interior(tmp_path, monkeypatch) -> InteriorityService:
    monkeypatch.setenv("AURA_STATE_ROOT", str(tmp_path))
    return InteriorityService()


def test_a_turn_uses_its_own_progress_and_prediction_readings(interior) -> None:
    notes = interior.ledger.notes
    notes.note_goal_delta(GAME, 0.6)
    notes.note_expectation("social", THEM, 0.95)
    felt = what_it_is_to_her(_turn(theirs="a move", foreseen=False, chance_before=0.30, chance_now=0.18), interior)
    assert felt.frame["congruence"].value == pytest.approx(-0.12)
    # Unforeseen, by a foresight that comes true 10 times in 16 by Laplace's rule: the move had 6 chances in 16.
    assert felt.frame["expectation_deviation"].value == pytest.approx(10 / 16)
    assert notes.goal_delta(GAME) == 0.6
    assert notes.expectation("social", THEM) == 0.95
    rival = interior.ledger.standing.rivalry_for(THEM)
    assert rival is not None and rival.standard == pytest.approx((14 * (11 / 14) + 1) / 16)
    unread = what_it_is_to_her(_turn(theirs="another move"), interior)
    assert not unread.frame["congruence"].present
    assert not unread.frame["expectation_deviation"].present


def test_another_appraisal_cannot_replace_the_activitys_readings(interior, monkeypatch) -> None:
    from core.interiority import telemetry
    from core.interiority.event import EventKind, InteriorEvent

    other = InteriorEvent(EventKind.OWN_ACTION, object="an unrelated activity")

    def publish(state, **_counts):
        if state.event_id != other.event_id:
            interior.tick(other)

    monkeypatch.setattr(telemetry, "publish", publish)
    felt = what_it_is_to_her(_turn(theirs="their next move", foreseen=False), interior)
    assert interior.last().event_id == other.event_id
    assert felt.frame.event.event_id == felt.state.event_id
    assert any(faculty == "rival friend" for faculty, *_ in felt.stirred)


def test_ambient_observations_do_not_describe_an_activitys_other_party(interior, monkeypatch) -> None:
    from core.interiority.event import EventKind, InteriorEvent
    from core.interiority.evidence import measured

    monkeypatch.setattr("core.interiority.service.live_channels", lambda **_kw: {"face": measured(1.0)})
    felt = what_it_is_to_her(_turn(theirs="their next move"), interior)
    assert not felt.frame.event.channel("face").present
    interior.tick(InteriorEvent(EventKind.SOCIAL, subject="a participant in the room"))
    assert interior.last_frame().event.channel("face").present


def test_a_turn_weighs_by_what_it_did_to_her_chances_or_how_far_it_was_from_what_she_expected(interior) -> None:
    def weight(**fields) -> float:
        return what_it_is_to_her(_turn(**fields), interior).weight()

    unforeseen_and_worse = weight(theirs="m", foreseen=False, chance_before=0.30, chance_now=0.18)
    foreseen_and_better = weight(theirs="m", foreseen=True, chance_before=0.30, chance_now=0.55)
    foreseen_and_level = weight(theirs="m", foreseen=True, chance_before=0.30, chance_now=0.30)
    assert unforeseen_and_worse > foreseen_and_better > foreseen_and_level > 0.0
    assert weight(theirs="m") == 0.0  # nothing measured is nothing to her
    assert weight(ended="lost", chance_before=0.40, chance_now=0.0) > weight(ended="lost", chance_before=0.05,
                                                                              chance_now=0.0)


def test_the_reading_is_what_her_systems_hold_and_what_her_appraisal_made_of_it(interior) -> None:
    turn = _turn(theirs="their bishop from c8 to g4", foreseen=False, instead="their pawn from d7 to d5",
                 chance_before=0.30, chance_now=0.18, mine="my knight from g1 to f3", because="It looks about even",
                 expects="their bishop from g4 to f3", hard=True)
    reading = the_reading(turn, what_it_is_to_her(turn, interior))
    for held in ("their bishop from c8 to g4", "You had foreseen their pawn from d7 to d5", "9 of 14",
                 "30% before their turn, 18% now", "my knight from g1 to f3", "It looks about even",
                 "their bishop from g4 to f3", "far more unsteady", "valence", "rival friend"):
        assert held in reading, held
    # What was not measured is not given as anything.
    bare = the_reading(ATurnOfIt(doing=GAME, theirs="a move"))
    assert "chance" not in bare and "foreseen" not in bare and "valence" not in bare
    uncertain = the_reading(ATurnOfIt(doing=GAME, unresolved_transition="The position changed without a clear move."))
    assert "Unresolved transition" in uncertain and "What they did" not in uncertain


class _Spoken:
    def __init__(self) -> None:
        self.given: list[tuple[str, str]] = []
        self.said: list[str] = []
        self.hold = asyncio.Event()
        self.hold.set()

    async def compose(self, heading: str, reading: str) -> str:
        self.given.append((heading, reading))
        await self.hold.wait()
        return f"words of hers on turn {len(self.given)}"

    async def say(self, text: str) -> bool:
        self.said.append(text)
        return True


def _going(interior, spoken: _Spoken, together: Together, **kwargs) -> AsItGoes:
    return AsItGoes(GAME, together=together, appraise=lambda turn: what_it_is_to_her(turn, interior),
                    compose=spoken.compose, say=spoken.say, who=lambda: "person:someone", lands=lambda _state: None,
                    **kwargs)


def test_her_own_practice_is_felt_and_nothing_is_said(interior) -> None:
    spoken, together = _Spoken(), Together()
    going = _going(interior, spoken, together, watched=False)
    assert asyncio.run(going.take(_turn(theirs="m", foreseen=False, chance_before=0.3, chance_now=0.1))) is None
    assert going.weights and going.weights[0] > 0.0
    assert spoken.given == [] and together.current("person:someone") is None


def test_asked_to_think_out_loud_she_speaks_of_the_turn_that_stands_out_and_not_of_the_ordinary_ones(interior) -> None:
    spoken, together = _Spoken(), Together()
    going = _going(interior, spoken, together, invited=3)

    async def game() -> None:
        for _ in range(4):
            await going.take(_turn(theirs="as foreseen", foreseen=True, chance_before=0.3, chance_now=0.3))
        await going.take(_turn(theirs="a move she never saw coming", foreseen=False, chance_before=0.3,
                               chance_now=0.1))
        await going.finished()

    asyncio.run(game())
    spoke = [say.speak for say in going.weighed]
    # The first turn has nothing to stand out against and is weighed as an even chance of doing so; after it, turns
    # like the ones before say nothing, and the one unlike them is spoken of.
    assert spoke[1:4] == [False, False, False] and spoke[4] is True
    heading, reading = spoken.given[-1]
    assert heading == HEADING and "a move she never saw coming" in reading
    assert spoken.said[-1] == going.said[-1]
    # The with begun for the game ends with it, onto her record.
    assert together.current("person:someone") is None


class _Clock:
    def __init__(self) -> None:
        self.at = 1000.0

    def __call__(self) -> float:
        return self.at


def test_unasked_she_speaks_of_a_turn_that_stands_out_after_a_pause_and_not_in_a_quick_run(interior) -> None:
    """LIVE 4 December 2026, 22:32: unasked, a turn worth 0.642 to her went unsaid, "0.160 against 0.562", and no turn
    of the game could have been said: nothing waiting lost was counted, and the cost of speaking rose every turn."""
    def game(last_gap_s: float) -> list[bool]:
        spoken, together, clock = _Spoken(), Together(), _Clock()
        going = _going(interior, spoken, together, clock=clock)

        async def play() -> None:
            for _ in range(5):
                clock.at += 2.0
                await going.take(_turn(theirs="as foreseen", foreseen=True, chance_before=0.3, chance_now=0.3))
            clock.at += last_gap_s
            await going.take(_turn(theirs="a move she never saw coming", foreseen=False, chance_before=0.3,
                                   chance_now=0.1))
            await going.finished()

        asyncio.run(play())
        return [say.speak for say in going.weighed]

    after_a_pause, in_a_quick_run = game(60.0), game(2.0)
    assert after_a_pause[1:5] == [False] * 4 and after_a_pause[5] is True
    assert in_a_quick_run[1:] == [False] * 5


def test_what_she_does_is_a_with_of_its_own_and_the_one_she_left_for_it_goes_on_her_record(interior,
                                                                                           monkeypatch) -> None:
    import core.together.a_with as a_with

    recorded: list[str] = []
    monkeypatch.setattr(a_with, "_on_her_record", lambda held: recorded.append(held.what))
    spoken, together = _Spoken(), Together()
    together.begin("person:someone", "keeping company at the desk")
    going = _going(interior, spoken, together)

    async def game() -> None:
        await going.take(_turn(theirs="m", foreseen=False, chance_before=0.3, chance_now=0.1))
        assert together.current("person:someone").what == GAME
        await going.finished()

    asyncio.run(game())
    assert recorded == ["keeping company at the desk", GAME]
    assert together.current("person:someone") is None


def test_she_does_not_begin_another_turn_of_hers_while_she_is_putting_one_into_words(interior) -> None:
    spoken, together = _Spoken(), Together()
    going = _going(interior, spoken, together, invited=3)

    async def game() -> None:
        spoken.hold.clear()
        first = asyncio.create_task(going.take(_turn(theirs="m", foreseen=False, chance_before=0.3, chance_now=0.1)))
        while not spoken.given:
            await asyncio.sleep(0)
        await going.take(_turn(theirs="n", foreseen=False, chance_before=0.1, chance_now=0.02))
        spoken.hold.set()
        await first

    asyncio.run(game())
    assert len(spoken.given) == 1 and len(going.weights) == 2
    assert spoken.said == []


def test_a_delayed_comment_cannot_revive_an_activity_that_was_replaced(interior, monkeypatch) -> None:
    monkeypatch.setattr("core.together.a_with._on_her_record", lambda _held: None)
    spoken, together = _Spoken(), Together()
    going = _going(interior, spoken, together, invited=3)

    async def exercise() -> None:
        spoken.hold.clear()
        turn = _turn(theirs="m", foreseen=False, chance_before=0.3, chance_now=0.1)
        draft = asyncio.create_task(going.take(turn))
        while not spoken.given:
            await asyncio.sleep(0)
        replacement = together.begin("person:someone", "looking at a sketch")
        spoken.hold.set()
        await draft
        assert spoken.said == []
        assert await going.take(turn) is None
        await going.finished()
        assert together.current("person:someone") is replacement and replacement.open

    asyncio.run(exercise())


def test_each_turn_of_a_game_goes_to_what_it_is_to_her_and_her_lines_carry_no_set_reaction(monkeypatch) -> None:
    monkeypatch.setattr(playing, "STILL_S", 0.02)
    monkeypatch.setattr(playing, "OFFERS_SHOW_S", 0.01)
    monkeypatch.setattr(playing, "WAITS_FOR_THE_FIRST_MOVE_S", 0.5)
    monkeypatch.setattr(playing._Rehearsing, "start", lambda self, pool, family: None)
    app = BoardApplication(NOBODYS_GAME, seed=5)
    said: list[str] = []
    turns: list[dict] = []

    async def run() -> dict:
        seat = playing.a_board_of_two_sides_at_its_start(app.draw())
        stop = asyncio.Event()
        answering = asyncio.create_task(app.answers(stop))
        try:
            return await playing.play_pieces_by_kind(seat, app.look, app.click, seconds=6.0, say=said.append,
                                                     thinks_s=0.1, goes=lambda **turn: turns.append(turn))
        finally:
            stop.set()
            await answering

    came = asyncio.run(run())
    mine = [turn for turn in turns if turn.get("mine")]
    # Each move she searched and made is a turn given; one made as the board offered it, where her rules left her no
    # move, is not searched and gives none.
    assert came["moves"] >= 2 and 2 <= len(mine) <= came["moves"]
    assert all(turn["because"] and turn["foresaw"] for turn in mine)
    # Each later turn carries an observed move or a typed gap. Only observed moves can score a forecast.
    assert all(bool(turn.get("theirs")) != bool(turn.get("unresolved_transition")) for turn in mine[1:])
    assert all(turn.get("foreseen") is None for turn in mine if turn.get("unresolved_transition"))
    assert all(turn.get("foreseen") in (True, False, None) for turn in mine)
    # Her own words are no longer a set reaction after each move, nor the reason in a set form.
    assert not any("as I expected" in line for line in said)
    assert all(line.endswith(".") and "looked" not in line for line in said if line.startswith("I played"))
    ATurnOfIt(doing=GAME, **mine[-1])  # every field the game gives is one a turn holds
