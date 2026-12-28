"""What is made of the places a reader points at: one thing asked for, each thing said in one input, and what is left open.

The reader is stood in for by a table of what it would point at, so these say nothing of how well it was taught. That is measured on
requests other people wrote (tools/teach_her_to_point.py)."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Annotated, ClassVar, Literal

import pytest
from pydantic import BaseModel, Field

from core.cognition.reading_a_request import ASKED, WAITS, Bars, parts_of, reading_of
from core.engineering.units import QuantityInput
from core.language.pointing_at_words import Pointed
from core.runtime.argument_types import ArgumentType, SequenceComponent
from core.runtime.what_is_wanted import Wanted, wants_of


class Kiln(BaseModel):
    """A tool that does two things."""

    wanted_by: ClassVar[str] = "does"
    wanted: ClassVar[dict[str, Wanted]] = {
        "fire": Wanted("Someone wants pots fired in the kiln.", ("pots",), ("lasting", "shelves")),
        "log": Wanted("Someone wants a line added to the kiln's log.", ("book", "line")),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "pots": "Which pots are fired?", "lasting": "How long are they fired for?", "shelves": "How many shelves are used?",
        "book": "Which file is the log?", "line": "What is the line to say?",
    }

    does: Literal["fire", "log"] = "fire"
    pots: str | None = None
    lasting: Annotated[int | None, QuantityInput("s")] = None
    shelves: Annotated[int | None, Field(ge=1, le=9)] = None
    book: Annotated[str | None, ArgumentType.FILESYSTEM_PATH] = None
    line: Annotated[str | None, ArgumentType.QUOTED_TEXT] = None


class Tile(BaseModel):
    """A tool that does one thing, and takes a size."""

    wanted: ClassVar[dict[str, Wanted]] = {"": Wanted("Someone wants a tile cut.", ("glaze",), ("across", "down"))}
    asked_for: ClassVar[dict[str, str]] = {
        "glaze": "What colour is the tile?", "across": "How wide is it?", "down": "How tall is it?",
    }

    glaze: str
    across: Annotated[int, SequenceComponent("size", 0, written_as="product")] = 10
    down: Annotated[int, SequenceComponent("size", 1, written_as="product")] = 10


TOOLS: Mapping[str, type] = {"kiln": Kiln, "tile": Tile}
FIRE, LOG, CUT = Kiln.wanted["fire"].sentence, Kiln.wanted["log"].sentence, Tile.wanted[""].sentence


def pointing(answers: Mapping[str, tuple[str, float]]):
    """A reader that points at ``answers[question]`` with that much more worth than silence, and at nothing for the rest."""
    asked: list[str] = []

    def points(said: str, questions: Sequence[str]) -> list[Pointed]:
        asked.extend(questions)
        words, at = [], 0
        for word in said.split(" "):
            words.append((at, at + len(word)))
            at += len(word) + 1
        read = []
        for question in questions:
            text, worth = answers.get(question.removeprefix(ASKED), ("", -9.0))
            start = said.find(text) if text else -1
            inside = [start >= 0 and first < start + len(text) and last > start for first, last in words]
            begins = [worth / 2 if here and first <= start else -20.0 for here, (first, _) in zip(inside, words, strict=True)]
            ends = [worth / 2 if here and last >= start + len(text) else -20.0 for here, (_, last) in zip(inside, words, strict=True)]
            read.append(Pointed(tuple(words), tuple(begins), tuple(ends), 0.0))
        return read

    points.asked = asked
    return points


def test_the_words_pointed_at_become_the_input_and_nothing_else_does():
    said = "the blue bowls could do with a firing"
    read = reading_of(said, TOOLS, points=pointing({FIRE: (said, 6.0), Kiln.asked_for["pots"]: ("the blue bowls", 5.0)}))
    assert read is not None
    assert (read.tool, read.arguments, read.open) == ("kiln", {"does": "fire", "pots": "the blue bowls"}, ())


def test_what_the_action_cannot_do_without_is_left_open():
    said = "get the kiln going"
    read = reading_of(said, TOOLS, points=pointing({FIRE: (said, 6.0)}))
    assert read is not None and read.open == ("pots",) and read.given == {}


def test_novel_count_inputs_are_bound_by_their_declared_noun_phrases():
    class LabBench(BaseModel):
        wanted: ClassVar[dict[str, Wanted]] = {
            "": Wanted("Someone wants laboratory containers calibrated.", ("containers", "controls")),
        }
        asked_for: ClassVar[dict[str, str]] = {
            "containers": "How many sample vials are calibrated?",
            "controls": "How many reference trays are calibrated?",
        }
        containers: int | None = None
        controls: int | None = None

    said = "Calibrate 8 sample vials and 3 reference trays."
    declaration = LabBench.wanted[""].sentence
    tools = {"laboratory_bench": LabBench}
    # The available reader proposes the operation, but points to the
    # opposite quantities. Their recorded labels identify the inputs.
    read = reading_of(said, tools, points=pointing({
        declaration: (said, 8.0),
        LabBench.asked_for["containers"]: ("3", 6.0),
        LabBench.asked_for["controls"]: ("8", 6.0),
    }))
    assert read is not None and read.open == ()
    assert read.arguments == {"containers": 8, "controls": 3}

    conflict = "Calibrate 8 sample vials and 3 sample vials."
    assert reading_of(conflict, tools, points=pointing({declaration: (conflict, 8.0)})) is None


def test_novel_numbered_and_counted_fields_hold_their_entire_addresses():
    class SignalCheck(BaseModel):
        wanted: ClassVar[dict[str, Wanted]] = {
            "": Wanted("Someone wants a signal checked.", ("slot", "windows"), ("note",)),
        }
        asked_for: ClassVar[dict[str, str]] = {
            "slot": "Which calibration slot number should be checked?",
            "windows": "How many sample windows should be kept?",
            "note": "What note should accompany the check?",
        }
        slot: int
        windows: int
        note: str | None = None

    tool = SignalCheck.wanted[""].sentence
    tools = {"signal_check": SignalCheck}
    for said in (
        "Check the signal on calibration slot 4 with 6 sample windows.",
        "Check the signal with 6 sample windows on calibration slot 4.",
    ):
        given = reading_of(said, tools, points=pointing({
            tool: (said, 8.0),
            SignalCheck.asked_for["slot"]: ("6", 6.0),
            SignalCheck.asked_for["windows"]: ("4", 6.0),
            SignalCheck.asked_for["note"]: ("calibration slot", 5.0),
        }))
        assert given is not None and given.open == ()
        assert given.arguments == {"slot": 4, "windows": 6}


@pytest.mark.parametrize(("unit", "expected"), (("centimeters", 30), ("seconds", None)))
def test_a_novel_tool_takes_the_unit_declared_in_its_question(unit, expected):
    class FixtureGap(BaseModel):
        wanted: ClassVar[dict[str, Wanted]] = {
            "": Wanted("Someone wants the fixture gap set.", ("gap",)),
        }
        asked_for: ClassVar[dict[str, str]] = {"gap": "What is the gap in millimeters?"}
        gap: Annotated[int | None, Field(ge=0, le=40)] = None

    said = f"Set the fixture gap to 3 {unit}."
    read = reading_of(said, {"fixture_gap": FixtureGap}, points=pointing({
        FixtureGap.wanted[""].sentence: (said, 8.0),
        FixtureGap.asked_for["gap"]: (f"3 {unit}", 6.0),
    }))
    if expected is None:
        assert read is None or read.open == ("gap",)
    else:
        assert read is not None and read.open == () and read.arguments == {"gap": expected}


@pytest.mark.parametrize(("question", "amount", "expected"), (
    ("How many seconds should it last?", "3 minutes", 180),
    ("How many days should the cycle take?", "48 hours", 2),
    ("How many days should the cycle take?", "18 hours", None),
    ("How many seconds should it last?", "3 meters", None),
    ("How many square meters are needed?", "3 meters", None),
    ("How many parking meters are available?", "3 meters", None),
    ("How many meters per second?", "3 meters", None),
    ("How many seconds should it last?", "6 minutes", None),
))
def test_a_count_question_can_declare_a_single_unit(question, amount, expected):
    class Cycle(BaseModel):
        wanted: ClassVar[dict[str, Wanted]] = {"": Wanted("Someone wants to set a cycle.", ("period",))}
        asked_for: ClassVar[dict[str, str]] = {"period": question}
        period: Annotated[int, Field(ge=1, le=300)]

    said = f"Set the cycle to {amount}."
    read = reading_of(said, {"cycle": Cycle}, points=pointing({
        Cycle.wanted[""].sentence: (said, 8.0), question: (amount, 6.0),
    }))
    if expected is None:
        assert read is None or read.open == ("period",)
    else:
        assert read and not read.open and read.arguments == {"period": expected}


def test_a_counted_noun_that_two_inputs_share_leaves_it_to_what_was_pointed_at():
    """"512 pixels wide and 768 high" was read as nothing, because its width and its height are both counted in pixels."""
    class Loom(BaseModel):
        wanted: ClassVar[dict[str, Wanted]] = {"": Wanted("Someone wants a cloth woven.", ("wide", "long"))}
        asked_for: ClassVar[dict[str, str]] = {"wide": "How many threads wide is it?", "long": "How many threads long is it?"}
        wide: int | None = None
        long: int | None = None

    said = "Weave a cloth 512 threads wide and 768 long"
    read = reading_of(said, {"loom": Loom}, points=pointing({
        Loom.wanted[""].sentence: (said, 8.0), Loom.asked_for["wide"]: ("512", 6.0), Loom.asked_for["long"]: ("768", 6.0)}))
    assert read is not None and read.given == {"wide": 512, "long": 768}


class Instrument(BaseModel):
    wanted: ClassVar[dict[str, Wanted]] = {
        "": Wanted("Someone wants to express an instrument reading in a different unit.", ("display", "reading", "dial"), ("places",)),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "display": "Which unit should the measurement be converted into?",
        "dial": "Which unit is the measurement currently in?",
        "reading": "What number is shown?",
        "places": "How many decimal places should the display show?",
    }
    display: str
    dial: str
    reading: Annotated[float, Field(gt=0, le=100)]
    places: int | None = None


def _instrument(said, measured, target, form=Instrument, waiting=""):
    points = pointing({
        form.wanted[""].sentence: (said, 10.0),
        form.asked_for["reading"]: (measured, 8.0),
        # Both fields point at the destination. The written quantity
        # identifies the original unit separately.
        form.asked_for["dial"]: (target, 8.0),
        form.asked_for["display"]: (target, 8.0),
        form.asked_for["places"]: ("2 decimal places", 6.0),
        WAITS: (waiting, 8.0),
    })
    return reading_of(said, {"instrument": form}, points=points)


@pytest.mark.parametrize(("said", "measured", "target", "expected"), (
    ("Transfer 3 volts to millivolts.", "3 volts", "millivolts", {"reading": 3, "dial": "volts", "display": "millivolts"}),
    ("Express 12 hours in minutes.", "12 hours", "minutes", {"reading": 12, "dial": "hours", "display": "minutes"}),
    ("Convert 4.2 bar to psi.", "4.2 bar", "psi", {"reading": 4.2, "dial": "bar", "display": "psi"}),
    ("Convert 16 meters to feet with 2 decimal places.", "16 meters", "feet",
     {"reading": 16, "dial": "meters", "display": "feet", "places": 2}),
))
def test_a_measurement_can_fill_three_inputs_together(said, measured, target, expected):
    read = _instrument(said, measured, target)
    assert read and not read.open and read.arguments == expected


@pytest.mark.parametrize(("said", "measured", "target"), (
    ("Convert 16 meters to seconds.", "16 meters", "seconds"),
    ("Convert 16 meters to feet or inches.", "16 meters", "feet"),
    ("Convert 16 meters to feet per second.", "16 meters", "feet"),
    ("Convert 16 meters per second to feet.", "16 meters", "feet"),
    ("Convert 16 meters and 3 inches to feet.", "16 meters", "feet"),
    ("Convert 116 meters to feet.", "116 meters", "feet"),
    ("Convert 16 meters to feet.", "16 meters", "meters"),
    ("Do not convert 16 meters to feet.", "16 meters", "feet"),
))
def test_invalid_or_ambiguous_pairs_do_not_fill_a_measurement(said, measured, target):
    read = _instrument(said, measured, target)
    assert read is None or read.open


def test_a_unit_in_another_sentence_does_not_fill_a_missing_conversion():
    read = _instrument("The diagram is in feet. Convert 16 meters to match it.", "16 meters", "feet")
    assert read is not None and read.open and "reading" not in read.arguments


def test_split_measurement_obeys_schema_and_timing():
    class FixedScale(Instrument):
        reading: Annotated[float, QuantityInput("second")]

    assert _instrument("Convert 16 meters to feet.", "16 meters", "feet", FixedScale) is None
    assert _instrument("If ready, convert 16 meters to feet.", "16 meters", "feet", waiting="If ready") is None


def test_nothing_is_read_where_nothing_is_asked_for():
    said = "the blue bowls were fired last week"
    assert reading_of(said, TOOLS, points=pointing({Kiln.asked_for["pots"]: ("the blue bowls", 5.0)})) is None


def test_two_things_asked_for_as_much_as_each_other_are_not_settled_by_a_hair():
    said = "sort out the blue bowls"
    answers = {FIRE: (said, 6.0), CUT: (said, 5.8), Kiln.asked_for["pots"]: ("the blue bowls", 5.0)}
    assert reading_of(said, TOOLS, points=pointing(answers)) is None
    assert reading_of(said, TOOLS, points=pointing({**answers, CUT: (said, 2.0)})) is not None


def test_what_waits_for_something_is_not_read_as_wanted_now():
    said = "Once the clay is dry, fire the blue bowls"
    asks = {FIRE: (said, 9.0), Kiln.asked_for["pots"]: ("the blue bowls", 9.0)}
    assert reading_of(said, TOOLS, points=pointing(asks)) is not None
    assert reading_of(said, TOOLS, points=pointing({**asks, WAITS: ("Once the clay is dry", 6.0)})) is None
    # "Quit it at the first sign of trouble": less likely than not to wait for something, and too likely to be done now.
    assert reading_of(said, TOOLS, points=pointing({**asks, WAITS: ("Once the clay is dry", -4.0)})) is None
    # The words that ask may be marked without what they wait for, which is then beside them and still theirs.
    apart = {**asks, FIRE: ("fire the blue bowls", 9.0), WAITS: ("Once the clay is dry", 6.0)}
    assert not any(part.read for part in parts_of(said, TOOLS, points=pointing(apart)))


def test_only_the_part_that_waits_is_left():
    first, second, third = "Cut a green tile", "fire the blue bowls", "if the kiln is cold"
    asks = {CUT: (first, 9.0), Tile.asked_for["glaze"]: ("green", 9.0), FIRE: (f"{second} {third}", 9.0),
            Kiln.asked_for["pots"]: ("the blue bowls", 9.0), WAITS: (third, 6.0)}
    parts = parts_of(f"{first}, then {second} {third}", TOOLS, points=pointing(asks))
    assert [part.read and part.read.tool for part in parts] == ["tile", None]


@pytest.mark.parametrize(("said", "is_read"), [
    ("Don't fire the blue bowls.", False),
    ("Please do not fire the blue bowls yet.", False),
    ("fire the blue bowls.", True),
    ("Don't forget to fire the blue bowls.", True),
])
def test_an_act_she_is_told_to_leave_out_is_not_read_however_sure_the_reader_is(said: str, is_read: bool):
    for words in (said, "fire the blue bowls"):
        parts = parts_of(said, TOOLS, points=pointing({FIRE: (words, 20.0), Kiln.asked_for["pots"]: ("the blue bowls", 9.0)}))
        assert any(part.read for part in parts) is is_read, words


def test_only_the_part_she_is_told_to_leave_out_is_left():
    said = "Cut a green tile. Don't fire the blue bowls."
    asks = {CUT: ("Cut a green tile.", 9.0), Tile.asked_for["glaze"]: ("green", 9.0), FIRE: ("fire the blue bowls", 9.0),
            Kiln.asked_for["pots"]: ("the blue bowls", 9.0)}
    parts = parts_of(said, TOOLS, points=pointing(asks))
    assert [part.read.tool for part in parts if part.read] == ["tile"]


def test_doing_a_thing_takes_more_certainty_than_asking_about_it():
    said = "get the kiln going"
    bars = Bars(asks=1.0, acts=5.0)
    whole = {FIRE: (said, 4.0), Kiln.asked_for["pots"]: ("the kiln", 5.0)}
    assert reading_of(said, TOOLS, points=pointing(whole), bars=bars) is None
    assert reading_of(said, TOOLS, points=pointing({**whole, FIRE: (said, 6.0)}), bars=bars) is not None
    open_one = reading_of(said, TOOLS, points=pointing({FIRE: (said, 4.0)}), bars=bars)
    assert open_one is not None and open_one.open == ("pots",)


def test_a_path_rules_out_every_action_with_no_place_for_one():
    said = "in /srv/kiln.log goes 'cone ten'"
    points = pointing({FIRE: (said, 9.0), LOG: (said, 6.0)})
    read = reading_of(said, TOOLS, points=points)
    assert read is not None
    assert read.arguments == {"does": "log", "book": "/srv/kiln.log", "line": "cone ten"}


def test_a_path_among_the_words_of_an_input_is_a_part_of_them():
    """"Run wc -l /tmp/a.txt inside /tmp" was read whole and thrown away, because the path in the command had no place of its own."""
    said = "Put a note that /tmp/glaze.txt is stale in /tmp/kiln.log"
    read = reading_of(said, TOOLS, points=pointing({
        LOG: (said, 9.0), "Which file is the log?": ("/tmp/kiln.log", 9.0), "What is the line to say?": ("/tmp/glaze.txt is stale", 8.0)}))
    assert read is not None and read.given == {"book": "/tmp/kiln.log", "line": "/tmp/glaze.txt is stale"}


def test_a_path_that_ends_up_in_no_input_leaves_the_request_unread():
    said = "Put a note that the glaze is stale in /tmp/kiln.log and not in /tmp/old.log"
    assert reading_of(said, TOOLS, points=pointing({
        LOG: (said, 9.0), "Which file is the log?": ("/tmp/kiln.log", 9.0), "What is the line to say?": ("the glaze is stale", 8.0)})) is None


def test_an_app_is_named_by_where_it_is_as_well_as_by_its_name():
    from core.skills.sovereign_terminal import TerminalInput

    tools, close = {"terminal": TerminalInput}, TerminalInput.wanted["close_app"].sentence
    for target in ("/Applications/Glaze Lab.app".replace(" ", ""), "GlazeLab"):
        said = f"Close {target} for me"
        read = reading_of(said, tools, points=pointing({close: (said, 9.0), "What is to be opened or closed?": (target, 9.0)}))
        assert read is not None and read.arguments == {"action": "close_app", "target": target} and not read.open
    said = "Close /tmp/notes.txt for me"
    assert reading_of(said, tools, points=pointing({close: (said, 9.0), "What is to be opened or closed?": ("/tmp/notes.txt", 9.0)})) is None


@pytest.mark.parametrize("target", ["it", "this", "them", "the same app as before"])
def test_a_pointed_reference_alone_is_no_application_identity(target):
    from core.skills.sovereign_terminal import TerminalInput

    said = f"Close {target}, please."
    operation = TerminalInput.wanted["close_app"].sentence
    read = reading_of(said, {"terminal": TerminalInput}, points=pointing({
        operation: (said, 9.0), "What is to be opened or closed?": (target, 9.0),
    }))
    assert read is not None and read.open == ("target",)
    assert read.arguments == {"action": "close_app"}


def test_two_things_asked_at_once_are_each_read_from_their_own_words():
    said = "Cut a green tile. Fire the blue bowls"
    points = pointing({CUT: ("Cut a green tile.", 6.0), FIRE: ("Fire the blue bowls", 8.0), Kiln.asked_for["pots"]: ("the blue bowls", 5.0),
                       Tile.asked_for["glaze"]: ("green", 5.0)})
    first, second = parts_of(said, TOOLS, points=points)
    assert (first.at, second.at) == ((0, 17), (18, len(said)))
    assert first.read is not None and first.read.arguments == {"glaze": "green"}
    assert second.read is not None and second.read.arguments == {"does": "fire", "pots": "the blue bowls"}
    assert reading_of(said, TOOLS, points=points) is None


def test_the_same_thing_asked_for_twice_is_read_twice():
    said = "Fire the blue bowls and fire the red cups"
    answers = {FIRE: ("Fire the blue bowls", 8.0), Kiln.asked_for["pots"]: ("the blue bowls", 5.0)}
    once_more = {FIRE: ("fire the red cups", 8.0), Kiln.asked_for["pots"]: ("the red cups", 5.0)}

    def points(words: str, questions: Sequence[str]) -> list[Pointed]:
        return pointing(answers if "blue" in words else once_more)(words, questions)

    read = [part.read.given if part.read else None for part in parts_of(said, TOOLS, points=points)]
    assert read == [{"pots": "the blue bowls"}, {"pots": "the red cups"}]


POTS, SHELVES = Kiln.asked_for["pots"], Kiln.asked_for["shelves"]


def _sentence_by_sentence(alone: Mapping[str, Mapping[str, tuple[str, float]]], together: Mapping[str, tuple[str, float]],
                          lesser: Mapping[str, tuple[str, float]] = {}):  # noqa: B006 - it is only read
    """A reader that points one way in each sentence by itself and another in all of them, where ``lesser`` answers too, but less."""
    def points(words: str, questions: Sequence[str]) -> list[Pointed]:
        by_itself = alone.get(words.strip(" ."))
        read = pointing(together if by_itself is None else by_itself)(words, questions)
        if by_itself is not None:
            return read
        less = pointing(lesser)(words, questions)
        return [Pointed(one.places, tuple(map(max, one.starts, other.starts)), tuple(map(max, one.ends, other.ends)), 0.0)
                for one, other in zip(read, less, strict=True)]

    return points


def test_what_is_said_of_the_second_thing_is_not_given_to_the_first():
    """"Draw a red fox. Draw a grey owl in watercolor" was read as one picture, of a fox, in watercolor."""
    first, second = "Fire the blue bowls now", "Fire the red cups on 3 shelves"
    points = _sentence_by_sentence(
        {first: {FIRE: (first, 9.0), POTS: ("the blue bowls", 9.0)},
         second: {FIRE: (second, 9.0), POTS: ("the red cups", 9.0), SHELVES: ("3", 9.0)}},
        {FIRE: (first, 9.0), POTS: ("the blue bowls", 9.0), SHELVES: ("3", 9.0)}, lesser={POTS: ("the red cups", 4.0)})
    read = [part.read and part.read.given for part in parts_of(f"{first}. {second}.", TOOLS, points=points)]
    assert read == [{"pots": "the blue bowls"}, {"pots": "the red cups", "shelves": 3}]


def test_one_thing_told_in_two_sentences_is_done_once():
    """"I need something square for the flyer. Make it three envelopes on a table" was read as two pictures, one of them of a flyer."""
    first, second = "Fire something for the shop now", "Make it the blue bowls on 3 shelves"
    points = _sentence_by_sentence(
        {first: {FIRE: (first, 9.0), POTS: ("the shop", 2.0)},
         second: {FIRE: (second, 9.0), POTS: ("the blue bowls", 9.0), SHELVES: ("3", 9.0)}},
        {FIRE: (first, 9.0), POTS: ("the blue bowls", 9.0), SHELVES: ("3", 9.0)}, lesser={POTS: ("the shop", 2.0)})
    (only,) = parts_of(f"{first}. {second}.", TOOLS, points=points)
    assert only.read is not None and only.read.given == {"pots": "the blue bowls", "shelves": 3}


def test_a_request_she_is_only_sure_enough_to_ask_about_still_gets_its_details():
    said = "Something about firing, and keep it to 3 shelves"
    points = pointing({FIRE: ("Something about firing", 2.0), SHELVES: ("3", 9.0)})
    (only,) = parts_of(said, TOOLS, points=points, bars=Bars(asks=0.0, acts=4.0))
    assert only.read is not None and only.read.open == ("pots",) and only.read.given == {"shelves": 3}


def test_no_request_ends_in_the_middle_of_a_path(monkeypatch):
    """"/tmp/photos/autumn" was read as two folders, because her grammar took a word inside it for an act."""
    from core.cognition import reading_a_request

    said = "Put cone ten in /tmp/fire/log.txt"
    # What her grammar did there, for a path it does not do it with.
    monkeypatch.setattr(reading_a_request, "directed_predicates", lambda document: (0, next(
        word.i for word in document if word.idx > said.index("/tmp"))))
    monkeypatch.setattr(reading_a_request, "asked_clause", lambda word: (word,))

    def points(words: str, questions: Sequence[str]) -> list[Pointed]:
        book = words[words.index("/"):] if "/" in words else ""
        return pointing({LOG: (words, 9.0), "Which file is the log?": (book, 9.0), "What is the line to say?": ("cone ten", 9.0)})(
            words, questions)

    read = [part.read and part.read.given for part in parts_of(said, TOOLS, points=points)]
    assert read == [{"book": "/tmp/fire/log.txt", "line": "cone ten"}]


def test_what_no_tool_is_asked_for_is_kept_beside_what_one_is():
    said = "Fire the blue bowls and tell me what you think of them."
    points = pointing({FIRE: ("Fire the blue bowls", 8.0), Kiln.asked_for["pots"]: ("the blue bowls", 5.0)})
    asked, beside = parts_of(said, TOOLS, points=points)
    assert asked.read is not None and beside.read is None
    assert said[slice(*beside.at)] == "tell me what you think of them."


def test_a_later_act_that_adds_nothing_to_what_is_read_is_something_else_that_was_asked():
    """The reader pointed at the whole line, and what was asked at the end of it was heard by nobody."""
    said = "Fire the blue bowls and tell me what you think of them."
    points = pointing({FIRE: (said, 8.0), Kiln.asked_for["pots"]: ("the blue bowls", 5.0)})
    asked, beside = parts_of(said, TOOLS, points=points)
    assert asked.read is not None and asked.read.given == {"pots": "the blue bowls"}
    assert (said[slice(*asked.at)], said[slice(*beside.at)]) == ("Fire the blue bowls", "tell me what you think of them.")
    assert beside.read is None


def test_a_later_act_that_gives_the_first_more_stays_with_it():
    said = "Fire the blue bowls and use 3 shelves"
    points = pointing({FIRE: (said, 8.0), Kiln.asked_for["pots"]: ("the blue bowls", 5.0), Kiln.asked_for["shelves"]: ("3", 5.0)})
    (only,) = parts_of(said, TOOLS, points=points)
    assert only.at == (0, len(said)) and only.read.given == {"pots": "the blue bowls", "shelves": 3}


def test_a_thing_asked_in_words_that_go_round_another_is_read_from_what_is_left_of_them():
    """"Close Blender. Open Krita." opened Krita: closing was asked of the whole line, and "Close Blender" has no verb in it
    that her grammar sees."""
    said = "Green tile. Fire the blue bowls."
    whole = {CUT: (said, 6.0), FIRE: ("Fire the blue bowls.", 9.0), Kiln.asked_for["pots"]: ("the blue bowls.", 5.0)}
    alone = {CUT: ("Green tile.", 9.0), Tile.asked_for["glaze"]: ("Green", 5.0)}

    def points(words: str, questions: Sequence[str]) -> list[Pointed]:
        return pointing(whole if "blue" in words else alone)(words, questions)

    assert [part.read.tool for part in parts_of(said, TOOLS, points=points)] == ["tile", "kiln"]
    # Where nothing is asked in them, a few words with no verb are no part of anything.
    del whole[CUT]
    alone.clear()
    assert [part.read.tool for part in parts_of(said, TOOLS, points=points)] == ["kiln"]


@pytest.mark.parametrize("second", [9.0, -9.0])
def test_two_things_asked_as_much_as_each_other_are_each_read_from_their_own_half(second):
    said = "Fire the blue bowls and cut a green tile"
    pots, glaze = {Kiln.asked_for["pots"]: ("the blue bowls", 5.0)}, {Tile.asked_for["glaze"]: ("green", 5.0)}

    def points(words: str, questions: Sequence[str]) -> list[Pointed]:
        answers = {FIRE: (said, 9.0), CUT: (said, 8.9)} if words == said else (
            {FIRE: (words, 9.0), **pots} if "blue" in words else {CUT: (words, second), **glaze})
        return pointing(answers)(words, questions)

    read = [part.read and part.read.tool for part in parts_of(said, TOOLS, points=points)]
    # A half that asks for nothing by itself settles nothing, so it stays as open as it was.
    assert read == (["kiln", "tile"] if second > 0 else [None])


@pytest.mark.parametrize(("in_all_of_it", "read"), [(1.0, ["kiln", None]), (8.0, ["kiln", "tile"])])
def test_a_few_of_the_words_ask_only_for_what_all_of_them_ask_for(in_all_of_it, read):
    """"Did it ever get saved? Just check it's there": alone, the last words sounded like fetching a web page."""
    first, second = "Fire the blue bowls.", "Give them a green look"
    pots, glaze = {Kiln.asked_for["pots"]: ("the blue bowls", 5.0)}, {Tile.asked_for["glaze"]: ("green", 5.0)}

    def points(words: str, questions: Sequence[str]) -> list[Pointed]:
        # Where only the first thing is asked, all of the words are marked as asking for it, and a little for the other as well.
        both = in_all_of_it > 4
        fire = {FIRE: (first if both else words, 9.0), **pots} if "blue" in words else {}
        cut = {CUT: (second if both or not fire else words, in_all_of_it if fire else 9.0), **glaze} if "green" in words else {}
        return pointing({**fire, **cut})(words, questions)

    parts = parts_of(f"{first} {second}", TOOLS, points=points)
    assert [part.read and part.read.tool for part in parts] == read


def test_what_beside_a_request_only_gives_it_more_is_part_of_it():
    said = "Fire the blue bowls and keep it to 3 shelves"
    points = pointing({FIRE: ("Fire the blue bowls", 8.0), Kiln.asked_for["pots"]: ("the blue bowls", 5.0),
                       Kiln.asked_for["shelves"]: ("3", 5.0)})
    (only,) = parts_of(said, TOOLS, points=points)
    assert only.read is not None and only.read.given == {"pots": "the blue bowls", "shelves": 3}


def test_a_word_that_only_joins_or_greets_is_no_part():
    said = "Morning, fire the blue bowls, please"
    points = pointing({FIRE: ("fire the blue bowls,", 8.0), Kiln.asked_for["pots"]: ("the blue bowls,", 5.0)})
    assert len(parts_of(said, TOOLS, points=points)) == 1


def test_two_things_in_the_same_words_are_left_unread_and_the_rest_is_not():
    said = "Sort out the blue bowls and cut a green tile"
    points = pointing({FIRE: ("Sort out the blue bowls", 6.0), LOG: ("Sort out the blue bowls", 5.8), CUT: ("cut a green tile", 7.0),
                       Tile.asked_for["glaze"]: ("green", 5.0)})
    unsure, tile = parts_of(said, TOOLS, points=points)
    assert unsure.read is None and tile.read is not None


@pytest.mark.parametrize(("written", "seconds"), [("two minutes", 120), ("90 seconds", 90), ("half a minute", 30), ("45s", 45)])
def test_a_length_of_time_is_given_in_the_unit_the_tool_counts_in(written: str, seconds: int):
    said = f"give the blue bowls {written} in the kiln"
    read = reading_of(said, TOOLS, points=pointing({
        FIRE: (said, 6.0), Kiln.asked_for["pots"]: ("the blue bowls", 5.0), Kiln.asked_for["lasting"]: (written, 4.0)}))
    assert read is not None and read.given == {"pots": "the blue bowls", "lasting": seconds}


def test_a_number_is_an_input_only_where_it_answers_that_inputs_question():
    said = "fire the 1969 bowls on 3 shelves"
    read = reading_of(said, TOOLS, points=pointing({
        FIRE: (said, 6.0), Kiln.asked_for["pots"]: ("the 1969 bowls", 5.0), Kiln.asked_for["shelves"]: ("3", 4.0)}))
    assert read is not None and read.given == {"pots": "the 1969 bowls", "shelves": 3}


def test_a_number_that_was_said_and_has_no_place_leaves_the_request_unread():
    said = "fire the bowls 7"
    assert reading_of(said, TOOLS, points=pointing({FIRE: (said, 6.0), Kiln.asked_for["pots"]: ("the bowls", 5.0)})) is None


def test_an_amount_nobody_can_count_is_left_open_rather_than_guessed():
    said = "fire the bowls on several shelves"
    read = reading_of(said, TOOLS, points=pointing({
        FIRE: (said, 6.0), Kiln.asked_for["pots"]: ("the bowls", 5.0), Kiln.asked_for["shelves"]: ("several", 4.0)}))
    assert read is not None and read.given == {"pots": "the bowls"} and read.open == ("shelves",)


def test_a_number_in_words_is_counted():
    said = "fire the bowls on four shelves"
    read = reading_of(said, TOOLS, points=pointing({
        FIRE: (said, 6.0), Kiln.asked_for["pots"]: ("the bowls", 5.0), Kiln.asked_for["shelves"]: ("four", 4.0)}))
    assert read is not None and read.given["shelves"] == 4


def test_a_size_goes_in_by_its_order():
    said = "cut me a green tile, 12x30"
    read = reading_of(said, TOOLS, points=pointing({CUT: (said, 6.0), Tile.asked_for["glaze"]: ("green", 5.0)}))
    assert read is not None and read.given == {"glaze": "green", "across": 12, "down": 30}


def test_no_word_is_given_twice():
    said = "a firing for the bowls"
    read = reading_of(said, TOOLS, points=pointing({
        FIRE: (said, 6.0), Kiln.asked_for["pots"]: ("the bowls", 5.0), Kiln.asked_for["shelves"]: ("the bowls", 3.0)}))
    assert read is not None and read.given == {"pots": "the bowls"} and read.open == ()


def test_without_a_reader_nothing_is_read():
    assert reading_of("fire the bowls", TOOLS, points=lambda _said, _questions: None) is None


def test_a_form_that_names_an_input_it_has_not_got_is_refused():
    class Wrong(BaseModel):
        wanted: ClassVar[dict[str, Wanted]] = {"": Wanted("Someone wants a jug.", ("size",))}
        asked_for: ClassVar[dict[str, str]] = {"size": "How big?"}

    with pytest.raises(ValueError, match="no input called size"):
        wants_of(Wrong)
    with pytest.raises(ValueError, match="Someone wants"):
        Wanted("Make a jug.")


class Post(BaseModel):
    """A tool that sends things, for what is written as data, picked from a few, or named by its month."""

    wanted: ClassVar[dict[str, Wanted]] = {
        "": Wanted("Someone wants a parcel sent.", ("where",), ("contents", "labels", "speed", "month", "wrapping"))}
    asked_for: ClassVar[dict[str, str]] = {
        "where": "Where does it go?", "contents": "What is in it?", "labels": "Which labels are on it?",
        "month": "In which month?", "wrapping": "What is it wrapped in?"}
    one_of: ClassVar[dict[str, dict[str, str]]] = {
        "speed": {"slow": "Someone wants it to go by sea.", "fast": "Someone wants it to go by air."}}
    literal_option_inventory: ClassVar[dict[str, tuple[str, ...]]] = {"wrapping": ("brown_paper", "paper")}

    where: Annotated[str, ArgumentType.WEB_ADDRESS]
    contents: dict[str, object] | list[object] | None = None
    labels: dict[str, str] | None = None
    speed: Literal["slow", "fast"] | None = None
    month: Annotated[int | None, Field(ge=1, le=12)] = None
    wrapping: str | None = None


SEND, POST = Post.wanted[""].sentence, Post.asked_for


def _posted(said: str, answers: Mapping[str, tuple[str, float]]):
    return reading_of(said, {"post": Post}, points=pointing({SEND: (said, 6.0), **answers}))


def test_data_is_taken_whole_and_as_it_is_written():
    data = '{"jars": [1, 2], "lid": "blue"}'
    read = _posted(f"https://a.example/in should get {data}", {POST["contents"]: (data, 5.0)})
    assert read is not None and read.given == {"where": "https://a.example/in", "contents": {"jars": [1, 2], "lid": "blue"}}


def test_data_has_no_place_in_a_tool_that_takes_none():
    said = 'fire the bowls {"cone": 10}'
    assert reading_of(said, TOOLS, points=pointing({FIRE: (said, 6.0), Kiln.asked_for["pots"]: ("the bowls", 5.0)})) is None


def test_named_values_are_read_as_a_header_is_written():
    read = _posted("https://a.example/in with Fragile: yes on it", {POST["labels"]: ("Fragile: yes", 5.0)})
    assert read is not None and read.given["labels"] == {"Fragile": "yes"}


def test_one_of_a_few_is_the_one_that_is_asked_for_and_none_where_none_is():
    said = "by air to https://a.example/in"
    slow, fast = Post.one_of["speed"].values()
    assert _posted(said, {slow: (said, 1.0), fast: (said, 4.0)}).given["speed"] == "fast"
    assert "speed" not in _posted(said, {}).given


def test_a_month_is_its_number_and_an_option_is_spelled_as_the_tool_spells_it():
    read = _posted("to https://a.example/in in October, in stiff brown paper",
                   {POST["month"]: ("October,", 4.0), POST["wrapping"]: ("stiff brown paper", 5.0)})
    assert read is not None and read.given["wrapping"] == "brown_paper"
    assert read.given["month"] == 10 and read.open == ()


def test_canonical_option_is_a_unique_whole_label():
    from core.cognition.values_in_words import of_the_options

    options = ("art", "digital_art", "watercolor")
    assert of_the_options("digital-art please", options) == "digital_art"
    assert of_the_options("cartography", options) == "cartography"
    assert of_the_options("digital art or watercolor", options) is None


def test_competing_options_leave_the_field_open_even_when_it_is_optional():
    class Wrapper(Post):
        literal_option_inventory: ClassVar = {"wrapping": ("brown_paper", "tissue_paper")}

    choice = "stiff brown paper or in tissue paper"
    said = f"Send the parcel in {choice} to https://a.example/in"
    read = reading_of(said, {"post": Wrapper}, points=pointing({
        Wrapper.wanted[""].sentence: (said, 9.0), Wrapper.asked_for["wrapping"]: (choice, 4.0),
    }))
    assert read is not None and read.open == ("wrapping",)
    assert read.given == {"where": "https://a.example/in"}
