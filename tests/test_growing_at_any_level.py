"""Adding a way of building ways of building, through the code that adds a word.

The claim under test is that there is no tower. If level 2 needs its own
mechanism, the next level needs another, and it never ends — so every test here
is really the same test: the level is a number and not a special case.
"""

from __future__ import annotations

import pytest

from core.cognition import an_invented_kind as kinds
from core.cognition import growing_at_any_level as levels
from core.cognition import widening_the_language as widening


def _three_in_a_row(size: int) -> tuple[int, ...]:
    """Far end, then one back, then one back — three words deep."""
    return tuple(((size - 1 - index) - 2) % size for index in range(size))


STATES = [
    (1, 2, 3, 4, 5), (6, 7, 8, 9, 1), (2, 4, 6, 8, 3),
    (5, 1, 9, 3, 7), (8, 2, 6, 4, 9), (3, 7, 1, 5, 2),
]
THREE_DEEP = [
    (state, tuple(state[where] for where in _three_in_a_row(len(state))))
    for state in STATES
]


@pytest.fixture(autouse=True)
def _levels_left_as_found():
    ways, registry = dict(kinds.WAYS_TO_BUILD), dict(levels.REGISTRY)
    kinds.WAYS_TO_BUILD.clear()
    levels.REGISTRY.clear()
    try:
        yield
    finally:
        for holds, was in ((kinds.WAYS_TO_BUILD, ways), (levels.REGISTRY, registry)):
            holds.clear()
            holds.update(was)


def _sayable() -> bool:
    return kinds.induce_from(THREE_DEEP) is not None


def test_three_words_deep_is_unsayable_as_given():
    assert not _sayable()


def test_one_level_of_growth_is_not_enough_for_a_three_deep_family():
    kinds.WAYS_TO_BUILD["one after another"] = widening.one_after_another
    assert not _sayable()


def test_growing_two_levels_at_once_makes_it_sayable():
    kept = levels.grow_until_sayable(
        [
            (1, "one after another", widening.one_after_another),
            (2, "twice over", levels.twice_over),
        ],
        now_sayable=_sayable,
    )
    assert _sayable()
    assert levels.how_far_up_it_goes() == 2
    assert {one.level for one in kept} == {1, 2}


def test_what_it_reached_answers_a_state_it_never_saw():
    levels.grow_until_sayable(
        [
            (1, "one after another", widening.one_after_another),
            (2, "twice over", levels.twice_over),
        ],
        now_sayable=_sayable,
    )
    found = kinds.induce_from(THREE_DEEP)
    assert found is not None
    unseen = (9, 8, 7, 6, 5)
    assert found.read(unseen) == tuple(
        unseen[where] for where in _three_in_a_row(len(unseen))
    )


def test_a_stack_that_does_not_help_is_rolled_back_whole():
    """Nothing is kept when the top of the stack still cannot say it."""
    nothing_helps = [((1, 2), (5, 5)), ((3, 4), (9, 9)), ((5, 6), (1, 1)),
                     ((7, 8), (2, 2)), ((9, 1), (3, 3)), ((2, 3), (7, 7))]

    kept = levels.grow_until_sayable(
        [
            (1, "one after another", widening.one_after_another),
            (2, "twice over", levels.twice_over),
        ],
        now_sayable=lambda: kinds.induce_from(nothing_helps) is not None,
    )
    assert kept == ()
    assert levels.REGISTRY == {}
    assert kinds.WAYS_TO_BUILD == {}


def test_a_level_that_was_not_needed_is_cut_back_out():
    """Two levels go in together; only the ones the answer needs stay."""
    two_deep = [
        (state, tuple(state[(len(state) - 1 - index - 1) % len(state)]
                      for index in range(len(state))))
        for state in STATES
    ]
    kept = levels.grow_until_sayable(
        [
            (1, "one after another", widening.one_after_another),
            (2, "twice over", levels.twice_over),
        ],
        now_sayable=lambda: kinds.induce_from(two_deep) is not None,
    )
    assert kinds.induce_from(two_deep) is not None
    assert 2 not in {one.level for one in kept}


def test_nothing_is_admitted_when_it_was_already_sayable():
    already = [
        (state, tuple(reversed(state))) for state in STATES
    ]
    kept = levels.grow_until_sayable(
        [(1, "one after another", widening.one_after_another)],
        now_sayable=lambda: kinds.induce_from(already) is not None,
    )
    assert kept == ()


def test_a_level_two_maker_multiplies_what_level_zero_reaches():
    plain = levels.what_it_reaches(0)
    levels.REGISTRY["one after another"] = levels.Maker(
        "one after another", 1, widening.one_after_another
    )
    levels._publish(1)
    once = levels.what_it_reaches(0)
    levels.REGISTRY["twice over"] = levels.Maker("twice over", 2, levels.twice_over)
    levels._publish(2)
    assert levels.what_it_reaches(0) > once > plain


def test_a_bare_run_of_numbers_is_read_as_a_sequence():
    """How a person writes one when they are not writing code."""
    from core.cognition.sequence_induction import read_sequence_question

    asked = read_sequence_question(
        "1 2 3 4 5 becomes 5 4 3 2 1. 6 7 8 9 1 becomes 1 9 8 7 6. "
        "What does 9 8 7 6 5 become?"
    )
    assert asked is not None
    assert asked.shown[0].before == (1, 2, 3, 4, 5)
    assert asked.shown[0].after == (5, 4, 3, 2, 1)
    assert asked.asked == (9, 8, 7, 6, 5)


def test_the_last_number_before_a_full_stop_is_not_eaten():
    from core.cognition.sequence_induction import read_sequence_question

    asked = read_sequence_question(
        "1 2 3 becomes 3 2 1. 4 5 6 becomes 6 5 4. What does 7 8 9 become?"
    )
    assert asked is not None
    assert all(len(one.before) == len(one.after) == 3 for one in asked.shown)


@pytest.mark.parametrize(
    "prose",
    [
        "I paid 12 50 for lunch and 3 40 for coffee, then walked 2 miles home.",
        "There were 3 4 5 people in the room over three days.",
        "I walked 3.5 6 7 miles and paid 2.25 for a coffee.",
    ],
)
def test_prose_with_numbers_in_it_is_not_read_as_examples(prose):
    from core.cognition.sequence_induction import read_sequence_question

    assert read_sequence_question(prose) is None


def test_the_answering_path_grows_two_levels_when_the_family_needs_them(
    tmp_path, monkeypatch
):
    """End to end: unsayable, grown, answered, and said out loud.

    Both stores are this test's own. The record and the language are
    process-wide and survive a restart by design, so reading whatever the
    suite's shared state root happened to hold made this test's subject the
    order of the run: a record warm enough and she recalls instead of growing,
    a language that already learned it and there is nothing to grow.

    Asking more than once is the claim, not a retry. The developmental policy
    refuses an unpriced change while finding out costs more than the family's
    ceiling, and the ceiling rises with the occasions that family has had —
    so the first askings are refused on budget and she reaches it afterwards.
    A single ask tests whichever of those two the shared state left behind.
    """
    from core.cognition import sequence_induction
    from core.cognition import the_record_of_her_own_work as record
    from core.cognition.sequence_induction import answer_sequence_question

    monkeypatch.setattr(record, "_KEPT_AT", tmp_path / "the_record.json")
    monkeypatch.setattr(
        sequence_induction, "_language_path", lambda: tmp_path / "relation_language.json"
    )
    record.forget_the_record()

    def rule(state):
        size = len(state)
        return tuple(
            max(state[(index + 2) % size], state[size - 1 - index])
            for index in range(size)
        )

    # A separate length was observed before the requested examples arrived.
    # It is never shown to the candidate constructor and can reject a rule
    # that just hard-codes the positions of a five-item sequence.
    unseen = [(*state, extra) for state, extra in zip(STATES, (7, 2, 5, 4, 3, 9), strict=True)]
    check = tuple((state, rule(state)) for state in unseen)
    record.note_an_episode(sequence_induction._what_family_this_is(check), route=None, walked=0, about=check)

    asked = (9, 8, 7, 6, 5)
    text = " ".join(
        f"{' '.join(map(str, state))} becomes {' '.join(map(str, rule(state)))}."
        for state in STATES
    )
    text += f" What does {' '.join(map(str, asked))} become?"

    said = ""
    for _ in range(8):
        said = answer_sequence_question(text)
        if said:
            break
    assert said, "eight occasions of one family and she never found it affordable"
    assert str(list(rule(asked))) in said
    # She grew the language to get there, and says so. Which mechanism reached
    # it is not the claim — a better one landing first is an improvement, and
    # a test that pins the mechanism would report that as a regression.
    assert "added it to that language" in said


# ── a maker at any level is a term, not a callable ───────────────────────


def test_a_term_can_be_admitted_at_any_level() -> None:
    """The gap this module left when it collapsed the levels.

    It made one registry hold every level and then took a Python callable at
    each of them, so the tower was a number and the thing that filled it was
    still authored. A term with a hole in it IS a way of building words, and
    that is the whole conversion.
    """
    from core.cognition.growing_at_any_level import REGISTRY, grow_at
    from core.cognition.one_algebra import Term

    was = dict(REGISTRY)
    REGISTRY.clear()
    try:
        branching = Term(
            "if",
            (
                Term("same as", (
                    Term("left over", (Term("many"), Term("fixed", value=2))),
                    Term("fixed", value=0),
                )),
                Term("hole", value=0),
                Term("hole", value=1),
            ),
        )
        asked = [False]

        def now_sayable() -> bool:
            # Unsayable until something is in the registry, which is what makes
            # the admission a measurement rather than a formality.
            said = bool(REGISTRY) and asked[0]
            asked[0] = True
            return said

        made = grow_at(1, "a term at level one", branching, now_sayable=now_sayable)
        assert made is not None
        assert "a term at level one" in REGISTRY
        assert REGISTRY["a term at level one"].term == branching
    finally:
        REGISTRY.clear()
        REGISTRY.update(was)


def test_something_that_is_neither_a_term_nor_callable_is_refused() -> None:
    from core.cognition.growing_at_any_level import REGISTRY, grow_at

    was = dict(REGISTRY)
    REGISTRY.clear()
    try:
        assert grow_at(1, "not a maker", 7, now_sayable=lambda: False) is None
        assert "not a maker" not in REGISTRY
    finally:
        REGISTRY.clear()
        REGISTRY.update(was)


def test_the_conversion_is_the_one_the_algebra_already_had() -> None:
    from core.cognition.growing_at_any_level import as_a_way_of_building
    from core.cognition.one_algebra import Term

    term = Term("through", (Term("hole", value=0), Term("where")))
    built = as_a_way_of_building(term)
    assert built is not None
    assert getattr(built, "term", None) == term
    assert as_a_way_of_building(lambda words: dict(words)) is not None
    assert as_a_way_of_building(None) is None
