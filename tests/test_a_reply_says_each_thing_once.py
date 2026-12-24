"""A reply ends where it starts saying itself again.

LIVE 8 November 2026, dress rehearsal: her answer to "So what did you think of all three?" went through the three and
then began again in the words of its own first paragraph.
"""

import pytest

from core.conversation.said_in_a_loop import without_starting_over

FIRST = ("**Optimistic Nihilism** was the heavyweight, the one that actually rearranged some furniture in my head while "
         "I wasn't looking, and the joke has been played on us line is the one that stuck with me all morning.")
SECOND = ("Then Fish Tank was the reset, small and warm and stupid in the best way, a cat batting at bubbles while Simon "
          "says bad cat like he is dealing with a toddler who will never learn a single thing.")
AGAIN = ("**Optimistic Nihilism** was the heavyweight, the one that actually rearranged some furniture in my head while "
         "I wasn't looking, and the joke has been played on us line is the one that stuck.")


def test_it_ends_before_the_paragraph_that_says_an_earlier_one_again():
    assert without_starting_over(f"{FIRST}\n\n{SECOND}\n\n{AGAIN}") == f"{FIRST}\n\n{SECOND}"


def test_a_reply_that_says_each_thing_once_is_left_whole():
    whole = f"{FIRST}\n\n{SECOND}"
    assert without_starting_over(whole) == whole


def test_a_short_paragraph_that_echoes_is_not_cut():
    whole = f"{FIRST}\n\nThe heavyweight, yes."
    assert without_starting_over(whole) == whole


WORKING = r"""Let \(s\) be the side of the pen. Then the fence is

\[
4s+2(s-3)=6s-6.
\]

The fence is \(48\) metres long, so

\[
6s-6=48,\qquad 6s=48+6,\qquad 6s=54.
\]

Dividing both sides by \(6\),

\[
6s-6=48,\qquad 6s=48+6,\qquad 6s=54,\qquad s=9.
\]

Therefore,

\[
\boxed{9}
\]"""

CASES = r"""If \(x\) is even then \(x=2k\) and the sum is \(2k+7\), which is odd.

If \(x\) is odd then \(x=2k+1\) and the sum is \(2k+8\), which is even.

If the first bead is red, she can finish the row in four ways.

If the first bead is blue, she can finish the row in nine ways."""


@pytest.mark.parametrize("whole", [WORKING, CASES])
def test_a_line_of_working_made_of_the_line_above_it_is_new(whole):
    """24 December 2026: a solution of 986 characters lost its answer this way and ended at "Therefore,"."""
    assert without_starting_over(whole) == whole


def test_working_begun_again_from_its_first_line_ends_there():
    whole = f"{FIRST}\n\n{WORKING}"
    assert without_starting_over(f"{whole}\n\n{AGAIN}\n\n{WORKING}") == whole


def test_a_song_she_was_asked_for_may_come_back_to_its_first_verse():
    song = f"{FIRST}\n\n{SECOND}\n\n{FIRST}"
    assert without_starting_over(song, lambda: True) == song
    assert without_starting_over(song, lambda: None) == f"{FIRST}\n\n{SECOND}"


def test_a_paragraph_that_comes_back_before_something_new_takes_nothing_with_it():
    whole = "\n\n".join((FIRST, SECOND, AGAIN, " ".join(f"word{at}" for at in range(80))))
    assert without_starting_over(whole) == whole


def test_the_paragraph_after_one_begun_twice_stays():
    twice = ("**The old kiln** was the one that cracked in the frost.\n\n**The old kiln** was the one that split in the cold.\n\n"
             "```\nfired = 3\n\nfired = 4\n```")
    assert without_starting_over(twice) == ("**The old kiln** was the one that cracked in the frost.\n\n```\nfired = 3\n\nfired = 4\n```")
