"""The last stop on one decode, beside the allowance it was given.

A decode ends by itself when it has written its allowance. This is the stop behind that one, for a decode whose allowance
is wrong. It was a fixed 8,192 tokens, set in April 2026 when no allowance was measured against anything.

LIVE 21 December 2026: a logic puzzle whose asker had said they would wait 40 minutes was given 29,554 tokens, all of them
inside the window measured for the artifact, and 28,018 of those for thinking. The fixed stop ended it at 8,192, in the
middle of a thought and after 685 seconds. Nothing had been said yet, so the turn was read as empty and the same prompt was
decoded again under the same stop.
"""

from __future__ import annotations

#: Where no window was measured for the turn, the stop stays where it was.
MOST_WITH_NO_WINDOW_MEASURED = 8_192


def most_one_decode_may_write(allowance: int, window_left: int) -> int:
    """How many tokens a decode may write before it is stopped from outside.

    ``allowance`` is what the turn was settled at, and ``window_left`` what the measured window holds beyond the prompt,
    which is zero unless the asker said how long they will wait. An allowance inside that window has been paid for in
    memory and in time, so the stop sits one token past it: the decoder's own end comes first, and is reported as its own.
    """
    if 0 < int(allowance) <= int(window_left):
        return max(MOST_WITH_NO_WINDOW_MEASURED, int(allowance) + 1)
    return MOST_WITH_NO_WINDOW_MEASURED
