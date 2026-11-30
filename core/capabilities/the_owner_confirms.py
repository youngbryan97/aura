"""Whether the Mac's owner, at the Mac, says yes: by Touch ID or their password, and no other way.

An act of hers that waits for Bryan's word must not be one she can say yes to herself. A button is not enough. She can
use the screen, so she can press one, and macOS takes a posted click for a real one. What she has posted is not
recorded on every way she has of typing and clicking, so it cannot tell her from him, and each new way would be another
gap (29 November 2026). She has neither his finger nor his password. The system asks for them in a window of its own,
and what is given there is never given to her.

Anything but a yes is a no: no such check on this Mac, one that failed or was put away, one nobody answered, and
whatever went wrong. Each check is a new one, so a yes is never carried over to the next.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

logger = logging.getLogger("Aura.TheOwnerConfirms")

__all__ = ["the_owner_confirms"]

#: How long the system's window is left up for an answer, in seconds. It is asked for by pressing a button, so somebody is there.
WAITS_S = 120.0


def _a_check() -> tuple[Any, Any]:
    """A new check, and what it is asked to hold to: Touch ID, or the password of whoever this Mac is."""
    from LocalAuthentication import LAContext, LAPolicyDeviceOwnerAuthentication

    check = LAContext.alloc().init()
    # A finger that unlocked the Mac a moment ago was not a yes to this.
    check.setTouchIDAuthenticationAllowableReuseDuration_(0.0)
    return check, LAPolicyDeviceOwnerAuthentication


async def the_owner_confirms(what: str, *, within_s: float = WAITS_S) -> bool:
    """Whether the owner confirms ``what``, which the system's window says, within ``within_s`` seconds."""
    if not " ".join(str(what).split()):
        return False
    loop = asyncio.get_running_loop()
    answered: asyncio.Future[bool] = loop.create_future()

    def settle(yes: bool) -> None:
        if not answered.done():
            answered.set_result(yes)

    def reply(succeeded: Any, _error: Any) -> None:
        # The system answers on a thread of its own. Only its own yes is one.
        loop.call_soon_threadsafe(settle, succeeded is True or succeeded == 1)

    try:
        check, policy = _a_check()
        can, _why = check.canEvaluatePolicy_error_(policy, None)
        if not can:
            logger.info("the owner cannot be asked to confirm on this Mac, so nothing is confirmed")
            return False
        check.evaluatePolicy_localizedReason_reply_(policy, " ".join(str(what).split()), reply)
    except (AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError) as why:
        logger.info("the owner could not be asked to confirm, so nothing is confirmed: %s", type(why).__name__)
        return False
    try:
        return await asyncio.wait_for(answered, timeout=within_s)
    except TimeoutError:
        logger.info("nobody confirmed in the %.0f s the window was up", within_s)
        return False
    finally:
        # Its window goes with it, however the waiting ended.
        check.invalidate()
