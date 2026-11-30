"""Signing in on a page of hers, done by her system: the sign-in kept for the page's site is put in, once, and sent.

What decides her next act has no part in it and is never given a password (core/security/signing_in.py). It is put in
only where all of this is so, read from the page as it stands:

- The page is at a site she has a sign-in for. Where its form says what it sends to, by itself or by a button of its
  own, that is the same site too.
- There is one field for a password, and it is for one that is there already, not a new one. What asks for a new one is
  for making an account or changing one, which is not signing in.
- The form does not put what it sends into an address, where a password would be kept by everything that keeps one.

Where the page has gone somewhere else before the password is put in, it is not put in. It is tried once. A site can lock
an account that is tried again and again.

Each thing it does on the page is asked for first (``may``), as her clicks and her typing are. Only her system begins it:
it is no action that what decides her next act can name (core/skills/sovereign_browser.py).

A code, or a check that a person is there, is theirs to answer and never hers. What went wrong is told by its kind and no
more, because the words of an error can hold what was being put in.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping
from enum import StrEnum
from typing import Any
from urllib.parse import urljoin

from core.runtime.page_gateway import get_page_gateway
from core.security.signing_in import ASignIn, site_of, the_sign_in_for

__all__ = ["INTERACTIONS", "Came", "sign_in", "signs_in_once"]

logger = logging.getLogger("Skills.SigningIn")

#: How long one thing is waited for on the page, in milliseconds, and how long what was sent is given to be answered, and how
#: often that is looked at, in seconds.
WAITS_MS, ANSWERED_IN_S, LOOKS_S = 5000, 12.0, 0.5
#: How many things it does on a page: who is signing in is put in, then the password, and then both are sent.
INTERACTIONS = 3
_PASSWORD, _CODE = "input[type=password]:visible", "input[autocomplete~=one-time-code]:visible"
#: The field for who is signing in, as a page can say it, the surest first.
_WHO = ("input[autocomplete~=username]:visible", "input[type=email]:visible", "input[name=username]:visible", "input[type=text]:visible")


class Came(StrEnum):
    """What came of it."""

    NOTHING_TO_SIGN_IN_TO = "there is nothing here to sign in to"
    NONE_KEPT = "no sign-in is kept for this site"
    NOT_SAFE = "what is put in here could go somewhere else"
    SENT = "the sign-in was taken"
    NOT_TAKEN = "the sign-in was not taken"
    THEIRS = "the site asks for something only a person can give"
    NOT_ALLOWED = "it was not allowed"
    BROKE_OFF = "it broke off"


async def _goes_elsewhere(form: Any, at: str, site: str) -> bool:
    """Whether a form could send what is put into it to another site, or put it into an address."""
    action = await form.get_attribute("action", timeout=WAITS_MS)
    method = (await form.get_attribute("method", timeout=WAITS_MS) or "").strip().casefold()
    buttons = form.locator("[formaction], [formmethod]")
    for button in [buttons.nth(i) for i in range(await buttons.count())]:
        its = await button.get_attribute("formaction", timeout=WAITS_MS)
        if its is not None and site_of(urljoin(at, its)) != site:
            return True
        if (await button.get_attribute("formmethod", timeout=WAITS_MS) or "").strip().casefold() == "get":
            return True
    # With nothing said of either, a page's own code takes what is sent. A form that says where it goes, and not how, goes
    # by its address.
    return bool(action is not None and site_of(urljoin(at, action)) != site or method == "get" or action is not None and not method)


async def _who(inside: Any) -> Any | None:
    """The one field for who is signing in; None where there is none or it cannot be told which."""
    for asked in _WHO:
        fields = inside.locator(asked)
        if (count := await fields.count()) == 1:
            return fields.first
        if count:
            return None
    return None


async def signs_in_once(observation: Mapping[str, Any], tried: set[str], signs_in: Callable[[], Awaitable[Mapping[str, Any]]],
                        *, kept: Callable[[str], ASignIn | None] = the_sign_in_for) -> dict[str, Any] | None:
    """Signing in where a page asks for a password, once at each site of a run (``tried``); what came of it, or None where
    there is nothing to do. ``signs_in`` does it as an act of hers. Where none is kept for the site, that is said, so
    that whoever it is for can be told what is needed."""
    site = site_of(str(observation.get("url") or ""))
    asks = any(isinstance(one, Mapping) and one.get("secret") and one.get("role") == "password" for one in observation.get("elements") or ())
    if site is None or site in tried or not asks:
        return None
    tried.add(site)
    if await asyncio.to_thread(kept, site) is None:
        return {"action": "sign_in", "ok": False, "came": Came.NONE_KEPT.value, "site": site}
    report = (await signs_in()).get("action_report") or [{}]
    return {"action": "sign_in", "ok": False, "came": Came.NOT_ALLOWED.value, **dict(report[0]), "site": site}


async def sign_in(page: Any, *, kept: Callable[[str], ASignIn | None] = the_sign_in_for, source: str,
                  may: Callable[[str], bool] = lambda _at: True) -> Came:
    """Sign in on ``page`` with what is kept for its site; what came of it. Nothing it says holds what was put in. Each
    thing it does is asked of ``may``, with where the page then is."""
    try:
        return await _sign_in(page, kept, source, may)
    except asyncio.CancelledError:
        raise
    # Any error of a page can hold what was being put in, so what is told of it is its kind, and nothing is raised from it.
    except Exception as why:  # noqa: BLE001 - as above
        logger.warning("Signing in broke off (%s).", type(why).__name__)
        return Came.BROKE_OFF


async def _sign_in(page: Any, kept: Callable[[str], ASignIn | None], source: str, may: Callable[[str], bool]) -> Came:
    at = str(page.url)
    site, secrets = site_of(at), page.locator(_PASSWORD)
    if site is None or await secrets.count() != 1:
        return Came.NOTHING_TO_SIGN_IN_TO
    secret = secrets.first
    if "new-password" in (await secret.get_attribute("autocomplete", timeout=WAITS_MS) or "").casefold().split():
        return Came.NOTHING_TO_SIGN_IN_TO
    forms = secret.locator("xpath=ancestor::form[1]")
    form = forms.first if await forms.count() else None
    if form is not None and await _goes_elsewhere(form, at, site):
        return Came.NOT_SAFE
    found = await asyncio.to_thread(kept, at)
    if found is None:
        return Came.NONE_KEPT
    if found.site != site:
        return Came.NOT_SAFE
    who = await _who(form if form is not None else page)
    for field, put_in in ((who, found.name), (secret, found.password)):
        if field is None:
            continue
        # It can have gone somewhere else since it was looked at.
        if site_of(str(page.url)) != site:
            return Came.NOT_SAFE
        if not may(str(page.url)):
            return Came.NOT_ALLOWED
        await get_page_gateway().fill(field, put_in, source=source, timeout=WAITS_MS)
    if site_of(str(page.url)) != site:
        return Came.NOT_SAFE
    if not may(str(page.url)):
        return Came.NOT_ALLOWED
    await get_page_gateway().press(secret, "Enter", source=source, timeout=WAITS_MS)
    return await _answered(page)


async def _answered(page: Any) -> Came:
    """What the site made of it, as its page comes to show."""
    for _ in range(max(1, int(ANSWERED_IN_S / LOOKS_S))):
        await asyncio.sleep(LOOKS_S)
        if await page.locator(_CODE).count():
            return Came.THEIRS
        if not await page.locator(_PASSWORD).count():
            return Came.SENT
    return Came.NOT_TAKEN
