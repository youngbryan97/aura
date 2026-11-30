"""Acting on a page rather than reading one.

A click, a typed field, a scroll, and the pause between them that keeps the
rhythm human. Each one writes a receipt of what it did, because an action
nobody recorded is an action she cannot later say she took.
"""
from __future__ import annotations

import asyncio
import logging
import random
import time
from typing import Any

from core.capabilities.browser_authority import (
    BrowserAction,
    authorize_browser_action,
)
from core.perception.browser_presence import show_activity
from core.runtime.errors import (
    record_degradation,
)
from core.utils.exceptions import capture_and_log
from core.runtime.page_gateway import get_page_gateway, page_script

logger = logging.getLogger("PhantomBrowser")

# The same optional-dependency guard the module this was lifted from carries.
# Importing the names from there instead would be a cycle: that module imports
# this one to build the class.
try:
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError
except ImportError:  # pragma: no cover - exercised where playwright is absent
    PlaywrightError = RuntimeError
    PlaywrightTimeoutError = TimeoutError

#: What a page says of a field that holds a secret, as the scripts that read its fields know it (phantom_browser.py).
_SECRET_FIELDS = frozenset({"current-password", "new-password", "one-time-code"})


class _ActsOnThePage:
    """Lifted whole from PhantomBrowser; see phantom_browser.py."""

    async def click(
        self,
        selector: str | None = None,
        text_match: str | None = None,
        *,
        principal: str = "",
        lease_id: str = "",
    ) -> bool:
        """Click an element, under a lease, with the effect recorded.

        A click can buy something, send something, or delete something,
        and this took no principal, no lease and no policy — the same
        boolean-returning interface as reading a page (CP126
        ``a66d2e59``). Success also meant only that Playwright accepted
        the call: no before/after URL, no target identity, no receipt
        (``ed96f557``).
        """
        principal = self._effective_principal(principal)
        verdict = authorize_browser_action(
            BrowserAction.CLICK,
            principal=principal,
            url=str(getattr(self.page, "url", "") or ""),
            lease_id=lease_id,
            target=str(selector or text_match or ""),
        )
        self._last_verdict = verdict.to_dict()
        if not verdict.allowed:
            logger.warning("Click refused: %s", verdict.reason)
            return False
        before_url = str(getattr(self.page, "url", "") or "")
        try:
            element = None
            if text_match:
                # Try multiple ways to find text (case-insensitive, contains)
                # Caller text was interpolated into selector strings and then
                # compiled as a regular expression, so a quote, a selector
                # metacharacter or a regex operator changed the matching
                # scope and could click a broader element than the literal
                # label asked for (CP126 ``ae66231a``). Playwright's own
                # quoting handles the literal case; the fuzzy fallback
                # escapes before compiling.
                safe = text_match.replace("\\", "\\\\").replace('"', '\\"')
                selectors = [
                    f'text="{safe}"',
                    f'a:has-text("{safe}")',
                    f'button:has-text("{safe}")',
                    f'*[role="button"]:has-text("{safe}")',
                ]
                for s in selectors:
                    try:
                        loc = self.page.locator(s).first
                        if await loc.is_visible(timeout=2000):
                            element = loc
                            break
                    except PlaywrightError:
                        continue
                
                if not element:
                    # Fallback to get_by_text with regex for fuzzy match
                    import re
                    try:
                        loc = self.page.get_by_text(
                            re.compile(re.escape(text_match), re.IGNORECASE)
                        ).first
                        if await loc.is_visible(timeout=2000):
                            element = loc
                    except (RuntimeError, AttributeError, TypeError, ValueError) as exc:
                        record_degradation('phantom_browser', exc, severity="debug", action="fuzzy text selector failed")
                        logger.debug("Fuzzy text selector failed: %s", exc)
            elif selector:
                element = self.page.locator(selector).first

            if element and await element.is_visible():
                # Where a link points is read while it is on the page: after the
                # click the locator looks for it in whatever page came next.
                points_to = await self._where_the_link_points(element)
                # A tab the click opens is watched for: a person looks at it.
                opened: list[Any] = []

                def a_tab_opened(tab: Any) -> None:
                    opened.append(tab)

                context = getattr(self, "context", None)
                if context is not None:
                    context.on("page", a_tab_opened)
                # Scroll into view if needed
                await element.scroll_into_view_if_needed()
                await self._human_delay(0.2, 0.5)
                
                # Human-like mouse movement
                box = await element.bounding_box()
                if box:
                    x = box['x'] + box['width'] / 2
                    y = box['y'] + box['height'] / 2
                    await self.page.mouse.move(x, y, steps=15)
                    await show_activity(self, "clicking", box={**box, "clickX": x, "clickY": y})
                    await self._human_delay(0.1, 0.3)
                
                # A styled-invisible control still has to be clickable.
                #
                # Playwright's actionability check includes hit-target: the
                # point being clicked must actually receive the event. Sites
                # hide the native input (opacity 0) and paint a custom graphic
                # over it, so the overlay receives the click and the check
                # times out — the element is visible, in view, and unclickable
                # by the ordinary path.
                #
                # MEASURED live 2026-08-18: a questionnaire ran five rounds of
                # observe-decide-act and the page never changed, because every
                # answer click was silently landing on nothing. The loop's
                # stall detector correctly stopped it and reported no_progress,
                # which named the symptom, not this.
                #
                # So an ordinary click first — it respects overlays, consent
                # banners and anything genuinely in the way — and a forced
                # click only when that times out, which is exactly the case
                # where the "obstruction" is the control's own decoration.
                try:
                    await get_page_gateway().click(element, source="phantom_browser_interaction.click", timeout=4000)
                except PlaywrightError as click_exc:
                    # `force=True` is NOT the answer here: it only skips the
                    # actionability checks and still clicks at a POINT, so the
                    # decoration on top receives it just the same. Measured
                    # against a covered radio: forced click, still unchecked.
                    #
                    # Dispatching to the element itself is what reaches the
                    # control, because it bypasses hit-testing rather than
                    # ignoring it.
                    logger.info(
                        "Ordinary click did not land on %s (%s); "
                        "dispatching to the element itself.",
                        selector or text_match,
                        type(click_exc).__name__,
                    )
                    await element.dispatch_event("click")
                await show_activity(self, "clicking", stage="completed",
                                    box=box if str(getattr(self.page, "url", "")) == before_url else None)
                logger.info("Clicked: %s", selector or text_match)
                await self._human_delay(0.5, 1.5)
                if context is not None:
                    context.remove_listener("page", a_tab_opened)
                if opened:
                    await self._follow_the_new_tab(opened[-1], principal)
                else:
                    await self._go_where_the_link_points(points_to, before_url, principal)
                await self._record_interaction(
                    "click", before_url, target=str(selector or text_match or "")
                )
                return True
            else:
                logger.warning("Element not found or not visible: %s", selector or text_match)
                return False
        except (ImportError, AttributeError, RuntimeError, PlaywrightError) as e:
            await show_activity(self, "clicking", stage="failed")
            record_degradation('phantom_browser', e)
            logger.error("Click failed: %s", e)
            return False

    @staticmethod
    async def _where_the_link_points(element: Any) -> str:
        """The address a control's link points at, or "" when it is not in a link.

        LIVE 2026-10-03 08:32 this was read after the click, by a locator that
        then looked for the link in the page the click had opened, waited past
        the click's ten seconds, and the browser was closed.
        """
        try:
            return str(await get_page_gateway().read(element, page_script("(el) => { const a = el.closest('a[href]'); return a ? a.href : ''; }")) or "")
        except (PlaywrightError, RuntimeError, AttributeError, TypeError) as exc:
            logger.debug("Could not read where the link points: %s", exc)
            return ""

    async def _follow_the_new_tab(self, tab: Any, principal: str) -> None:
        """A link that opened a new tab, followed here: what it opened is what the click was for.

        LIVE 2026-10-06 a museum's game page linked the game itself in another
        site, in a new tab. The click left her own page as it was, the link was
        retired as one that went nowhere, and the game was never reached. Its
        address is taken from the new tab and opened in hers, and the new tab
        closed, so she goes on in the one tab she watches.
        """
        try:
            await tab.wait_for_load_state("domcontentloaded", timeout=10000)
        except (PlaywrightError, RuntimeError, AttributeError) as exc:
            logger.debug("The new tab did not finish loading: %s", exc)
        url = str(getattr(tab, "url", "") or "")
        try:
            await tab.close()
        except (PlaywrightError, RuntimeError, AttributeError) as exc:
            logger.debug("The new tab could not be closed: %s", exc)
        if url.startswith(("http://", "https://")):
            logger.info("The link opened a new tab; following it here to %s", url)
            await self.browse(url, principal=principal)

    async def _go_where_the_link_points(self, href: str, before_url: str, principal: str) -> None:
        """Follow a link whose click left the page where it was.

        A link's address is where clicking it is meant to take you. LIVE
        2026-10-03 06:14, a game's link on a list was clicked and the list
        stayed, an advert laid over it holding the navigation
        ("#google_vignette"); she took the unchanged page for her own mistake
        and counted the list again. A link within the page itself (a "#"
        jump) is left alone.

        Held means the click changed only the part after "#" while the link
        points at another page. A navigation that has not arrived yet leaves
        the address as it was, and a second one started on top of it is a
        collision: LIVE 2026-10-03 08:07 that ran the click past its time and
        closed the browser.
        """

        def the_page(url: object) -> str:
            return str(url or "").split("#", 1)[0]

        if not href.startswith(("http://", "https://")) or the_page(href) == the_page(before_url):
            return
        now = str(getattr(self.page, "url", "") or "")
        if the_page(now) != the_page(before_url) or now == before_url:
            return
        logger.info("The link stayed where it was when clicked; following it to %s", href)
        await self.browse(href, principal=principal)

    async def type(
        self, selector: str, text: str, *, principal: str = "", lease_id: str = ""
    ) -> bool:
        """Type into a field, under a lease, and read the value back.

        Typing puts the person's words into someone else's form. It took
        no principal and no lease, and "success" meant the keystrokes were
        accepted — there was no read-back proving the field holds what was
        typed (CP126 ``a66d2e59``, ``ed96f557``).
        """
        principal = self._effective_principal(principal)
        verdict = authorize_browser_action(
            BrowserAction.TYPE,
            principal=principal,
            url=str(getattr(self.page, "url", "") or ""),
            lease_id=lease_id,
            target=str(selector or ""),
        )
        self._last_verdict = verdict.to_dict()
        if not verdict.allowed:
            logger.warning("Typing refused: %s", verdict.reason)
            return False
        if await self._holds_a_secret(selector):
            # What is typed here is chosen by what decides her next act, and that has no password to type.
            logger.warning("Typing refused: the field holds a secret, and only her sign-in fills one in.")
            return False
        before_url = str(getattr(self.page, "url", "") or "")
        try:
            if not await self.click(selector, principal=principal, lease_id=lease_id):
                return False

            logger.info("Typing %d characters into selector %s", len(text), selector)
            await show_activity(self, "typing")
            for char in text:
                await get_page_gateway().type_text(self.page.keyboard, char, source="phantom_browser_interaction.type")
                # Random typing delay between keystrokes
                await asyncio.sleep(random.uniform(0.05, 0.15))

            await self._human_delay(0.5, 1.0)
            landed = await self._field_value(selector)
            if landed is not None and landed != text:
                # The keystrokes were accepted and the field holds
                # something else — a masked input, a reformatter, a
                # controlled component. Reporting success here is the
                # finding; the caller needs to know.
                await self._record_interaction(
                    "type", before_url, target=selector, verified=False,
                    detail="field value differs from what was typed",
                )
                return False
            await self._record_interaction(
                "type", before_url, target=selector, verified=landed is not None
            )
            await show_activity(self, "typing", stage="completed")
            return True
        except (RuntimeError, AttributeError, TypeError, ValueError, PlaywrightError) as e:
            record_degradation('phantom_browser', e)
            logger.error("Typing failed: %s", e)
            return False

    async def _holds_a_secret(self, selector: str) -> bool:
        """Whether a field held a secret when the page was last looked at, or says now that it does."""
        if selector in getattr(self, "_secret_fields", ()):
            return True
        try:
            field = self.page.locator(selector).first
            kind, says = [str(await field.get_attribute(name, timeout=2000) or "").lower() for name in ("type", "autocomplete")]
        # not a failure: what cannot be read is no field, and typing into it fails by itself.
        except (RuntimeError, AttributeError, TypeError, ValueError, PlaywrightError):
            return False
        return kind == "password" or any(word in _SECRET_FIELDS or word.startswith("cc-") for word in says.split())

    async def _field_value(self, selector: str) -> str | None:
        """What the field holds now, or None when it cannot be read."""
        try:
            return str(await self.page.locator(selector).first.input_value(timeout=2000))
        # not a failure: the docstring above says it: None when the field cannot be read.
        except (RuntimeError, AttributeError, TypeError, ValueError, PlaywrightError):
            return None

    async def _record_interaction(
        self,
        action: str,
        before_url: str,
        *,
        target: str = "",
        verified: bool = True,
        detail: str = "",
    ) -> None:
        """A receipt for one interaction: what changed, and whether it was seen."""
        after_url = str(getattr(self.page, "url", "") or "")
        self._last_interaction = {
            "schema": "aura.capabilities.phantom_browser.interaction.v1",
            "action": action,
            "target": str(target)[:200],
            "url_before": before_url,
            "url_after": after_url,
            "navigated": bool(before_url and after_url and before_url != after_url),
            "postcondition_verified": bool(verified),
            "detail": detail,
            "at": time.time(),
        }

    async def scroll(
        self, direction: str = "down", amount: int = 500, *, principal: str = ""
    ) -> bool:
        """Scroll the page in a human-like manner."""
        principal = self._effective_principal(principal)
        verdict = authorize_browser_action(
            BrowserAction.SCROLL,
            principal=principal,
            url=str(getattr(self.page, "url", "") or ""),
        )
        self._last_verdict = verdict.to_dict()
        if not verdict.allowed:
            logger.warning("Scroll refused: %s", verdict.reason)
            return False
        try:
            await show_activity(self, "scrolling")
            steps = 5
            step_amount = amount // steps
            for _ in range(steps):
                if direction == "down":
                    await self.page.mouse.wheel(0, step_amount)
                else:
                    await self.page.mouse.wheel(0, -step_amount)
                await asyncio.sleep(random.uniform(0.1, 0.3))
            await self._human_delay(0.5, 1.0)
            await show_activity(self, "scrolling", stage="completed")
            return True
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('phantom_browser', e)
            logger.error("Scroll failed: %s", e)
            return False

    async def _human_delay(self, min_s: int=0.5, max_s: int=1.5) -> None:
        """Random delay to simulate human pause, modulated by homeostasis."""
        if self._homeostasis is None:
            try:
                from core.container import ServiceContainer
                self._homeostasis = ServiceContainer.get("homeostatic_coupling", default=None)
            except (ImportError, AttributeError, RuntimeError) as e:
                record_degradation('phantom_browser', e)
                capture_and_log(e, {'module': __name__})
        
        delay_mod = 1.0
        if self._homeostasis:
            mods = self._homeostasis.get_modifiers()
            # Exhaustion (low vitality) makes her move SLOWER
            if mods.overall_vitality < 0.4:
                delay_mod = 2.5 # Significant fatigue delay
            elif mods.overall_vitality < 0.7:
                delay_mod = 1.5 # Mild fatigue delay
            
            # Urgency makes her move FASTER
            if mods.urgency_flag:
                delay_mod *= 0.6
                
        await asyncio.sleep(random.uniform(min_s, max_s) * delay_mod)
