"""Phantom Browser Module
Playwright-based "human-like" browser agent for Aura.

Capabilities:
- Dynamic Visibility: Headless (background) vs Headed (interactive)
- Human-like Interaction: Random microsleeps, typing speeds, cursor movements
- Robust Navigation: Handling broken links, backing out, reading content
- Content Extraction: Getting markdown from pages

Usage:
    browser = PhantomBrowser()
    browser.browse("https://aura.internal")
    browser.type("input[name='q']", "Hello World")
    browser.click("input[name='btnK']")
"""
import asyncio
import contextlib
import hashlib
import logging
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any

from core.capabilities.browser_authority import (
    BrowserAction,
    authorize_browser_action,
)
from core.capabilities.browser_graphics_policy import graphics_arguments, software_graphics_verified
from core.capabilities.where_downloads_go import keep_downloads
from core.perception.browser_presence import BOOTSTRAP as PRESENCE
from core.perception.browser_presence import show_activity, without_presence
from core.runtime.errors import (
    DependencyUnavailable,
    FallbackClassification,
    Severity,
    record_degradation,
)
from core.runtime.flags import FlagKind as _FlagKind
from core.runtime.flags import declare as _declare
from core.runtime.lockdep import checked_async_lock
from core.runtime.page_gateway import await_browser_call, get_page_gateway, page_script
from core.runtime.runtime_hygiene import get_runtime_hygiene
from core.runtime.wall_clock import monotonic_time
from core.utils.readable_text import published_canonical_address

from .phantom_browser_arrival import _NAVIGATION_MS, _ArrivesWhereItWasSent
from .phantom_browser_frames import _ReadsItsFrames
from .phantom_browser_interaction import _ActsOnThePage

try:
    from playwright.async_api import Error as PlaywrightError
    from playwright.async_api import Page, async_playwright
    from playwright.async_api import TimeoutError as PlaywrightTimeoutError
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PlaywrightError = RuntimeError
    PlaywrightTimeoutError = TimeoutError
    Page = Any
    PLAYWRIGHT_AVAILABLE = False

try:
    from playwright_stealth import Stealth
    _STEALTH = Stealth()
    _STEALTH_IMPORT_ERROR = ""
    STEALTH_AVAILABLE = True
except (ImportError, TypeError, ValueError) as stealth_import_error:
    _STEALTH = None
    _STEALTH_IMPORT_ERROR = f"{type(stealth_import_error).__name__}: {stealth_import_error}"
    STEALTH_AVAILABLE = False

logger = logging.getLogger("PhantomBrowser")

_SYSTEM_CHROMIUM_EXECUTABLES = (
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
)


#: On. Bryan, 19 October 2026: she may browse in private and quietly; she is not a bot, spams no site or account, and
#: is trusted to use her skills responsibly. It was turned off on 18 October (d2d6c4759) on a misreading of his rules.
#: Whether her browser's window shows is a different switch (``visible``). CAPTCHAs are still never solved for her.
_BROWSER_STEALTH = _declare(
    "AURA_BROWSER_STEALTH",
    kind=_FlagKind.STRING,
    default="1",
    description=(
        "Whether her browser hides that it is automated: playwright-stealth, a borrowed user agent, "
        "and the automation flag switched off. 0 to browse as an automated browser"
    ),
    owner="core/capabilities/phantom_browser.py",
)


#: A page she is working in keeps running when its window is covered. Chromium
#: stops drawing a window it judges hidden behind others, and a game drawn by
#: requestAnimationFrame stands still: LIVE 2026-10-04 she had mended a Pong
#: and opened it to play, its window sat behind another, and every stretch of
#: play ended "nothing on the screen has moved". Nothing here hides that the
#: browser is automated.
_KEEPS_RUNNING = [
    "--disable-backgrounding-occluded-windows",
    "--disable-renderer-backgrounding",
    "--disable-background-timer-throttling",
]


def _chromium_graphics_arguments(backend: str = 'host') -> list[str]:
    """An explicit software request keeps its driver across launch attempts."""
    return graphics_arguments(backend, sys.platform)


async def _browser_graphics(browser: Any) -> dict | None:
    cdp = None
    try:
        cdp = await await_browser_call(browser.new_browser_cdp_session(), timeout=3.)
        gpu = (await asyncio.wait_for(cdp.send('SystemInfo.getInfo'), timeout=3.))['gpu']
        return {'renderer': gpu.get('auxAttributes', {}).get('glRenderer'), 'features': gpu.get('featureStatus', {})}
    except (PlaywrightError, RuntimeError, AttributeError, TypeError, KeyError, ValueError, TimeoutError) as why:
        logger.debug('browser graphics could not be measured: %s', why)
        return None
    finally:
        if cdp is not None:
            try:
                await asyncio.wait_for(cdp.detach(), timeout=1.)
            except (PlaywrightError, RuntimeError, AttributeError, TimeoutError) as why:
                logger.debug('graphics measurement session ended without confirmation: %s', why)


def _hides_automation() -> bool:
    return str(_BROWSER_STEALTH.value()).strip().lower() not in {"0", "false", "no", "off"}


def _record_browser_degradation(
    error: BaseException,
    *,
    stage: str,
    action: str,
    severity: Severity = "warning",
    extra: dict[str, Any] | None = None,
) -> None:
    payload = {"stage": stage, "repair_requested": True}
    if extra:
        payload.update(extra)
    record_degradation(
        "phantom_browser",
        error,
        severity=severity,
        action=action,
        classification=FallbackClassification.SAFE_FALLBACK,
        extra=payload,
    )

USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (X11; Linux x86_64; rv:123.0) Gecko/20100101 Firefox/123.0",
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_3_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.3.1 Mobile/15E148 Safari/604.1",
    "Mozilla/5.0 (iPad; CPU OS 17_3_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.3.1 Mobile/15E148 Safari/604.1"
]

_CONTENT_HINT_RE = re.compile(
    r"(article|story|content|entry|main|body|markdown|post|read|chapter|prose|text)",
    re.IGNORECASE,
)
_NOISE_HINT_RE = re.compile(
    r"(nav|footer|header|menu|sidebar|cookie|share|social|comment|promo|banner|breadcrumb|related|recommend|subscribe|login|signup|advert)",
    re.IGNORECASE,
)
_NOISY_LINE_RE = re.compile(
    r"^(?:home|about|menu|privacy|terms|cookies?|share|subscribe|login|sign up|contact|next|previous|advertisement)$",
    re.IGNORECASE,
)


def _clean_extracted_page_text(raw_text: str) -> str:
    seen: set[str] = set()
    cleaned_lines: list[str] = []
    for raw_line in str(raw_text or "").splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            continue
        lower = line.lower()
        if _NOISY_LINE_RE.match(line):
            continue
        if len(line) < 18 and not re.match(r"^(chapter|part|section)\b", lower):
            continue
        if lower in seen:
            continue
        seen.add(lower)
        cleaned_lines.append(line)
    return "\n\n".join(cleaned_lines)


def _score_content_block(title: str, block: dict[str, Any]) -> float:
    text = _clean_extracted_page_text(str(block.get("text") or ""))
    if not text:
        return float("-inf")

    tag = str(block.get("tag") or "").lower()
    block_id = str(block.get("id") or "").lower()
    class_name = str(block.get("class_name") or "").lower()
    meta = " ".join(part for part in (tag, block_id, class_name) if part)
    title_tokens = set(re.findall(r"[a-z0-9]+", str(title or "").lower()))
    text_tokens = set(re.findall(r"[a-z0-9]+", text[:1200].lower()))
    token_overlap = len(title_tokens & text_tokens) / max(1, len(title_tokens)) if title_tokens else 0.0

    sentence_count = max(1, len(re.findall(r"[.!?]", text)))
    paragraph_count = int(block.get("paragraph_count") or 0)
    link_density = float(block.get("link_density") or 0.0)
    score = min(len(text) / 180.0, 8.0)
    score += min(sentence_count * 0.12, 2.0)
    score += min(paragraph_count * 0.18, 1.8)
    score += token_overlap * 1.2

    if tag in {"article", "main"}:
        score += 1.2
    if _CONTENT_HINT_RE.search(meta):
        score += 0.8
    if _NOISE_HINT_RE.search(meta):
        score -= 2.4
    score -= min(link_density, 0.8) * 3.0
    return score

def _normalize_url(url: str) -> str:
    text = str(url or "").strip()
    if not text:
        return ""
    # `startswith('http')` also accepted "httpfoo://" and anything else
    # beginning with those four letters.
    lowered = text.lower()
    if lowered.startswith(("http://", "https://")):
        return text
    return "https://" + text


def why_it_would_not_load(browser: Any) -> str:
    """The reason this browser already has for a navigation that did not arrive.

    ``browse()`` returns False and keeps the reason on its navigation record —
    a redirect somewhere else, a page that never settled, a bot block. Callers
    reported "Failed to load X" instead, which covers all of them and helps with
    none: LIVE 2026-08-31, 2048game.com began serving a captcha and what she
    said was that the URL would not load; LIVE 2026-09-28, r/futurology answered
    `bot_block_or_captcha` and the adapter reported "Failed to load
    r/futurology". `sovereign_browser` read the record and no other caller did,
    so the reading lives here, beside the record it reads.
    """
    record = getattr(browser, "_last_navigation", None) or {}
    said = str(record.get("reason") or "").strip()
    if said == "bot_block_or_captcha":
        return (
            "the site is blocking automated browsers (a captcha or bot check), "
            "so this is not something more tries will get past"
        )
    return said


#: What her browsers held as they closed, their drivers and everything under them: the MB summed, and how many. Her
#: own measure of what one more browser costs her.
_HELD_AS_THEY_CLOSED: dict[str, float] = {"mb": 0.0, "browsers": 0.0}


def _held_by(pid: int | None) -> float | None:
    """The memory a process and everything under it holds, in MB; None where it cannot be read."""
    if not pid:
        return None
    from core.runtime.resource_observation import get_resource_observer

    tree = get_resource_observer().process_tree(pid)
    if not tree.available:
        return None
    return sum(process.rss_bytes for process in tree.processes) / (1024 * 1024)


def room_in_her_memory() -> dict[str, Any]:
    """Whether her own memory has room for one more browser under the soft ceiling her watchdog keeps, by what her
    browsers have measured; room where either is not known, as the host's own admission answers unknown."""
    try:
        from core.container import ServiceContainer

        # Her watchdog as boot registers it (core/orchestrator/boot.py): the same reading and ceiling it acts on.
        watchdog = ServiceContainer.get("memory_watchdog", default=None)
        sample = watchdog.last_sample() if watchdog is not None else None
        soft = float(watchdog.thresholds.soft_mb) if watchdog is not None else 0.0
    except (ImportError, AttributeError, TypeError, ValueError):
        return {"room": True, "reason": "her memory is not measured"}
    measured = dict(_HELD_AS_THEY_CLOSED)
    if sample is None or not soft or not measured["browsers"]:
        return {"room": True, "reason": "her memory or a browser's size is not measured"}
    one_more = measured["mb"] / measured["browsers"]
    managed = float(sample.managed_rss_mb)
    if managed + one_more <= soft:
        return {"room": True, "reason": ""}
    return {"room": False, "reason": f"her memory {managed:.0f} MB and a browser's {one_more:.0f} MB would pass her "
                                     f"soft ceiling of {soft:.0f} MB"}


#: Part of every script of hers that reads a page's fields: which of them hold a secret. A secret somebody typed is never
#: read from the page: not from its field, from what the page's own code copies into the field's attributes, or after a
#: "show password" button has made it an ordinary field. Until 30 November 2026 the first 80 characters of every field
#: were read, a password's among them.
_HIDDEN_FIELDS = r"""
        const SECRETS = new Set(['current-password', 'new-password', 'one-time-code']);
        const hidden = window[Symbol.for('aura.secret_fields')] || new WeakSet();
        window[Symbol.for('aura.secret_fields')] = hidden;
        const isSecret = (el) => {
            const says = (el.getAttribute('autocomplete') || '').toLowerCase().split(/\s+/);
            if (el.type === 'password' || says.some((word) => SECRETS.has(word) || word.startsWith('cc-'))) hidden.add(el);
            return hidden.has(el);
        };
        for (const el of document.querySelectorAll('input')) isSecret(el);
"""
#: A page's HTML as it stands, with nothing a secret field holds.
_ITS_HTML = page_script(r"""
    () => {""" + _HIDDEN_FIELDS + r"""
        const whole = document.documentElement.cloneNode(true);
        const copies = whole.querySelectorAll('input');
        document.querySelectorAll('input').forEach((el, i) => {
            if (copies[i] && isSecret(el)) copies[i].removeAttribute('value');
        });
        return {html: '<!DOCTYPE html>' + whole.outerHTML};
    }
""")


class PhantomBrowser(_ArrivesWhereItWasSent, _ReadsItsFrames, _ActsOnThePage):
    """High-fidelity browser agent (Async Version).
    """

    def __init__(
        self,
        visible: bool = False,
        browser_type: str = "chromium",
        *,
        principal: str = "",
        graphics_backend: str = 'host',
    ):
        graphics_arguments(graphics_backend, sys.platform)
        if graphics_backend == 'software' and browser_type != 'chromium':
            raise ValueError('verified software graphics requires Chromium')
        self.graphics_backend = graphics_backend
        self.playwright = None
        self.browser = None
        self.context = None
        self.page: Page | None = None
        self.visible = visible
        self.browser_type = browser_type
        # Bind ownership once when a production service creates the browser.
        # Individual operations may still provide a narrower principal, while
        # anonymous ad-hoc browser objects remain refused by BrowserAuthority.
        self.principal = str(principal or "").strip()
        self.is_active = False
        self._homeostasis = None
        self._resource_lock = None
        # Whether background work was actually told to stand down, and the
        # last admission verdict. Both are reported, because "running" and
        # "running with coordination" are different states.
        self._resource_coordinated = False
        self._last_admission: dict[str, Any] = {}
        self._startup_error = ""
        self._startup_failure_count = 0
        self._last_launch_attempts: list[str] = []
        self._last_executable_attempts: list[str] = []
        self._launched_executable = ""
        self._graphics: dict[str, Any] | None = None
        self._stealth_applied = False
        self._stealth_error = _STEALTH_IMPORT_ERROR
        #: The fields of the page that held a secret when it was last looked at, by how they are found.
        self._secret_fields: frozenset[str] = frozenset()
        self._driver_pid: int | None = None
        self._driver_registered = False
        self._last_navigation: dict[str, Any] = {"ok": False, "reason": "never_navigated"}
        self._document: dict[str, Any] | None = None
        self._last_verdict: dict[str, Any] = {}
        self._last_interaction: dict[str, Any] = {}
        self._last_extraction: dict[str, Any] = {}
        self._presence_available = False
        # One owner for start / rotate / close. Without it two callers
        # could each launch a browser and one could close what the other
        # just created (CP126 ``d9990559``).
        self._lifecycle_lock = checked_async_lock("core.capabilities.phantom_browser")
        self._generation = 0
        #: Resources this close could not confirm. Reported rather than
        #: hidden behind an unconditional 'Browser closed'.
        self._close_failures: list[str] = []
        #: Which engine actually launched. The fallback path left
        #: browser_type reporting the requested engine.
        self._launched_engine: str = ""

        if not PLAYWRIGHT_AVAILABLE:
            return

    @property
    def last_verdict(self) -> dict[str, Any]:
        """How the last governed browser action was decided.

        A refused read returns an empty string, which is also what a blank
        page returns, so a caller reading only the content cannot tell a
        refusal from nothing being there. One task reported that its keywords
        were missing from a page it had never been allowed to read.
        """
        return dict(self._last_verdict)

    def _effective_principal(self, principal: str = "") -> str:
        return str(principal or "").strip() or str(
            getattr(self, "principal", "") or ""
        ).strip()

    async def ensure_ready(self) -> bool:
        """Start the browser if needed. One starter at a time.

        ``is_active`` was an unsynchronized flag read here and written in
        ``_start_browser``, so several callers could each launch Playwright
        and a browser concurrently while rotation and close mutated the
        same references — one operation closing what another had just
        created (CP126 ``d9990559``).
        """
        async with self._lifecycle_lock:
            if not self.is_active:
                await self._start_browser()
            return self.is_active

    #: Playwright's own bound on one launch attempt (its default), stated
    #: here so whatever waits on a start can be sized from it.
    LAUNCH_TIMEOUT_S = 30.0

    def startup_bound_s(self) -> float:
        """The longest a start can take with every inner bound honoured.

        The driver comes up, then each engine and each executable is tried in
        turn, every attempt under `LAUNCH_TIMEOUT_S`. A wait shorter than
        that sum cuts the start off before the attempts' own limits can.
        LIVE 27 Sep, on a host in Low Power Mode: a flat 30-second wait on the
        whole start ended a pursuit sized in hours before its first page, with
        not one launch attempt reported.
        """
        engines = 1 if str(self.browser_type or "") == "chromium" else 2
        try:
            executables = max(1, len(self._chromium_launch_candidates()))
        except (OSError, RuntimeError, AttributeError, TypeError, ValueError):
            executables = 1
        return self.LAUNCH_TIMEOUT_S * (1 + engines + executables)

    #: Below this the host cannot afford a browser's several hundred MB and
    #: handful of processes. Deliberately generous — refusing a user-visible
    #: browse is a real cost, so this protects the machine from a launch that
    #: would push it into swap rather than being frugal for its own sake.
    MIN_AVAILABLE_GB_FOR_BROWSER = 2.0

    def _browser_admission(self) -> dict[str, Any]:
        """Can this host afford to start a browser right now?

        Answers unknown-as-admit on purpose: if memory cannot be measured,
        refusing every browse would break the capability wholesale on any
        platform without the monitor. The check exists to catch a MEASURED
        shortage, which is the case that actually hurt.
        """
        try:
            from core.utils.memory_monitor import get_memory_pressure_snapshot

            snapshot = get_memory_pressure_snapshot()
            available_gb = float(snapshot.available_gb)
        except (ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "phantom_browser",
                exc,
                severity="info",
                action="admitted the browser because memory pressure could not be measured",
                enforce_failure_policy=False,
            )
            return {"can_admit": True, "reason": "pressure_unmeasured", "available_gb": None}
        if available_gb < self.MIN_AVAILABLE_GB_FOR_BROWSER:
            return {
                "can_admit": False,
                "reason": f"insufficient_memory:{available_gb:.1f}GB_available",
                "available_gb": available_gb,
            }
        return {"can_admit": True, "reason": "", "available_gb": available_gb}

    def get_status(self) -> dict[str, Any]:
        return {
            "active": self.is_active,
            "visible": self.visible,
            "browser_type": self.browser_type,
            "startup_failure_count": self._startup_failure_count,
            "startup_error": self._startup_error[:240],
            "last_launch_attempts": list(self._last_launch_attempts),
            "last_executable_attempts": list(self._last_executable_attempts),
            "stealth_available": bool(STEALTH_AVAILABLE),
            "stealth_applied": bool(self._stealth_applied),
            "stealth_error": self._stealth_error[:240],
            "driver_pid": self._driver_pid,
            "driver_registered": bool(self._driver_registered),
            # A browser running WITHOUT resource coordination is a different
            # state from one running with it; reporting only "active" made
            # them look identical.
            "resource_coordinated": bool(self._resource_coordinated),
            "last_admission": dict(self._last_admission),
            # Live state, not configuration. This reported the browser_type
            # the caller ASKED for even when the fallback launched something
            # else, and `active` alone could not tell a dead page from a
            # healthy one (CP126 ``97a07e2a``).
            "engine_launched": self._launched_engine or "none",
            "executable_launched": self._launched_executable or "none",
            "graphics": self._graphics,
            "graphics_backend_requested": self.graphics_backend,
            "browser_connected": bool(getattr(self.browser, "is_connected", lambda: False)())
            if self.browser is not None
            else False,
            "page_open": bool(self.page is not None and not getattr(self.page, "is_closed", lambda: True)()),
            "current_url": str(getattr(self.page, "url", "") or "") if self.page else "",
            "generation": self._generation,
            "close_failures": list(self._close_failures),
            "last_navigation": dict(self._last_navigation),
        }

    async def _start_browser(self) -> bool:
        """Start the Playwright browser asynchronously"""
        try:
            if self.is_active:
                return True

            if not PLAYWRIGHT_AVAILABLE:
                error = DependencyUnavailable("playwright is not installed")
                self._startup_failure_count += 1
                self._startup_error = str(error)
                _record_browser_degradation(
                    error,
                    stage="dependency_check",
                    action="kept phantom browser inactive because Playwright is unavailable",
                    severity="degraded",
                    extra={"browser_type": self.browser_type},
                )
                return False

            # CP126 (medium): "Resource-lock failure is explicitly fail-open.
            # Browser startup continues after homeostatic resource
            # coordination cannot be acquired. There is no admission
            # decision, resource budget, or later reconciliation, so memory-
            # or latency-sensitive runtime periods can still start a full
            # browser while status presents normal readiness."
            #
            # The missing piece was the admission decision, not the lock. A
            # browser is hundreds of megabytes and several processes, and it
            # was launched without anyone asking whether the machine could
            # afford one — on a host already holding a ~20GB resident model.
            # Her own memory as well as the host's: a browser starts where it fits under the soft ceiling her
            # watchdog keeps, and waits, within a launch's own bound, for one of hers to close where it does not. LIVE
            # 29 November 2026 at 08:12 four of her browsers started within twenty seconds while the host had 25 GB
            # free; her managed memory reached its soft ceiling, one did not close in time, and her runaway guard
            # refused all consequential work.
            room = room_in_her_memory()
            waited_until = monotonic_time() + self.LAUNCH_TIMEOUT_S
            while not room["room"] and monotonic_time() < waited_until:
                await asyncio.sleep(1.0)
                room = room_in_her_memory()
            if not room["room"]:
                # Expected backpressure, said and not recorded as a failure: a failure recorded here adds to the
                # pressure that locks her down.
                self._startup_error = f"no_room_in_her_memory:{room['reason']}"
                logger.info("a browser was not started: %s", room["reason"])
                return False
            admission = self._browser_admission()
            self._last_admission = admission
            if not admission["can_admit"]:
                self._startup_error = f"admission_refused:{admission['reason']}"
                _record_browser_degradation(
                    RuntimeError(f"browser admission refused: {admission['reason']}"),
                    stage="admission",
                    action="refused to start a browser while the host could not afford one",
                    severity="warning",
                    extra={"available_gb": admission.get("available_gb")},
                )
                return False

            # Signal resource lock — heavy background tasks will pause.
            try:
                from core.utils.resource_lock import get_resource_lock
                self._resource_lock = get_resource_lock()
                self._resource_lock.begin_browser_session()
                self._resource_coordinated = True
            except (ImportError, AttributeError, RuntimeError) as lock_exc:
                # Continuing is right — the lock is a courtesy signal to
                # background work, and refusing to browse because a
                # coordination helper is missing would be over-strict. What
                # was wrong is that status then claimed normal readiness, so
                # the uncoordinated state is now reported.
                _record_browser_degradation(
                    lock_exc,
                    stage="resource_lock",
                    action="continued browser startup without resource-lock coordination",
                    severity="warning",
                )
                self._resource_lock = None
                self._resource_coordinated = False

            self.playwright = await async_playwright().start()
            self._register_playwright_driver()

            # RESILIENCE: Build a fallback cascade of browser types.
            # If the configured browser (e.g. Firefox) isn't installed,
            # fall back to chromium which is the most reliably available.
            browser_attempts = [self.browser_type]
            if self.browser_type != "chromium":
                browser_attempts.append("chromium")

            launch_error = None
            self._last_launch_attempts = []
            self._last_executable_attempts = []
            self._launched_executable = ""
            for bt in browser_attempts:
                self._last_launch_attempts.append(bt)
                try:
                    if bt == "firefox":
                        self.browser = await self.playwright.firefox.launch(
                            headless=not self.visible, timeout=self.LAUNCH_TIMEOUT_S * 1000.0
                        )
                        self._launched_executable = str(
                            getattr(self.playwright.firefox, "executable_path", "")
                            or "playwright_firefox"
                        )
                    elif bt == "webkit":
                        self.browser = await self.playwright.webkit.launch(
                            headless=not self.visible, timeout=self.LAUNCH_TIMEOUT_S * 1000.0
                        )
                        self._launched_executable = str(
                            getattr(self.playwright.webkit, "executable_path", "")
                            or "playwright_webkit"
                        )
                    else:
                        (
                            self.browser,
                            self._launched_executable,
                        ) = await self._launch_chromium()
                    if bt != self.browser_type:
                        logger.info("✓ Fell back to %s after %s was unavailable.", bt, self.browser_type)
                    # What ACTUALLY launched. `browser_type` stayed at the
                    # requested engine, so a Chromium fallback was reported
                    # as the healthy requested browser (CP126 ``97a07e2a``).
                    self._launched_engine = bt
                    launch_error = None
                    break  # Launch succeeded
                except (
                    PlaywrightError,
                    PlaywrightTimeoutError,
                    RuntimeError,
                    AttributeError,
                    TypeError,
                    ValueError,
                ) as launch_exc:
                    self._startup_failure_count += 1
                    self._startup_error = f"{bt}: {launch_exc}"
                    _record_browser_degradation(
                        launch_exc,
                        stage="browser_launch",
                        action="trying next browser fallback after launch attempt failed",
                        severity="warning",
                        extra={
                            "attempted_browser": bt,
                            "configured_browser": self.browser_type,
                            "attempts": list(self._last_launch_attempts),
                        },
                    )
                    launch_error = launch_exc
                    logger.warning("Browser %s failed to launch: %s. Trying next fallback...", bt, launch_exc)

            if launch_error or self.browser is None:
                raise launch_error or RuntimeError("All browser types failed to launch.")

            user_agent = self._get_random_ua()

            try:
                self.context = await self.browser.new_context(**self._page_size(), user_agent=user_agent)
                from core.perception.the_drawing_as_objects import BOOTSTRAP
                from core.perception.what_the_page_plays import BOOTSTRAP as LISTEN

                await self.context.add_init_script(BOOTSTRAP)
                # What a page plays is heard from its first sound (core/perception/what_the_page_plays.py).
                await self.context.add_init_script(LISTEN)
                await self.context.add_init_script(PRESENCE)
                keep_downloads(self.context)  # core/capabilities/where_downloads_go.py
                await self._apply_stealth(self.context)
                self.page = await self.context.new_page()
                self._presence_available = True
            except (
                PlaywrightError,
                PlaywrightTimeoutError,
                RuntimeError,
                AttributeError,
                TypeError,
                ValueError,
            ):
                # The failure path released the resource lock and stopped
                # Playwright, and explicitly closed nothing — so a browser,
                # a context or a page created before the failure survived
                # while the object reported inactive (CP126 ``9fbf83b2``).
                await self._abandon_partial_startup()
                raise

            self._generation += 1
            self.is_active = True
            self._startup_error = ""
            logger.info("✓ Phantom Browser initialized (Visible: %s, UA: %s...)", self.visible, (user_agent or "its own")[:30])
            return True
        except asyncio.CancelledError:
            # A cancelled launch can own a driver and pages before it sets
            # is_active. Release them before the next startup takes over.
            try:
                await self._abandon_partial_startup()
            finally:
                driver, self.playwright = self.playwright, None
                try:
                    if driver is not None:
                        await self._close_resource("playwright", driver.stop, close_timeout=5.0)
                finally:
                    self._driver_pid = None
                    self._driver_registered = False
                    self.is_active = False
                    self._release_resource_lock()
            raise
        except (
            ImportError,
            PlaywrightError,
            PlaywrightTimeoutError,
            AttributeError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as e:
            self._startup_failure_count += 1
            self._startup_error = f"{type(e).__name__}: {e}"
            _record_browser_degradation(
                e,
                stage="startup",
                action="marked phantom browser inactive and released startup resources after startup failed",
                severity="degraded",
                extra={
                    "browser_type": self.browser_type,
                    "attempts": list(self._last_launch_attempts),
                },
            )
            logger.error("Failed to start browser: %s", e)
            self.is_active = False
            # Release resource lock on failure
            self._release_resource_lock()
            if self.playwright is not None:
                try:
                    await await_browser_call(self.playwright.stop(), timeout=5.0)
                except (RuntimeError, AttributeError, TypeError, ValueError, TimeoutError) as stop_exc:
                    _record_browser_degradation(
                        stop_exc,
                        stage="startup_cleanup",
                        action="left startup cleanup after Playwright stop failed",
                        severity="warning",
                    )
                finally:
                    self.playwright = None
            return False

    def _chromium_launch_candidates(self) -> list[tuple[str, str | None]]:
        """Return existing bundled/system Chromium executables in priority order."""

        chromium = getattr(self.playwright, "chromium", None)
        bundled = str(getattr(chromium, "executable_path", "") or "").strip()
        candidates: list[tuple[str, str | None]] = []
        if not bundled:
            # Test doubles and older Playwright versions may not expose a path;
            # retain Playwright's own resolver in that case.
            candidates.append(("playwright_default", None))
        elif Path(bundled).is_file():
            candidates.append(("playwright_bundled", None))

        seen = {bundled} if bundled else set()
        for raw_path in _SYSTEM_CHROMIUM_EXECUTABLES:
            path = str(Path(raw_path).expanduser())
            if (
                path in seen
                or not Path(path).is_file()
                or not os.access(path, os.X_OK)
            ):
                continue
            seen.add(path)
            candidates.append(("system_browser", path))
        return candidates

    async def _launch_chromium(self) -> tuple[Any, str]:
        """Launch the first usable Chromium without assuming a cache revision."""

        candidates = self._chromium_launch_candidates()
        if not candidates:
            bundled = str(
                getattr(
                    getattr(self.playwright, "chromium", None),
                    "executable_path",
                    "",
                )
                or ""
            ).strip()
            raise DependencyUnavailable(
                "no usable Chromium executable was found"
                + (f" (Playwright expected {bundled})" if bundled else "")
            )

        failures: list[str] = []
        graphics = _chromium_graphics_arguments(self.graphics_backend)
        launches = [(source, executable, graphics) for source, executable in candidates]
        if graphics and self.graphics_backend == 'host':
            launches += [(source, executable, []) for source, executable in candidates]
        for source, executable, renderer_args in launches:
            label = executable or source
            self._last_executable_attempts.append(label)
            kwargs: dict[str, Any] = {
                "headless": not self.visible,
                "args": (["--disable-blink-features=AutomationControlled"] if _hides_automation() else []) + _KEEPS_RUNNING
                + renderer_args + (["--window-size=1280,880"] if self.visible else []),
                "timeout": self.LAUNCH_TIMEOUT_S * 1000.0,
            }
            if executable:
                kwargs["executable_path"] = executable
            try:
                browser = await self.playwright.chromium.launch(**kwargs)
                self._graphics = await _browser_graphics(browser)
                if self.graphics_backend == 'software' and not software_graphics_verified(self._graphics):
                    await await_browser_call(browser.close(), timeout=5.)
                    raise RuntimeError('requested software renderer was not verified by the browser')
                self._executable = executable or str(getattr(getattr(self.playwright, "chromium", None), "executable_path", "") or "")
                return browser, label
            except (
                PlaywrightError,
                PlaywrightTimeoutError,
                RuntimeError,
                AttributeError,
                TypeError,
                ValueError,
            ) as exc:
                failures.append(f"{label}:{type(exc).__name__}:{exc}")
        raise RuntimeError("all Chromium executables failed: " + "; ".join(failures))

    def _get_random_ua(self) -> str | None:
        """A user agent drawn from a list, or the browser's own when it is browsing as what it is.

        Only a desktop one: her window is a desktop window (1280 wide), and a phone's user agent in it is served a
        phone's page laid out for a desktop's width (LIVE 20 October 2026, an iPhone's drawn for the watching
        rehearsal).
        """
        if not _hides_automation():
            return None
        return random.choice([agent for agent in USER_AGENTS if "Mobile" not in agent and "iPad" not in agent])

    async def _apply_stealth(self, context: Any) -> bool:
        """Apply the installed playwright-stealth API before creating pages.

        Off when AURA_BROWSER_STEALTH says so. What it does is hide that the
        browser is automated, and a site that refuses automated visitors has
        said what it wants: LIVE-like offline 2026-10-04, the museum of Flash
        games serves its pages to an automated browser and refuses it the game
        files, which the Internet Archive serves to anyone.
        """
        self._stealth_applied = False
        if not _hides_automation():
            self._stealth_error = "switched off (AURA_BROWSER_STEALTH)"
            return False
        if not STEALTH_AVAILABLE or _STEALTH is None:
            self._stealth_error = _STEALTH_IMPORT_ERROR or "dependency_unavailable"
            logger.warning(
                "playwright-stealth unavailable: %s",
                self._stealth_error,
            )
            return False
        try:
            await _STEALTH.apply_stealth_async(context)
        except (
            PlaywrightError,
            PlaywrightTimeoutError,
            RuntimeError,
            AttributeError,
            TypeError,
            ValueError,
        ) as exc:
            self._stealth_error = f"{type(exc).__name__}: {exc}"
            _record_browser_degradation(
                exc,
                stage="stealth_setup",
                action="continued with standard browser context after stealth setup failed",
                severity="warning",
                extra={"browser_type": self.browser_type},
            )
            logger.warning("Stealth application failed: %s", exc)
            return False
        self._stealth_applied = True
        self._stealth_error = ""
        return True

    def _register_playwright_driver(self) -> bool:
        """Bind Playwright's asyncio-owned driver to Aura's process owner."""
        self._driver_pid = None
        self._driver_registered = False
        self._last_navigation: dict[str, Any] = {"ok": False, "reason": "never_navigated"}
        self._document: dict[str, Any] | None = None
        self._last_verdict: dict[str, Any] = {}
        self._last_interaction: dict[str, Any] = {}
        self._last_extraction: dict[str, Any] = {}
        try:
            driver = self.playwright._impl_obj._connection._transport._proc
            pid = int(getattr(driver, "pid", 0) or 0)
            if pid <= 0:
                raise RuntimeError("playwright driver pid unavailable")
            get_runtime_hygiene().register_process_handle(
                driver,
                kind="subprocess",
                name="playwright.driver",
                source="core.capabilities.phantom_browser",
                command="playwright driver",
            )
        except (
            AttributeError,
            RuntimeError,
            TypeError,
            ValueError,
        ) as exc:
            _record_browser_degradation(
                exc,
                stage="driver_registration",
                action="kept browser active but exposed missing driver ownership evidence",
                severity="warning",
                extra={"browser_type": self.browser_type},
            )
            return False
        self._driver_pid = pid
        self._driver_registered = True
        return True

    async def rotate_user_agent(self):
        """Switch to a new context with a different user agent."""
        if not self.is_active:
            await self._start_browser()
            return

        logger.info("Rotating User Agent...")
        ua = self._get_random_ua()

        async with self._lifecycle_lock:
            old_context = self.context
            old_page = self.page
            new_context = None
            new_page = None
            try:
                # Build the whole replacement BEFORE publishing any of it.
                # The new context used to be assigned to self before the page
                # and stealth setup ran, so a failure left the object holding
                # a broken context while the old session stayed open with
                # nothing to close it (CP126 ``d1b5bf25``).
                new_context = await self.browser.new_context(**self._page_size(), user_agent=ua)
                await new_context.add_init_script(PRESENCE)
                keep_downloads(new_context)
                await self._apply_stealth(new_context)
                new_page = await new_context.new_page()
            except (RuntimeError, AttributeError, TypeError, ValueError, PlaywrightError) as exc:
                _record_browser_degradation(
                    exc,
                    stage="user_agent_rotation",
                    action="kept the existing session; the replacement context was discarded",
                    severity="warning",
                )
                if new_page is not None:
                    await self._close_resource("rotation page", new_page.close, close_timeout=3.0)
                if new_context is not None:
                    await self._close_resource(
                        "rotation context", new_context.close, close_timeout=5.0
                    )
                return

            self.context = new_context
            self.page = new_page
            self._generation += 1

        # Cookies, storage, permissions and downloads do NOT migrate. A
        # rotation is a new session, and callers that were mid-flow need to
        # know rather than discover it as a logged-out page.
        self._last_navigation = {
            "ok": False,
            "reason": "session_replaced_by_user_agent_rotation",
            "generation": self._generation,
        }
        if old_page:
            await self._close_resource("old page", old_page.close, close_timeout=3.0)
        if old_context:
            await self._close_resource("old context", old_context.close, close_timeout=5.0)
        logger.info("✓ User Agent rotated to: %s...", (ua or "its own")[:30])

    async def set_visibility(self, visible: bool):
        """Toggle visibility (requires restart)"""
        if self.visible != visible:
            logger.info("Switching visibility: %s -> %s", self.visible, visible)
            self.visible = visible
            await self.close()
            await self._start_browser()

    async def browse(self, url: str, *, principal: str = "") -> bool:
        """Navigate to a URL, after policy and with the arrival checked.

        Three findings meet here.

        ``8bf8d32e`` — this checked whether the string started with the
        letters "http" and otherwise prefixed "https". No parse, no scheme
        restriction, no credential rejection, no private-address
        exclusion, no rebinding defence, no port policy. Every one of
        those already existed in ``core/runtime/url_policy``; the browser
        never called it.

        ``a66d2e59`` — no principal, so anything that could reach this
        object could drive a real browser at a real site.

        ``16fd33d1`` — it returned True after ``domcontentloaded``
        regardless of HTTP status, final URL, redirect target, or bot
        block, and the ``is_blocked`` method next to it was never called.
        The arrival is checked now, and the redirect destination is
        revalidated because a 302 can land somewhere policy would have
        refused.
        """
        principal = self._effective_principal(principal)
        verdict = authorize_browser_action(
            BrowserAction.NAVIGATE, principal=principal, url=_normalize_url(url)
        )
        self._last_verdict = verdict.to_dict()
        if not verdict.allowed:
            # The newest request did not reach the network. Retire an older
            # HTTP failure before a caller decides whether another route helps.
            self._last_navigation = {"ok": False, "reason": f"policy_refused:{verdict.reason}",
                                     "requested_url": _normalize_url(url), "final_url": ""}
            logger.warning("Navigation refused: %s", verdict.reason)
            return False
        url = _normalize_url(url)

        if not self.is_active:
            await self._start_browser()
            if not self.is_active:
                logger.error("Browser failed to start.")
                return False

        logger.info("Navigating to: %s", url)
        await show_activity(self, "navigating")
        self._document = None
        # A navigation the browser answers with a download raises from goto. LIVE 15-16 November 2026 that was
        # every arXiv paper she opened as a PDF ("Page.goto: Download is starting"), five times; the file was
        # kept (where_downloads_go) and never read. The download is heard here, and a document is read as the page.
        downloads: list[Any] = []
        a_download = asyncio.Event()

        def heard(download: Any) -> None:
            # A function, not ``downloads.append``: Playwright sets an attribute on its handler, which a bound
            # builtin cannot take.
            downloads.append(download)
            a_download.set()

        page = self.page
        if callable(getattr(page, "on", None)):
            page.on("download", heard)
        started = time.monotonic()
        try:
            response = await await_browser_call(get_page_gateway().go_to(
                page, url, source="phantom_browser.browse", timeout=_NAVIGATION_MS, wait_until="domcontentloaded",
            ))
            await self._human_delay(1, 2)
        except (RuntimeError, AttributeError, TypeError, ValueError, PermissionError, PlaywrightError) as e:
            if not downloads and "Download is starting" in str(e):
                # Playwright's documented error for a navigation answered with a file. Its download event can come
                # after the error: on headless Chromium it came after it, by at most 0.2 ms, in 20 of 20 navigations
                # (16 November 2026). It is waited for as long as the navigation had left.
                left = max(0.0, _NAVIGATION_MS / 1000.0 - (time.monotonic() - started))
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(a_download.wait(), timeout=left)
            if downloads:
                arrived = await self._arrive_at_a_document(url, downloads[0], principal=principal)
                await show_activity(self, "navigating", stage="completed" if arrived else "failed")
                return arrived
            record_degradation('phantom_browser', e)
            logger.error("Navigation failed: %s", e)
            self._last_navigation = {"ok": False, "reason": f"navigation_error:{type(e).__name__}"}
            await show_activity(self, "navigating", stage="failed")
            return False
        finally:
            if callable(getattr(page, "remove_listener", None)):
                page.remove_listener("download", heard)

        arrival = await self._verify_arrival(url, response, principal=principal)
        self._last_navigation = arrival
        await show_activity(self, "navigating", stage="completed" if arrival["ok"] else "failed")
        if not arrival["ok"]:
            logger.warning("Navigation did not arrive: %s", arrival["reason"])
            # The archive's copy refused is the page itself to go to, as a page refused is its copy
            # (core/skills/sovereign_browser_going.py). LIVE 2026-10-06 a link followed from an archived
            # page to a game in the Internet Archive came wrapped in the archive's address, and the
            # archive does not serve copies of itself.
            original = re.match(r"^https?://web\.archive\.org/web/[0-9a-z_*]+/(https?://.+)$", url)
            if original:
                logger.info("The archive's copy was refused; going to the page itself: %s", original.group(1))
                return await self.browse(original.group(1), principal=principal)
        return bool(arrival["ok"])

    async def read_content(self, *, principal: str = "") -> str:
        """Extract page content by scoring likely article/content containers, or a document's text."""
        principal = self._effective_principal(principal)
        document = self._document_on_the_page()
        page = self.page
        allowed_url = document["url"] if document else str(getattr(page, "url", "") or "")
        verdict = authorize_browser_action(
            BrowserAction.READ,
            principal=principal,
            url=allowed_url,
        )
        self._last_verdict = verdict.to_dict()
        if not verdict.allowed:
            logger.warning("Page read refused: %s", verdict.reason)
            return ""
        if document:
            text = str(document["text"])
            self._last_extraction = {
                "schema": "aura.capabilities.phantom_browser.extraction.v1",
                "final_url": document["url"],
                "page_bound": True,
                "delivered_body_sha256": hashlib.sha256(text[:self.MAX_EXTRACT_CHARS].encode("utf-8", "replace")).hexdigest(),
                "title": str(document["title"])[:200],
                "retrieved_at": time.time(),
                "characters": len(text),
                "truncated": len(text) > self.MAX_EXTRACT_CHARS,
                "omitted_characters": max(0, len(text) - self.MAX_EXTRACT_CHARS),
                "selected_block": document["kind"],
                "content_sha256": hashlib.sha256(text.encode("utf-8", "replace")).hexdigest(),
                "trust": "untrusted_external_page",
                "extraction": "document_text",
            }
            return f"# {document['title']}\n\n{text[:self.MAX_EXTRACT_CHARS]}"
        try:
            if page is None:
                return ""

            await show_activity(self, "reading")
            observation = await get_page_gateway().read(page, page_script("""({authorizedUrl, maxChars}) => {
                if (location.href !== authorizedUrl) return null;
                function isVisible(el) {
                    const style = window.getComputedStyle(el);
                    const rect = el.getBoundingClientRect();
                    return style.display !== 'none' &&
                        style.visibility !== 'hidden' &&
                        style.opacity !== '0' &&
                        rect.width > 0 &&
                        rect.height > 0;
                }

                function collectCandidates() {
                    const selectors = [
                        'article',
                        'main',
                        '[role="main"]',
                        '[itemprop="articleBody"]',
                        '.article',
                        '.article-body',
                        '.entry-content',
                        '.post-content',
                        '.story-content',
                        '.story-body',
                        '.main-content',
                        '.content',
                        'section',
                        'body',
                    ];
                    const seen = new Set();
                    const blocks = [];
                    for (const selector of selectors) {
                        const nodes = Array.from(document.querySelectorAll(selector));
                        for (const el of nodes) {
                            if (!el || seen.has(el) || !isVisible(el)) continue;
                            const text = (el.innerText || '').replace(/\\u00a0/g, ' ').trim();
                            if (text.length < 80) continue;
                            seen.add(el);
                            const linkText = Array.from(el.querySelectorAll('a'))
                                .map(a => (a.innerText || '').trim())
                                .join(' ');
                            blocks.push({
                                tag: (el.tagName || '').toLowerCase(),
                                id: (el.id || ''),
                                class_name: (el.className || '').toString(),
                                text: text.slice(0, maxChars),
                                raw_characters: text.length,
                                paragraph_count: el.querySelectorAll('p, li, blockquote').length,
                                heading_count: el.querySelectorAll('h1, h2, h3, h4').length,
                                link_density: text.length ? (linkText.length / text.length) : 0,
                            });
                            if (blocks.length === 24) return blocks;
                        }
                    }
                    return blocks;
                }

                const wholeBody = document.body?.innerText || '';
                return {
                    url: location.href,
                    title: document.title || '',
                    canonical: Array.from(document.head?.querySelectorAll('link[rel~=canonical i][href]') || [])
                        .map(link => link.href),
                    blocks: collectCandidates(),
                    body: wholeBody.slice(0, maxChars),
                    body_characters: wholeBody.length
                };
            }"""), {"authorizedUrl": allowed_url, "maxChars": self.MAX_EXTRACT_CHARS})
            if (not isinstance(observation, dict) or observation.get("url") != allowed_url
                    or str(page.url) != allowed_url):
                self._last_extraction = {}
                return ""
            title = str(observation.get("title") or "")
            candidate_blocks = observation.get("blocks")

            best_text = ""
            best_score = float("-inf")
            selected_label = "none"
            raw_characters = 0
            for block in list(candidate_blocks or []):
                if not isinstance(block, dict):
                    continue
                score = _score_content_block(title, block)
                text = _clean_extracted_page_text(str(block.get("text") or ""))
                if text and score > best_score:
                    best_score = score
                    best_text = text
                    selected_label = str(block.get("selector") or block.get("tag") or "block")
                    raw_characters = int(block.get("raw_characters") or 0)

            if len(best_text) < 200:
                fallback_text = _clean_extracted_page_text(str(observation.get("body") or ""))
                if len(fallback_text) > len(best_text):
                    best_text = fallback_text
                    # The scored container lost to a raw body dump. That is a
                    # materially different extraction and the caller could
                    # not tell (CP126 ``808c3430``).
                    selected_label = "body_fallback"
                    raw_characters = int(observation.get("body_characters") or 0)

            body = best_text[:self.MAX_EXTRACT_CHARS]
            omitted = max(0, raw_characters - self.MAX_EXTRACT_CHARS)
            self._last_extraction = {
                "schema": "aura.capabilities.phantom_browser.extraction.v1",
                "final_url": allowed_url,
                "page_bound": True,
                "canonical_url": published_canonical_address(observation.get("canonical") or (), allowed_url),
                "delivered_body_sha256": hashlib.sha256(body.encode("utf-8", "replace")).hexdigest(),
                "title": title[:200],
                "retrieved_at": time.time(),
                "characters": len(best_text),
                "truncated": omitted > 0,
                "omitted_characters": omitted,
                "selected_block": selected_label,
                "content_sha256": hashlib.sha256(
                    best_text.encode("utf-8", "replace")
                ).hexdigest(),
                # The text is a third party's, read through a heuristic that
                # drops short and duplicate lines and picks one container.
                # It is never Aura's own finding.
                "trust": "untrusted_external_page",
                "extraction": "heuristic_scored_container",
            }
            await show_activity(self, "reading", stage="completed")
            return f"# {title}\n\n{body}"
        except (
            OSError,
            ConnectionError,
            TimeoutError,
            # Page closure, a failed evaluate, malformed block data and a
            # missing attribute all escaped into the caller instead of
            # producing the documented empty fallback (CP126 ``569ce6e5``).
            RuntimeError,
            AttributeError,
            TypeError,
            ValueError,
            KeyError,
            PlaywrightError,
        ) as e:
            record_degradation('phantom_browser', e)
            logger.error("Read content failed: %s", e)
            self._last_extraction = {
                "schema": "aura.capabilities.phantom_browser.extraction.v1",
                "final_url": str(getattr(self.page, "url", "") or ""),
                "error": type(e).__name__,
                "characters": 0,
                "trust": "untrusted_external_page",
            }
            return ""

    #: Bounds on what may cross the capability boundary in one call. Both
    #: were unbounded: a screenshot returned the whole page image
    #: base64-encoded, and get_links returned every link on it with no
    #: scheme filter (CP126 ``a02663f7``).
    MAX_EXTRACT_CHARS = 60_000
    MAX_LINKS = 500
    MAX_SCREENSHOT_BYTES = 4 * 1024 * 1024
    #: How many of a page's words travel with one observation. What a single
    #: decision shows of them is measured where the decision is drawn, and a
    #: cut here is carried with it as ``text_chars`` so it can be said.
    PAGE_TEXT_ROOM = 4000

    #: Interactive roles worth offering as choices. Everything else on a page
    #: is scenery: it cannot be clicked, typed into, or toggled, so listing it
    #: only spends tokens and invites a decision that cannot be executed.
    _OBSERVE_SCRIPT = page_script(r"""
    (maxElements) => {""" + _HIDDEN_FIELDS + r"""
        // A form control styled transparent is still the real control.
        //
        // MEASURED on a live questionnaire: every answer radio reported
        // opacity 0 with visibility 'visible', display 'block' and a real box
        // of 36-56px, carrying its meaning in aria-label ("I disagree",
        // "I moderately disagree"). Sites hide the native control and paint a
        // custom graphic over it constantly, so an opacity filter drops
        // exactly the elements a form-filling agent needs and nothing else.
        // Playwright clicks them happily; only the observer could not see them.
        //
        // So opacity is judged only for scenery. Anything intrinsically
        // interactive is kept on geometry alone.
        const FORM_ROLES = new Set(['radio', 'checkbox', 'switch', 'option']);
        const isFormControl = (el) => {
            const tag = el.tagName.toLowerCase();
            if (tag === 'input' || tag === 'select' || tag === 'textarea') return true;
            return FORM_ROLES.has((el.getAttribute('role') || '').toLowerCase());
        };
        const isVisible = (el) => {
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden') return false;
            if (parseFloat(style.opacity || '1') === 0 && !isFormControl(el)) return false;
            const rect = el.getBoundingClientRect();
            if (rect.width <= 1 || rect.height <= 1) return false;
            // How far down the document a control sits does not decide whether
            // it exists. This window — four viewport heights, nothing above the
            // fold — was written to bound a long page of scenery, and it bounded
            // the form instead: LIVE 2026-09-29, openpsychometrics.org OEJTS
            // page one holds sixty questions in three hundred radios, and the
            // observer returned thirty-two groups. Items 33 to 60 were below the
            // window and were never offered; as she answered and the page
            // scrolled, the ones she had passed fell off the top. What a watcher
            // saw was a questionnaire answered in scroll order with holes in it.
            //
            // So the window is for scenery, like the opacity test above it. A
            // control is carried wherever the document puts it, because that is
            // what it means for a page to be asking sixty questions, and what
            // any one decision is OFFERED is ranked and bounded downstream.
            if (isFormControl(el)) return true;
            // In both directions. Counted from the top of the screen only, a
            // control she had scrolled past was gone: LIVE 2026-10-03 04:31,
            // on her results she pressed one "more", scrolled, and said the
            // other three "aren't exposed as clickable controls on this page".
            const reach = window.innerHeight * 4;
            if (rect.bottom < -reach || rect.top > reach) return false;
            return true;
        };
        const accessibleName = (el) => {
            const byLabel = el.getAttribute('aria-label');
            if (byLabel && byLabel.trim()) return byLabel.trim();
            const labelledBy = el.getAttribute('aria-labelledby');
            if (labelledBy) {
                const parts = labelledBy.split(/\s+/)
                    .map((id) => document.getElementById(id))
                    .filter(Boolean)
                    .map((node) => (node.innerText || '').trim())
                    .filter(Boolean);
                if (parts.length) return parts.join(' ');
            }
            if (el.id) {
                const label = document.querySelector('label[for="' + CSS.escape(el.id) + '"]');
                if (label && (label.innerText || '').trim()) return label.innerText.trim();
            }
            const wrapping = el.closest('label');
            if (wrapping && (wrapping.innerText || '').trim()) return wrapping.innerText.trim();
            for (const attr of ['title', 'placeholder', 'alt', 'name', 'value']) {
                const v = attr === 'value' && isSecret(el) ? '' : el.getAttribute(attr);
                if (v && v.trim()) return v.trim();
            }
            const text = (el.innerText || el.textContent || '').trim();
            return text;
        };
        // A selector that still resolves after the page mutates. Ids first,
        // then a positional path — index-only references break the moment a
        // re-render reorders anything, which is the classic way these loops
        // click the wrong thing on step nine.
        //
        // An id names one element only where the page gives it to one. LIVE
        // 2026-10-20 13:27 every result on YouTube's search page had
        // id="thumbnail": all of them became the one control "#thumbnail",
        // which resolves to the first in the page, a hidden one, and the
        // click on the video she chose found nothing. The path climbs until
        // it names this element and no other.
        const ownId = (node) => node.id
            && document.querySelectorAll('#' + CSS.escape(node.id)).length === 1;
        const cssPath = (el) => {
            if (ownId(el)) return '#' + CSS.escape(el.id);
            const parts = [];
            let node = el;
            while (node && node.nodeType === 1 && parts.length < 16) {
                let part = node.tagName.toLowerCase();
                if (ownId(node)) { parts.unshift('#' + CSS.escape(node.id)); break; }
                const parent = node.parentElement;
                if (parent) {
                    const siblings = Array.from(parent.children).filter(
                        (c) => c.tagName === node.tagName);
                    if (siblings.length > 1) {
                        part += ':nth-of-type(' + (siblings.indexOf(node) + 1) + ')';
                    }
                }
                parts.unshift(part);
                node = node.parentElement;
                if (parts.length >= 6 && document.querySelector(parts.join(' > ')) === el) break;
            }
            return parts.join(' > ');
        };
        const selector = 'a[href], button, input, select, textarea, summary,'
            + ' [role="button"], [role="link"], [role="checkbox"], [role="radio"],'
            + ' [role="tab"], [role="menuitem"], [role="option"], [role="switch"],'
            + ' [contenteditable="true"], [onclick], [tabindex]:not([tabindex="-1"])';
        const seen = new Set();
        const out = [];
        const nodes = [];
        for (const el of document.querySelectorAll(selector)) {
            if (maxElements > 0 && out.length >= maxElements) break;
            if (!isVisible(el)) continue;
            if (el.disabled) continue;
            // A frame is a page inside the page, read under its own address,
            // not a control. Offered as one it was pressed as a whole, which
            // presses whatever it holds: LIVE 2026-10-03 20:04 a frame the
            // page titled "ad" was taken for the game's start, six times.
            if (el.tagName === 'IFRAME' || el.tagName === 'FRAME') continue;
            const path = cssPath(el);
            if (!path || seen.has(path)) continue;
            seen.add(path);
            const tag = el.tagName.toLowerCase();
            const role = el.getAttribute('role')
                || (tag === 'a' ? 'link' : (tag === 'input' ? (el.type || 'text') : tag));
            const entry = { role: role, name: accessibleName(el).slice(0, 140), selector: path };
            // Where a link leaves this site for: a link named after a game that
            // goes to another site's copy of it says nothing of that in its words.
            if (tag === 'a' && el.href) {
                try {
                    const there = new URL(el.href, location.href);
                    // Where it leads, so what she has already watched there can be told from what she has not.
                    if (/^https?:$/.test(there.protocol)) entry.href = there.href.slice(0, 300);
                    if (/^https?:$/.test(there.protocol) && there.hostname.replace(/^www\./, '') !== location.hostname.replace(/^www\./, '')) {
                        entry.goes_to = there.hostname.replace(/^www\./, '');
                    }
                } catch (e) { /* not an address */ }
            }
            if (typeof el.checked === 'boolean') entry.checked = el.checked;
            // Which question this option belongs to.
            //
            // A form's radios carry their grouping in `name`: one group is one
            // question, and its options are mutually exclusive. Without it a
            // caller sees forty-two identical-looking radios and cannot tell
            // that they are six questions of seven options — so answering one
            // per question is guesswork and answering one in total is the safe
            // read. The grouping is in the DOM; it just was not being carried.
            if (el.name) entry.group = String(el.name).slice(0, 60);
            if (isSecret(el)) {
                entry.secret = true;
                entry.filled = Boolean(el.value);
            } else if (el.value !== undefined && typeof el.value === 'string' && el.value) {
                entry.value = el.value.slice(0, 80);
            }
            const pressed = el.getAttribute('aria-checked') || el.getAttribute('aria-selected');
            if (pressed) entry.selected = pressed;
            out.push(entry);
            nodes.push(el);
        }
        // Where each control stands in a list of controls like it.
        //
        // A page of fifty-six game tiles is a list, and a request can name an
        // item by its place in it ("the fifth game", "number 21"). Counting
        // fifty-six links by reading them is where a language model goes wrong:
        // LIVE 2026-10-03 19:58 she counted 58 and picked the wrong game. The
        // count is a fact of the page. Controls of one tag and class, in
        // places of one tag and class two levels up, are one list; each
        // carries its place and the list's length, counted over the whole page
        // so that a capped list of controls does not shorten it.
        const likeness = (el) => {
            const parts = [];
            let node = el;
            for (let depth = 0; node && node.nodeType === 1 && depth < 3; depth++) {
                parts.push(node.tagName.toLowerCase() + '.' + Array.from(node.classList).sort().join('.'));
                node = node.parentElement;
            }
            return parts.join('<');
        };
        // Drawn anywhere on the page: the list's length does not stop at the
        // window the controls are carried from.
        const isDrawn = (el) => {
            const style = window.getComputedStyle(el);
            if (style.display === 'none' || style.visibility === 'hidden') return false;
            const rect = el.getBoundingClientRect();
            return rect.width > 1 && rect.height > 1;
        };
        const allAlike = new Map();
        for (const el of document.querySelectorAll(selector)) {
            if (!isDrawn(el) || el.disabled) continue;
            const key = likeness(el);
            allAlike.set(key, (allAlike.get(key) || []).concat([el]));
        }
        nodes.forEach((el, i) => {
            const kin = allAlike.get(likeness(el)) || [];
            if (kin.length >= 4) out[i].alike = [kin.indexOf(el) + 1, kin.length];
        });
        // What each question asks, laid out as the page lays it out.
        //
        // An option's own name often says nothing: a row "makes lists ( ) ( )
        // ( ) ( ) ( ) relies on memory" has five unlabelled radios whose
        // meaning is where they sit between two phrases, and a grid of
        // statements has its scale in a heading row above them. So each group
        // carries the words of the smallest part of the page that holds all of
        // its options, in order, with each option shown in its place by its
        // value, and the nearest row above it in its table that has words and
        // no controls.
        const byGroup = new Map();
        out.forEach((entry, i) => {
            if (!entry.group) return;
            if (!byGroup.has(entry.group)) byGroup.set(entry.group, []);
            byGroup.get(entry.group).push(i);
        });
        for (const [, indices] of byGroup) {
            const members = indices.map((i) => nodes[i]);
            if (members.length < 2) continue;
            let box = members[0].parentElement;
            while (box && !members.every((m) => box.contains(m))) box = box.parentElement;
            if (!box || box === document.body || box === document.documentElement) continue;
            const parts = [];
            const walk = (node) => {
                if (node.nodeType === 3) {
                    const words = node.textContent.replace(/\s+/g, ' ').trim();
                    if (words) parts.push(words);
                    return;
                }
                if (node.nodeType !== 1) return;
                if (members.includes(node)) {
                    parts.push('[' + (isSecret(node) ? '' : node.value || '') + ']');
                    return;
                }
                const tag = node.tagName;
                if (tag === 'INPUT' || tag === 'SCRIPT' || tag === 'STYLE' || tag === 'SELECT') return;
                const style = window.getComputedStyle(node);
                if (style.display === 'none' || style.visibility === 'hidden') return;
                for (const child of node.childNodes) walk(child);
            };
            walk(box);
            const asks = parts.join(' ').slice(0, 240);
            let heading = '';
            let headingRow = null;
            const row = box.tagName === 'TR' ? box : box.closest('tr');
            const table = row ? row.closest('table') : null;
            if (table) {
                const rows = Array.from(table.rows);
                for (let j = rows.indexOf(row) - 1; j >= 0; j--) {
                    if (rows[j].querySelector('input, select, textarea, button')) continue;
                    const words = (rows[j].innerText || '').replace(/\s+/g, ' ').trim();
                    if (words) { heading = words.slice(0, 160); headingRow = rows[j]; break; }
                }
            }
            // The words in each control's OWN column, which is what a person
            // reads off a grid.
            //
            // The heading above a grid of statements carries the scale —
            // "Disagree   Neutral   Agree" — and collapsing the row to one
            // string throws away which end is which. So a run of unlabelled
            // controls under it could only be read as a scale when the page
            // also put words on both SIDES of the run, and a Likert grid puts
            // them on top instead. LIVE 2026-09-29: openpsychometrics.org OEJTS
            // part two, twenty-eight statements on a five-point agree scale,
            // and her record could place none of them — every answer on that
            // half of the instrument came from naming controls instead.
            //
            // A cell's position in its row is the column. Nothing here knows
            // what a scale is; it carries the words that sit above each choice.
            if (headingRow && row && row.cells && headingRow.cells) {
                const cells = Array.from(row.cells);
                for (const i of indices) {
                    const cell = nodes[i].closest('td, th');
                    const at = cell ? cells.indexOf(cell) : -1;
                    if (at < 0 || at >= headingRow.cells.length) continue;
                    const words = (headingRow.cells[at].innerText || '')
                        .replace(/\s+/g, ' ').trim();
                    if (words) out[i].column = words.slice(0, 60);
                }
            }
            for (const i of indices) {
                if (asks) out[i].asks = asks;
                if (heading) out[i].heading = heading;
            }
        }
        // The prose half of the observation. Elements say what can be DONE;
        // this says what is being ASKED. A questionnaire is unanswerable from
        // a list of radio labels alone — "I agree" with what? — so both halves
        // travel together or the decision is uninformed.
        // What the page draws rather than writes, as one thing on the page.
        // A game or a whiteboard on a canvas holds no element to read, and the
        // canvas can sit in a component's shadow root (a Flash game drawn by
        // Ruffle). Its size is a fact; that it can be seen and not read is too.
        let drawn = null;
        let drawnSays = '';
        const walkDrawn = (root, host) => {
            for (const el of root.querySelectorAll('*')) {
                if (el.tagName === 'CANVAS') {
                    const r = el.getBoundingClientRect();
                    if (r.width > 1 && r.height > 1
                        && (!drawn || r.width * r.height > drawn.width * drawn.height)) {
                        drawn = { left: r.left, top: r.top, width: r.width, height: r.height };
                        // What the player around the drawing writes over it:
                        // an embedded player says so when its game failed to
                        // load, in its own shadow root where the page's words
                        // are never read from.
                        drawnSays = host && host.shadowRoot
                            ? Array.from(host.shadowRoot.querySelectorAll('*'))
                                .filter((n) => n.children.length === 0 && n.offsetParent !== null)
                                .map((n) => (n.textContent || '').trim())
                                .filter(Boolean).join(' ').replace(/\s+/g, ' ').slice(0, 240)
                            : '';
                    }
                }
                if (el.shadowRoot) walkDrawn(el.shadowRoot, host || el);
            }
        };
        walkDrawn(document, null);
        if (drawn) {
            out.push({
                role: 'drawing',
                // What choosing it does, as a button's label says what pressing
                // it does: LIVE 2026-10-03 20:04 she saw the drawing appear and
                // looked for a button to get into it.
                name: 'what the page draws, ' + Math.round(drawn.width) + ' by '
                    + Math.round(drawn.height) + ': it can be seen but not read;'
                    + ' choosing it plays it by sight, with keys and clicks inside it'
                    + (drawnSays ? '; its player writes over it: ' + drawnSays : ''),
                selector: '::drawing',
                drawing: drawn,
            });
        }
        // The page's own words: its main landmark, or else a form that holds
        // most of them (a questionnaire is its form), or else all of it. The
        // first form in the document used to win, and on a site with a search
        // box in its header that was every word she got: LIVE 2026-10-03, the
        // Cartoon Network games list read as no text at all, with fifty-six
        // games on it to count through.
        const bodyWords = ((document.body && document.body.innerText) || '').length;
        const formWithMost = [...document.querySelectorAll('form')]
            .map((form) => [form, (form.innerText || '').length])
            .sort((a, b) => b[1] - a[1])[0];
        const main = document.querySelector('main, [role="main"]')
            || (formWithMost && formWithMost[1] * 2 > bodyWords ? formWithMost[0] : null)
            || document.body;
        // What components draw in their own shadow roots is on the screen too,
        // and innerText never reaches it: LIVE-like offline 2026-10-04 a game
        // player's "failed to load" sat over the page, unread. Each one that
        // shows words is added after the page's own, saying where it came from.
        const inShadows = [];
        const shadowWords = (root, host) => {
            for (const el of root.querySelectorAll('*')) {
                if (el.shadowRoot) {
                    const said = Array.from(el.shadowRoot.querySelectorAll('*'))
                        .filter((n) => n.children.length === 0 && n.offsetParent !== null && !['STYLE', 'SCRIPT'].includes(n.tagName))
                        .map((n) => (n.textContent || '').trim()).filter(Boolean)
                        .join(' ').replace(/\s+/g, ' ').slice(0, 400);
                    if (said) inShadows.push('[' + el.tagName.toLowerCase() + ' shows: ' + said + ']');
                    shadowWords(el.shadowRoot, el);
                }
            }
        };
        if (main) shadowWords(main, null);
        const text = (((main && main.innerText) || '') + (inShadows.length ? '\n\n' + inShadows.join('\n') : ''))
            .replace(/\n{3,}/g, '\n\n').trim();
        // Where in those words she is looking, and where each frame sits among
        // them, as offsets into `text`. Each text node is found in `text` after
        // the one before it; one that cannot be (restyled, preformatted) is
        // passed over rather than guessed at. Text held fixed on the screen, a
        // header or a cookie bar, is on screen at every scroll and says nothing
        // about where she is.
        let seenAt = 0;
        const framesAt = [];
        const frameCount = main ? main.querySelectorAll('iframe').length : 0;
        if (main && (window.scrollY > 0 || frameCount)) {
            const heldOnScreen = (el) => {
                for (let at = el; at && at !== main.parentElement; at = at.parentElement) {
                    const how = window.getComputedStyle(at).position;
                    if (how === 'fixed' || how === 'sticky') return true;
                }
                return false;
            };
            const walker = document.createTreeWalker(
                main, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT
            );
            const span = document.createRange();
            let cursor = 0;
            let looking = window.scrollY > 0 ? -1 : 0;
            for (let node = walker.nextNode(); node; node = walker.nextNode()) {
                if (node.nodeType === Node.ELEMENT_NODE) {
                    if (node.tagName === 'IFRAME') {
                        const r = node.getBoundingClientRect();
                        framesAt.push({ at: cursor, left: r.left, top: r.top });
                    }
                    continue;
                }
                if (looking >= 0 && framesAt.length === frameCount) break;
                const words = (node.nodeValue || '').replace(/\s+/g, ' ').trim();
                if (!words) continue;
                span.selectNodeContents(node);
                const r = span.getBoundingClientRect();
                if (!r.width && !r.height) continue;
                const found = text.indexOf(words, cursor);
                if (found < 0) continue;
                cursor = found + words.length;
                if (looking < 0 && r.top >= 0 && !heldOnScreen(node.parentElement)) {
                    looking = found;
                }
            }
            seenAt = Math.max(looking, 0);
        }
        return {
            url: location.href,
            title: document.title || '',
            text: text,
            seen_at: seenAt,
            frames_at: framesAt,
            scroll_y: Math.round(window.scrollY),
            scroll_height: Math.round(document.body ? document.body.scrollHeight : 0),
            viewport_height: Math.round(window.innerHeight),
            elements: out,
        };
    }
    """)

    async def observe(
        self, *, principal: str = "", max_elements: int | None = None, as_html: bool = False
    ) -> dict[str, Any]:
        """What is on this page and what can be done to it, as structured text; ``as_html``, its HTML instead, under
        ``html``. Neither holds what is in a secret field.

        The missing half of this browser. It could already ``click(selector)``
        and ``read_content()``, but nothing could enumerate what was CLICKABLE,
        so every interaction had to be scripted from selectors known in
        advance. That makes an open loop: fine for a known page, useless for a
        flow whose next screen depends on the last answer.

        This is the perception primitive a closed loop needs, and it is the one
        the 2026 web-agent literature converges on — a pruned, indexed list of
        interactive elements as structured text rather than pixels, which is
        both cheaper and more reliable than screenshot reasoning.

        Every element carries a CSS path rather than only an index. Indices are
        positions in a list that a re-render reorders; a path still resolves,
        which is the difference between clicking "Agree" on step nine and
        clicking whatever moved into slot four.
        """

        principal = self._effective_principal(principal)
        verdict = authorize_browser_action(
            BrowserAction.READ,
            principal=principal,
            url=str(getattr(self.page, "url", "") or ""),
        )
        self._last_verdict = verdict.to_dict()
        if not verdict.allowed:
            logger.warning("Page observation refused: %s", verdict.reason)
            return {}
        if not self.page:
            return {}
        await show_activity(self, "reading")
        # Every control the page has, unless the caller names a number. A flat
        # 120 cut a questionnaire off at its 24th question: LIVE-rehearsed on
        # 27 Sep, OEJTS page one has 32 questions of five choices and a Next
        # button, 161 controls, and the last eight questions and the button
        # were never seen. What a decision is offered is ranked and bounded
        # downstream; what the page holds is not a choice to make here.
        script, given = (_ITS_HTML, 0) if as_html else (self._OBSERVE_SCRIPT, int(max_elements) if max_elements else 0)
        try:
            observation = await get_page_gateway().read(self.page, script, given)
        except (
            OSError,
            ConnectionError,
            TimeoutError,
            RuntimeError,
            AttributeError,
            TypeError,
            ValueError,
            KeyError,
            PlaywrightError,
        ) as exc:
            record_degradation("phantom_browser", exc)
            logger.warning("Page observation failed: %s", exc)
            return {}
        if not isinstance(observation, dict):
            return {}
        if as_html:
            return {"html": str(observation.get("html") or "")}
        elements = observation.get("elements")
        observation["elements"] = list(elements) if isinstance(elements, list) else []
        self._secret_fields = frozenset(str(one["selector"]) for one in observation["elements"] if isinstance(one, dict) and one.get("secret"))
        frames = await self._what_its_frames_say(principal) if observation.get("frames_at") else []
        observation.update(_the_words_to_carry(observation, frames, self.PAGE_TEXT_ROOM))
        observation.pop("frames_at", None)
        observation.pop("seen_at", None)
        await show_activity(self, "reading", stage="completed")
        return observation

    async def get_links(self, *, principal: str = "") -> list[dict[str, str]]:
        """Links on this page, bounded and scheme-filtered."""
        principal = self._effective_principal(principal)
        verdict = authorize_browser_action(
            BrowserAction.READ,
            principal=principal,
            url=str(getattr(self.page, "url", "") or ""),
        )
        self._last_verdict = verdict.to_dict()
        if not verdict.allowed:
            return []
        try:
            if not self.page:
                return []
            links = await get_page_gateway().read(self.page, page_script("""() => {
                return Array.from(document.querySelectorAll('a')).map(a => ({
                    text: a.innerText.trim(),
                    url: a.href
                })).filter(l => l.text && l.url)
            }"""))
            # javascript:, data: and file: links are not destinations, and
            # handing them out invites a caller to follow one.
            safe = [
                link for link in links
                if str(link.get("url", "")).lower().startswith(("http://", "https://"))
            ]
            return safe[: self.MAX_LINKS]
        except (RuntimeError, AttributeError, TypeError, ValueError, PlaywrightError) as e:
            record_degradation('phantom_browser', e)
            logger.error("Get links failed: %s", e)
            return []

    async def screenshot(self, *, principal: str = "") -> str | None:
        """A screenshot of the visible viewport, size-capped, with a receipt.

        This encoded the ENTIRE page image with no size cap, no origin
        binding, no retention policy and no access record, so a long page
        of someone's private account could cross the capability boundary
        as one base64 string (CP126 ``a02663f7``).
        """
        principal = self._effective_principal(principal)
        verdict = authorize_browser_action(
            BrowserAction.SCREENSHOT,
            principal=principal,
            url=str(getattr(self.page, "url", "") or ""),
        )
        self._last_verdict = verdict.to_dict()
        if not verdict.allowed:
            logger.warning("Screenshot refused: %s", verdict.reason)
            return None
        try:
            if not self.page:
                return None
            import base64

            # Viewport, not full_page: the whole scrollable document is far
            # more of the person's session than a caller asking for "a
            # screenshot" is asking for.
            async with without_presence(self.page):
                bytes_data = await self.page.screenshot(full_page=False)
            if len(bytes_data) > self.MAX_SCREENSHOT_BYTES:
                record_degradation(
                    "phantom_browser",
                    ValueError(f"screenshot of {len(bytes_data)} bytes exceeds the cap"),
                    severity="info",
                    action="refused to export an oversized page image",
                )
                return None
            self._last_extraction = {
                "schema": "aura.capabilities.phantom_browser.screenshot.v1",
                "final_url": str(getattr(self.page, "url", "") or ""),
                "bytes": len(bytes_data),
                "principal": verdict.principal,
                "retrieved_at": time.time(),
                "trust": "untrusted_external_page",
            }
            return base64.b64encode(bytes_data).decode('utf-8')
        except (ImportError, AttributeError, RuntimeError, ValueError, PlaywrightError) as e:
            record_degradation('phantom_browser', e)
            logger.error("Screenshot failed: %s", e)
            return None

    async def _abandon_partial_startup(self) -> None:
        """Close everything a failed startup managed to create."""
        for label, resource in (("page", self.page), ("context", self.context), ("browser", self.browser)):
            if resource is None:
                continue
            await self._close_resource(label, resource.close, close_timeout=5.0)
        self.page = None
        self.context = None
        self.browser = None
        self._launched_engine = ""

    async def _close_resource(self, label: str, close_factory, *, close_timeout: float) -> bool:
        """Close one resource. Returns whether it actually closed.

        This swallowed CancelledError along with everything else, so a
        shutdown could not be interrupted and a resource that failed to
        close was indistinguishable from one that did (CP126
        ``5d5a051a``).
        """
        try:
            await await_browser_call(close_factory(), timeout=close_timeout)
            return True
        except asyncio.CancelledError:
            # Cancellation is the caller's decision, not a cleanup failure.
            # Absorbing it here made shutdown uninterruptible.
            self._close_failures.append(f"{label}:cancelled")
            raise
        except (RuntimeError, TimeoutError, AttributeError, PlaywrightError) as exc:
            self._close_failures.append(f"{label}:{type(exc).__name__}")
            record_degradation("phantom_browser", exc)
            logger.debug("Phantom browser %s close failed: %s", label, exc)

    def receipts(self) -> dict[str, Any]:
        """Everything the last operations recorded, in one place.

        Five one-line accessors were five methods on a class the size
        ratchet already refused, and a caller had to know which one to ask.
        """
        return {
            "generation": self._generation,
            "principal": str(getattr(self, "principal", "") or ""),
            "navigation": dict(self._last_navigation),
            "authorization": dict(self._last_verdict),
            "interaction": dict(self._last_interaction),
            "extraction": dict(self._last_extraction),
        }

    def _page_size(self) -> dict[str, Any]:
        """The page's size: a fixed one headless; in a window, the window's own.

        A viewport set apart from the window it is shown in is scaled into it
        on every frame: LIVE 2026-10-04 a game played in her window ran at
        sixteen pictures a second, drawn at half size in its corner, where the
        same game headless gave forty.
        """
        return {"no_viewport": True} if self.visible else {"viewport": {"width": 1280, "height": 800}}

    async def come_forward(self) -> bool:
        """Put her browser's window in front of the person, where what she does in it can be watched.

        A window behind others is one the system lets sleep: LIVE 2026-10-04
        a game she had mended and opened to play stood still at 0-0 for a
        minute in a window behind the one the person was in, and every
        stretch of play ended "nothing on the screen has moved". The app is
        asked to come forward the way a click on it would; no setting is
        changed.
        """
        executable = str(getattr(self, "_executable", "") or "")
        if not self.visible or sys.platform != "darwin" or ".app/" not in executable:
            return False
        app = executable[: executable.index(".app/") + len(".app")]
        try:
            opened = await asyncio.create_subprocess_exec("/usr/bin/open", "-a", app)
            await asyncio.wait_for(opened.wait(), timeout=5.0)
        except (OSError, TimeoutError) as why:
            logger.info("her browser could not be brought forward: %s", why)
            return False
        return opened.returncode == 0

    async def close(self):
        self._close_failures = []
        """Close browser resources with per-step timeouts to prevent hangs."""
        await show_activity(self, "closed", stage="completed")
        self._presence_available = False
        # What it held at its largest, as it closes: her measure of what one more browser costs.
        held = await asyncio.to_thread(_held_by, self._driver_pid)
        if held:
            _HELD_AS_THEY_CLOSED["mb"] += held
            _HELD_AS_THEY_CLOSED["browsers"] += 1
        if self.page:
            await self._close_resource("page", self.page.close, close_timeout=3.0)
        if self.context:
            await self._close_resource("context", self.context.close, close_timeout=5.0)
        if self.browser:
            await self._close_resource("browser", self.browser.close, close_timeout=5.0)
        if self.playwright:
            await self._close_resource("playwright", self.playwright.stop, close_timeout=5.0)
        self.page = None
        self.context = None
        self.browser = None
        self.playwright = None
        self._driver_pid = None
        self._driver_registered = False
        self._last_navigation: dict[str, Any] = {"ok": False, "reason": "never_navigated"}
        self._document: dict[str, Any] | None = None
        self._last_verdict: dict[str, Any] = {}
        self._last_interaction: dict[str, Any] = {}
        self._last_extraction: dict[str, Any] = {}
        self.is_active = False
        self._generation += 1
        self._release_resource_lock()
        if self._close_failures:
            # "Browser closed" was logged unconditionally, so a live child
            # process could become untracked while the log said otherwise.
            _record_browser_degradation(
                RuntimeError(f"resources that did not close: {self._close_failures[:6]}"),
                stage="close",
                action="dropped the references anyway; a child resource may still be running",
                severity="warning",
            )
            logger.warning(
                "Browser closed with %d resource(s) unconfirmed: %s",
                len(self._close_failures),
                self._close_failures[:6],
            )
        else:
            logger.info("Browser closed")

    def _release_resource_lock(self):
        """Release the resource lock so background tasks can resume."""
        lock = getattr(self, '_resource_lock', None)
        if lock:
            lock.end_browser_session()
            self._resource_lock = None
        self._resource_coordinated = False


# Integration Helper
async def integrate_phantom_browser(orchestrator) -> bool:
    """Attach the browser to the orchestrator. Returns whether it is usable.

    ``ensure_ready``'s boolean was ignored, the object was attached
    regardless, and "Phantom Browser integrated" was logged
    unconditionally — so downstream code received a failed capability
    presented as an available one (CP126 ``5c9be33c``).

    The object is still attached on failure, because it can recover and a
    caller can ask ``get_status()``. What changed is that the log and the
    return value say which of the two happened.
    """
    pb = PhantomBrowser(visible=False)
    ready = await pb.ensure_ready()
    orchestrator.phantom_browser = pb
    if ready:
        logger.info("Phantom Browser integrated")
        return True
    status = pb.get_status()
    _record_browser_degradation(
        RuntimeError(f"browser attached but not ready: {status.get('startup_error', '')[:160]}"),
        stage="integration",
        action="attached the browser so it can retry; callers must check get_status()",
        severity="warning",
    )
    logger.warning(
        "Phantom Browser attached but NOT ready (%s); callers must check get_status().",
        status.get("startup_error", "")[:160] or "unknown",
    )
    return False


def _the_words_to_carry(
    observation: dict[str, Any], frames: list[dict[str, Any]], room: int
) -> dict[str, Any]:
    """The page's words with each frame's put where it sits, from where she looks.

    Every observation carried the first `room` characters of the page, so on a
    page longer than that no scroll changed what she read: the rest was below
    her in the window and absent from the words. What is carried now starts at
    the first words on her screen, or at a frame she has in view, and how much
    lies on either side travels with it to be said.
    """
    text = str(observation.get("text") or "")
    seen = max(0, min(int(observation.get("seen_at") or 0), len(text)))
    viewport = float(observation.get("viewport_height") or 0)
    placed = list(observation.get("frames_at") or [])
    inserts: list[tuple[int, str, bool]] = []
    for frame in frames:
        here = next(
            (
                spot for spot in placed
                if round(spot.get("left", -1)) == round(frame["x"])
                and round(spot.get("top", -1)) == round(frame["y"])
            ),
            None,
        )
        if here is not None:
            placed.remove(here)
        at = int(here["at"]) if here is not None else len(text)
        in_view = frame["y"] < viewport and frame["y"] + frame["height"] > 0
        block = f"(Shown in a frame on this page, from {frame['where']}:)\n{frame['said']}"
        inserts.append((max(0, min(at, len(text))), block, in_view))
    whole, start, prev = "", None, 0
    for at, block, in_view in sorted(inserts, key=lambda insert: insert[0]):
        if start is None and prev <= seen < at:
            start = len(whole) + (seen - prev)
        whole += text[prev:at]
        if in_view and start is None:
            start = len(whole)
        whole += ("\n\n" if whole else "") + block + "\n\n"
        prev = at
    if start is None:
        start = len(whole) + max(0, seen - prev)
    whole = (whole + text[prev:]).strip()
    start = max(0, min(start, len(whole) - room))
    return {"text": whole[start:start + room], "text_chars": len(whole), "text_from": start}
