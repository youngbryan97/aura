"""Browser trials for unpublished software, with only the trial document served."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import uuid4

from core.runtime.errors import record_degradation
from core.runtime.page_gateway import await_browser_call, get_page_gateway

OFFLINE_CSP = (
    "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; "
    "img-src data: blob:; media-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'"
)

TRIAL_BROWSER_IO_S = 30.0
TRIAL_BROWSER_CLOSE_S = 5.0


async def close_trial_resource(close: Callable[[], Awaitable[Any]], resource: str) -> None:
    """Release an owned trial resource without replacing its result or error."""
    from playwright.async_api import Error as PlaywrightError

    try:
        await await_browser_call(close(), timeout=TRIAL_BROWSER_CLOSE_S)
    except TimeoutError as exc:
        record_degradation("making", exc, action=f"timed out while closing the {resource}",
                           enforce_failure_policy=False)
    except (PlaywrightError, AttributeError) as exc:
        record_degradation("making", exc, action=f"could not close the {resource}",
                           enforce_failure_policy=False)


@asynccontextmanager
async def trial_context(browser: Any, **options: Any) -> AsyncIterator[Any]:
    context = await await_browser_call(browser.new_context(**options), timeout=TRIAL_BROWSER_IO_S)
    try:
        yield context
    finally:
        await close_trial_resource(context.close, "trial context")


class ExperimentBrowser:
    def __init__(self, browser: Any, root: Path | None) -> None:
        self.browser, self.root = browser, root

    async def new_context(self, **options: Any) -> Any:
        options.update(service_workers="block", accept_downloads=False)
        context = await self.browser.new_context(**options)
        try:
            await context.route("**/*", lambda route: route.abort())
            await context.route_web_socket("**/*", lambda socket: socket.close())
        except BaseException:
            await close_trial_resource(context.close, "trial context")
            raise
        return context

    async def new_page(self, **options: Any) -> Any:
        context = await self.new_context(**options)
        try:
            page = await context.new_page()

            async def close_context(_page: Any) -> None:
                await close_trial_resource(context.close, "trial context")

            page.once("close", close_context)
        except BaseException:
            await close_trial_resource(context.close, "trial context")
            raise
        return page


async def open_trial(browser: Any, page: Any, where: Path, *, source: str, timeout_ms: int) -> Any:
    gateway = get_page_gateway()
    absolute, resolved = await asyncio.to_thread(lambda: (where.absolute(), where.resolve()))
    if not isinstance(browser, ExperimentBrowser):
        return await await_browser_call(
            gateway.go_to(page, resolved.as_uri(), source=source, wait_until="load", timeout=timeout_ms),
            timeout=timeout_ms / 1_000,
        )
    if browser.root is None or resolved != absolute or not resolved.is_relative_to(browser.root):
        raise OSError("Trial document is outside the experiment workspace")
    return await _serve_trial(page, {"path": where}, source=source, timeout_ms=timeout_ms)


@asynccontextmanager
async def open_experiment_browser(root: Path | None = None) -> AsyncIterator[ExperimentBrowser]:
    """Start one sandboxed offline browser for an admitted experiment."""
    from playwright.async_api import async_playwright

    driver = async_playwright()
    try:
        started = await await_browser_call(driver.start(), timeout=TRIAL_BROWSER_IO_S)
    except (TimeoutError, asyncio.CancelledError):
        await close_trial_resource(lambda: driver.__aexit__(None, None, None), "browser driver")
        raise
    try:
        browser = await await_browser_call(
            started.chromium.launch(
                headless=True, chromium_sandbox=True,
                args=["--force-webrtc-ip-handling-policy=disable_non_proxied_udp",
                      "--host-resolver-rules=MAP * ~NOTFOUND"],
            ),
            timeout=TRIAL_BROWSER_IO_S,
        )
        try:
            yield ExperimentBrowser(browser, root)
        finally:
            await close_trial_resource(browser.close, "trial browser")
    finally:
        await close_trial_resource(started.stop, "browser driver")


async def open_trial_document(browser: ExperimentBrowser, page: Any, document: str, *, source: str) -> Any:
    """Serve a supplied document as bytes in an owned, offline trial context."""
    if not isinstance(browser, ExperimentBrowser):
        raise ValueError("A supplied document needs an isolated experiment browser.")
    return await _serve_trial(page, {"body": document}, source=source, timeout_ms=4000)


async def _serve_trial(page: Any, material: dict[str, Any], *, source: str, timeout_ms: int) -> Any:
    gateway = get_page_gateway()
    address = f"https://work-experiment.invalid/{uuid4().hex}"
    served = False

    async def serve(route: Any) -> None:
        nonlocal served
        if served or route.request.frame != page.main_frame or not route.request.is_navigation_request():
            await route.abort()
            return
        served = True
        await route.fulfill(**material, headers={"Content-Type": "text/html; charset=utf-8",
                                                 "Content-Security-Policy": OFFLINE_CSP})

    await await_browser_call(page.route(address, serve), timeout=TRIAL_BROWSER_IO_S)
    return await await_browser_call(
        gateway.go_to(page, address, source=source, wait_until="load", timeout=timeout_ms),
        timeout=timeout_ms / 1_000,
    )
