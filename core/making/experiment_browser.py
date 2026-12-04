"""Browser trials for unpublished software, with only the trial document served."""
from __future__ import annotations

import asyncio
from contextlib import suppress
from pathlib import Path
from typing import Any
from uuid import uuid4

from core.runtime.page_gateway import get_page_gateway

OFFLINE_CSP = (
    "default-src 'none'; script-src 'unsafe-inline' 'unsafe-eval'; style-src 'unsafe-inline'; "
    "img-src data: blob:; media-src data: blob:; font-src data:; base-uri 'none'; form-action 'none'"
)


class ExperimentBrowser:
    def __init__(self, browser: Any, root: Path) -> None:
        self.browser, self.root = browser, root

    async def new_context(self, **options: Any) -> Any:
        options.update(service_workers="block", accept_downloads=False)
        context = await self.browser.new_context(**options)
        await context.route("**/*", lambda route: route.abort())
        await context.route_web_socket("**/*", lambda socket: socket.close())
        return context

    async def new_page(self, **options: Any) -> Any:
        context = await self.new_context(**options)
        page = await context.new_page()
        async def close_context(_page: Any) -> None:
            from playwright.async_api import Error

            with suppress(Error):
                await context.close()

        page.once("close", close_context)
        return page


async def open_trial(browser: Any, page: Any, where: Path, *, source: str, timeout_ms: int) -> Any:
    gateway = get_page_gateway()
    absolute, resolved = await asyncio.to_thread(lambda: (where.absolute(), where.resolve()))
    if not isinstance(browser, ExperimentBrowser):
        return await gateway.go_to(page, resolved.as_uri(), source=source, wait_until="load", timeout=timeout_ms)
    if resolved != absolute or not resolved.is_relative_to(browser.root):
        raise OSError("Trial document is outside the experiment workspace")
    address = f"https://work-experiment.invalid/{uuid4().hex}"
    served = False

    async def serve(route: Any) -> None:
        nonlocal served
        if served or route.request.frame != page.main_frame or not route.request.is_navigation_request():
            await route.abort()
            return
        served = True
        await route.fulfill(path=where, headers={"Content-Type": "text/html; charset=utf-8",
                                                 "Content-Security-Policy": OFFLINE_CSP})

    await page.route(address, serve)
    return await gateway.go_to(page, address, source=source, wait_until="load", timeout=timeout_ms)
