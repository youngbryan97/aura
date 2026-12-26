"""Use the companion page with local stand-ins for the desktop HTTP routes."""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

import pytest

STATIC = Path(__file__).resolve().parents[1] / "interface" / "static"
PENDING = "aura-companion-pending-v1"


@pytest.mark.asyncio
@pytest.mark.parametrize("engine", ["webkit", "chromium"])
async def test_only_an_explicit_answer_follows_a_question_through_recovery(engine):
    playwright = pytest.importorskip("playwright.async_api")
    recent = [
        {"id": "a" * 32, "unanswered": True, "notice": "Which batch?", "binding_reply_to": "prior:batch",
         "status": "complete"},
        {"unanswered": True, "notice": "Missing key.", "binding_reply_to": "bad key"},
        {"aura": "Which batch?", "binding_reply_to": "aura-wording"},
    ]
    posted = []
    missing = []
    recovered = {}
    question = {"response": "", "said_by": "runtime", "awaiting_input": True,
                "binding_continuation": {"missing": ["weights"]}, "notice": "Which weights?"}

    async def route_request(route):
        request = route.request
        path = urlsplit(request.url).path
        if path.startswith("/static/"):
            return await route.fulfill(path=STATIC / Path(path).name)
        if path == "/api/ui/bootstrap":
            return await route.fulfill(json={"conversation": {"recent": recent, "history_status": "ready"}})
        if path == "/api/chat":
            key = request.headers["x-idempotency-key"]
            item = request.post_data_json
            posted.append((key, item))
            if item["message"] == "partial":
                return await route.fulfill(json={**question, "idempotency_key": key})
            if item["message"] == "other":
                return await route.fulfill(json={**question, "idempotency_key": "foreign"})
            if item["message"] == "closed":
                return await route.fulfill(json={**question, "idempotency_key": key, "awaiting_input": False})
            if item["message"] == "wrong origin":
                return await route.fulfill(json={**question, "idempotency_key": key, "said_by": "aura"})
            if item["message"] == "no continuation":
                return await route.fulfill(json={**question, "idempotency_key": key, "binding_continuation": []})
            if item["message"] == "[2, 3]" and not missing:
                return await route.fulfill(status=202, json={})
            return await route.fulfill(json={"response": "Result delivered."})
        if path.startswith("/api/chat/delivery/"):
            if recovered:
                return await route.fulfill(json={"terminal": True, "result": recovered})
            missing.append(path)
            return await route.fulfill(status=404, json={"retry_after_ms": 250})
        return await route.fulfill(json={})

    async with playwright.async_playwright() as api:
        try:
            browser = await getattr(api, engine).launch()
        except playwright.Error as unavailable:
            if "Executable doesn't exist" in str(unavailable):
                pytest.skip(f"{engine} browser is unavailable")
            raise
        page = await browser.new_page(viewport={"width": 320, "height": 440})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        await page.route("**/*", route_request)
        await page.goto("https://companion.test/static/companion_chat.html")
        send = page.locator("#send")
        composer = page.locator("#input")
        buttons = page.get_by_role("button", name="Answer question")
        preview = page.locator("#reply-bar")
        await playwright.expect(send).to_be_enabled()
        await playwright.expect(buttons).to_have_count(1)
        await buttons.first.evaluate("button => button.click()")
        await playwright.expect(preview).to_be_hidden()
        await buttons.first.click()
        await playwright.expect(preview).to_contain_text("Which batch?")
        await composer.fill("A draft")
        await composer.press("Escape")
        await playwright.expect(preview).to_be_hidden()
        assert await composer.input_value() == "A draft"
        await buttons.first.click()
        await playwright.expect(preview).to_be_hidden()
        await composer.press("Enter")
        await playwright.expect(send).to_be_enabled()
        assert posted[-1][1] == {"message": "A draft"}

        for text in ("other", "closed", "wrong origin", "no continuation"):
            await composer.fill(text)
            await composer.press("Enter")
            await playwright.expect(send).to_be_enabled()
            await playwright.expect(buttons).to_have_count(1)
        await buttons.first.click()
        await composer.fill("partial")
        await composer.press("Enter")
        await playwright.expect(buttons).to_have_count(2)
        partial_key, body = posted[-1]
        assert body == {"message": "partial", "binding_reply_to": "prior:batch"}
        await playwright.expect(preview).to_be_hidden()
        await buttons.last.click()
        await playwright.expect(preview).to_contain_text("Which weights?")
        await page.get_by_role("button", name="Cancel reply").click()
        await playwright.expect(preview).to_be_hidden()
        await buttons.first.click()
        await buttons.last.click()
        await composer.fill("[2, 3]")
        async with page.expect_response("https://companion.test/api/chat") as accepted:
            await composer.press("Enter")
        assert (await accepted.value).status == 202
        saved = await page.evaluate("key => JSON.parse(localStorage.getItem(key))", PENDING)
        assert saved["bindingReplyTo"] == partial_key
        await page.reload()
        await playwright.expect(send).to_be_enabled(timeout=7000)
        expected = (saved["key"], {"message": "[2, 3]", "binding_reply_to": partial_key})
        assert posted[-2:] == [expected, expected]
        assert await page.evaluate("key => localStorage.getItem(key)", PENDING) is None
        await playwright.expect(preview).to_be_hidden()
        await playwright.expect(page.get_by_text("Result delivered.")).to_have_count(1)

        # A recovered delivery can supply the key missing from a history entry.
        exchange = "b" * 32
        recent.append({"id": exchange, "unanswered": True, "status": "complete", "notice": question["notice"]})
        recovered.update(question, history_exchange_id=exchange, idempotency_key=partial_key)
        await page.evaluate("([key, item]) => localStorage.setItem(key, JSON.stringify(item))",
                            [PENDING, {"message": "partial", "key": partial_key}])
        await page.reload()
        await playwright.expect(send).to_be_enabled()
        await playwright.expect(buttons).to_have_count(2)
        await playwright.expect(page.locator(".msg.err").filter(has_text=question["notice"])).to_have_count(1)
        await composer.fill("new question")
        await composer.press("Enter")
        await playwright.expect(send).to_be_enabled()
        assert posted[-1][1] == {"message": "new question"}

        # A late pending notice cannot turn an answered message into a new request.
        recent[-1] = {"id": exchange, "aura": question["notice"], "status": "complete"}
        await page.evaluate("([key, item]) => localStorage.setItem(key, JSON.stringify(item))",
                            [PENDING, {"message": "partial", "key": partial_key}])
        await page.reload()
        await playwright.expect(send).to_be_enabled()
        await playwright.expect(buttons).to_have_count(1)
        await playwright.expect(page.locator(".msg.her").filter(has_text=question["notice"])).to_have_count(1)
        assert not errors
        await browser.close()
