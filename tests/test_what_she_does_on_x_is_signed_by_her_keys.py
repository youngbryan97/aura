"""What she does on X goes through her network gateway, signed with her account's keys, with no tweepy.

tweepy held oauthlib below 4.0, and every oauthlib below 4.0.1 carries a published advisory. The adapter now builds each
call itself: OAuth 1.0a from oauthlib for what is done as her account, the bearer token for a search.
"""

from __future__ import annotations

import json
import urllib.parse
from types import SimpleNamespace
from typing import Any

import pytest

from skills.social_media import TwitterAdapter

_KEYS = {"api_key": "ck", "api_secret": "cs", "access_token": "at", "access_secret": "as"}


class _Gateway:
    def __init__(self, answers: dict[str, dict[str, Any]]) -> None:
        self.answers = answers
        self.calls: list[dict[str, Any]] = []

    async def request_async(self, method: str, url: str, **kw: Any) -> dict[str, Any]:
        self.calls.append({"method": method, "url": url, **kw})
        path = urllib.parse.urlsplit(url).path.removeprefix("/2")
        answer = self.answers.get(f"{method} {path}", {})
        return {"status_code": answer.get("status", 200), "content": json.dumps(answer.get("body", {})).encode()}


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch):
    def install(answers: dict[str, dict[str, Any]]) -> _Gateway:
        made = _Gateway(answers)
        monkeypatch.setattr("core.runtime.network_gateway.get_network_gateway", lambda: made)
        return made
    for name in ("TWITTER_BEARER_TOKEN", "BEARER_TOKEN", "TWITTER_API_KEY", "API_KEY"):
        monkeypatch.delenv(name, raising=False)
    return install


@pytest.mark.asyncio
async def test_a_post_and_a_reply_are_signed_as_her_account_and_sent_as_json(gateway) -> None:
    sent = gateway({"POST /tweets": {"body": {"data": {"id": "17", "text": "hello there"}}}})
    adapter = TwitterAdapter(dict(_KEYS))

    assert await adapter.post("hello there", reply_to_id="9") == "17"

    call = sent.calls[0]
    assert (call["method"], call["url"]) == ("POST", "https://api.x.com/2/tweets")
    assert json.loads(call["data"]) == {"text": "hello there", "reply": {"in_reply_to_tweet_id": "9"}}
    authorization = call["headers"]["Authorization"]
    assert authorization.startswith("OAuth ")
    assert 'oauth_consumer_key="ck"' in authorization and 'oauth_token="at"' in authorization
    assert "oauth_signature=" in authorization
    assert call["read_only"] is False


@pytest.mark.asyncio
async def test_a_signature_is_the_one_oauth_gives_for_that_call(gateway) -> None:
    """Signed again by oauthlib's own server-side check, with her secrets: a call whose method or address was changed
    after signing would not hold."""
    from oauthlib.oauth1.rfc5849 import signature
    from oauthlib.oauth1.rfc5849.utils import parse_authorization_header

    sent = gateway({"GET /users/me": {"body": {"data": {"id": "42", "username": "her"}}},
                    "GET /users/42/mentions": {"body": {"data": [{"id": "5", "text": "a mention of her"}]}}})
    adapter = TwitterAdapter(dict(_KEYS))

    assert await adapter.get_notifications() == [{"id": "5", "text": "a mention of her", "type": "mention"}]

    call = sent.calls[-1]
    params = parse_authorization_header(call["headers"]["Authorization"])
    query = urllib.parse.parse_qsl(urllib.parse.urlsplit(call["url"]).query)
    given = urllib.parse.unquote(dict(params)["oauth_signature"])
    normalized = signature.normalize_parameters([p for p in params if p[0] != "oauth_signature"] + query)
    base = signature.signature_base_string("GET", signature.base_string_uri(call["url"]), normalized)
    secrets = SimpleNamespace(client_secret="cs", resource_owner_secret="as")
    assert signature.sign_hmac_sha1_with_client(base, secrets) == given
    assert adapter.get_status()["handle"] == "@her"


@pytest.mark.asyncio
async def test_a_search_goes_with_the_bearer_token_and_asks_for_at_least_ten(gateway, monkeypatch) -> None:
    sent = gateway({"GET /tweets/search/recent": {"body": {"data": [{"id": "1", "text": "a"}, {"id": "2", "text": "b"}]}}})
    adapter = TwitterAdapter({"bearer_token": "app-token"})

    assert await adapter.search("tide pools", limit=1) == [{"id": "1", "text": "a"}]

    call = sent.calls[0]
    assert call["headers"]["Authorization"] == "Bearer app-token"
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(call["url"]).query))
    assert query["query"] == "tide pools" and query["max_results"] == "10"
    assert call["read_only"] is True
    # Without her account's keys nothing is posted, and nothing is sent to try.
    assert await adapter.post("not sent") is None
    assert len(sent.calls) == 1


@pytest.mark.asyncio
async def test_what_x_refuses_is_nothing_done_not_an_error_raised(gateway) -> None:
    sent = gateway({"POST /tweets": {"status": 403, "body": {"title": "Forbidden"}}})
    adapter = TwitterAdapter(dict(_KEYS))

    assert await adapter.post("refused") is None
    assert len(sent.calls) == 1


def test_no_credentials_leave_it_idle() -> None:
    adapter = TwitterAdapter({})
    status = adapter.get_status()
    assert status["connected"] is False and status["rw_capable"] is False and status["handle"] is None
