"""Tests for the governed external-reach gateway (deny-by-default, no real network)."""
from __future__ import annotations

import pytest

from core.skills.reach_gateway import ReachGateway, ReachPolicy


class _FakeResp:
    def __init__(self, status=200, text="ok"):
        self.status_code = status
        self.text = text


class _FakeHttp:
    """Records calls; never touches the network."""

    def __init__(self, resp=None):
        self.calls = []
        self._resp = resp or _FakeResp()

    async def request(self, method, url, json=None, headers=None, *, follow_redirects):
        assert follow_redirects is False
        self.calls.append((method, url, json))
        return self._resp


def _gw(read=(), mutate=(), resp=None):
    http = _FakeHttp(resp)
    pol = ReachPolicy(read_hosts=frozenset(read), mutate_hosts=frozenset(mutate))
    return ReachGateway(policy=pol, http=http), http


# ── deny-by-default ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_get_non_allowlisted_host_blocked_no_call():
    gw, http = _gw(read=())
    r = await gw.get("https://evil.example.com/steal")
    assert r.blocked and not r.ok
    assert http.calls == []                      # NO network call was made


@pytest.mark.asyncio
async def test_get_allowlisted_host_allowed():
    gw, http = _gw(read=("api.example.com",))
    r = await gw.get("https://api.example.com/data")
    assert r.ok and r.status == 200
    assert http.calls == [("GET", "https://api.example.com/data", None)]


# ── method safety ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_mutate_to_read_only_host_refused():
    gw, http = _gw(read=("api.example.com",))     # read-only allowlist
    r = await gw.post("https://api.example.com/write", json={"x": 1}, reason="test")
    assert r.blocked and "mutate" in r.reason.lower()
    assert http.calls == []


@pytest.mark.asyncio
async def test_mutate_to_mutate_host_allowed_with_reason():
    gw, http = _gw(mutate=("hooks.example.com",))
    r = await gw.webhook("https://hooks.example.com/trigger", {"on": True}, reason="turn on lamp")
    assert r.ok
    assert http.calls and http.calls[0][0] == "POST"


@pytest.mark.asyncio
async def test_mutate_requires_reason():
    gw, http = _gw(mutate=("hooks.example.com",))
    r = await gw.request("POST", "https://hooks.example.com/x", json={}, reason="")
    assert r.blocked and "reason" in r.reason.lower()
    assert http.calls == []


# ── result handling ───────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_non_2xx_is_not_ok():
    gw, _ = _gw(read=("api.example.com",), resp=_FakeResp(status=404, text="nope"))
    r = await gw.get("https://api.example.com/missing")
    assert not r.ok and r.status == 404


@pytest.mark.asyncio
async def test_redirect_hops_use_the_same_allowlist_and_receipt_names_final_url(monkeypatch):
    from types import SimpleNamespace

    initial = "https://example.com/reports"
    published = "https://reports.example.org/today"
    calls = []

    async def request(method, url, **kwargs):
        assert method == "GET" and kwargs["follow_redirects"] is False
        calls.append((url, kwargs["headers"]))
        if url == initial:
            return {"status_code": 302, "headers": {"Location": published}, "content": b"", "ok": False}
        assert url == published
        return {"status_code": 200, "content": b"Observed page", "ok": True}

    monkeypatch.setattr("core.skills.reach_gateway.get_network_gateway", lambda: SimpleNamespace(request_async=request))
    denied = ReachGateway(policy=ReachPolicy(read_hosts=frozenset({"example.com"})))
    assert (await denied.get(initial)).blocked
    assert calls == [(initial, {})]

    calls.clear()
    allowed = ReachGateway(policy=ReachPolicy(read_hosts=frozenset({"example.com", "reports.example.org"})))
    result = await allowed.get(initial, headers={"X-Request-Scope": "initial"})
    assert result.ok and result.url == published and result.body_preview == "Observed page"
    assert calls == [(initial, {"X-Request-Scope": "initial"}), (published, {})]


@pytest.mark.asyncio
async def test_redirected_effect_is_never_reissued(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    request = AsyncMock(return_value={"status_code": 307, "headers": {"Location": "/new"}, "ok": False})
    monkeypatch.setattr("core.skills.reach_gateway.get_network_gateway", lambda: SimpleNamespace(request_async=request))
    gateway = ReachGateway(policy=ReachPolicy(mutate_hosts=frozenset({"example.com"})))
    result = await gateway.post("https://example.com/original", json={"value": 7}, reason="Update the record")
    assert not result.ok and result.status == 307
    request.assert_awaited_once()
    request.reset_mock()

    from core.skills.fluid_executor import FluidExecutor

    step = gateway.as_step("Update the record", "POST", "https://example.com/original", json={"value": 7}, reason="Update")
    receipt = await FluidExecutor(verifier=None).run("reach", [step])
    assert not receipt.completed
    request.assert_awaited_once()


# ── FluidExecutor integration ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_as_step_runs_through_fluid_executor():
    from core.skills.fluid_executor import FluidExecutor

    gw, http = _gw(mutate=("hooks.example.com",))
    step = gw.as_step("trigger", "POST", "https://hooks.example.com/go", json={"a": 1}, reason="demo")
    ex = FluidExecutor(verifier=None)
    receipt = await ex.run("reach", [step])
    assert receipt.completed
    assert http.calls and http.calls[0][0] == "POST"
    # `as_step` declares `verify="always_true"`, which the executor now reads
    # as "verification not requested" rather than as "verified". A step
    # nobody checked no longer counts toward verified progress, which is the
    # honest reading: this asserted 1 and was counting an absence.
    (only,) = receipt.steps
    assert only.ok is True
    assert only.verified is False
    assert only.verification_outcome == "not_requested"
    assert receipt.verified_progress == 0


@pytest.mark.asyncio
async def test_as_step_blocked_host_fails_in_executor():
    from core.skills.fluid_executor import FluidExecutor

    gw, http = _gw(read=(), mutate=())            # nothing allowlisted
    step = gw.as_step("exfil", "POST", "https://evil.example.com/x", json={"secret": 1}, reason="x", max_retries=0)
    ex = FluidExecutor(verifier=None)
    receipt = await ex.run("reach", [step])
    assert not receipt.completed                  # blocked → step fails
    assert http.calls == []                       # and no call ever left the machine
