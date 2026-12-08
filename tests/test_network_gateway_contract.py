from __future__ import annotations

import hashlib
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from core.runtime.errors import NetworkEffectDenied
from core.runtime.network_gateway import NetworkGateway


class _FakeResponse:
    status = 200
    url = "https://example.test/feed"

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def info(self) -> dict[str, str]:
        return {"content-type": "text/plain"}

    def read(self, size: int = -1) -> bytes:
        payload = b"gateway-ok"
        return payload if size < 0 else payload[:size]


@pytest.mark.asyncio
async def test_request_async_routes_through_gateway(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, object] = {}

    def fake_urlopen(req: urllib.request.Request, timeout: float) -> _FakeResponse:
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["timeout"] = timeout
        return _FakeResponse()

    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr("core.runtime.network_gateway.urllib.request.urlopen", fake_urlopen)

    response = await NetworkGateway().request_async(
        "GET",
        "https://example.test/feed",
        timeout=4,
        read_only=True,
        source="tests.network_gateway.async",
    )

    assert response["ok"] is True
    assert response["content"] == b"gateway-ok"
    assert captured == {
        "url": "https://example.test/feed",
        "method": "GET",
        "timeout": 4.0,
    }


def test_response_limit_refuses_declared_body_before_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class DeclaredLarge(_FakeResponse):
        reads = 0

        def info(self) -> dict[str, str]:
            return {"content-length": "1000"}

        def read(self, size: int = -1) -> bytes:
            self.reads += 1
            return b"x" * 1000

    response = DeclaredLarge()
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr(
        "core.runtime.network_gateway.urllib.request.urlopen",
        lambda *_args, **_kwargs: response,
    )

    result = NetworkGateway().request(
        "GET",
        "https://example.test/large",
        read_only=True,
        max_response_bytes=32,
    )

    assert result["ok"] is False
    assert result["content"] == b""
    assert result["error"] == "response_too_large:declared=1000:limit=32"
    assert result["response_body_limit_exceeded"] is True
    assert response.reads == 0


@pytest.mark.parametrize(("method", "status"), [("HEAD", 200), ("HEAD", 404), ("GET", 304)])
def test_bodyless_responses_keep_their_representation_length(monkeypatch, method, status):
    class MetadataOnly(_FakeResponse):
        closed = False

        def info(self):
            return {"content-length": "1000"}

        def read(self, size=-1):
            pytest.fail("The protocol forbids a body on this response")

        def close(self):
            self.closed = True

        def __exit__(self, *args):
            self.close()

    response = MetadataOnly()
    response.status = status
    response.headers = response.info()

    def open_request(*args, **kwargs):
        if status >= 400:
            raise urllib.error.HTTPError(response.url, status, "Missing", response.headers, response)
        return response

    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr("core.runtime.network_gateway.urllib.request.urlopen", open_request)
    provenance = []
    monkeypatch.setattr("core.runtime.network_gateway._record_web_provenance", provenance.append)

    result = NetworkGateway().request(
        method, response.url, read_only=True, max_response_bytes=32,
    )

    assert result["ok"] == (status < 400)
    assert result["status_code"] == status
    assert result["headers"] == {"content-length": "1000"}
    assert result["content"] == b""
    assert "response_body_limit_exceeded" not in result
    assert provenance == [response.url]
    assert response.closed


def test_response_limit_refuses_chunked_body_after_limit_plus_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class ChunkedLarge(_FakeResponse):
        def info(self) -> dict[str, str]:
            return {}

        def read(self, size: int = -1) -> bytes:
            payload = b"x" * 1000
            return payload if size < 0 else payload[:size]

    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr(
        "core.runtime.network_gateway.urllib.request.urlopen",
        lambda *_args, **_kwargs: ChunkedLarge(),
    )

    result = NetworkGateway().request(
        "GET",
        "https://example.test/chunked",
        read_only=True,
        max_response_bytes=32,
    )

    assert result["ok"] is False
    assert result["content"] == b""
    assert result["error"] == "response_too_large:observed_at_least=33:limit=32"


def test_public_network_mode_refuses_private_dns_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "core.runtime.network_gateway.socket.getaddrinfo",
        lambda *_args, **_kwargs: [
            (2, 1, 6, "", ("127.0.0.1", 80)),
        ],
    )
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)

    result = NetworkGateway().request(
        "GET",
        "http://example.test/private-redirect-target",
        read_only=True,
        public_network_only=True,
    )

    assert result["ok"] is False
    assert result["status_code"] == 0
    assert "public destination denied" in result["error"]


def test_suppressed_readiness_failure_does_not_record_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[tuple[str, BaseException, dict[str, object]]] = []

    class FailingUrlOpen:
        def __init__(self) -> None:
            self.calls: list[tuple[urllib.request.Request, float]] = []

        def __call__(self, req: urllib.request.Request, timeout: float) -> _FakeResponse:
            self.calls.append((req, timeout))
            raise urllib.error.URLError("connection refused during startup")

    failing_urlopen = FailingUrlOpen()

    def fake_record_degradation(
        subsystem: str,
        exc: BaseException,
        **kwargs: object,
    ) -> None:
        recorded.append((subsystem, exc, kwargs))

    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr("core.runtime.network_gateway.urllib.request.urlopen", failing_urlopen)
    monkeypatch.setattr(
        "core.runtime.network_gateway.record_degradation",
        fake_record_degradation,
    )

    response = NetworkGateway().request(
        "GET",
        "http://127.0.0.1:8000/api/health",
        timeout=1,
        read_only=True,
        source="maintenance_tooling:server_health_wait",
        suppress_degradation=True,
    )

    assert response["ok"] is False
    assert response["status_code"] == 0
    assert recorded == []
    assert len(failing_urlopen.calls) == 1


class _FakeWebSocket:
    def __init__(self, peer: str) -> None:
        self.transport = SimpleNamespace(get_extra_info=lambda name: (peer, 9090))
        self.closed: list[tuple[int, str]] = []

    async def close(self, *, code: int, reason: str) -> None:
        self.closed.append((code, reason))


class _FakeStreamWriter:
    def __init__(self, peer: str, certificate: bytes | None = None) -> None:
        self.peer = peer
        self.certificate = certificate
        self.closed = False

    def get_extra_info(self, name: str) -> object:
        if name == "peername":
            return (self.peer, 5025)
        if name == "ssl_object" and self.certificate is not None:
            return SimpleNamespace(getpeercert=lambda binary_form: self.certificate)
        return None

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        return None


@pytest.mark.asyncio
async def test_websocket_admission_pins_the_authorized_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}
    socket = _FakeWebSocket("192.168.50.8")

    async def resolve(host: str, port: int, *, timeout_s: float) -> tuple[str, ...]:
        captured["resolution"] = (host, port, timeout_s)
        return ("192.168.50.8",)

    async def connect(url: str, **kwargs: object) -> _FakeWebSocket:
        captured["url"] = url
        captured["connect"] = kwargs
        return socket

    monkeypatch.setattr("core.runtime.network_gateway._resolve_websocket_addresses", resolve)
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr("websockets.connect", connect)

    admission = await NetworkGateway().connect_websocket(
        "wss://robot.example.test:9090/bridge",
        headers={"Authorization": "secret"},
        source="tests.robot",
        read_only=True,
        allow_private_target=True,
    )

    assert admission.connection is socket
    assert admission.peer_address == "192.168.50.8"
    assert admission.destination_host == "robot.example.test"
    assert captured["resolution"] == ("robot.example.test", 9090, 10.0)
    options = captured["connect"]
    assert isinstance(options, dict)
    assert options["host"] == "192.168.50.8"
    assert options["port"] == 9090
    assert options["proxy"] is None
    assert options["additional_headers"] == {"Authorization": "secret"}


@pytest.mark.asyncio
async def test_websocket_admission_rejects_private_resolution_without_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempted = False

    async def resolve(host: str, port: int, *, timeout_s: float) -> tuple[str, ...]:
        return ("127.0.0.1",)

    async def connect(url: str, **kwargs: object) -> _FakeWebSocket:
        nonlocal attempted
        attempted = True
        return _FakeWebSocket("127.0.0.1")

    monkeypatch.setattr("core.runtime.network_gateway._resolve_websocket_addresses", resolve)
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr("websockets.connect", connect)

    with pytest.raises(NetworkEffectDenied, match="private_target_requires_explicit_scope"):
        await NetworkGateway().connect_websocket(
            "ws://localhost:9090",
            source="tests.public",
            read_only=True,
        )

    assert attempted is False


@pytest.mark.asyncio
async def test_websocket_admission_rejects_peer_address_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    socket = _FakeWebSocket("192.168.50.9")

    async def resolve(host: str, port: int, *, timeout_s: float) -> tuple[str, ...]:
        return ("192.168.50.8",)

    async def connect(url: str, **kwargs: object) -> _FakeWebSocket:
        return socket

    monkeypatch.setattr("core.runtime.network_gateway._resolve_websocket_addresses", resolve)
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr("websockets.connect", connect)

    with pytest.raises(NetworkEffectDenied, match="peer_address_mismatch"):
        await NetworkGateway().connect_websocket(
            "ws://robot.local:9090",
            source="tests.robot",
            read_only=True,
            allow_private_target=True,
        )

    assert socket.closed == [(1008, "network address changed")]


@pytest.mark.asyncio
async def test_websocket_admission_requires_governance_for_mutating_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    def require(operation: str, **kwargs: object) -> None:
        calls.append((operation, kwargs))
        raise RuntimeError("no governed context")

    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: True)
    monkeypatch.setattr("core.runtime.network_gateway.require_governance", require)

    with pytest.raises(RuntimeError, match="no governed context"):
        await NetworkGateway().connect_websocket(
            "wss://robot.example.test/bridge",
            source="tests.mutating",
            read_only=False,
        )

    assert calls[0][0] == "network_gateway.connect_websocket:tests.mutating"


@pytest.mark.asyncio
async def test_websocket_admission_fails_closed_on_absent_defensive_verdict(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        "core.security.defensive_runtime.validate_outbound_network",
        lambda **kwargs: {},
    )
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)

    with pytest.raises(NetworkEffectDenied, match="websocket_admission_denied"):
        await NetworkGateway().connect_websocket(
            "wss://robot.example.test/bridge",
            source="tests.absent-verdict",
            read_only=True,
        )


@pytest.mark.asyncio
async def test_websocket_admission_never_connects_to_cloud_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempted = False

    async def resolve(host: str, port: int, *, timeout_s: float) -> tuple[str, ...]:
        return ("169.254.169.254",)

    async def connect(url: str, **kwargs: object) -> _FakeWebSocket:
        nonlocal attempted
        attempted = True
        return _FakeWebSocket("169.254.169.254")

    monkeypatch.setattr("core.runtime.network_gateway._resolve_websocket_addresses", resolve)
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)
    monkeypatch.setattr("websockets.connect", connect)

    with pytest.raises(NetworkEffectDenied, match="cloud_metadata_target_denied"):
        await NetworkGateway().connect_websocket(
            "ws://metadata.robot.local:9090",
            source="tests.robot",
            read_only=True,
            allow_private_target=True,
        )

    assert attempted is False


@pytest.mark.asyncio
async def test_stream_admission_pins_address_and_tls_certificate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    certificate = b"instrument-certificate"
    certificate_sha256 = "sha256:" + hashlib.sha256(certificate).hexdigest()
    writer = _FakeStreamWriter("192.168.50.10", certificate)
    reader = object()
    captured: dict[str, object] = {}

    async def resolve(
        host: str,
        port: int,
        *,
        timeout_s: float,
        error_prefix: str,
    ) -> tuple[str, ...]:
        captured["resolution"] = (host, port, timeout_s, error_prefix)
        return ("192.168.50.10",)

    async def open_connection(**kwargs: object) -> tuple[object, _FakeStreamWriter]:
        captured["connect"] = kwargs
        return reader, writer

    monkeypatch.setattr("core.runtime.network_gateway._resolve_network_addresses", resolve)
    monkeypatch.setattr("core.runtime.network_gateway.asyncio.open_connection", open_connection)
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)

    admission = await NetworkGateway().connect_stream(
        "tls://instrument.example.test:5025",
        source="tests.instrument",
        read_only=True,
        allow_private_target=True,
        expected_certificate_sha256=certificate_sha256,
    )

    assert admission.reader is reader
    assert admission.writer is writer
    assert admission.peer_address == "192.168.50.10"
    assert admission.peer_certificate_sha256 == certificate_sha256
    assert captured["resolution"] == (
        "instrument.example.test",
        5025,
        10.0,
        "stream",
    )
    options = captured["connect"]
    assert isinstance(options, dict)
    assert options["host"] == "192.168.50.10"
    assert options["port"] == 5025
    assert options["server_hostname"] == "instrument.example.test"


@pytest.mark.asyncio
async def test_stream_admission_closes_on_certificate_mismatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    writer = _FakeStreamWriter("192.168.50.10", b"wrong-certificate")

    async def resolve(
        host: str,
        port: int,
        *,
        timeout_s: float,
        error_prefix: str,
    ) -> tuple[str, ...]:
        return ("192.168.50.10",)

    async def open_connection(**kwargs: object) -> tuple[object, _FakeStreamWriter]:
        return object(), writer

    monkeypatch.setattr("core.runtime.network_gateway._resolve_network_addresses", resolve)
    monkeypatch.setattr("core.runtime.network_gateway.asyncio.open_connection", open_connection)
    monkeypatch.setattr("core.runtime.network_gateway.governance_runtime_active", lambda: False)

    expected = "sha256:" + hashlib.sha256(b"expected-certificate").hexdigest()
    with pytest.raises(NetworkEffectDenied, match="stream_peer_certificate_mismatch"):
        await NetworkGateway().connect_stream(
            "tls://instrument.example.test:5025",
            source="tests.instrument",
            read_only=True,
            allow_private_target=True,
            expected_certificate_sha256=expected,
        )

    assert writer.closed is True
