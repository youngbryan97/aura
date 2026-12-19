"""The duplex route owns a microphone lease for exactly the socket lifetime."""

from __future__ import annotations

import asyncio
import json
import time
from types import SimpleNamespace

import pytest

from core.voice.microphone_authority import MicrophoneDenial, MicrophoneLease


class _Socket:
    client = SimpleNamespace(host="127.0.0.1")
    scope = {"headers": ()}
    query_params = {"mode": "focused"}

    def __init__(self) -> None:
        self.closed = asyncio.Event()
        self.text: list[str] = []
        self.close_code = 0
        self.close_reason = ""

    async def accept(self) -> None:
        return None

    async def receive(self):
        await self.closed.wait()
        return {"type": "websocket.disconnect"}

    async def send_text(self, value: str) -> None:
        self.text.append(value)

    async def send_bytes(self, _value: bytes) -> None:
        return None

    async def close(self, *, code: int, reason: str) -> None:
        self.close_code = code
        self.close_reason = reason
        self.closed.set()


def _local_auth(monkeypatch) -> None:
    from interface import auth

    monkeypatch.setattr(
        auth,
        "request_has_allowed_local_browser_origin",
        lambda _request: True,
    )
    monkeypatch.setattr(auth, "device_for_request", lambda _request: None)


def test_microphone_denial_happens_before_voice_models_are_constructed(monkeypatch):
    async def exercise() -> None:
        from interface.routes import voice_duplex

        _local_auth(monkeypatch)
        monkeypatch.setattr(voice_duplex, "_voice_input_permitted", lambda: True)
        monkeypatch.setattr(voice_duplex, "_voice_output_permitted", lambda: True)

        class Authority:
            def acquire(self, *_args, **_kwargs):
                return MicrophoneDenial(
                    "device_busy",
                    "another focused session owns the host microphone",
                    "end the other session",
                )

        monkeypatch.setattr(
            voice_duplex,
            "get_microphone_authority",
            lambda: Authority(),
        )
        monkeypatch.setattr(
            voice_duplex,
            "get_voice_model_runtime",
            lambda _config: (_ for _ in ()).throw(
                AssertionError("models constructed before microphone admission")
            ),
        )
        socket = _Socket()

        await voice_duplex.voice_duplex_endpoint(socket)

        assert socket.close_code == 4004
        payload = json.loads(socket.text[-1])
        assert payload["status"] == "microphone_device_busy"
        assert voice_duplex._SESSION_RESERVATIONS == {}

    asyncio.run(exercise())


@pytest.mark.parametrize("stop", ["revoked", "model_failed", "close_session", "close_floor", "overheard_then_close"])
def test_voice_transport_releases_microphone_and_capacity(monkeypatch, stop):
    async def exercise() -> None:
        from core.brain import llm_health_router_gate_owners as resource_owners
        from core.voice.duplex import address_process
        from interface.routes import voice_duplex

        _local_auth(monkeypatch)
        monkeypatch.setattr(address_process, "warm_her_address_process", lambda: None)
        monkeypatch.setattr(voice_duplex, "a_voice_session_opened", lambda: None)
        monkeypatch.setattr(voice_duplex, "a_voice_session_closed", lambda: None)
        monkeypatch.setattr(resource_owners, "_LIVE_TURNS", set())
        preemptions: list[str] = []
        monkeypatch.setattr(resource_owners, "_background_stands_aside", preemptions.append)
        input_allowed = True
        released: list[str] = []
        lease = MicrophoneLease(
            lease_id="lease-1",
            holder="duplex",
            principal="owner:127.0.0.1",
            source="browser_duplex",
            group="host_microphone",
            mode="focused",
            session_id="session",
            generation=1,
            acquired_at=time.monotonic(),
            last_seen=time.monotonic(),
            preemptible=False,
        )

        class Authority:
            def acquire(self, *_args, **_kwargs):
                return lease

            def validate(self, value):
                return (value.active, "active" if value.active else value.revoked_reason)

            def heartbeat(self, _value):
                return True

            def release(self, value, *, reason):
                value._released = True
                value._revoked_reason = reason
                released.append(reason)
                return True

        authority = Authority()
        monkeypatch.setattr(
            voice_duplex,
            "get_microphone_authority",
            lambda: authority,
        )
        monkeypatch.setattr(
            voice_duplex,
            "get_audio_ingress_broker",
            lambda: SimpleNamespace(admit=lambda *_args: True),
        )
        monkeypatch.setattr(
            voice_duplex,
            "_voice_input_permitted",
            lambda: input_allowed,
        )
        monkeypatch.setattr(voice_duplex, "_voice_output_permitted", lambda: True)

        class Runtime:
            tts = object()

            async def reserve_session(self, session_id):
                self.session_id = session_id
                if stop == "model_failed":
                    raise RuntimeError("model admission unavailable")

            def release_session(self, session_id):
                assert session_id == self.session_id
                if stop == "model_failed":
                    raise RuntimeError("model release unavailable")

            @staticmethod
            def new_asr():
                return object()

        monkeypatch.setattr(voice_duplex, "get_voice_model_runtime", lambda _cfg: Runtime())

        class Session:
            def __init__(self, *, send_json, **_kwargs):
                self.send_json = send_json

            async def start(self):
                nonlocal input_allowed
                input_allowed = stop != "revoked"
                if stop == "overheard_then_close":
                    for state in ("user_speaking", "thinking", "listening"):
                        await self.send_json({"type": "voice.state", "state": state})

            async def close(self):
                return None

            def status(self):
                return {"state": "idle"}

        monkeypatch.setattr(voice_duplex, "DuplexVoiceSession", Session)
        socket = _Socket()
        if stop == "overheard_then_close":
            socket.query_params = {"mode": "ambient"}
        if stop in {"close_session", "close_floor", "overheard_then_close"}:
            close = socket.close

            async def close_after_release(*, code, reason):
                assert code == 1000 and not lease.active
                assert not voice_duplex._SESSION_RESERVATIONS
                await close(code=code, reason=reason)

            async def read_close():
                command = {"command": "close_session"} if stop != "close_floor" else {
                    "command": "set_floor", "open": False,
                }
                return {"type": "websocket.receive", "text": json.dumps(command)}

            socket.close = close_after_release
            socket.receive = read_close

        await asyncio.wait_for(voice_duplex.voice_duplex_endpoint(socket), timeout=2.0)
        if stop == "model_failed":
            assert socket.close_code == 1011
            assert released == ["duplex_transport_closed"]
        elif stop in {"close_session", "close_floor", "overheard_then_close"}:
            assert socket.close_code == 1000 and released == ["duplex_session_closed"]
        else:
            assert socket.close_code == 4004
            assert socket.close_reason == "Voice disabled"
            assert any("voice_disabled_in_settings" in value for value in socket.text)
            assert released == ["duplex_session_closed"]
        assert voice_duplex._SESSION_RESERVATIONS == {}
        assert voice_duplex._SESSION_MICROPHONE_LEASES == {}
        assert not preemptions
        assert not resource_owners.a_live_turn_is_under_way()

    asyncio.run(exercise())


def test_room_listening_requires_the_ambient_address_gate(monkeypatch):
    async def exercise() -> None:
        from interface.routes import voice_duplex

        _local_auth(monkeypatch)
        monkeypatch.setenv("AURA_VOICE_AMBIENT", "0")
        monkeypatch.setattr(voice_duplex, "_voice_input_permitted", lambda: True)
        monkeypatch.setattr(voice_duplex, "_voice_output_permitted", lambda: True)

        def unexpected_microphone():
            pytest.fail("The ambient connection reached microphone acquisition.")

        monkeypatch.setattr(voice_duplex, "get_microphone_authority", unexpected_microphone)
        socket = _Socket()
        socket.query_params = {"mode": "ambient"}
        await voice_duplex.voice_duplex_endpoint(socket)
        assert socket.close_code == 4004
        assert json.loads(socket.text[-1])["status"] == "ambient_voice_unavailable"
        assert not voice_duplex._SESSION_RESERVATIONS

    asyncio.run(exercise())
