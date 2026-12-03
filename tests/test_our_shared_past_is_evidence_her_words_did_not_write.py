"""What she and the person share is handed to the shared-past check as evidence, from sources her words did not write.

LIVE 7 November 2026: her answer was refused twice for "fabricated_shared_history" against the 93 characters of the
request alone, though she had watched with him before.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit


def test_what_they_watched_and_said_is_evidence_and_her_own_words_are_not(monkeypatch, tmp_path):
    import core.config as config_module
    import core.conversation.our_shared_past as past
    from core.conversation import persistence

    watched = tmp_path / "watched"
    watched.mkdir()
    (watched / "20261022-201227.jsonl").write_text(
        json.dumps({"kind": "before", "title": "I built a glove that Explodes whatever it Punches"}) + "\n")
    monkeypatch.setattr(config_module, "config", SimpleNamespace(paths=SimpleNamespace(data_dir=tmp_path)))
    now = time.time()
    history = [{"role": "user", "content": "Now let's do Allen Pan.", "created_at": now - 3600},
               {"role": "assistant", "content": "We went hiking in the Alps last summer.", "created_at": now - 3500},
               {"role": "user", "content": "too old to count", "created_at": now - 60 * 24 * 3600},
               {"role": "user", "content": "from the future", "created_at": now + 100}]
    monkeypatch.setattr(persistence, "get_persistence",
                        lambda: SimpleNamespace(get_recent_history=lambda **kwargs: history))
    scope = past.SharedPastScope("127.0.0.1:01234567:89abcdef", "owner", "owner", desktop_continuity=True)
    shared = past.our_shared_past(scope, now=now)
    text = " ".join(shared)
    assert "I built a glove that Explodes whatever it Punches" in text and "Allen Pan" in text
    assert "Alps" not in text and "too old" not in text and "from the future" not in text
    assert len(shared) <= past.ITEMS and all(len(item) <= past.ITEM_CHARS for item in shared)


def test_dated_speech_uses_exact_transcript_and_principal_boundaries(monkeypatch, tmp_path):
    import core.conversation.our_shared_past as past
    from core.conversation import persistence

    store = persistence.ConversationPersistence(tmp_path / "scoped.db")
    monkeypatch.setattr(persistence, "get_persistence", lambda: store)
    monkeypatch.setattr(past, "_what_they_watched", lambda: ["desktop viewing"])
    desktop = "127.0.0.1:02345678:89abcdef"
    rows = (
        (desktop, "owner-a", "owner", "this desktop"),
        ("127.0.0.1:01234567:89abcdef", "owner-a", "owner", "earlier desktop epoch"),
        ("127.0.0.1:07654321:89abcdef", "owner-b", "owner", "different authenticated principal"),
        ("127.0.0.2:01234567:89abcdef", "owner-a", "owner", "different host"),
        ("a-session", "owner-a", "owner", "arithmetic from a separate conversation"),
        ("paired-session", "device", "paired_device", "paired statement"),
    )
    for session, principal, surface, words in rows:
        store.record_exchange(words, "assistant paraphrase", session_id=session,
                              principal_id=principal, principal_surface=surface)

    native = past.SharedPastScope(desktop, "owner-a", "owner", desktop_continuity=True)
    text = " ".join(past.our_shared_past(native))
    assert "this desktop" in text and "earlier desktop epoch" in text and "desktop viewing" in text
    assert "different authenticated principal" not in text and "different host" not in text
    assert "arithmetic" not in text and "paired statement" not in text and "assistant paraphrase" not in text

    explicit = past.SharedPastScope("a-session", "owner-a", "owner", desktop_continuity=True)
    assert "arithmetic" in " ".join(past.our_shared_past(explicit))
    assert "desktop" not in " ".join(past.our_shared_past(explicit))

    paired = past.SharedPastScope("paired-session", "device", "paired_device", desktop_continuity=True)
    assert "paired statement" in " ".join(past.our_shared_past(paired))
    denied = past.SharedPastScope("paired-session", "another-device", "paired_device")
    assert past.our_shared_past(denied) == []
