from pathlib import Path

import pytest


@pytest.mark.asyncio
async def test_profile_manager_reports_partial_fact_write_failures():
    from core.cognition.what_a_person_tells import LIKES, SELF, Telling
    from core.memory.profile_manager import ProfileManager

    def read(said, by, _kept):
        return [(Telling(said="I prefer concise status updates", by=by, kind=LIKES), []),
                (Telling(said="I work on a small team", by=by, kind=SELF), [])]

    class FailingUserProfile:
        def __init__(self):
            self.calls = 0

        def get_facts_by_category(self, _user_id, _category):
            return []

        def add_or_update_fact(self, _user_id, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("user profile write failed")
            return True

    class Authority:
        @staticmethod
        def allows(_user_id, _kind, _operation):
            return True

    manager = ProfileManager()
    manager._authority = Authority()
    manager._read = read
    user_profile = FailingUserProfile()
    manager._user_profile = user_profile

    user_count, aura_count = await manager.learn_from_turn(
        "bryan",
        "I prefer concise status updates. I work on a small team.",
        "We should ship Aura cleanly together.",
        session_id="test",
    )

    status = manager.get_status()
    assert (user_count, aura_count) == (1, 0)
    assert user_profile.calls == 2
    assert status["initialized"] is True
    assert status["learning_attempts"] == 1
    assert status["learning_failures"] == 1
    assert status["fact_processing_failures"] == 1
    assert "user profile write failed" in status["last_failure_reason"]


def test_profile_memory_runtime_uses_narrow_recoverable_exceptions():
    root = Path(__file__).resolve().parents[1]
    for relative in (
        "core/memory/aura_self_profile.py",
        "core/memory/profile_manager.py",
        "core/memory/user_profile.py",
    ):
        source = (root / relative).read_text(encoding="utf-8")
        assert "except Exception" not in source
        assert "except BaseException" not in source
