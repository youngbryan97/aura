import sys
from pathlib import Path

sys.path.append(str(Path(__file__).parent.parent))

from core.brain.personality_engine import get_personality_engine


def test_time_awareness():
    personality = get_personality_engine()
    ctx = personality.get_time_context()

    assert "period" in ctx
    assert "formatted" in ctx
    assert "energy_level" in ctx


if __name__ == "__main__":
    test_time_awareness()
