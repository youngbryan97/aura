import pytest

from core.cognitive.state_machine import Intent, StateMachine
from core.synthesis import cure_personality_leak


class OrchestratorProbe:
    AI_ROLE = "assistant"

    def __init__(self):
        self.conversation_history = []
        self.telemetry = []

    def _publish_telemetry(self, payload):
        self.telemetry.append(dict(payload))


class TimeoutLLMProbe:
    def __init__(self):
        self.calls = []

    async def generate(self, **kwargs):
        self.calls.append(dict(kwargs))
        raise TimeoutError("simulated live chat timeout")


@pytest.mark.asyncio
async def test_state_machine_timeout_returns_current_degraded_reply():
    orchestrator = OrchestratorProbe()
    state_machine = StateMachine(orchestrator=orchestrator)
    llm = TimeoutLLMProbe()
    state_machine.llm = llm

    response, tools = await state_machine.execute(Intent.CHAT, "Test timeout")

    assert tools == []
    assert "live chat attempt timed out" in response
    assert len(llm.calls) == 2
    # No turn of anybody's owns this reply, so it is in no window's dialogue.
    assert not any(str(event.get("type")).startswith("chat_stream_") for event in orchestrator.telemetry)


def test_cleaning_a_reply_keeps_its_wording():
    for said in ("I am just a digital entity here to assist.", "I don't have feelings or opinions.", "The tide turned at four."):
        assert cure_personality_leak(said) == said


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
