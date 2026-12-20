from core.brain.reasoning_strategies import ReasoningStrategies, StrategyType


def test_reasoning_strategies_still_allow_real_debate_queries():
    strategies = ReasoningStrategies(lambda *args, **kwargs: "")

    assert (
        strategies.classify("Give me the pros and cons of remote work versus office work.")
        == StrategyType.DEBATE
    )
