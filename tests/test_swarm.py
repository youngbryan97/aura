################################################################################

import asyncio
import logging

logging.basicConfig(level=logging.INFO)

from core.brain.cognitive_engine import CognitiveEngine

class MockOrchestrator:
    def __init__(self):
        self.cognitive_engine = CognitiveEngine()
        self.conversation_history = []

async def main():
    orc = MockOrchestrator()
    try:
        
        from core.collective.delegator import AgentDelegator
        delegator = AgentDelegator(orc)
        
        # Test 2: Swarm Consensus
        topic = "Should we migrate from JSON-based vector memory to a persistent SQLite-backed vector memory system?"
        print(f"\n--- Test 2: Initiating Swarm Debate on: {topic} ---")
        
        consensus = await delegator.delegate_debate(
            topic=topic,
            roles=["critic", "architect", "optimizer"],
            timeout=120.0
        )
        
        print("\n=== FINAL CONSENSUS ===")
        print(consensus)
        
    except (AttributeError, ImportError, RuntimeError, TimeoutError, TypeError, ValueError) as e:
        print(f"Error: {e}")
        raise SystemExit(1) from e



##


# `main()` above drives a real 120-second swarm debate against live models.
# It was never collected (not named test_*), and it must not become a unit
# test — the live instance is sacred and a debate is not a contract. These
# test the pieces it depends on, without the debate.

import pytest


def test_mock_orchestrator_builds_a_cognitive_engine():
    orc = MockOrchestrator()
    assert orc.cognitive_engine is not None
    assert orc.conversation_history == []


def test_delegator_accepts_an_orchestrator():
    from core.collective.delegator import AgentDelegator

    assert AgentDelegator(MockOrchestrator()) is not None


def test_delegator_exposes_the_debate_entry_point():
    from core.collective.delegator import AgentDelegator

    assert callable(getattr(AgentDelegator, "delegate_debate", None))
