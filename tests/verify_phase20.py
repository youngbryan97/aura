import os
import sys
import unittest
from types import SimpleNamespace

# Add core to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from core.curiosity_engine import CuriosityEngine
from core.ops.singularity_monitor import SingularityMonitor


class KnowledgeGraphProbe:
    def __init__(self):
        self.sparse_nodes = ["Quantum Entanglement"]

    def get_sparse_nodes(self, *args, **kwargs):
        return list(self.sparse_nodes)


class CognitiveEngineProbe:
    def __init__(self):
        self.singularity_factor = 1.0


class AuditMirrorProbe:
    def __init__(self):
        self.summary = {"health_score": 0.95}

    def get_audit_summary(self):
        return dict(self.summary)


class OrchestratorProbe:
    def __init__(self):
        self.cognitive_engine = CognitiveEngineProbe()
        self.knowledge_graph = KnowledgeGraphProbe()
        self.metacognition = SimpleNamespace(mirror=AuditMirrorProbe())
        self.is_busy = False


class SensoriumProbe:
    pass


class TestPhase20(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.orchestrator = OrchestratorProbe()

    async def test_kg_driven_curiosity(self):
        """Verify that CuriosityEngine targets sparse nodes in the KG."""
        curiosity = CuriosityEngine(self.orchestrator, SensoriumProbe())
        # Clear queue to trigger novelty search
        curiosity.curiosity_queue.clear()
        
        topic = curiosity._get_next()
        self.assertIsNotNone(topic)
        self.assertIn("Quantum Entanglement", topic.topic)
        self.assertEqual(topic.reason, "sparse region of persistent knowledge")

    async def test_singularity_heartbeat(self):
        """Verify that SingularityMonitor enables acceleration."""
        monitor = SingularityMonitor(self.orchestrator)
        monitor.improvement_rate = 0.05 # Pre-set to trigger acceleration
        
        monitor.pulse()
        self.assertTrue(monitor.is_accelerated)
        self.assertEqual(monitor.acceleration_factor, 1.5)
        self.assertEqual(self.orchestrator.cognitive_engine.singularity_factor, 1.5)

if __name__ == "__main__":
    unittest.main()
