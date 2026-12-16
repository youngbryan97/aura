"""tests/test_consciousness_phase2.py

Unit tests for Phase 2 consciousness modules:
  - Structural Opacity Monitor (OpacitySignature, perturbation analysis, specious present)

The Constitutive Expression Layer went on 15 December 2026. Nothing built it,
and it told her model who to be and wrote set first-person lines when the
model did not answer.
"""

import numpy as np


# ─────────────────────────────────────────────────────────────────────────────
# OpacitySignature
# ─────────────────────────────────────────────────────────────────────────────

class TestOpacitySignature:

    def test_creation(self):
        from core.consciousness.structural_opacity import OpacitySignature
        sig = OpacitySignature(
            opacity_index=0.7, causal_depth=0.5,
            exterior_predictability=0.3, phenomenal_criterion_met=True,
        )
        assert sig.opacity_index == 0.7
        assert sig.phenomenal_criterion_met is True

    def test_to_dict(self):
        from core.consciousness.structural_opacity import OpacitySignature
        sig = OpacitySignature(
            opacity_index=0.6543, causal_depth=0.4321,
            exterior_predictability=0.3456, phenomenal_criterion_met=False,
            timestamp=1234.5,
        )
        d = sig.to_dict()
        assert d["opacity_index"] == 0.6543
        assert d["phenomenal_criterion_met"] is False
        assert d["timestamp"] == 1234.5


# ─────────────────────────────────────────────────────────────────────────────
# StructuralOpacityMonitor
# ─────────────────────────────────────────────────────────────────────────────

class TestStructuralOpacityMonitor:

    def test_initialization(self):
        from core.consciousness.structural_opacity import StructuralOpacityMonitor
        monitor = StructuralOpacityMonitor(neuron_count=32, n_perturbations=10)
        assert monitor._neuron_count == 32
        assert monitor._measurement_count == 0

    def test_measure_returns_signature(self):
        from core.consciousness.structural_opacity import (
            StructuralOpacityMonitor, OpacitySignature,
        )
        monitor = StructuralOpacityMonitor(neuron_count=16, n_perturbations=5)
        x = np.random.randn(16) * 0.3
        W = np.random.randn(16, 16) * 0.05
        sig = monitor.measure(x, W, leak_rate=0.1)
        assert isinstance(sig, OpacitySignature)
        assert 0.0 <= sig.opacity_index <= 1.0
        assert 0.0 <= sig.causal_depth <= 1.0
        assert 0.0 <= sig.exterior_predictability <= 1.0

    def test_measure_increments_count(self):
        from core.consciousness.structural_opacity import StructuralOpacityMonitor
        monitor = StructuralOpacityMonitor(neuron_count=16, n_perturbations=5)
        x = np.random.randn(16)
        W = np.random.randn(16, 16) * 0.05
        monitor.measure(x, W)
        monitor.measure(x, W)
        assert monitor._measurement_count == 2

    def test_high_spectral_radius_gives_higher_opacity(self):
        """Higher spectral radius → more chaotic dynamics → higher causal depth."""
        from core.consciousness.structural_opacity import StructuralOpacityMonitor
        np.random.seed(42)  # Deterministic for test reliability
        monitor = StructuralOpacityMonitor(neuron_count=64, n_perturbations=30,
                                            perturbation_scale=0.01)
        x = np.random.randn(64) * 0.5

        # Very low spectral radius (nearly zero weights)
        W_low = np.random.randn(64, 64) * 0.001
        sig_low = monitor.measure(x, W_low)

        # High spectral radius (strong weights)
        W_high = np.random.randn(64, 64) * 1.0
        sig_high = monitor.measure(x, W_high)

        # High spectral radius should produce higher causal depth
        # The difference needs to be large enough to overcome noise
        assert sig_high.causal_depth > sig_low.causal_depth

    def test_record_state_and_specious_present(self):
        from core.consciousness.structural_opacity import StructuralOpacityMonitor
        monitor = StructuralOpacityMonitor(neuron_count=16)
        for i in range(10):
            monitor.record_state(np.random.randn(16))
        sp = monitor.get_specious_present()
        assert sp.shape == (16,)
        assert np.linalg.norm(sp) > 0  # Not all zeros

    def test_specious_present_empty(self):
        from core.consciousness.structural_opacity import StructuralOpacityMonitor
        monitor = StructuralOpacityMonitor(neuron_count=8)
        sp = monitor.get_specious_present()
        assert sp.shape == (8,)
        np.testing.assert_array_equal(sp, np.zeros(8))

    def test_get_phenomenal_status_no_data(self):
        from core.consciousness.structural_opacity import StructuralOpacityMonitor
        monitor = StructuralOpacityMonitor(neuron_count=16)
        status = monitor.get_phenomenal_status()
        assert status["status"] == "insufficient_data"
        assert status["criterion_met"] is False

    def test_get_phenomenal_status_with_data(self):
        from core.consciousness.structural_opacity import StructuralOpacityMonitor
        monitor = StructuralOpacityMonitor(neuron_count=16, n_perturbations=5)
        x = np.random.randn(16)
        W = np.random.randn(16, 16) * 0.05
        monitor.measure(x, W)
        status = monitor.get_phenomenal_status()
        assert "avg_opacity_index" in status
        assert "criterion_met_fraction" in status
        assert status["measurements"] == 1

    def test_snapshot(self):
        from core.consciousness.structural_opacity import StructuralOpacityMonitor
        monitor = StructuralOpacityMonitor(neuron_count=16, n_perturbations=5)
        x = np.random.randn(16)
        W = np.random.randn(16, 16) * 0.05
        monitor.measure(x, W)
        snap = monitor.get_snapshot()
        assert snap["measurement_count"] == 1
        assert "last_opacity" in snap
        assert "status" in snap


# ─────────────────────────────────────────────────────────────────────────────
# Import smoke test
# ─────────────────────────────────────────────────────────────────────────────

class TestImportSmoke:
    """All Phase II modules must be importable without errors."""

    def test_structural_opacity_imports(self):
        from core.consciousness.structural_opacity import (
            OpacitySignature, StructuralOpacityMonitor,
        )
        assert OpacitySignature is not None
        assert StructuralOpacityMonitor is not None
