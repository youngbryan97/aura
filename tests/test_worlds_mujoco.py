"""MuJoCo backend: high-fidelity seam behind the same interfaces.

Skips cleanly when mujoco is not installed; asserts real dynamics when
it is (it is installed on this host by owner approval, 2026-07-13).
"""
from __future__ import annotations

import math

import pytest

from core.worlds.generation import generate_world
from core.worlds.mujoco_backend import (
    MujocoAgentSimulator,
    blueprint_to_mjcf,
    mujoco_available,
    simulate_blueprint,
)

# mujoco is an owner-approved committed dependency (3.10.0): a missing
# install must FAIL the suite loudly, never skip past the capability.
import mujoco  # noqa: F401  (import-time proof the dependency exists)


def test_blueprint_compiles_and_settles():
    blueprint = generate_world(9, size=16, theme="arena")
    xml = blueprint_to_mjcf(blueprint)
    assert xml.startswith("<mujoco") and "terrain_" in xml or "ball" in xml

    report = simulate_blueprint(blueprint, seconds=2.0)
    assert report["engine"] == "mujoco"
    assert report["steps"] > 0
    # Dynamic props ended at finite, plausible heights (not exploded).
    for name, pos in report["bodies"].items():
        assert all(math.isfinite(v) for v in pos), name
        assert -1.0 <= pos[2] <= 60.0, (name, pos)


def test_agent_simulator_honors_interface_contract():
    sim = MujocoAgentSimulator()
    obs = sim.reset(seed=3)
    assert obs.distance > 0.0
    vec = obs.to_vector()
    assert vec.shape == (7,)

    # PD-drive toward the target: pure pursuit orbits under real inertia;
    # adding velocity damping converges — exactly what genuine dynamics
    # (not a scripted lerp) must exhibit.
    for _ in range(600):
        dx = obs.target[0] - obs.position[0]
        dy = obs.target[1] - obs.position[1]
        ax = 1.4 * dx - 0.9 * obs.velocity[0]
        ay = 1.4 * dy - 0.9 * obs.velocity[1]
        obs = sim.step((max(-1.0, min(1.0, ax)), max(-1.0, min(1.0, ay))))
    assert obs.distance < 0.4, obs.distance


def test_agent_simulator_is_seed_reproducible():
    a = MujocoAgentSimulator().reset(seed=11)
    b = MujocoAgentSimulator().reset(seed=11)
    assert a.position == b.position and a.target == b.target


def test_the_reference_compiles_realized_geometry_with_exact_identity_and_mass():
    import numpy as np

    from core.worlds.mujoco_backend import world_to_mjcf
    from core.worlds.physics import Body, PhysicsWorld

    world = PhysicsWorld(gravity=-4.2, dt=0.013)
    world.add_body(Body("plane", "plane", (0, 0, 99), (0, 0, 0), mass=0, plane_height=-2.5))
    rotation = [math.cos(0.3), 0.0, 0.0, math.sin(0.3)]
    box = world.add_body(Body(
        "box & fixture", "box", (1.003422169, 3.0, 0.7), (0, 0, 0), mass=3.5,
        half_extents=(0.233333333, 0.8, 0.35), oriented=True, orientation=rotation, friction=0.26,
    ))
    world.add_body(Body(
        "locked", "sphere", (-2, 1, 1), (0, 0, 0), mass=8.5, radius=0.28, angular_locked=True,
    ))
    model = mujoco.MjModel.from_xml_string(world_to_mjcf(world))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    geom = model.geom(box.body_id)
    body = model.body(int(geom.bodyid[0]))
    assert body.mass[0] == pytest.approx(3.5)
    assert np.allclose(geom.size, box.half_extents, rtol=0, atol=1e-12)
    assert np.allclose(data.geom_xpos[geom.id], box.position, rtol=0, atol=1e-12)
    assert np.allclose(data.geom_xmat[geom.id].reshape(3, 3), box.rotation_matrix())
    assert geom.friction[0] == pytest.approx(0.26)
    assert data.geom_xpos[model.geom("plane").id, 2] == pytest.approx(-2.5)
    assert model.body("native:locked").dofnum[0] == 3
    assert model.opt.timestep == pytest.approx(0.013)
    assert model.opt.gravity[2] == pytest.approx(-4.2)
