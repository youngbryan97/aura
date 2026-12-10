"""core/worlds/mujoco_backend.py
──────────────────────────────
MuJoCo-backed high-fidelity simulation for Aura's worlds.

Two integration seams, both honest about what MuJoCo adds (full 6-DoF
rigid-body dynamics with oriented boxes, soft contacts, and a mature
constraint solver) versus the native engine (exact, digest-stable,
dependency-free):

1. ``MujocoAgentSimulator`` implements the existing
   ``SimulatorInterface`` (reset/step toward a target with 2D force
   actions), so every trainer written against the local 2D simulator
   can run on MuJoCo unchanged — the promise simulator_bridge made.
2. ``world_to_mjcf`` compiles the current native scene into MJCF. The
   same exporter serves generated blueprints and lets a second engine
   corroborate sensing against actual authored or moved objects.

MuJoCo is optional: ``mujoco_available()`` gates everything, and the
native engine remains the canonical, digest-stable substrate.
"""
from __future__ import annotations

import hashlib
import math
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable
from typing import TYPE_CHECKING, Any

import numpy as np

from core.embodiment.simulator_bridge import SimObservation, SimulatorInterface
from core.worlds.generation import WorldBlueprint
from core.worlds.physics import Body, PhysicsError, PhysicsWorld

if TYPE_CHECKING:
    from core.worlds.embodied import EmbodiedAgent

_MUJOCO_ERRORS = (ImportError, AttributeError, RuntimeError, TypeError, ValueError)


def mujoco_available() -> bool:
    try:
        import mujoco  # noqa: F401

        return True
    # not a failure: the module is optional here, and its absence is the answer.
    except ImportError:
        return False


def _vector(values: Iterable[float]) -> str:
    return " ".join(format(float(value), ".17g") for value in values)


def _body_name(body: Body) -> str:
    return f"native:{body.body_id}"


def world_to_mjcf(world: PhysicsWorld, *, excluded: frozenset[str] = frozenset()) -> str:
    """Compile realized geometry, including frame, mass, and body constraints."""
    scene = ET.Element("mujoco", model="aura_world")
    ET.SubElement(scene, "compiler", alignfree="false", fusestatic="false")
    ET.SubElement(scene, "option", timestep=_vector((world.dt,)), gravity=_vector(world.gravity))
    shapes = ET.SubElement(scene, "worldbody")
    for key, body in sorted(world.bodies.items()):
        if key in excluded:
            continue
        position = (0.0, 0.0, body.plane_height) if body.shape == "plane" else body.position
        frame = ET.SubElement(shapes, "body", name=_body_name(body), pos=_vector(position))
        if body.oriented or body.shape == "sphere":
            frame.set("quat", _vector(body.orientation))
        if not body.is_static:
            if body.rotates:
                ET.SubElement(frame, "freejoint")
            else:
                # The native body can translate in all world axes even if
                # its orientation is locked. MJCF joint axes are body-local.
                axes = body.rotation_matrix().T if body.oriented or body.shape == "sphere" else np.eye(3)
                for axis in axes.T:
                    ET.SubElement(frame, "joint", type="slide", axis=_vector(axis))
        if body.shape == "sphere":
            dimensions = (body.radius,)
        elif body.shape == "box":
            dimensions = body.half_extents
        else:
            dimensions = (0.0, 0.0, 1.0)
        geom = ET.SubElement(
            frame, "geom", name=body.body_id, type=body.shape, size=_vector(dimensions),
            friction=_vector((body.friction, 0.005, 0.0001)),
        )
        if not body.is_static:
            geom.set("mass", _vector((body.mass,)))
    return ET.tostring(scene, encoding="unicode")


def blueprint_to_mjcf(blueprint: WorldBlueprint, *, terrain_columns: int = 8) -> str:
    """Use exactly the same realized terrain and props as the native engine."""
    return world_to_mjcf(blueprint.to_physics_world(terrain_columns=terrain_columns))


def _reference_scene(world: PhysicsWorld, *, excluded: frozenset[str] = frozenset()) -> tuple[Any, Any, str]:
    if not mujoco_available():
        raise PhysicsError("mujoco is not installed")
    import mujoco

    xml = world_to_mjcf(world, excluded=excluded)
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    for body in world.bodies.values():
        if body.is_static or body.body_id in excluded:
            continue
        first_joint = model.body(_body_name(body)).jntadr[0]
        start = int(model.jnt_dofadr[first_joint])
        data.qvel[start:start + 3] = body.velocity
        if body.rotates:
            data.qvel[start + 3:start + 6] = body.rotation_matrix().T @ body.angular_velocity
    mujoco.mj_forward(model, data)
    return model, data, hashlib.sha256(xml.encode("utf-8")).hexdigest()


def cross_check_look(
    agent: EmbodiedAgent, *, rays: int, max_distance: float, checkpoint: Callable[[], None],
) -> dict[str, Any]:
    """Compare both engines' rays on the same immutable hosted scene."""
    from core.worlds.embodied import RayHit

    observations = agent.look(rays=rays, max_distance=max_distance)
    checkpoint()
    if not mujoco_available():
        return {"observations": observations, "reference": {"engine": "mujoco", "available": False}}
    import mujoco

    excluded = frozenset(body_id for body_id in (agent.state.agent_id, agent.state.held_body)
                         if body_id is not None)
    model, data, scene = _reference_scene(agent.world, excluded=excluded)
    origin = agent.body.position.copy()
    geom = np.empty(1, dtype=np.int32)
    mismatches = []
    for index, ((_, direction), row) in enumerate(zip(agent.look_directions(rays), observations, strict=True)):
        checkpoint()
        distance = mujoco.mj_ray(model, data, origin, np.asarray(direction), None, True, -1, geom)
        other = None
        if 1e-9 < distance <= max_distance:
            other = RayHit(model.geom(int(geom[0])).name, float(distance),
                           (origin + distance * np.asarray(direction)).tolist()).to_dict()
        row["reference_hit"] = other
        native = row["hit"]
        if native is None or other is None:
            agrees = native is other
        else:
            agrees = (native["body_id"] == other["body_id"]
                      and math.isclose(native["distance"], other["distance"], abs_tol=1e-6, rel_tol=0.0))
        if not agrees:
            mismatches.append(index)
    return {"observations": observations, "reference": {
        "engine": "mujoco", "available": True, "version": mujoco.__version__, "scene_sha256": scene,
        "tick": agent.world.tick, "origin": origin.tolist(), "yaw": agent.state.yaw,
        "rays": rays, "mismatched_rays": mismatches,
    }}


def simulate_blueprint(
    blueprint: WorldBlueprint, *, seconds: float = 2.0
) -> dict[str, Any]:
    """Run the same realized blueprint in the independent engine."""
    model, data, _ = _reference_scene(blueprint.to_physics_world())
    import mujoco

    steps = max(1, int(seconds / model.opt.timestep))
    for _ in range(steps):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)
    poses = {}
    for entity in blueprint.entities:
        name = str(entity["entity_id"])
        geom = model.geom(name)
        poses[name] = [round(float(v), 5) for v in data.geom_xpos[geom.id]]
    return {
        "engine": "mujoco",
        "timestep": float(model.opt.timestep),
        "steps": steps,
        "bodies": poses,
    }


class MujocoAgentSimulator(SimulatorInterface):
    """SimulatorInterface on MuJoCo: a force-actuated ball seeking a
    target on a plane — drop-in high-fidelity replacement for the
    LocalPhysics2DSimulator."""

    _XML = """
    <mujoco model="aura_agent_sim">
      <option timestep="0.01" gravity="0 0 -9.81"/>
      <worldbody>
        <geom name="floor" type="plane" size="0 0 1" friction="0.4 0.005 0.0001"/>
        <body name="agent" pos="0 0 0.2">
          <freejoint/>
          <geom type="sphere" size="0.2" mass="1.0"/>
        </body>
      </worldbody>
    </mujoco>
    """

    def __init__(self, *, force_scale: float = 6.0):
        if not mujoco_available():
            raise PhysicsError("mujoco is not installed")
        import mujoco

        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_string(self._XML)
        self.data = mujoco.MjData(self.model)
        self.force_scale = float(force_scale)
        self.target = np.array([1.0, 1.0], dtype=np.float64)

    def reset(self, seed: int = 0) -> SimObservation:
        rng = np.random.default_rng(seed)
        self._mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[0:2] = rng.uniform(-1.0, 1.0, size=2)
        self.target = rng.uniform(-1.0, 1.0, size=2)
        self._mujoco.mj_forward(self.model, self.data)
        return self._obs()

    def step(self, action: tuple[float, float]) -> SimObservation:
        fx = float(np.clip(action[0], -1.0, 1.0)) * self.force_scale
        fy = float(np.clip(action[1], -1.0, 1.0)) * self.force_scale
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise PhysicsError("action must be finite")
        self.data.xfrc_applied[1, 0] = fx
        self.data.xfrc_applied[1, 1] = fy
        self._mujoco.mj_step(self.model, self.data)
        return self._obs()

    def _obs(self) -> SimObservation:
        position = (float(self.data.qpos[0]), float(self.data.qpos[1]))
        velocity = (float(self.data.qvel[0]), float(self.data.qvel[1]))
        distance = float(math.hypot(
            position[0] - self.target[0], position[1] - self.target[1]))
        return SimObservation(
            position=position,
            velocity=velocity,
            target=(float(self.target[0]), float(self.target[1])),
            distance=distance,
        )
