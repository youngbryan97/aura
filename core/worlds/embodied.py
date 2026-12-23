"""core/worlds/embodied.py
───────────────────────
An embodied agent inside Aura's physics worlds.

This closes the perception–action loop the wishlist calls "robust
perception and embodiment" and "high-level task execution": a body with
real dynamics, senses that measure the world (raycasts, proprioception),
effectors that change it (locomotion, jumping, grasping, throwing), and
a navigator that plans over generated terrain and reports success or
failure honestly.

Everything stays deterministic: rays are exact analytic intersections,
locomotion is force-based through the same physics step as every other
body, and A* checks walking edges against the realized static scene.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np

from core.cognition.swept_boxes import ray_box_distance
from core.worlds.generation import WorldBlueprint
from core.worlds.physics import Body, PhysicsError, PhysicsWorld
from core.worlds.walking_geometry import WalkingGeometry

AGENT_RADIUS = 0.45
AGENT_MASS = 60.0
_WALK_ACCEL = 24.0  # m/s² of drive while grounded
_AIR_ACCEL = 4.0  # weak air control
_MAX_WALK_SPEED = 3.0  # m/s horizontal
_JUMP_SPEED = 4.5  # m/s vertical
_GROUND_EPSILON = 0.12
_GRASP_RANGE = 1.6
_GRASP_MAX_MASS = 20.0
_MAX_WALK_TICKS = 6_000
_MAX_NAV_TICKS = 36_000  # 5 simulated minutes at 120 Hz
_WAYPOINT_RADIUS = 0.6


@dataclass
class RayHit:
    body_id: str
    distance: float
    point: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "body_id": self.body_id,
            "distance": round(self.distance, 6),
            "point": [round(p, 6) for p in self.point],
        }


@dataclass
class AgentState:
    agent_id: str
    yaw: float = 0.0  # radians, 0 = +x
    held_body: str | None = None
    last_navigation: dict[str, Any] = field(default_factory=dict)


class EmbodiedAgent:
    """A dynamic body plus senses and effectors, bound to one world."""

    def __init__(
        self, world: PhysicsWorld, blueprint: WorldBlueprint | None, agent_id: str = "agent"
    ):
        self.world = world
        self.blueprint = blueprint
        self.state = AgentState(agent_id=agent_id)

    # ── lifecycle ──────────────────────────────────────────────

    @classmethod
    def spawn(
        cls,
        world: PhysicsWorld,
        blueprint: WorldBlueprint | None,
        *,
        agent_id: str = "agent",
        position: tuple[float, float, float] | None = None,
    ) -> EmbodiedAgent:
        if agent_id in world.bodies:
            raise PhysicsError(f"body '{agent_id}' already exists in this world")
        if position is None:
            spawn = blueprint.spawn_point if blueprint else [0.0, 0.0, 1.0]
            position = (spawn[0], spawn[1], spawn[2] + AGENT_RADIUS)
        world.add_body(
            Body(
                body_id=agent_id,
                shape="sphere",
                position=np.asarray(position, dtype=np.float64),
                velocity=np.zeros(3, dtype=np.float64),
                mass=AGENT_MASS,
                radius=AGENT_RADIUS,
                restitution=0.0,
                friction=0.9,
                # A body, not a ball: locomotion must not spin it into an
                # uncontrolled rolling sphere under contact friction.
                angular_locked=True,
            )
        )
        return cls(world, blueprint, agent_id)

    @property
    def body(self) -> Body:
        return self.world.body(self.state.agent_id)

    # ── proprioception ─────────────────────────────────────────

    def grounded(self) -> bool:
        """Couple movement to measured support, with a small floor probe for locomotion."""
        if self.world.has_upward_contact(self.state.agent_id):
            return True
        hit = self.raycast(direction=(0.0, 0.0, -1.0), max_distance=AGENT_RADIUS + _GROUND_EPSILON)
        return hit is not None

    def proprioception(self) -> dict[str, Any]:
        body = self.body
        return {
            "agent_id": self.state.agent_id,
            "position": [round(float(x), 4) for x in body.position],
            "velocity": [round(float(x), 4) for x in body.velocity],
            "speed": round(float(np.linalg.norm(body.velocity)), 4),
            "yaw": round(self.state.yaw, 4),
            "grounded": self.grounded(),
            "holding": self.state.held_body,
        }

    # ── exteroception: exact analytic raycasts ─────────────────

    def raycast(
        self,
        *,
        direction: tuple[float, float, float],
        max_distance: float = 50.0,
        origin: tuple[float, float, float] | None = None,
    ) -> RayHit | None:
        d = np.asarray(direction, dtype=np.float64)
        if d.shape != (3,) or not np.all(np.isfinite(d)):
            raise PhysicsError("ray direction must be a finite 3-vector")
        max_distance = float(max_distance)
        if not math.isfinite(max_distance) or max_distance <= 0.0:
            raise PhysicsError("ray max_distance must be finite and positive")
        norm = float(np.linalg.norm(d))
        if norm <= 1e-12:
            raise PhysicsError("ray direction must be nonzero")
        d = d / norm
        o = (
            np.asarray(origin, dtype=np.float64)
            if origin is not None
            else self.body.position.copy()
        )
        if o.shape != (3,) or not np.all(np.isfinite(o)):
            raise PhysicsError("ray origin must be a finite 3-vector")

        best: RayHit | None = None
        for key in sorted(self.world.bodies):
            if key == self.state.agent_id or key == self.state.held_body:
                continue
            body = self.world.bodies[key]
            t = self._intersect(o, d, body)
            if t is not None and 1e-9 < t <= max_distance:
                if best is None or t < best.distance:
                    point = o + t * d
                    best = RayHit(key, float(t), [float(p) for p in point])
        return best

    @staticmethod
    def _intersect(o: np.ndarray, d: np.ndarray, body: Body) -> float | None:
        if body.shape == "sphere":
            oc = o - body.position
            b = float(oc @ d)
            c = float(oc @ oc) - body.radius**2
            disc = b * b - c
            if disc < 0.0:
                return None
            root = math.sqrt(disc)
            near, far = -b - root, -b + root
            return near if near > 0.0 else far if far > 0.0 else None
        if body.shape == "plane":
            if abs(d[2]) < 1e-12:
                return None
            t = (body.plane_height - o[2]) / d[2]
            return t if t > 0.0 else None
        if body.shape == "box":
            local = o - body.position
            if body.oriented:
                to_local = body.rotation_matrix().T
                local, d = to_local @ local, to_local @ d
            struck: float | None = ray_box_distance(local, d, body.half_extents)
            return struck
        return None

    def look(self, *, rays: int = 8, max_distance: float = 30.0) -> list[dict[str, Any]]:
        """A horizontal sweep of rays around the current yaw — a cheap,
        exact depth scan of the surroundings."""
        if isinstance(rays, bool) or not isinstance(rays, int) or not 1 <= rays <= 64:
            raise PhysicsError("look rays must be an integer in [1, 64]")
        if not math.isfinite(max_distance) or not 0.0 < max_distance <= 1_000.0:
            raise PhysicsError("look max_distance must be finite and in (0, 1000]")
        observations = []
        for angle, direction in self.look_directions(rays):
            hit = self.raycast(direction=direction, max_distance=max_distance)
            observations.append(
                {
                    "bearing": round(angle, 4),
                    "hit": hit.to_dict() if hit else None,
                }
            )
        return observations

    def look_directions(self, rays: int) -> list[tuple[float, tuple[float, float, float]]]:
        bearings = (self.state.yaw + (i - rays // 2) * (math.pi / rays) for i in range(rays))
        return [(angle, (math.cos(angle), math.sin(angle), 0.0)) for angle in bearings]

    # ── effectors ──────────────────────────────────────────────

    def walk(
        self, *, heading: float | None = None, ticks: int = 1,
        checkpoint: Callable[[], None] | None = None,
    ) -> None:
        """Drive toward ``heading`` (radians) for ``ticks`` physics steps.
        Force-based: acceleration is applied through velocity like any
        other dynamics, capped at walking speed, weak in the air."""
        if heading is not None:
            if not math.isfinite(heading):
                raise PhysicsError("walk heading must be finite")
            self.state.yaw = float(heading)
        if (
            isinstance(ticks, bool)
            or not isinstance(ticks, int)
            or not 1 <= ticks <= _MAX_WALK_TICKS
        ):
            raise PhysicsError(f"walk ticks must be an integer in [1, {_MAX_WALK_TICKS}]")
        heading_vector = np.array([math.cos(self.state.yaw), math.sin(self.state.yaw)])
        for _ in range(ticks):
            if checkpoint is not None:
                checkpoint()
            accel = _WALK_ACCEL if self.grounded() else _AIR_ACCEL
            self._drive_tick(heading_vector * accel * self.world.dt)

    def _drive_tick(self, velocity_change: np.ndarray) -> None:
        body = self.body
        body.velocity[:2] += velocity_change
        speed = float(np.linalg.norm(body.velocity[:2]))
        if speed > _MAX_WALK_SPEED:
            body.velocity[:2] *= _MAX_WALK_SPEED / speed
        body.sleeping = False
        body.still_ticks = 0
        self.world.step()
        self._carry_held_body()

    def _approach_tick(self, waypoint: np.ndarray) -> None:
        """Use current position and velocity to stay within the braking distance."""
        body = self.body
        offset = waypoint - body.position[:2]
        distance = float(np.linalg.norm(offset))
        dt = self.world.dt
        accel = _WALK_ACCEL if self.grounded() else _AIR_ACCEL
        desired = np.zeros(2)
        if distance > 0.0:
            self.state.yaw = math.atan2(float(offset[1]), float(offset[0]))
            speed = min(_MAX_WALK_SPEED, math.sqrt(2.0 * accel * distance), distance / dt)
            desired = offset * (speed / distance)
        change = desired - body.velocity[:2]
        magnitude = float(np.linalg.norm(change))
        if magnitude > accel * dt:
            change *= accel * dt / magnitude
        self._drive_tick(change)

    def jump(self) -> bool:
        if not self.grounded():
            return False
        body = self.body
        body.velocity[2] = _JUMP_SPEED
        body.sleeping = False
        return True

    def grasp_candidates(
        self, *, checkpoint: Callable[[], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Sense the current bodies that satisfy the same contact check as grasp."""
        if self.state.held_body is not None:
            return []
        candidates = []
        for target in self.world.bodies.values():
            if checkpoint is not None:
                checkpoint()
            if target.is_static or target.mass > _GRASP_MAX_MASS:
                continue
            hit = self._grasp_contact(target)
            if hit is not None:
                candidates.append((hit.distance, target.body_id, hit))
        return [hit.to_dict() for _, _, hit in sorted(candidates)]

    def _grasp_contact(self, target: Body) -> RayHit | None:
        origin = self.body.position
        offset = target.position - origin
        gap = float(np.linalg.norm(offset))
        if target.body_id == self.state.agent_id or not 1e-9 < gap <= _GRASP_RANGE:
            return None
        direction = offset / gap
        distance = self._intersect(origin, direction, target)
        if distance is None or not 1e-9 < distance <= gap:
            return None
        for body in self.world.bodies.values():
            if body.body_id in (self.state.agent_id, target.body_id):
                continue
            blocker = self._intersect(origin, direction, body)
            if blocker is not None and 0.0 < blocker <= distance:
                return None
        contact = origin + direction * distance
        return RayHit(target.body_id, distance, contact.tolist())

    def grasp(self, body_id: str) -> bool:
        """Pick up a nearby, light, dynamic body with a clear approach ray."""
        if self.state.held_body is not None:
            raise PhysicsError(f"already holding '{self.state.held_body}'")
        target = self.world.body(body_id)
        if target.is_static:
            raise PhysicsError(f"'{body_id}' is static")
        if target.mass > _GRASP_MAX_MASS:
            raise PhysicsError(f"'{body_id}' is too heavy to carry")
        if self._grasp_contact(target) is None:
            return False
        self.state.held_body = body_id
        self._carry_held_body()
        return True

    def throw(self, *, speed: float = 6.0, pitch: float = 0.35) -> str:
        """Release the held body with a velocity along the current yaw."""
        if self.state.held_body is None:
            raise PhysicsError("not holding anything")
        speed = float(speed)
        pitch = float(pitch)
        if not math.isfinite(speed) or not 0.0 <= speed <= 25.0:
            raise PhysicsError("throw speed must be finite and in [0, 25]")
        if not math.isfinite(pitch) or not -math.pi / 2.0 <= pitch <= math.pi / 2.0:
            raise PhysicsError("throw pitch must be finite and in [-pi/2, pi/2]")
        held = self.world.body(self.state.held_body)
        held.velocity = (
            np.array(
                [
                    math.cos(self.state.yaw) * math.cos(pitch) * speed,
                    math.sin(self.state.yaw) * math.cos(pitch) * speed,
                    math.sin(pitch) * speed,
                ]
            )
            + self.body.velocity
        )
        held.sleeping = False
        held.still_ticks = 0
        released = self.state.held_body
        self.state.held_body = None
        return released

    def _carry_held_body(self) -> None:
        if self.state.held_body is None:
            return
        held = self.world.body(self.state.held_body)
        offset = np.array([math.cos(self.state.yaw), math.sin(self.state.yaw), 0.4]) * (
            AGENT_RADIUS + held.radius + 0.1
        )
        held.position = self.body.position + offset
        held.velocity = self.body.velocity.copy()
        held.sleeping = False

    # ── navigation: plan on the heightfield, walk the plan ─────

    def plan_path(
        self, target_xy: tuple[float, float], *, checkpoint: Callable[[], None] | None = None,
    ) -> list[tuple[float, float]] | None:
        """Return walking waypoints checked against the current static scene."""
        return self._plan_path(target_xy, WalkingGeometry(self.world, self.body), checkpoint=checkpoint)

    def _plan_path(
        self, target_xy: tuple[float, float], geometry: WalkingGeometry, *, checkpoint: Callable[[], None] | None,
    ) -> list[tuple[float, float]] | None:
        if self.blueprint is None:
            raise PhysicsError("navigation needs a generated world (no blueprint)")
        size = self.blueprint.size
        target = np.asarray(target_xy, dtype=np.float64)
        if target.shape != (2,) or not np.all(np.isfinite(target)):
            raise PhysicsError("navigation target must be a finite 2-vector")
        lower, upper = -size / 2.0, size / 2.0
        if not (lower <= target[0] < upper and lower <= target[1] < upper):
            raise PhysicsError(f"navigation target must lie inside world bounds [{lower}, {upper})")
        here = float(self.body.position[0]), float(self.body.position[1])
        wanted = float(target[0]), float(target[1])
        if not (lower <= here[0] < upper and lower <= here[1] < upper):
            return None

        def to_grid(point: tuple[float, float]) -> tuple[int, int]:
            return int(point[0] - lower), int(point[1] - lower)

        first, last = to_grid(here), to_grid(wanted)
        # The measured start and requested end have their own vertices.
        # This allows a detour even when a small obstacle divides one cell.
        start, goal = (-1, 0), (-1, 1)

        def position(cell: tuple[int, int]) -> tuple[float, float]:
            if cell == start:
                return here
            if cell == goal:
                return wanted
            return cell[0] + lower + 0.5, cell[1] + lower + 0.5

        @cache
        def support(cell: tuple[int, int]) -> float:
            top: float = geometry.support(position(cell))
            return top

        def nearby(cell: tuple[int, int]) -> list[tuple[int, int]]:
            i, j = cell
            return [(x, y) for x, y in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1))
                    if 0 <= x < size and 0 <= y < size]

        finish = {last, *nearby(last)}
        frontier = [(math.dist(here, wanted), 0.0, start)]
        came_from: dict[tuple[int, int], tuple[int, int]] = {}
        cost = {start: 0.0}
        while frontier:
            if checkpoint is not None:
                checkpoint()
            _, paid, current = heapq.heappop(frontier)
            if paid != cost[current]:
                continue
            if current == goal:
                break
            if current == start:
                neighbors = [first, *nearby(first)]
                if first in finish:
                    neighbors.insert(0, goal)
            else:
                neighbors = nearby(current)
                if current in finish:
                    neighbors.insert(0, goal)
            a = position(current)
            for neighbor in neighbors:
                b = position(neighbor)
                horizontal = math.dist(a, b)
                if paid + horizontal >= cost.get(neighbor, math.inf):
                    continue
                climb = geometry.crossing(a, b, support(current), support(neighbor))
                if climb is None:
                    continue
                new_cost = paid + horizontal + climb
                if new_cost >= cost.get(neighbor, math.inf):
                    continue
                cost[neighbor] = new_cost
                came_from[neighbor] = current
                heapq.heappush(frontier, (new_cost + math.dist(b, wanted), new_cost, neighbor))
        if goal not in came_from:
            return None
        path = []
        node = goal
        while node != start:
            path.append(position(node))
            node = came_from[node]
        return path[::-1]

    def navigate_to(
        self,
        target_xy: tuple[float, float],
        *,
        tolerance: float = 1.0,
        max_ticks: int = _MAX_NAV_TICKS,
        checkpoint: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        """Walk to a supported stop in the requested radius within the tick budget."""
        if (
            isinstance(max_ticks, bool)
            or not isinstance(max_ticks, int)
            or not 1 <= max_ticks <= _MAX_NAV_TICKS
        ):
            raise PhysicsError(f"navigation max_ticks must be an integer in [1, {_MAX_NAV_TICKS}]")
        tolerance = float(tolerance)
        if not math.isfinite(tolerance) or not 0.0 < tolerance <= 10.0:
            raise PhysicsError("navigation tolerance must be finite and in (0, 10]")
        geometry = WalkingGeometry(self.world, self.body)
        path = self._plan_path(target_xy, geometry, checkpoint=checkpoint)
        if path is None:
            result = {"status": "no_path", "target": list(target_xy), "ticks_used": 0}
            self.state.last_navigation = result
            return result

        ticks_used = 0
        waypoint_index = 0
        target = np.array([target_xy[0], target_xy[1]])
        while True:
            if checkpoint is not None:
                checkpoint()
            body = self.body
            position = body.position[:2]
            distance = float(np.linalg.norm(position - target))
            if (distance <= tolerance and self.world.is_at_rest(body.body_id)
                    and self._has_arrival_support(body)):
                result = {
                    "status": "reached",
                    "target": list(target_xy),
                    "ticks_used": ticks_used,
                    "final_distance": round(distance, 4),
                }
                self.state.last_navigation = result
                return result
            if ticks_used == max_ticks:
                break
            while (
                waypoint_index < len(path) - 1
                and float(np.linalg.norm(position - np.array(path[waypoint_index])))
                < _WAYPOINT_RADIUS
            ):
                following = path[waypoint_index + 1]
                a = float(position[0]), float(position[1])
                if geometry.crossing(a, following, geometry.support(a), geometry.support(following)) is None:
                    break
                waypoint_index += 1
            self._approach_tick(np.asarray(path[waypoint_index]))
            ticks_used += 1
        result = {
            "status": "timed_out",
            "target": list(target_xy),
            "ticks_used": ticks_used,
            "final_distance": round(float(np.linalg.norm(self.body.position[:2] - target)), 4),
        }
        self.state.last_navigation = result
        return result

    def _has_arrival_support(self, body: Body) -> bool:
        """Use a measured support contact or an exactly touching surface at spawn."""
        if self.raycast(direction=(0.0, 0.0, -1.0), max_distance=math.nextafter(body.radius, math.inf)):
            return True
        return self.world.has_upward_contact(body.body_id, include_unrecorded=True)
