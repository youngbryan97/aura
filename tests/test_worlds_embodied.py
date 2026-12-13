"""Embodied agent + counterfactual forking verification.

Raycasts are checked against analytic intersection distances; locomotion,
navigation, grasping, and forking are checked by observable outcome.
"""

from __future__ import annotations

import math

import pytest

import core.worlds.hosting as hosting
from core.worlds import (
    Body,
    EmbodiedAgent,
    PhysicsError,
    PhysicsWorld,
    generate_world,
)
from core.worlds.embodied import AGENT_RADIUS


def _flat_world() -> PhysicsWorld:
    world = PhysicsWorld(dt=1.0 / 120.0)
    world.add_body(
        Body(
            body_id="ground",
            shape="plane",
            position=(0, 0, 0),
            velocity=(0, 0, 0),
            mass=0.0,
            plane_height=0.0,
            restitution=0.1,
            friction=0.9,
        )
    )
    return world


def _spawned(world=None) -> EmbodiedAgent:
    world = world or _flat_world()
    return EmbodiedAgent.spawn(world, None, position=(0, 0, AGENT_RADIUS))


# ── Exact senses ─────────────────────────────────────────────────


def test_raycast_sphere_distance_is_analytic():
    world = _flat_world()
    world.add_body(
        Body(
            body_id="ball",
            shape="sphere",
            position=(5, 0, AGENT_RADIUS),
            velocity=(0, 0, 0),
            mass=1.0,
            radius=0.5,
        )
    )
    agent = _spawned(world)
    hit = agent.raycast(direction=(1, 0, 0))
    assert hit is not None and hit.body_id == "ball"
    assert hit.distance == pytest.approx(5.0 - 0.5, abs=1e-9)


def test_raycast_box_and_plane_distances():
    world = _flat_world()
    world.add_body(
        Body(
            body_id="wall",
            shape="box",
            position=(0, 4, 1),
            velocity=(0, 0, 0),
            mass=0.0,
            half_extents=(3, 0.5, 1),
        )
    )
    agent = _spawned(world)
    hit = agent.raycast(direction=(0, 1, 0))
    assert hit is not None and hit.body_id == "wall"
    assert hit.distance == pytest.approx(3.5, abs=1e-9)

    down = agent.raycast(direction=(0, 0, -1))
    assert down is not None and down.body_id == "ground"
    assert down.distance == pytest.approx(AGENT_RADIUS, abs=1e-6)


def test_raycast_reports_nearest_and_misses_honestly():
    world = _flat_world()
    world.add_body(
        Body(
            body_id="near",
            shape="sphere",
            position=(3, 0, AGENT_RADIUS),
            velocity=(0, 0, 0),
            mass=1.0,
            radius=0.4,
        )
    )
    world.add_body(
        Body(
            body_id="far",
            shape="sphere",
            position=(8, 0, AGENT_RADIUS),
            velocity=(0, 0, 0),
            mass=1.0,
            radius=0.4,
        )
    )
    agent = _spawned(world)
    assert agent.raycast(direction=(1, 0, 0)).body_id == "near"
    assert agent.raycast(direction=(-1, 0, 0)) is None
    with pytest.raises(PhysicsError):
        agent.raycast(direction=(0, 0, 0))


def test_look_returns_bearing_sweep():
    world = _flat_world()
    world.add_body(
        Body(
            body_id="pillar",
            shape="box",
            position=(4, 0, 1),
            velocity=(0, 0, 0),
            mass=0.0,
            half_extents=(0.3, 0.3, 1),
        )
    )
    agent = _spawned(world)
    scan = agent.look(rays=9)
    assert len(scan) == 9
    hits = [entry for entry in scan if entry["hit"]]
    assert any(entry["hit"]["body_id"] == "pillar" for entry in hits)

    with pytest.raises(PhysicsError, match=r"\[1, 64\]"):
        agent.look(rays=0)
    with pytest.raises(PhysicsError, match="finite"):
        agent.raycast(direction=(float("nan"), 0.0, 0.0))


# ── Proprioception + locomotion ──────────────────────────────────


def test_agent_is_grounded_and_walks_where_told():
    agent = _spawned()
    assert agent.grounded()
    agent.walk(heading=0.0, ticks=240)  # 2 seconds east
    state = agent.proprioception()
    assert state["position"][0] > 2.0
    assert abs(state["position"][1]) < 0.2
    assert state["speed"] <= 3.01  # walk speed cap holds

    with pytest.raises(PhysicsError, match="walk ticks"):
        agent.walk(ticks=6001)
    with pytest.raises(PhysicsError, match="heading"):
        agent.walk(heading=float("inf"))


def test_jump_only_from_ground():
    agent = _spawned()
    assert agent.jump() is True
    agent.world.step(10)
    assert not agent.grounded()
    assert agent.jump() is False  # no double jump


# ── Grasp and throw ──────────────────────────────────────────────


def test_grasp_carry_throw_cycle():
    world = _flat_world()
    world.add_body(
        Body(
            body_id="rock",
            shape="sphere",
            position=(1.0, 0, 0.3),
            velocity=(0, 0, 0),
            mass=2.0,
            radius=0.3,
        )
    )
    agent = _spawned(world)
    assert agent.grasp("rock") is True
    agent.walk(heading=0.0, ticks=120)
    rock = world.body("rock")
    # Carried: the rock moved with the agent.
    assert float(rock.position[0]) > 1.5
    released = agent.throw(speed=8.0, pitch=0.4)
    assert released == "rock"
    assert agent.state.held_body is None
    assert float(rock.velocity[0]) > 3.0 and float(rock.velocity[2]) > 1.0


def test_grasp_limits_are_enforced():
    world = _flat_world()
    world.add_body(
        Body(
            body_id="anvil",
            shape="sphere",
            position=(1.0, 0, 0.5),
            velocity=(0, 0, 0),
            mass=500.0,
            radius=0.5,
        )
    )
    world.add_body(
        Body(
            body_id="distant",
            shape="sphere",
            position=(9.0, 0, 0.3),
            velocity=(0, 0, 0),
            mass=1.0,
            radius=0.3,
        )
    )
    agent = _spawned(world)
    with pytest.raises(PhysicsError):
        agent.grasp("anvil")  # too heavy
    assert agent.grasp("distant") is False  # out of range
    with pytest.raises(PhysicsError):
        agent.grasp("ground")  # static
    with pytest.raises(PhysicsError):
        agent.throw()  # holding nothing


def test_throw_and_navigation_bounds_are_rejected_not_clamped():
    world = _flat_world()
    world.add_body(
        Body(
            body_id="rock",
            shape="sphere",
            position=(1.0, 0, 0.3),
            velocity=(0, 0, 0),
            mass=2.0,
            radius=0.3,
        )
    )
    agent = _spawned(world)
    assert agent.grasp("rock")
    with pytest.raises(PhysicsError, match="throw speed"):
        agent.throw(speed=26.0)

    blueprint = generate_world(3, size=16, theme="plains")
    navigator = EmbodiedAgent.spawn(blueprint.to_physics_world(), blueprint)
    with pytest.raises(PhysicsError, match="world bounds"):
        navigator.navigate_to((100.0, 0.0))
    with pytest.raises(PhysicsError, match="max_ticks"):
        navigator.navigate_to((1.0, 1.0), max_ticks=36_001)


# ── Navigation ───────────────────────────────────────────────────


def test_navigation_reaches_target_on_generated_terrain():
    blueprint = generate_world(21, size=24, theme="plains")
    world = blueprint.to_physics_world()
    agent = EmbodiedAgent.spawn(world, blueprint)
    outcome = agent.navigate_to((6.0, 5.0), tolerance=1.2, max_ticks=24000)
    assert outcome["status"] == "reached", outcome
    position = agent.proprioception()["position"]
    assert math.hypot(position[0] - 6.0, position[1] - 5.0) <= 1.5


def test_navigation_reports_no_path_honestly():
    blueprint = generate_world(5, size=16, theme="plains")
    # The generated mesh samples alternate rows at this resolution.
    # Put the cliff in a column that exists in the realized world.
    for row in range(16):
        blueprint.heightfield[11][row] = 50.0
    world = blueprint.to_physics_world()
    agent = EmbodiedAgent.spawn(world, blueprint, position=(0, 0, AGENT_RADIUS + 0.2))
    outcome = agent.navigate_to((6.5, 0.0), max_ticks=2000)
    assert outcome["status"] == "no_path"


# ── Hosted embodiment + forking ──────────────────────────────────


@pytest.fixture
def host(tmp_path):
    yield hosting.reset_world_host_for_tests(tmp_path / "worlds")
    hosting.reset_world_host_for_tests(tmp_path / "unused")


async def test_hosted_agent_survives_restart(host, tmp_path):
    await host.create_world("home", seed=9, size=16, theme="plains")
    spawned = await host.spawn_agent("home", "aura")
    await host.agent_command("home", "aura", "walk", heading=0.0, ticks=120)
    moved = await host.agent_command("home", "aura", "proprioception")

    reloaded = hosting.reset_world_host_for_tests(tmp_path / "worlds")
    state = await reloaded.agent_command("home", "aura", "proprioception")
    assert state["position"] == moved["position"]
    assert state["position"][0] > spawned["position"][0]


async def test_fork_intervene_compare(host):
    await host.create_world("base", seed=13, size=16, theme="arena")
    await host.step_world("base", 240)  # settle
    await host.fork_world("base", "branch")

    baseline = host.compare_worlds("base", "branch")
    assert baseline["identical"] is True

    world = host.load_world("branch")
    movable = next(
        key for key in sorted(world.physics.bodies) if not world.physics.bodies[key].is_static
    )
    await host.apply_impulse("branch", movable, (6.0, 0.0, 3.0))
    await host.step_world("branch", 240)
    await host.step_world("base", 240)

    report = host.compare_worlds("base", "branch")
    assert report["identical"] is False
    assert report["bodies_diverged"] >= 1
    assert report["largest_divergences"][0]["position_delta"] > 0.1
    # The fork remembers its origin.
    kinds = {event["kind"] for event in host.load_world("branch").journal}
    assert "forked_from" in kinds


async def test_compare_detects_velocity_only_and_agent_state_divergence(host):
    await host.create_world("source", seed=15, size=16, theme="arena")
    await host.spawn_agent("source", "aura")
    await host.fork_world("source", "branch-velocity")
    branch = host.load_world("branch-velocity")
    movable = next(
        key
        for key in sorted(branch.physics.bodies)
        if not branch.physics.bodies[key].is_static and key != "aura"
    )

    await host.apply_impulse("branch-velocity", movable, (3.0, 0.0, 0.0))
    report = host.compare_worlds("source", "branch-velocity")

    assert report["identical"] is False
    assert report["bodies_diverged"] >= 1
    row = next(item for item in report["largest_divergences"] if item["body_id"] == movable)
    assert row["position_delta"] == 0.0
    assert row["velocity_delta"] > 0.0


async def test_last_navigation_state_survives_host_restart(host, tmp_path):
    await host.create_world("continuity", seed=19, size=16, theme="plains")
    await host.spawn_agent("continuity", "aura")
    outcome = await host.agent_command(
        "continuity",
        "aura",
        "navigate",
        target=(1.0, 1.0),
        max_ticks=4000,
    )
    assert outcome["navigation"]["status"] in {"reached", "timed_out"}

    reloaded = hosting.WorldHost(tmp_path / "worlds").load_world("continuity")
    assert reloaded.agent("aura").state.last_navigation == outcome["navigation"]


async def test_agent_actions_are_journaled(host):
    await host.create_world("diary", seed=2, size=16, theme="plains")
    await host.spawn_agent("diary")
    await host.agent_command("diary", "agent", "walk", heading=1.0, ticks=60)
    await host.agent_command("diary", "agent", "jump")
    journal = host.load_world("diary").journal
    kinds = [event["kind"] for event in journal]
    assert "agent_spawned" in kinds
    assert kinds.count("agent_action") >= 2


async def test_world_forge_skill_embodiment_flow(host):
    from core.skills.world_forge import WorldForgeSkill

    skill = WorldForgeSkill()
    assert (
        await skill.execute(
            {"action": "create", "world_id": "quest", "seed": 4, "size": 16, "theme": "plains"}, {}
        )
    )["ok"]
    assert (await skill.execute({"action": "spawn_agent", "world_id": "quest"}, {}))["ok"]
    walked = await skill.execute(
        {"action": "agent", "world_id": "quest", "command": "walk", "heading": 0.0, "ticks": 120},
        {},
    )
    assert walked["ok"] and walked["position"][0] > 1.0
    looked = await skill.execute({"action": "agent", "world_id": "quest", "command": "look"}, {})
    assert looked["ok"] and len(looked["observations"]) > 0
    forked = await skill.execute({"action": "fork", "world_id": "quest", "new_id": "quest-b"}, {})
    assert forked["ok"]
    compared = await skill.execute(
        {"action": "compare", "world_id": "quest", "other_id": "quest-b"}, {}
    )
    assert compared["ok"] and compared["comparison"]["identical"] is True


def test_raycast_measures_rotated_boxes_in_their_local_frame():
    world = _flat_world()
    angle = math.pi / 4.0
    world.add_body(Body("turned", "box", (4, 0, AGENT_RADIUS), (0, 0, 0), mass=0.0,
                        half_extents=(2.0, 0.5, 1.0), oriented=True,
                        orientation=(math.cos(angle), 0, 0, math.sin(angle))))
    agent = _spawned(world)
    hit = agent.raycast(direction=(1, 0, 0))
    assert hit is not None and hit.body_id == "turned"
    assert hit.distance == pytest.approx(3.5)
    inside = agent.raycast(direction=(1, 0, 0), origin=(4, 0, AGENT_RADIUS))
    assert inside is not None and inside.distance == pytest.approx(0.5)


def test_navigation_reaches_the_exact_requested_position_inside_a_cell():
    from core.worlds.generation import WorldBlueprint

    world = _flat_world()
    blueprint = WorldBlueprint(1, 6, "flat", [[0.0] * 6 for _ in range(6)], [], [0.0, 0.0, 0.0])
    agent = EmbodiedAgent.spawn(world, blueprint)
    target = (0.92, 0.14)
    assert agent.plan_path(target) == [target]
    stopped = agent.navigate_to(target, tolerance=0.01, max_ticks=1)
    assert stopped["status"] == "timed_out"
    assert stopped["ticks_used"] == world.tick == 1
    result = agent.navigate_to(target, tolerance=0.01, max_ticks=300)
    assert result["status"] == "reached"
    assert result["final_distance"] <= 0.01


@pytest.mark.parametrize(("height", "vx"), [(1.0, 0.0), (0.03, 0.0), (0.0, 3.0)])
def test_navigation_waits_for_a_supported_stop_inside_the_goal(height, vx):
    from core.worlds.generation import WorldBlueprint

    world = _flat_world()
    blueprint = WorldBlueprint(1, 6, "flat", [[0.0] * 6 for _ in range(6)], [], [0.0, 0.0, 0.0])
    agent = EmbodiedAgent.spawn(world, blueprint, position=(0.0, 0.0, AGENT_RADIUS + height))
    agent.body.velocity[0] = vx

    early = agent.navigate_to((0.0, 0.0), tolerance=0.05, max_ticks=1)
    assert early["status"] == "timed_out" and early["ticks_used"] == 1
    finished = agent.navigate_to((0.0, 0.0), tolerance=0.05, max_ticks=300)
    assert finished["status"] == "reached"
    assert agent.grounded() and world.is_at_rest(agent.body.body_id)


def test_support_beside_the_centre_ray_is_current_geometry_including_after_reload():
    world = _flat_world()
    world.add_body(Body("ledge", "box", (0.52, 0, 0.5), (0, 0, 0), mass=0, half_extents=(0.5, 1, 0.5)))
    agent = EmbodiedAgent.spawn(world, None, position=(0.0, 0.0, 1.449))
    world.step()
    assert agent.raycast(direction=(0.0, 0.0, -1.0), max_distance=0.6) is None
    assert agent.grounded() and agent._has_arrival_support(agent.body)

    reopened = PhysicsWorld.from_dict(world.to_dict())
    recovered = EmbodiedAgent(reopened, None)
    assert recovered._has_arrival_support(recovered.body)
    world.remove_body("ledge")
    assert not agent.grounded() and not agent._has_arrival_support(agent.body)


async def test_world_forge_cross_checks_the_realized_scene_without_mutating_it(host):
    from core.skills.world_forge import WorldForgeSkill

    await host.create_world("sensed", seed=23, size=16, theme="arena")
    agent = await host.spawn_agent("sensed")
    x, y, z = agent["position"]
    await host.conjure_body("sensed", {
        "body_id": "screen", "shape": "box", "mass": 0, "at": (x + 2.0, y, z),
        "half_extents": (0.13, 1.0, 1.0), "oriented": True,
    })
    world = host.load_world("sensed")
    original = world.physics.state_digest()
    journal_size = len(world.journal)
    report = await WorldForgeSkill().execute({
        "action": "agent", "world_id": "sensed", "command": "look",
        "cross_check": True, "rays": 1,
    }, {})

    assert report["ok"], report
    assert report["reference"]["available"] is True
    assert report["reference"]["tick"] == world.physics.tick
    assert len(report["reference"]["scene_sha256"]) == 64
    assert report["reference"]["mismatched_rays"] == []
    ray, = report["observations"]
    assert ray["hit"]["body_id"] == ray["reference_hit"]["body_id"] == "screen"
    assert ray["hit"]["distance"] == pytest.approx(1.87, abs=1e-5)
    assert world.physics.state_digest() == original and len(world.journal) == journal_size


def test_navigation_uses_rotated_structures_in_the_current_world():
    from core.worlds.generation import WorldBlueprint

    world = _flat_world()
    blueprint = WorldBlueprint(1, 8, "flat", [[0.0] * 8 for _ in range(8)], [], [-2.0, 0.0, 0.0])
    agent = EmbodiedAgent.spawn(world, blueprint)
    goal = (2.0, 0.0)
    world.add_body(Body(
        "slanted", "box", (0, 0, 1), (0, 0, 0), mass=0.0, half_extents=(0.08, 1.1, 1.0),
        oriented=True, orientation=(math.cos(0.18), 0, 0, math.sin(0.18)),
    ))
    path = agent.plan_path(goal)
    assert path is not None and path[-1] == goal
    assert max(abs(y) for _, y in path) > 1.1
    result = agent.navigate_to(goal, tolerance=0.08, max_ticks=1200)
    assert result["status"] == "reached", result
    world.remove_body("slanted")
    # With a wall joining the outer limits, the solver cannot go around the
    # sides through adjacent space outside the world's coordinate frame.
    world.add_body(Body("wall", "box", (0, 0, 1), (0, 0, 0), mass=0.0, half_extents=(0.08, 4, 1)))
    blocked = agent.navigate_to((-2, 0), tolerance=0.08, max_ticks=1200)
    assert blocked["status"] == "no_path" and blocked["ticks_used"] == 0


def test_clearance_checks_the_footprint_and_leaves_room_beneath_overhangs():
    from core.worlds.walking_geometry import WalkingGeometry

    world = _flat_world()
    agent = _spawned(world)
    world.add_body(Body("raised", "box", (1, 0, 1.5), (0, 0, 0), mass=0, half_extents=(0.3, 1, 0.2)))
    world.add_body(Body("round", "sphere", (1, 1.4, 0.45), (0, 0, 0), mass=0, radius=0.2))
    geometry = WalkingGeometry(world, agent.body)
    assert geometry.crossing((0, 0), (2, 0), 0, 0) == 0.0
    assert geometry.crossing((0, 1), (2, 1), 0, 0) is None
    assert geometry.crossing((1, 1.4), (1, 1.4), 0, 0) is None


def test_walking_clearance_shares_box_shapes_across_independent_poses():
    from core.worlds.walking_geometry import WalkingGeometry

    world = _flat_world()
    agent = _spawned(world)
    size = (0.18, 0.7, 0.6)
    first = world.add_body(Body("first", "box", (-2, 0, 0.6), (0, 0, 0),
                                mass=0, oriented=True, half_extents=size))
    second = world.add_body(Body("second", "box", (2, 0, 0.6), (0, 0, 0),
                                 mass=0, oriented=True, half_extents=size,
                                 orientation=(math.sqrt(0.5), 0, 0, math.sqrt(0.5))))
    geometry = WalkingGeometry(world, agent.body)
    assert geometry._oriented[0][2] is geometry._oriented[1][2]

    def in_world(body, local):
        return body.position + body.rotation_matrix() @ local

    for body in (first, second):
        assert not geometry.clear(in_world(body, (-1, 0, 0)), in_world(body, (1, 0, 0)))
        assert geometry.clear(in_world(body, (-1, 2, 0)), in_world(body, (1, 2, 0)))
    first.position[:] = (0, -3, 0.6)
    assert not geometry.clear((-3, 0, 0.6), (-1, 0, 0.6))


def test_congruent_segments_reuse_the_same_checked_contact_geometry():
    from core.worlds.walking_geometry import WalkingGeometry

    world = _flat_world()
    agent = _spawned(world)
    size = (0.25, 0.75, 0.75)
    world.add_body(Body("first", "box", (-2, 0, 0.75), (0, 0, 0), mass=0, oriented=True, half_extents=size))
    world.add_body(Body("second", "box", (2, 0, 0.75), (0, 0, 0), mass=0, oriented=True, half_extents=size,
                        orientation=(0, 0, 0, 1)))
    geometry = WalkingGeometry(world, agent.body)
    assert not geometry.clear((-3, 0, 0.75), (-1, 0, 0.75))
    first = geometry._checked_in_local_frame.cache_info()
    assert not geometry.clear((3, 0, 0.75), (1, 0, 0.75))
    after = geometry._checked_in_local_frame.cache_info()
    assert after.hits == first.hits + 1
    assert geometry.clear((3, 2, 0.75), (1, 2, 0.75))


def test_box_clearance_transports_reflections_and_equal_axes_only():
    from core.worlds.walking_geometry import WalkingGeometry

    def geometry(half_extents):
        world = _flat_world()
        agent = _spawned(world)
        world.add_body(Body("box", "box", (0, 0, 1), (0, 0, 0), mass=0, oriented=True,
                            half_extents=half_extents))
        return WalkingGeometry(world, agent.body)

    square = geometry((0.75, 0.75, 0.5))
    assert not square.clear((-2, 0.5, 1), (2, 0.5, 1))
    hits = square._checked_in_local_frame.cache_info().hits
    assert not square.clear((-0.5, -2, 1), (-0.5, 2, 1))
    assert square._checked_in_local_frame.cache_info().hits == hits + 1

    rectangle = geometry((0.25, 0.75, 0.5))
    offset = 0.50 + rectangle.radius
    assert not rectangle.clear((-2, offset, 1), (2, offset, 1))
    assert rectangle.clear((-offset, -2, 1), (-offset, 2, 1))


async def test_world_skill_senses_only_current_reachable_objects_and_rechecks_pickup(host):
    from core.skills.world_forge import WorldForgeSkill

    await host.create_world("reach", seed=41, size=8, theme="arena")
    spawned = await host.spawn_agent("reach")
    x, y, z = spawned["position"]
    for body_id, offset in (("hidden", (1.25, 0, 0)), ("clear", (0, 1.25, 0)), ("distant", (0, 2.5, 0))):
        await host.conjure_body("reach", {
            "body_id": body_id, "shape": "sphere", "mass": 1, "radius": 0.18,
            "at": tuple(a + b for a, b in zip((x, y, z), offset, strict=True)),
        })
    await host.conjure_body("reach", {
        "body_id": "divider", "shape": "box", "mass": 0, "at": (x + 0.65, y, z),
        "half_extents": (0.1, 0.4, 0.4),
    })
    world = host.load_world("reach")
    skill = WorldForgeSkill()
    common = {"action": "agent", "world_id": "reach"}
    starting = world.to_document()
    response = await skill.execute({**common, "command": "grasp_candidates"}, {})
    assert response["ok"] and not response["durable"]
    assert response["tick"] == world.physics.tick
    assert [item["body_id"] for item in response["candidates"]] == ["clear"]
    assert world.to_document() == starting

    refused = await skill.execute({**common, "command": "grasp", "body_id": "hidden"}, {})
    assert refused["ok"] is False and refused["holding"] is None

    await host.banish_body("reach", "divider")
    response = await skill.execute({**common, "command": "grasp_candidates"}, {})
    assert {item["body_id"] for item in response["candidates"]} == {"clear", "hidden"}
    accepted = await skill.execute({**common, "command": "grasp", "body_id": "hidden"}, {})
    assert accepted["ok"] and accepted["holding"] == "hidden"


async def test_a_preview_is_read_only_and_an_old_observation_cannot_move_the_agent(host):
    from core.skills.world_forge import WorldForgeSkill

    await host.create_world("route", seed=41, size=8, theme="arena")
    spawned = await host.spawn_agent("route")
    x, y, _ = spawned["position"]
    target = (x + 0.6, y)
    world = host.load_world("route")
    starting = world.to_document()
    skill = WorldForgeSkill()
    common = {"action": "agent", "world_id": "route", "target": target}
    planned = await skill.execute({**common, "command": "plan_route"}, {})
    assert planned["ok"] and not planned["durable"]
    route = planned["route"]
    assert route["status"] == "planned" and route["waypoints"][-1] == list(target)
    assert world.to_document() == starting

    changed_target = await skill.execute({
        **common, "command": "navigate", "target": (x + 0.7, y), "route_revision": route["revision"],
    }, {})
    assert changed_target["navigation"]["status"] == "stale_plan"
    assert world.to_document() == starting

    await host.conjure_body("route", {
        "body_id": "added", "shape": "box", "mass": 0, "at": (x + 3, y, 1.5),
        "half_extents": (0.2, 0.3, 0.5),
    })
    changed = world.to_document()
    stale = await skill.execute({**common, "command": "navigate", "route_revision": route["revision"]}, {})
    assert stale["navigation"]["status"] == "stale_plan"
    assert not stale["durable"] and world.to_document() == changed

    refreshed = await skill.execute({**common, "command": "plan_route"}, {})
    final = await skill.execute({
        **common, "command": "navigate", "route_revision": refreshed["route"]["revision"], "tolerance": 0.04,
    }, {})
    assert final["ok"] and final["navigation"]["status"] == "reached"
    assert final["durable"] and world.journal[-1]["navigation"] == final["navigation"]


def test_walking_terrain_support_and_boundaries_share_one_immutable_frame():
    from core.worlds.walking_geometry import WalkingGeometry

    world = _flat_world()
    agent = _spawned(world)
    terrain = world.add_body(Body("column", "box", (0.0, 0.0, 0.5), (0, 0, 0), mass=0,
                                  half_extents=(0.25, 0.5, 0.5), terrain_column=True))
    first = WalkingGeometry(world, agent.body)
    assert first.support((0, 0)) == 1.0
    assert first.crossing((-1, 0), (1, 0), 0.0, 0.0) is None
    assert first.crossing((1, 0), (-1, 0), 0.0, 0.0) is None

    terrain.position[:] = (2.0, 0.0, 0.5)
    fresh = WalkingGeometry(world, agent.body)
    assert first.support((0, 0)) == 1.0 and first.support((2, 0)) == 0.0
    assert fresh.support((0, 0)) == 0.0 and fresh.support((2, 0)) == 1.0
    assert first.crossing((-1, 0), (1, 0), 0.0, 0.0) is None
    assert fresh.crossing((-1, 0), (1, 0), 0.0, 0.0) == 0.0


def test_equal_endpoint_heights_cannot_certify_a_gap_between_column_faces():
    from core.worlds.walking_geometry import WalkingGeometry

    world = _flat_world()
    agent = _spawned(world)
    for index, x in enumerate((-0.5, 1.5)):
        world.add_body(Body(f"ledge-{index}", "box", (x, 0, 1), (0, 0, 0), mass=0,
                            half_extents=(0.5, 1, 0.5), terrain_column=True))
    geometry = WalkingGeometry(world, agent.body)
    start, end = (0, 0), (1, 0)
    assert geometry.support(start) == geometry.support(end) == 1.5
    assert geometry.support((0.5, 0)) == 0.0
    assert geometry.crossing(start, end, 1.5, 1.5) is None
    assert geometry.crossing(end, start, 1.5, 1.5) is None
