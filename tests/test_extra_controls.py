"""Borrow a measured choice on a larger surface, keeping all controls available."""
import asyncio

from core.cognition.browser_observation_trials import run_browser_observation_trial
from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
from tests.test_browser_observation_trials import _host


def test_new_bounding_panel_is_not_a_new_independent_choice():
    import io

    from PIL import Image, ImageDraw

    from core.cognition.visual_probes import visual_probes

    def capture(background):
        img = Image.new("RGB", (440, 250), "white")
        drawing = ImageDraw.Draw(img)
        drawing.rectangle((20, 30, 280, 140), fill=background)
        for x in (40, 110, 180):
            drawing.rectangle((x, 52, x + 40, 86), fill="black")
        stream = io.BytesIO()
        img.save(stream, format="PNG")
        return visual_probes(stream.getvalue(), img.size)

    assert capture("white").disjoint
    assert not capture("silver").disjoint


def test_extra_regions_can_change_the_order_of_probes_but_cannot_supply_an_effect(tmp_path):
    async def trial(order, success, budget=3, *, scope="shop", scale=2, storage="flag"):
        page = f"""
        <canvas width=720 height=280></canvas>
        <script>
        const art = document.querySelector('canvas'), c = art.getContext('2d');
        const steps = {order}, scale = {scale};
        for (let i=0; i<steps.length; i++) {{
            const x = 25 + i * 137;
            c.fillStyle = '#265289'; c.fillRect(x,54,40*scale,22*scale);
            c.fillStyle = '#e18020'; c.fillRect(x+(3+6*steps[i])*scale,54+4*scale,4*scale,6*scale);
        }}
        art.onclick = ev => {{
            const selected = steps[Math.floor((ev.offsetX-25)/137)];
            c.clearRect(0,0,720,280);
            if (selected === {success}) localStorage.setItem('{storage}', 'met');
        }};
        </script>
        """
        async with _host(tmp_path, page) as (fresh, load, _):
            return await run_browser_observation_trial(
                fresh, load, storage_key=storage, expected_value="met", observation="pixels",
                history_depth=1, observation_budget=budget,
                memory=FiniteOutcomeMemory(tmp_path / "practice.db", scope=scope),
            )

    async def run():
        widened = [4, 2, 1, 3, 0]
        earlier = await trial([0, 1, 2], 1, 6, scale=1)
        assert earlier["status"] == "verified" and earlier["route_retained"]
        cold = await trial(widened, 1, scope="other")
        assert cold["acquisition"]["route_search"]["proposed"] == 0
        assert cold["status"] == "unresolved"
        for order in ([4, 1, 0], [4, 2, 1, 1, 0], [2, 1], [2, 0, 3, 4]):
            assert (await trial(order, -1))["acquisition"]["route_search"]["proposed"] == 0
        assert (await trial(widened, 1, storage="unrelated"))["acquisition"]["route_search"]["proposed"] == 0
        changed = await trial(widened, 3)
        assert changed["status"] == "unresolved" and "replay" not in changed
        assert changed["acquisition"]["route_search"]["refuted"] >= 1
        fresh = await trial(widened, 1)
        assert fresh["status"] == "verified" and fresh["route_retained"]
        assert fresh["acquisition"]["visits"] == 3
        assert fresh["acquisition"]["route_search"] == {
            "proposed": 1, "projected_probes": 1, "expanded_probes": 1, "refuted": 0,
        }
        assert fresh["replay"]["actions"] != earlier["replay"]["actions"]
        assert fresh["replay"]["reason"] == "goal_confirmed"
        exact = await trial(widened, 1)
        assert exact["acquisition"]["route_search"] == {"proposed": 1, "refuted": 0}
        # Two overlapping smaller displays lead to different successful choices.
        other = await trial([4, 2, 0], 4, 6, scale=1, scope="conflict")
        first = await trial([0, 1, 2], 1, 6, scale=1, scope="conflict")
        assert first["route_retained"] and other["route_retained"]
        conflict = await trial(widened, 1, scope="conflict")
        assert conflict["acquisition"]["route_search"]["proposed"] == 0

    asyncio.run(run())
