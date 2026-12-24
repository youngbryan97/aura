"""Check transfer under exact changes of pixel scale in an isolated browser."""
import asyncio
import io

import numpy as np
from PIL import Image

from core.cognition.browser_observation_trials import run_browser_observation_trial
from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
from core.cognition.visual_probes import visual_probes
from tests.test_browser_observation_trials import _host


def test_pixel_repetition_preserves_every_rgb_change_and_relative_dimension():
    def measure(scale, *, shift=0, stretch=0, alter=False):
        rgb = np.full((240, 480, 3), 252, dtype=np.uint8)
        for x, color in ((20, [60, 98, 210]), (240, [26, 118, 31])):
            left = x + shift
            right = left + 30 * scale + (stretch if x == 20 else 0)
            rgb[25:25+20*scale, left:right] = color
            rgb[25+4*scale:25+7*scale, left+5*scale:left+11*scale] = [201, 179, 66]
        if alter:
            rgb[32, 24, 0] += 1
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, format="PNG")
        return visual_probes(out.getvalue(), (480, 240))

    first = measure(2)
    assert len(set(first.scale_classes)) == 2
    second = measure(3, shift=17)
    assert first.scale_classes == second.scale_classes
    assert first.fingerprint != second.fingerprint and first.appearances != second.appearances
    assert first.scale_classes != measure(2, alter=True).scale_classes
    assert first.scale_classes != measure(2, stretch=2).scale_classes


def test_resized_route_rebinds_fresh_controls_and_stops_at_a_changed_successor(tmp_path):
    async def trial(scale, order, *, budget=10, changed=False, owner="bench", flipped=False):
        html = f"""
        <canvas width=660 height=270></canvas>
        <script>
        const page = document.querySelector('canvas'), p = page.getContext('2d');
        const s = {scale}, order = {order};
        const colors = ['#78195b', '#2ca8ec', '#33be78'];
        let stage = 0;
        for(let i=0; i<3; i++) {{
            p.fillStyle = colors[order[i]];
            p.fillRect(40+i*180, 30, 40*s, 26*s);
            p.fillStyle = 'white';
            p.fillRect(40+i*180+4*s, 30+4*s, 8*s, 3*s);
        }}
        page.onclick = e => {{
            p.clearRect(0,0,660,270);
            if(!stage && order[Math.floor((e.offsetX-40)/180)] === {2 if flipped else 1}) {{
                p.fillStyle = '{'#9d4482' if changed else '#9d4481'}';
                p.fillRect(30+80*s, 130, 34*s, 24*s);
                stage = 1;
            }} else if(stage && e.offsetY>130 && Math.abs(e.offsetX-30-97*s)<12*s) {{
                localStorage.setItem('lane','ready');
            }}
        }};
        </script>
        """
        async with _host(tmp_path, html) as (fresh, load, _):
            return await run_browser_observation_trial(
                fresh, load, storage_key="lane", expected_value="ready", observation="pixels",
                history_depth=2, observation_budget=budget,
                memory=FiniteOutcomeMemory(tmp_path / "routes.sqlite3", scope=owner),
            )

    async def run():
        first = await trial(2, [0, 1, 2])
        assert first["status"] == "verified" and first["route_retained"]
        moved = await trial(3, [2, 0, 1], budget=4)
        assert moved["status"] == "verified", moved
        assert moved["acquisition"]["route_search"] == {"proposed": 2, "projected_probes": 2, "refuted": 0}
        assert moved["acquisition"]["visits"] == 4
        assert set(first["replay"]["actions"]).isdisjoint(moved["replay"]["actions"])
        # The next frame shows a different successor after the first trial.
        changed = await trial(1, [1, 2, 0], changed=True)
        assert changed["status"] == "verified"
        assert changed["acquisition"]["route_search"]["projected_probes"] == 1
        assert changed["acquisition"]["route_search"]["refuted"] >= 1
        other = await trial(3, [1, 2, 0], owner="stranger")
        assert other["acquisition"]["route_search"]["proposed"] == 0
        # The original region now leads nowhere. Retention requires a
        # successful independent replay of the changed action sequence.
        wrong = await trial(1, [2, 1, 0], flipped=True)
        assert wrong["status"] == "verified" and wrong["acquisition"]["route_search"]["refuted"] >= 1
        assert wrong["replay"]["actions"][0] != changed["replay"]["actions"][0]

    asyncio.run(run())
