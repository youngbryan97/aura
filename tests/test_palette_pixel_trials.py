"""Shape correspondences across palette changes nominate measurements on a new screen."""
import asyncio
import io

import numpy as np
from PIL import Image

from core.cognition.browser_observation_trials import run_browser_observation_trial
from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
from core.cognition.visual_probes import visual_probes
from tests.test_browser_observation_trials import _host


def test_palette_class_preserves_distinct_regions_and_pixel_boundaries():
    def measure(colors, *, split=False, duplicate=False):
        frame = np.full((180, 400, 3), colors[0], dtype=np.uint8)
        for x, mark in ((30, 17), (240, 17 if duplicate else 35)):
            frame[25:80, x:x + 72] = colors[1]
            frame[31:36, x + mark:x + mark + 10] = colors[2]
        if split:
            frame[62, 60] = colors[2]
        out = io.BytesIO()
        Image.fromarray(frame).save(out, format="PNG")
        return visual_probes(out.getvalue(), (400, 180))

    primary, other = (250, 140, 40), (240, 75, 170)
    earlier, recolored = measure(primary), measure(other)
    assert len(set(earlier.palette_classes)) == 2
    assert earlier.palette_classes == recolored.palette_classes
    assert earlier.scale_classes != recolored.scale_classes
    assert earlier.fingerprint != recolored.fingerprint
    assert earlier.palette_classes != measure(other, split=True).palette_classes
    assert len(set(measure(other, duplicate=True).palette_classes)) == 1


def test_palette_transfer_probes_new_points_and_rechecks_the_requested_effect(tmp_path):
    async def trial(colors, order, *, owner="bench", changed=False, budget=10, extra_boundary=False):
        background_color = "#ffffff" if extra_boundary else colors[0]
        html = f"""
        <style>body {{ background: {background_color}; }}</style>
        <canvas width=660 height=270></canvas>
        <script>
        const canvas = document.querySelector('canvas'), p = canvas.getContext('2d');
        const colors = {colors}, order = {order};
        const width = 94, height = 64;
        let stage = 0;
        function background() {{
            p.fillStyle = colors[0];
            p.fillRect(0,0,660,270);
        }}
        background();
        for (let i = 0; i < 3; i++) {{
            const x = 40 + i * 180;
            p.fillStyle = colors[1];
            p.fillRect(x, 30, width, height);
            p.fillStyle = colors[2];
            p.fillRect(x + 12 + 15 * order[i], 38, 10, 6);
        }}
        canvas.onclick = event => {{
            background();
            if (!stage && order[Math.floor((event.offsetX - 40) / 180)] === 1) {{
                stage = 1;
                p.fillStyle = colors[1];
                p.fillRect(220, 135, 70, 52);
            }} else if (stage && event.offsetY > 135) {{
                localStorage.setItem('calibration', {'"blocked"' if changed else '"ready"'});
            }}
        }};
        </script>
        """
        async with _host(tmp_path, html) as (fresh, load, _):
            return await run_browser_observation_trial(
                fresh, load, storage_key="calibration", expected_value="ready", observation="pixels",
                history_depth=2, observation_budget=budget,
                memory=FiniteOutcomeMemory(tmp_path / "palette-routes.sqlite3", scope=owner),
            )

    async def run():
        light = ["#ecf3ff", "#2663a5", "#b74320"]
        dark = ["#3f0d41", "#f2c662", "#448eda"]
        first = await trial(light, [0, 1, 2])
        assert first["status"] == "verified" and first["route_retained"]
        later = await trial(dark, [2, 0, 1], budget=4)
        assert later["status"] == "verified", (later["reason"], later["acquisition"]["route_search"],
                                                later["acquisition"]["visits"])
        assert later["acquisition"]["route_search"] == {
            "proposed": 2, "projected_probes": 2, "fallback_projected_probes": 2, "refuted": 0,
        }
        assert later["acquisition"]["visits"] == 4
        assert set(first["replay"]["actions"]).isdisjoint(later["replay"]["actions"])
        altered_partition = await trial(dark, [2, 0, 1], budget=4, extra_boundary=True)
        assert altered_partition["acquisition"]["route_search"]["proposed"] == 0
        changed = await trial(dark, [1, 2, 0], changed=True)
        assert changed["status"] == "unresolved" and "replay" not in changed
        assert changed["acquisition"]["route_search"]["refuted"] >= 1
        other = await trial(light, [2, 1, 0], owner="someone else")
        assert other["acquisition"]["route_search"]["proposed"] == 0

    asyncio.run(run())
