"""A retried workflow may encounter a known screen after a different prefix."""
import asyncio

from core.cognition.browser_observation_trials import run_browser_observation_trial
from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
from core.cognition.surface_goal import VisibleTextGoal
from core.runtime.chat_delivery_journal import canonical_request_hash
from tests.test_browser_observation_trials import _host


def _action(name):
    return canonical_request_hash(["button", name])


def test_observed_prefix_can_join_a_verified_suffix_in_a_new_page(tmp_path):
    # Put the useful choice last in the instrument's cold exploration.
    labels = sorted(["Cabinet", "Bench", "Locker", "Tray"], key=_action)
    exits = sorted(["Tint", "Glaze", "Glint"], key=_action)
    db = tmp_path / "fragments.sqlite3"

    async def trial(entry, *, owner="bench", visits=5, transitions=9, depth=3, changed=False):
        show_middle = "this.parentElement.hidden=true;document.querySelector('main').hidden=false"
        front = f'<header><button onclick="{show_middle}">{entry}</button></header>' if entry else ""
        reveal = "this.parentElement.hidden=true;document.querySelector('section').hidden=false"
        idle = "document.body.textContent='Idle'"
        middle = "".join(
            f'<button onclick="{reveal if label == labels[-1] and not changed else idle}">{label}</button>'
            for label in reversed(labels)
        )
        final = "".join(
            f"""<button onclick="document.body.textContent='{result}'">{label}</button>"""
            for label, result in zip(exits, ["Idle", "Idle", "Sealed"], strict=True)
        )
        markup = f"{front}<main {'hidden' if front else ''}>{middle}</main><section hidden>{final}</section>"
        async with _host(tmp_path, markup) as (fresh, load, _):
            return await run_browser_observation_trial(
                fresh, load, surface_goal=VisibleTextGoal(kind="visible_text", text="Sealed"),
                history_depth=depth, observation_budget=visits, transition_budget=transitions,
                memory=FiniteOutcomeMemory(db, scope=owner),
            )

    async def run():
        cold = await trial("New intake")
        assert cold["status"] == "unresolved"
        old = await trial("Old intake", visits=14, transitions=40)
        assert old["status"] == "verified" and old["route_retained"]
        assert old["replay"]["actions"] == list(map(_action, ["Old intake", labels[-1], exits[-1]]))
        for options in ({"owner": "another"}, {"transitions": 8}, {"depth": 2}, {"visits": 4}):
            limited = await trial("New intake", **options)
            assert limited["status"] == "unresolved"
            assert limited["acquisition"]["route_search"]["proposed"] == 0
        changed = await trial("Third intake", changed=True)
        assert changed["status"] == "unresolved" and "replay" not in changed
        assert changed["acquisition"]["route_search"] == {"proposed": 1, "rejoined_probes": 1, "refuted": 1}
        warm = await trial("New intake")
        assert warm["status"] == "verified" and warm["route_retained"]
        assert warm["acquisition"]["visits"] == 5
        assert warm["acquisition"]["route_search"] == {"proposed": 2, "rejoined_probes": 2, "refuted": 0}
        expected = [_action("New intake"), *old["replay"]["actions"][1:]]
        assert warm["replay"]["actions"] == expected and warm["replay"]["reason"] == "goal_confirmed"
        # The whole newly checked path can now stand on its own.
        saved = await trial("New intake")
        assert saved["acquisition"]["route_search"] == {"proposed": 3, "refuted": 0}
        assert saved["replay"]["actions"] == expected
        midway = await trial("", depth=2, visits=4, transitions=5)
        assert midway["status"] == "verified" and midway["replay"]["actions"] == expected[1:]
        assert midway["acquisition"]["route_search"]["rejoined_probes"] == 2
        assert all(word.encode() not in db.read_bytes() for word in [*labels, *exits, "Sealed", "intake"])

    asyncio.run(run())


def test_new_opening_and_rescaled_reordered_targets_need_new_pixel_readings(tmp_path):
    async def trial(first, scale, order, *, budget, changed=False):
        html = f"""
        <canvas width=650 height=300></canvas>
        <script>
        const page = document.querySelector('canvas'), p = page.getContext('2d');
        const scale = {scale}, order = {order}, x = {first};
        let stage = 0;
        p.fillStyle = "{'#e72935' if first == 38 else '#215f8a'}";
        p.fillRect(x, 20, {94 if first == 38 else 76}, 42);
        page.onclick = event => {{
            p.clearRect(0,0,650,300);
            if (!stage && event.offsetX > x && event.offsetX < x+94 && event.offsetY < 62) {{
                stage = 1;
                for (let i = 0; i < 3; i++) {{
                    p.fillStyle = '#3f197c';
                    p.fillRect(40+i*180, 120, 42*scale, 26*scale);
                    p.fillStyle = '#df6cb6';
                    p.fillRect(40+i*180+(4+8*order[i])*scale, 120+4*scale, 6*scale, 4*scale);
                }}
            }} else if (stage && event.offsetY > 120 && order[Math.floor((event.offsetX-40)/180)] === 1) {{
                localStorage.setItem('rack', '{"off" if changed else "set"}');
            }}
        }};
        </script>
        """
        async with _host(tmp_path, html) as (fresh, load, _):
            return await run_browser_observation_trial(
                fresh, load, storage_key="rack", expected_value="set", observation="pixels",
                history_depth=2, observation_budget=budget,
                memory=FiniteOutcomeMemory(tmp_path / "fragment-pixels.sqlite3", scope="workshop"),
            )

    async def run():
        earlier = await trial(38, 2, [1, 2, 0], budget=10)
        assert earlier["status"] == "verified" and earlier["route_retained"]
        altered = await trial(390, 3, [2, 0, 1], budget=4, changed=True)
        assert altered["status"] == "unresolved" and "replay" not in altered
        assert altered["acquisition"]["route_search"]["refuted"] >= 1
        new = await trial(390, 3, [2, 0, 1], budget=4)
        assert new["status"] == "verified" and new["route_retained"]
        assert new["acquisition"]["route_search"] == {
            "proposed": 1, "rejoined_probes": 1, "projected_probes": 1, "refuted": 0,
        }
        assert new["acquisition"]["visits"] == 4
        assert set(earlier["replay"]["actions"]).isdisjoint(new["replay"]["actions"])

    asyncio.run(run())
