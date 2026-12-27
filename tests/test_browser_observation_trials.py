"""Real trial documents. No task-specific control readers or transition lists."""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

import pytest

from core.cognition.browser_observation_trials import (
    _Episode,
    _inventory,
    compare_browser_trial_outcomes,
    run_browser_observation_trial,
)
from core.cognition.finite_trace_acquisition import TraceReadStopped
from core.making.experiment_browser import ExperimentBrowser, open_trial, trial_context
from core.runtime.chat_delivery_journal import canonical_request_hash
from core.runtime.page_gateway import get_page_gateway, page_script


def test_opaque_controls_are_bound_to_semantics_not_position() -> None:
    a = ["button", "deliberately awkward ' ] selector", False, None, []]
    b = ["checkbox", "Include returns", False, True, []]
    c = ["button", "Not ready", True, None, []]
    first, actions = _inventory({"fields": ["Draft"], "rows": [a, b, c, None]})
    second, reordered = _inventory({"fields": ["Draft"], "rows": [c, b, a]})
    assert first == second and actions.keys() == reordered.keys()
    assert len(actions) == 2 and all(len(key) == 64 for key in actions)
    assert sorted(actions.values()) == [0, 1]
    assert sorted(reordered.values()) == [1, 2]
    assert first != _inventory({"fields": ["Draft"], "rows": [a, [*b[:3], False, []], c]})[0]
    with pytest.raises(TraceReadStopped, match="ambiguous_control"):
        _inventory({"fields": [], "rows": [a, a]})


@asynccontextmanager
async def _host(root: Path, markup: str):
    playwright = pytest.importorskip("playwright.async_api")
    document = root / "untaught.html"
    document.write_text("<!doctype html>" + markup, encoding="utf-8")
    async with playwright.async_playwright() as driver:
        try:
            browser = await driver.chromium.launch()
        except playwright.Error as exc:
            if "Executable doesn't exist" in str(exc):
                pytest.skip("Chromium is unavailable")
            raise
        try:
            isolated = ExperimentBrowser(browser, root)
            runs = []

            def fresh():
                return trial_context(isolated)

            async def load(page):
                runs.append(page)
                return await open_trial(isolated, page, document, source="test.browser_trial", timeout_ms=3000)

            yield fresh, load, runs
            assert runs and all(page.is_closed() for page in runs)
            assert not browser.contexts
        finally:
            await browser.close()


def test_unrelated_trials_learn_and_replay_on_new_pages(tmp_path: Path) -> None:
    async def run() -> None:
        tasks = [
            ("""
                <main><p>Release notes</p>
                  <button onclick="document.body.textContent = 'Published!'">Discard</button>
                  <button onclick="document.querySelector('main').hidden=true;
                                   document.querySelector('section').hidden=false">Preview</button>
                </main>
                <section hidden><button onclick="localStorage.setItem('release','v9');
                    document.body.textContent='Published!'">Publish</button></section>
             """, "release", "v9"),
            ("""
                <p>Pick a channel</p>
                <label><input type="checkbox" onchange="this.disabled = true;
                    document.querySelector('button').disabled = false">Backup</label>
                <button disabled onclick="localStorage.setItem('routing','backup');
                    document.body.textContent='Settings saved'">Apply settings</button>
             """, "routing", "backup"),
        ]
        for markup, key, value in tasks:
            async with _host(tmp_path, markup) as (fresh, load, runs):
                receipt = await run_browser_observation_trial(
                    fresh, load, storage_key=key, expected_value=value, history_depth=2,
                )
                assert receipt["status"] == "verified", receipt["reason"]
                assert receipt["acquisition"]["status"] == "proved"
                assert len(receipt["replay"]["actions"]) == 2
                assert receipt["replay"]["reason"] == "goal_confirmed"
                assert len(runs) == receipt["acquisition"]["instrument_activity"]["resets"] + 1
                assert len({p.context for p in runs}) == len(runs)
                assert receipt.pop("receipt_sha256") == canonical_request_hash(receipt)

    asyncio.run(run())


def test_refuse_partial_or_ambiguous_inventories_and_unearned_goals(tmp_path: Path) -> None:
    async def run() -> None:
        examples = [
            ("<button>Go</button><button>Go</button>", "ambiguous_control"),
            ('<section aria-label="Same"><button>Go</button></section>'
             '<section aria-label="Same"><button>Go</button></section>', "ambiguous_control"),
            ("<button>Go</button><input type=text>", "incomplete_control_inventory"),
            ('<label>Multiple<select multiple><option>One</option></select></label>', "unsupported_select"),
            ("<script>localStorage.setItem('out','1')</script><p>Done</p>", "goal_already_present"),
            ("""<button onclick="document.body.textContent = 'Saved!'">Save</button>""",
             "no_bounded_winning_policy"),
            ("""<script>window.onpagehide = () => localStorage.clear()</script>
                 <button onclick="localStorage.setItem('out','1'); this.remove()">Save</button>""",
             "independent_goal_unconfirmed"),
        ]
        for markup, reason in examples:
            async with _host(tmp_path, markup) as (fresh, load, _):
                receipt = await run_browser_observation_trial(fresh, load, storage_key="out", expected_value="1")
                assert receipt["status"] == "unresolved"
                assert receipt["reason"] == reason

    asyncio.run(run())


_REPLACE = page_script("""() => {
    const original = document.querySelector('button');
    original.replaceWith(original.cloneNode(true));
}""")


def test_replaced_control_stops_before_the_click(tmp_path: Path) -> None:
    async def run() -> None:
        markup = """<button onclick="localStorage.setItem('out','1')">Ready</button>"""
        async with _host(tmp_path, markup) as (fresh, load, runs):
            episode = _Episode(fresh, load, "out", "1")
            async with episode.resources:
                sample = await episode.reset()
                action, = sample.reading.legal_actions
                await get_page_gateway().read(runs[-1], _REPLACE, source="test.browser_trial")
                with pytest.raises(TraceReadStopped, match="control_replaced"):
                    await episode.attempt(action)
                assert not await episode.matches_stored_goal()

    asyncio.run(run())


@pytest.mark.parametrize("expected", [False, True])
def test_a_partially_set_checkbox_reaches_neither_boolean_state_until_acted_on(tmp_path, expected):
    from core.cognition.surface_goal import ControlStateGoal

    async def run():
        state = "true" if expected else "false"
        markup = (
            '<label><input type="checkbox" id="packing" disabled>Pack all shelves</label>'
            '<script>packing.checked = ' + state + '; packing.indeterminate = true;</script>'
            '<button onclick="packing.indeterminate = false; this.disabled = true">Finish counting</button>'
        )
        goal = ControlStateGoal(kind="control_state", role="checkbox", name="Pack all shelves", state=expected)
        async with _host(tmp_path, markup) as (fresh, load, _):
            receipt = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=1)
            assert receipt["status"] == "verified", receipt["reason"]
            assert len(receipt["replay"]["actions"]) == 1

    asyncio.run(run())


@pytest.mark.parametrize("expected", [False, True])
def test_a_partial_result_cannot_finish_a_boolean_control_goal(tmp_path, expected):
    from core.cognition.surface_goal import ControlStateGoal

    async def run():
        opposite = "" if expected else "checked"
        state = "true" if expected else "false"
        markup = (
            f'<label><input type="checkbox" id="packing" {opposite} disabled>Pack all shelves</label>'
            '<button onclick="packing.checked = ' + state + '; packing.indeterminate = true; '
            'this.disabled = true">Mark partial</button>'
        )
        goal = ControlStateGoal(kind="control_state", role="checkbox", name="Pack all shelves", state=expected)
        async with _host(tmp_path, markup) as (fresh, load, _):
            receipt = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=1)
            assert receipt["status"] == "unresolved"
            assert "route_retained" not in receipt

    asyncio.run(run())


def test_success_replays_even_when_some_choices_repeat_without_progress(tmp_path: Path) -> None:
    async def run() -> None:
        markup = """
        <button onclick="document.body.dataset.noop = 'true'">Wait</button>
        <button onclick="prepare()">Prepare</button>
        <script>
        function prepare() {
            document.body.innerHTML = '<button onclick="commit()">Commit</button>';
        }
        function commit() {
            localStorage.setItem('release', 'yes');
            document.body.textContent = 'Complete';
        }
        </script>
        """
        async with _host(tmp_path, markup) as (fresh, load, _):
            receipt = await run_browser_observation_trial(
                fresh, load, storage_key="release", expected_value="yes", history_depth=3,
            )
            assert receipt["status"] == "verified"
            assert receipt["acquisition"]["termination"] == "success_repeated"
            assert receipt["replay"]["reason"] == "goal_confirmed"

    asyncio.run(run())


def test_compare_an_evaluator_on_a_separate_verified_form(tmp_path: Path) -> None:
    # The two documents share the number of available choices but no labels,
    # storage keys, expected values, or file bytes.
    def form(name: str, key: str, value: str) -> str:
        return f"""
        <div id="work"></div>
        <script>
        function button(caption, action) {{
            const b = document.createElement('button');
            b.textContent = caption;
            b.addEventListener('click', action);
            work.appendChild(b);
        }}
        function end() {{ work.textContent = '{name} complete'; }}
        function stage(i) {{
            work.innerHTML = '<p>{name} review ' + i + '</p>';
            button('{name} apply ' + i, () => {{
                localStorage.setItem('{key}', '{value}');
                end();
            }});
            button('{name} defer ' + i, () => {{
                work.innerHTML = '<p>{name} skipped ' + i + '</p>';
                button('{name} acknowledge ' + i, end);
            }});
        }}
        button('{name} first', () => stage(1));
        button('{name} second', () => stage(2));
        </script>
        """

    async def observe(name, key, value):
        async with _host(tmp_path, form(name, key, value)) as (fresh, load, _):
            trial = await run_browser_observation_trial(
                fresh, load, storage_key=key, expected_value=value, history_depth=3,
                close_inventory=True,
            )
            assert trial["status"] == "verified", trial["reason"]
            assert trial["acquisition"]["model"]["status"] == "proved"
            return trial

    async def run() -> None:
        learned = await observe("Archive", "transfer", "agreed")
        later = await observe("Supply", "shipment", "ready")
        report = compare_browser_trial_outcomes(learned, later)
        assert report["training_trial"] != report["evaluation_trial"]
        assert report["evaluation"]["feature_fields"] == [["available"]]
        scores = report["evaluation"]["holdout"]
        assert scores["observations"] == scores["scored"] == 5
        assert scores["mean_absolute_error"] == 0
        assert scores["baseline_mean_absolute_error"] > 0
        with pytest.raises(ValueError, match="absent from training"):
            compare_browser_trial_outcomes(learned, learned)
        with pytest.raises(ValueError, match="closed trial"):
            compare_browser_trial_outcomes(learned, {**later, "require_closed_inventory": False})

    asyncio.run(run())


def test_browser_evaluator_learns_a_numeric_split_from_separate_closed_trials(tmp_path: Path) -> None:
    def form(caption: str, count: int, rejected: int) -> str:
        return f"""
        <main id="surface"></main>
        <script>
        function stop() {{ surface.textContent = '{caption} closed'; }}
        function choices(count, stage, lead, next) {{
            surface.replaceChildren();
            for (let index = 0; index < count; index++) {{
                const control = document.createElement('button');
                control.textContent = '{caption} ' + stage + ' ' + index;
                control.onclick = index === 0 ? lead : next;
                surface.append(control);
            }}
        }}
        function finish() {{ localStorage.setItem('{caption}', 'confirmed'); stop(); }}
        function review() {{ choices({count}, 'review', finish, stop); }}
        function discard() {{ choices({rejected}, 'discard', stop, stop); }}
        choices({count}, 'start', review, discard);
        </script>
        """

    async def observe(name, count, rejected):
        async with _host(tmp_path, form(name, count, rejected)) as (fresh, load, _):
            checked = await run_browser_observation_trial(
                fresh, load, storage_key=name, expected_value="confirmed", history_depth=3,
                observation_budget=100, close_inventory=True,
            )
        assert checked["status"] == "verified", checked["reason"]
        return checked

    async def run():
        first = await observe("Survey", 5, 2)
        second = await observe("Catalogue", 7, 2)
        third = await observe("Workshop", 6, 1)
        report = compare_browser_trial_outcomes(first, third, additional_training=[second])
        evidence = report["evaluation"]
        assert report["additional_training_trials"] == [second["receipt_sha256"]]
        assert evidence["feature_fields"] == [["available"]]
        assert evidence["numeric_projection"] == {"split": "7/2", "range": ["2", "7"]}
        held = evidence["holdout"]
        assert held["scored"] == 2 and held["observations"] == 3
        assert held["unsupported_classes"] == ["outside the measured numeric range"]
        assert held["mean_absolute_error"] == 0 < held["baseline_mean_absolute_error"]
        with pytest.raises(ValueError, match="training traces must use distinct"):
            compare_browser_trial_outcomes(first, third, additional_training=[first])

    asyncio.run(run())


def test_visible_groups_bind_repeated_action_labels_in_an_unfamiliar_form(tmp_path: Path) -> None:
    async def run() -> None:
        markup = """
        <fieldset><legend>Calibration request</legend>
          <button onclick="const root = this.closest('fieldset');
              root.innerHTML = '<legend>Calibration review</legend><button onclick=finish()>Continue</button>'">
            Continue
          </button>
        </fieldset>
        <section aria-label="Discard draft">
          <button onclick="document.body.textContent = 'Draft closed'">Continue</button>
        </section>
        <script>
        function finish() {
            localStorage.setItem('approval', 'calibrated');
            document.body.textContent = 'Calibration recorded';
        }
        </script>
        """
        async with _host(tmp_path, markup) as (fresh, load, _):
            result = await run_browser_observation_trial(
                fresh, load, storage_key="approval", expected_value="calibrated",
                history_depth=2, close_inventory=True,
            )
            assert result["status"] == "verified", result["reason"]
            assert result["acquisition"]["model"]["status"] == "proved"
            assert len(result["replay"]["actions"]) == 2
            assert len(set(result["replay"]["actions"])) == 2
            assert result["replay"]["reason"] == "goal_confirmed"

    asyncio.run(run())


def test_radio_choices_are_observed_as_mutually_exclusive_controls(tmp_path: Path) -> None:
    async def run() -> None:
        markup = """
        <fieldset><legend>Document distribution</legend>
            <label><input type="radio" name="route" value="print" checked>Printed copy</label>
            <label><input type="radio" name="route" value="accessible">Accessible copy</label>
            <button onclick="preview()">Review</button>
        </fieldset>
        <script>
        let route;
        function preview() {
            route = document.querySelector('input[name=route]:checked').value;
            document.body.innerHTML = '<p>Review route</p><button onclick=save()>Confirm</button>';
        }
        function save() {
            localStorage.setItem('distribution', route);
            document.body.textContent = 'Selection saved';
        }
        </script>
        """
        async with _host(tmp_path, markup) as (fresh, load, _):
            result = await run_browser_observation_trial(
                fresh, load, storage_key="distribution", expected_value="accessible", history_depth=4,
            )
            assert result["status"] == "verified", result["reason"]
            assert len(result["replay"]["actions"]) == 3
            assert result["replay"]["reason"] == "goal_confirmed"

    asyncio.run(run())


def test_native_dropdown_options_are_bound_to_observed_elements(tmp_path: Path) -> None:
    async def run() -> None:
        markup = """
        <label>Delivery format
          <select id="format">
            <option value="a">Standard</option>
            <option value="b">Reader friendly</option>
            <option value="never" disabled>Unavailable</option>
            <option value="hidden" hidden>Concealed</option>
          </select>
        </label>
        <button onclick="review()">Review</button>
        <script>
        let selected;
        function review() {
            selected = document.querySelector('select').value;
            document.body.innerHTML = '<p>Review format</p><button onclick=save()>Confirm</button>';
        }
        function save() {
            localStorage.setItem('format', selected);
            document.body.textContent = 'Selection saved';
        }
        </script>
        """
        async with _host(tmp_path, markup) as (fresh, load, _):
            result = await run_browser_observation_trial(
                fresh, load, storage_key="format", expected_value="b", history_depth=4,
            )
            assert result["status"] == "verified", result["reason"]
            assert len(result["replay"]["actions"]) == 3
            assert result["replay"]["reason"] == "goal_confirmed"
        async with _host(tmp_path, markup) as (fresh, load, runs):
            episode = _Episode(fresh, load, "format", "b")
            async with episode.resources:
                sample = await episode.reset()
                assert len(sample.reading.legal_actions) == 3
                choices = [target for target in episode.actions.values() if isinstance(target, tuple)]
                assert len(choices) == 2
                await get_page_gateway().read(runs[-1], page_script("""() => {
                    const option = document.querySelectorAll('option')[1];
                    option.replaceWith(option.cloneNode(true));
                }"""), source="test.browser_trial")
                action = next(key for key, target in episode.actions.items() if isinstance(target, tuple))
                with pytest.raises(TraceReadStopped, match="control_replaced"):
                    await episode.attempt(action)
                assert not await episode.matches_stored_goal()

    asyncio.run(run())


def test_verified_browser_outcomes_are_reused_in_another_document_and_scoped_to_the_owner(tmp_path, monkeypatch):
    from core.cognition import finite_outcome_memory
    from core.cognition.finite_trace_model import FiniteTraceSpec
    from core.cognition.observed_task_learning import ObservedTask
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope

    monkeypatch.setattr(finite_outcome_memory, "state_root", lambda: tmp_path)

    async def observe(title, key, value):
        document = (
            f"<button onclick=\"localStorage.setItem('{key}','{value}');"
            f"document.body.textContent='{title} complete'\">{title}</button>"
            "<button onclick=\"document.body.textContent='Cancelled'\">Discard</button>"
        )
        memory = finite_outcome_memory.FiniteOutcomeMemory.for_conversation()
        async with _host(tmp_path, document) as (fresh, load, _):
            receipt = await run_browser_observation_trial(
                fresh, load, storage_key=key, expected_value=value, history_depth=2,
                close_inventory=True, memory=memory,
            )
        assert receipt["status"] == "verified", receipt["reason"]
        return receipt

    async def run():
        with bind_shared_past_scope(SharedPastScope("first", "workflow-owner", "owner")):
            first = await observe("Archive report", "archive", "complete")
        assert first["outcome_memory"] == {"retained": True, "reused_decisions": 0}
        with bind_shared_past_scope(SharedPastScope("later", "workflow-owner", "owner")):
            later = await observe("Release shipment", "release", "ready")
        assert later["outcome_memory"]["retained"] and later["outcome_memory"]["reused_decisions"] > 0
        assert first["goal_sha256"] != later["goal_sha256"]
        # The target now belongs to the public observation channel, with no
        # storage record or shared control name from the previous trials.
        from core.cognition.surface_goal import VisibleTextGoal

        with bind_shared_past_scope(SharedPastScope("surface", "workflow-owner", "owner")):
            markup = (
                "<button onclick=\"document.body.textContent='Calibration displayed'\">Present</button>"
                "<button onclick=\"document.body.textContent='Nothing displayed'\">Dismiss</button>"
            )
            async with _host(tmp_path, markup) as (fresh, load, _):
                surface = await run_browser_observation_trial(
                    fresh, load, surface_goal=VisibleTextGoal(kind="visible_text", text="Calibration displayed"),
                    close_inventory=True, history_depth=2,
                    memory=finite_outcome_memory.FiniteOutcomeMemory.for_conversation(),
                )
            assert surface["status"] == "verified", surface["reason"]
            assert surface["outcome_memory"]["retained"] and surface["outcome_memory"]["reused_decisions"] > 0
        with bind_shared_past_scope(SharedPastScope("other", "other-owner", "owner")):
            foreign = finite_outcome_memory.FiniteOutcomeMemory.for_conversation()
            task = ObservedTask.from_trace(FiniteTraceSpec.model_validate(later["acquisition"]["trace"]),
                                           memory=foreign, retain_outcomes=False)
        assert foreign is not None and foreign.reused_decisions == 0 and not foreign.retained
        assert task.certificate["status"] == "proved"

    asyncio.run(run())

@pytest.mark.parametrize("close_inventory", [True, False])
def test_browser_policy_is_retained_only_after_independent_goal_confirmation(tmp_path, close_inventory):
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory

    async def run():
        markup = """
        <script>window.onpagehide = () => localStorage.clear()</script>
        <button onclick="localStorage.setItem('out','1'); document.body.textContent='Done'">Commit</button>
        <button onclick="document.body.textContent='Discarded'">Discard</button>
        """
        memory = FiniteOutcomeMemory(tmp_path / "classes.sqlite3", scope="trial")
        async with _host(tmp_path, markup) as (fresh, load, _):
            receipt = await run_browser_observation_trial(fresh, load, storage_key="out", expected_value="1",
                                                          close_inventory=close_inventory, memory=memory)
        assert not receipt["route_retained"]
        assert receipt["status"] == "unresolved" and receipt["reason"] == "independent_goal_unconfirmed"
        assert not memory.retained and not (tmp_path / "classes.sqlite3").exists()

    asyncio.run(run())


def test_observable_goals_settle_on_live_controls_without_a_hidden_storage_contract(tmp_path):
    from core.cognition.surface_goal import ControlStateGoal, VisibleTextGoal

    async def run():
        cases = [
            ("""
             <p id="status">Awaiting review</p>
             <button onclick="document.querySelector('#status').textContent='Ready for dispatch';
                              document.querySelectorAll('button')[1].disabled=false">Review</button>
             <button disabled onclick="document.querySelector('#status').innerHTML='Dispatch <strong>accepted</strong>'">
                 Dispatch
             </button>
             """, VisibleTextGoal(kind="visible_text", text="Dispatch accepted"), 2),
            ("""
             <label>Routing channel<select>
               <option selected>Primary</option><option>Reserve</option>
             </select></label><button>Help</button>
             """, ControlStateGoal(kind="control_state", role="option", name="Reserve",
                                    context=("Routing channel",), state=True), 1),
            ("""
             <label><input type="checkbox" checked>Include draft</label>
             <button>Review</button>
             """, ControlStateGoal(kind="control_state", role="checkbox", name="Include draft", state=False), 1),
        ]
        for document, goal, length in cases:
            async with _host(tmp_path, document) as (fresh, load, runs):
                result = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=length)
                assert result["status"] == "verified", result["reason"]
                assert len(result["replay"]["actions"]) == length
                assert result["goal_observation"] == goal.kind
                assert result["goal_sha256"] == canonical_request_hash(goal.model_dump(mode="json"))
                assert len({page.context for page in runs}) == len(runs)

    asyncio.run(run())


def test_surface_goal_does_not_count_hidden_or_preexisting_content(tmp_path):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        goal = VisibleTextGoal(kind="visible_text", text="Dispatch accepted")
        for document, expected in [
            ("<p>Dispatch accepted</p><button>Begin</button>", "goal_already_present"),
            ("""<button onclick="document.body.innerHTML='<p style=opacity:0>Dispatch accepted</p>'">
                    Begin</button>""", "no_bounded_winning_policy"),
            ("""<p>Pending</p><button onclick="document.querySelector('p').innerHTML='Not <em>Dispatch accepted</em>'; this.disabled=true">
                    Begin</button>""", "no_bounded_winning_policy"),
            ("""<p>Pending</p><button onclick="document.querySelector('p').innerHTML='Dispatch<br>accepted'; this.disabled=true">
                    Begin</button>""", "no_bounded_winning_policy"),
            ("""<div id=field>Pending</div><button
                   onclick="document.querySelector('#field').innerHTML='<div>Dispatch</div><div>accepted</div>'; this.disabled=true">
                    Begin</button>""", "no_bounded_winning_policy"),
        ]:
            async with _host(tmp_path, document) as (fresh, load, _):
                result = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=2)
                assert result["status"] == "unresolved" and result["reason"] == expected

    asyncio.run(run())


@pytest.mark.parametrize("style", [
    ".status em { color: transparent }",
    ".status { position: absolute; left: -3000px }",
    ".status { position: absolute; top: 200vh }",
    ".status { -webkit-text-fill-color: transparent }",
    ".status { clip-path: inset(100%) }",
    ".status { width: 12px; white-space: nowrap; overflow: hidden }",
    ".status::before { content: 'Not ' }",
    ".status em::after { content: ' pending review' }",
    ".generated::before { content: 'Not ' }",
])
def test_text_goals_leave_unverified_paint_and_generated_content_open(tmp_path, style):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        document = f"""
          <style>{style}</style>
          <p class="status">Pending</p>
          <button onclick="document.querySelector('.status').innerHTML=
              '<span class=generated></span>Dispatch <em>accepted</em>'; this.disabled=true">Begin</button>
        """
        async with _host(tmp_path, document) as (fresh, load, _):
            goal = VisibleTextGoal(kind="visible_text", text="Dispatch accepted")
            receipt = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=1)
            assert receipt["status"] == "unresolved"
            assert receipt["reason"] == "visible_text_appearance_unconfirmed"

    asyncio.run(run())


def test_style_uncertainty_in_one_field_does_not_hide_another_field(tmp_path):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        document = """
          <style>.banner::before { content: 'Draft: ' }</style>
          <p class="banner">Notes</p>
          <p id="status">Pending</p>
          <button onclick="document.querySelector('#status').innerHTML='Dispatch <em>accepted</em>';
                           this.disabled=true">Begin</button>
        """
        async with _host(tmp_path, document) as (fresh, load, _):
            goal = VisibleTextGoal(kind="visible_text", text="Dispatch accepted")
            receipt = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=1)
            assert receipt["status"] == "verified", receipt["reason"]

    asyncio.run(run())


def test_surface_goal_requires_a_separate_current_readback(tmp_path):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        goal = VisibleTextGoal(kind="visible_text", text="Ready")
        markup = """<p>Pending</p><button onclick="document.querySelector('p').textContent='Ready'">Begin</button>"""
        async with _host(tmp_path, markup) as (fresh, load, runs):
            episode = _Episode(fresh, load, None, None, surface_goal=goal)
            async with episode.resources:
                sample = await episode.reset()
                action, = sample.reading.legal_actions
                accepted, sample = await episode.attempt(action)
                assert accepted and sample.reading.terminal == 1
                assert await episode.confirm()
                await get_page_gateway().read(
                    runs[-1], page_script("() => { document.querySelector('p').hidden = true; }"),
                    source="test.browser_trial",
                )
                assert not await episode.confirm()

    asyncio.run(run())


def test_surface_conditions_must_be_true_in_the_same_readback(tmp_path):
    from core.cognition.surface_goal import AllSurfaceGoals, ControlStateGoal, VisibleTextGoal

    goal = AllSurfaceGoals(kind="all", conditions=(
        VisibleTextGoal(kind="visible_text", text="Ready"),
        ControlStateGoal(kind="control_state", role="checkbox", name="Reviewed", state=True),
    ))
    markup = """
    <label><input type="checkbox" oninput="document.querySelector('p').textContent='Pending'">Reviewed</label>
    <p>Pending</p>
    <button onclick="document.querySelector('p').textContent='Ready'">Publish</button>
    """

    async def run():
        async with _host(tmp_path, markup) as (fresh, load, runs):
            episode = _Episode(fresh, load, None, None, surface_goal=goal)
            async with episode.resources:
                await episode.reset()
                review = next(key for key, index in episode.actions.items() if index == 0)
                publish = next(key for key, index in episode.actions.items() if index == 1)
                _, sample = await episode.attempt(publish)
                assert sample.reading.terminal is None
                assert not await episode.confirm()
                _, sample = await episode.attempt(review)
                assert sample.reading.terminal is None
                assert not await episode.confirm()
                _, sample = await episode.attempt(publish)
                assert sample.reading.terminal == 1
                assert await episode.confirm()
                await get_page_gateway().read(
                    runs[-1], page_script("() => { document.querySelector('input').checked = false; }"),
                    source="test.browser_trial",
                )
                assert not await episode.confirm()
                await get_page_gateway().read(runs[-1], _REPLACE, source="test.browser_trial")
                with pytest.raises(TraceReadStopped, match="control_replaced"):
                    await episode.confirm()

    asyncio.run(run())


def test_surface_conjunction_rejects_conflicting_states_for_a_control():
    from core.cognition.surface_goal import AllSurfaceGoals, ControlStateGoal

    reviewed = ControlStateGoal(kind="control_state", role="checkbox", name="Reviewed", state=True)
    with pytest.raises(ValueError, match="opposing states"):
        AllSurfaceGoals(kind="all", conditions=(reviewed, reviewed.model_copy(update={"state": False})))


def test_unfamiliar_controls_take_their_labels_from_visible_references(tmp_path):
    from core.cognition.surface_goal import AllSurfaceGoals, ControlStateGoal, VisibleTextGoal

    document = """
      <p id="area">Parcel review</p><p id="hold">Hold</p><p id="release">Release</p>
      <section aria-labelledby="area">
        <button aria-labelledby="hold operation" aria-pressed="false"
                onclick="this.setAttribute('aria-pressed','true')">Next</button>
        <button aria-labelledby="release operation" aria-label="Other" aria-pressed="false"
                onclick="this.setAttribute('aria-pressed','true');
                         document.getElementById('status').textContent='Released'">Next</button>
      </section>
      <p id="operation">parcel</p><p id="status">Awaiting review</p>
    """
    goal = AllSurfaceGoals(kind="all", conditions=(
        VisibleTextGoal(kind="visible_text", text="Released"),
        ControlStateGoal(kind="control_state", role="button", name="Release parcel",
                         context=("Parcel review",), state=True),
    ))

    async def run():
        async with _host(tmp_path, document) as (fresh, load, runs):
            result = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=2)
            assert result["status"] == "verified", result["reason"]
            assert len(result["replay"]["actions"]) == 1
            assert len({page.context for page in runs}) == len(runs)

    asyncio.run(run())


@pytest.mark.parametrize("heading", [
    '<span id="anchor" hidden>Hidden</span>',
    '<span id="anchor">Left</span><span id="anchor">Right</span>',
    '<span id="other">Missing reference</span>',
])
def test_an_unresolved_label_reference_cannot_supply_a_control(tmp_path, heading):
    async def run():
        document = f"""{heading}<button aria-labelledby="anchor" onclick="localStorage.setItem('out','1')">
          A fallback label that names a different control
        </button>"""
        async with _host(tmp_path, document) as (fresh, load, _):
            result = await run_browser_observation_trial(fresh, load, storage_key="out", expected_value="1")
            assert result["status"] == "unresolved" and result["reason"] == "unresolved_control_label"

    asyncio.run(run())


def test_a_label_change_cancels_its_old_action_before_dispatch(tmp_path):
    async def run():
        document = """<button aria-labelledby="target" onclick="localStorage.setItem('out','1')">Choose</button>
                      <p id="target">Copy</p>"""
        async with _host(tmp_path, document) as (fresh, load, runs):
            episode = _Episode(fresh, load, "out", "1")
            async with episode.resources:
                sample = await episode.reset()
                action, = sample.reading.legal_actions
                update = page_script("() => { document.getElementById('target').textContent = 'Archive'; }")
                await get_page_gateway().read(runs[-1], update, source="test.browser_trial")
                with pytest.raises(TraceReadStopped, match="stale_control"):
                    await episode.attempt(action)
                assert not await episode.matches_stored_goal()

    asyncio.run(run())


@pytest.mark.parametrize("words", [
    'The page should display “Saved or queued” and the checkbox named “Print and archive” in “Options” is not checked.',
    'The “Print and archive” checkbox under “Options” must be unchecked; show “Saved or queued”.',
    'The check box labelled “Print and archive” in “Options” must not be checked and the page should show “Saved or queued”.',
    'The “Print and archive” check box in “Options” shouldn’t be checked and show “Saved or queued”.',
])
def test_worded_goals_preserve_literal_words_and_control_polarity(words):
    from core.cognition.surface_goal import read_surface_goal

    reading = read_surface_goal(words).model_dump(mode="json")
    constraints = {item["kind"]: item for item in reading["conditions"]}
    assert constraints["visible_text"]["text"] == "Saved or queued"
    assert constraints["control_state"] == {
        "kind": "control_state", "role": "checkbox", "name": "Print and archive",
        "context": ["Options"], "state": False,
    }


@pytest.mark.parametrize("words", [
    'If the page shows “Draft”, open it.',
    'Show “Ready” or “Pending”.',
    'Show “Ready” and send the report.',
    'Show @.',
    'Show @“Ready”.',
    'Show “Ready” and then display “Accepted”.',
    'The “Format” option is pressed.',
    'The “Print” checkbox is checked and the “Print” checkbox is not checked.',
    'The “Print” checkbox is checked. Notes “maybe”.',
    'Display “unfinished',
])
def test_goal_words_cannot_admit_actions_conflicts_or_partial_readings(words):
    from core.cognition.surface_goal import read_surface_goal

    with pytest.raises(ValueError):
        read_surface_goal(words)

def test_punctuation_inside_a_goal_literal_preserves_the_value():
    from core.cognition.surface_goal import read_surface_goal

    assert read_surface_goal('Display “Saved @ home; ready.”').text == "Saved @ home; ready."


def test_verified_route_guides_fresh_probes_and_yields_to_changed_readings(tmp_path):
    """Learning changes which branches fit in a later trial's budget."""
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.surface_goal import VisibleTextGoal

    def identity(name):
        return canonical_request_hash(["button", name])

    controls = sorted(["Line feed", "Rescan", "Prepare rolls"], key=identity)
    exits = sorted(["Split", "Splice"], key=identity)
    db = tmp_path / "route.sqlite3"

    async def trial(*, scope="owner", goal="Aligned", budget=12, changed=False, reverse=False, close=False):
        reveal = "this.parentElement.hidden=true;document.querySelector('section').hidden=false"
        front = ""
        for label in (reversed(controls) if reverse else controls):
            effect = reveal if label == controls[-1] else "document.body.textContent='Idle'"
            front += f'<button onclick="{effect}">{label}</button>'
        back = "".join(
            f"""<button onclick="document.body.textContent='{result}'">{label}</button>"""
            for label, result in zip(exits, ["Aligned", "Idle"] if changed else ["Idle", "Aligned"], strict=True)
        )
        markup = f"<main>{front}</main><section hidden>{'Manual' if changed else 'Auto'}{back}</section>"
        async with _host(tmp_path, markup) as (fresh, load, _):
            return await run_browser_observation_trial(
                fresh, load, surface_goal=VisibleTextGoal(kind="visible_text", text=goal), observation_budget=budget,
                history_depth=2, transition_budget=20, memory=FiniteOutcomeMemory(db, scope=scope),
                close_inventory=close,
            )

    async def run():
        before = await trial(budget=4)
        assert before["status"] == "unresolved" and not db.exists()
        cold = await trial()
        assert cold["status"] == "verified" and cold["route_retained"]
        assert cold["acquisition"]["visits"] > 4
        assert cold["replay"]["actions"] == [identity(controls[-1]), identity(exits[-1])]
        assert all(word.encode() not in db.read_bytes() for word in [*controls, *exits, "Aligned"])
        for args in ({"scope": "elsewhere"}, {"goal": "Second target"}, {"close": True}):
            miss = await trial(budget=4, **args)
            assert miss["status"] == "unresolved"
            assert miss["acquisition"]["route_search"]["proposed"] == 0
        warm = await trial(budget=4, reverse=True)
        assert warm["status"] == "verified" and warm["replay"]["reason"] == "goal_confirmed"
        assert warm["acquisition"]["route_search"] == {"proposed": 2, "refuted": 0}
        assert warm["acquisition"]["visits"] == 4
        assert warm["acquisition"]["model"]["status"] == "unresolved"
        assert warm["replay"]["actions"] == cold["replay"]["actions"]
        revised = await trial(changed=True)
        assert revised["acquisition"]["route_search"] == {"proposed": 1, "refuted": 1}
        assert revised["status"] == "verified" and revised["route_retained"]
        assert revised["replay"]["actions"] == [identity(controls[-1]), identity(exits[0])]
        later = await trial(budget=4, changed=True)
        assert later["status"] == "verified" and later["replay"]["actions"] == revised["replay"]["actions"]

    asyncio.run(run())


def test_pixel_trials_discover_actions_without_dom_controls_and_recheck_saved_path(tmp_path):
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory

    def label(x, y):
        return canonical_request_hash(["region", x, y])

    choices = sorted([(60, 66), (203, 85), (332, 61)], key=lambda point: label(*point))
    commit = (195, 180)
    # Only the experiment sees the hit regions. Every DOM read of the
    # canvas would see the same empty control inventory at all three steps.
    markup = f"""
        <style>body {{margin:0}}</style>
        <canvas width=410 height=240></canvas>
        <script>
          const panel = document.querySelector('canvas'), ctx = panel.getContext('2d');
          let stage = 0;
          function paint(x,y) {{
            ctx.fillStyle = '#2985b8';
            ctx.fillRect(x-32, y-21, 64, 42);
            ctx.fillStyle = 'white';
            ctx.fillText('go?', x-7, y+5);
          }}
          const points = {list(map(list, choices))};
          points.forEach(p => paint(...p));
          panel.addEventListener('click', e => {{
            const hit = (x,y) => Math.abs(e.offsetX-x)<30 && Math.abs(e.offsetY-y)<19;
            ctx.clearRect(0,0,410,240);
            if (stage === 0 && hit(...points[2])) {{
              stage = 1;
              paint(...{list(commit)});
            }} else if (stage === 1 && hit(...{list(commit)})) {{
              localStorage.setItem('progress','settled');
            }}
          }});
        </script>"""

    async def run():
        async with _host(tmp_path, markup) as (fresh, load, _):
            async def trial(budget):
                return await run_browser_observation_trial(
                    fresh, load, storage_key="progress", expected_value="settled",
                    observation_budget=budget, history_depth=2, observation="pixels",
                    memory=FiniteOutcomeMemory(tmp_path / "paths.db", scope="panel-owner"),
                )

            initial = await trial(10)
            assert initial["status"] == "verified", initial
            assert initial["route_retained"]
            trace = initial["acquisition"]["trace"]
            assert all(row["legal_actions"] is None for row in trace["states"].values())
            assert initial["acquisition"]["model"]["status"] == "unresolved"
            assert initial["acquisition"]["visits"] == 6
            assert len(initial["replay"]["actions"]) == 2
            assert initial["replay"]["actions"][0] == label(*choices[-1])
            repeated = await trial(4)
            assert repeated["status"] == "verified"
            assert repeated["acquisition"]["visits"] == 4
            assert repeated["acquisition"]["route_search"] == {"proposed": 2, "refuted": 0}
            assert repeated["replay"]["actions"] == initial["replay"]["actions"]

    asyncio.run(run())

_SHIFT_INK = page_script("""() => {
    document.querySelector('canvas').getContext('2d').fillRect(185, 15, 1, 1);
}""")


def test_a_single_changed_pixel_away_from_target_invalidates_the_observation(tmp_path):
    from core.cognition.browser_observation_trials import _PixelEpisode

    async def run():
        markup = """
            <canvas onclick="localStorage.setItem('out','1')"></canvas>
            <script>document.querySelector('canvas').getContext('2d').fillRect(50,50,80,45)</script>
        """
        async with _host(tmp_path, markup) as (fresh, load, runs):
            episode = _PixelEpisode(fresh, load, "out", "1")
            async with episode.resources:
                sample = await episode.reset()
                assert sample.reading.legal_actions is None
                action, = sample.action_hints
                await get_page_gateway().read(runs[-1], _SHIFT_INK, source="test.browser_trial")
                with pytest.raises(TraceReadStopped, match="stale_control"):
                    await episode.attempt(action)
                assert not await episode.matches_stored_goal()

    asyncio.run(run())


def test_pixel_trials_never_certify_absence_or_an_unconfirmed_write(tmp_path):
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory

    async def run():
        db = tmp_path / "rejected.sqlite3"
        for document, expected in [
            ("<canvas></canvas>", "control_inventory_needed"),
            ("""<canvas onclick="localStorage.setItem('out','1')"></canvas>
                <script>
                    document.querySelector('canvas').getContext('2d').fillRect(10,10,70,40);
                    window.onpagehide = () => localStorage.clear();
                </script>""", "independent_goal_unconfirmed"),
        ]:
            async with _host(tmp_path, document) as (fresh, load, _):
                result = await run_browser_observation_trial(
                    fresh, load, storage_key="out", expected_value="1", observation="pixels",
                    memory=FiniteOutcomeMemory(db, scope="unknown-app"),
                )
                assert result["status"] == "unresolved" and result["reason"] == expected
                assert not db.exists()
        with pytest.raises(ValueError, match="open inventory"):
            await run_browser_observation_trial(
                fresh, load, storage_key="out", expected_value="1", observation="pixels", close_inventory=True,
            )

    asyncio.run(run())


def test_pixel_appearance_transfer_rebinds_moved_controls_and_rejects_lookalikes(tmp_path):
    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory

    async def trial(order, *, changed=False, duplicate=False, budget=10, shift=0):
        palette = ["#138ffc", "#be3e99", "#1cd2a0"]
        if duplicate:
            palette[2] = palette[0]
        markup = f"""
            <canvas width="440" height="180"></canvas>
            <script>
              const canvas = document.querySelector('canvas'), pen = canvas.getContext('2d');
              const order = {order}, colors = {palette};
              for (let i = 0; i < order.length; ++i) {{
                pen.fillStyle = colors[order[i]];
                pen.fillRect(45+i*125, 50, 84, 36);
              }}
              let stage = 0;
              canvas.addEventListener('click', e => {{
                const choice = Math.floor((e.offsetX-45)/125);
                pen.clearRect(0,0,440,180);
                if (!stage && order[choice] === 1) {{
                  pen.fillStyle = '{'#333388' if changed else '#334433'}';
                  pen.fillRect(40 + order[0]*100 + {shift},110,45,45);
                  stage = 1;
                }} else if (stage && e.offsetY > 110 && Math.abs(e.offsetX-62-order[0]*100-{shift})<20) {{
                  localStorage.setItem('stage','accepted');
                }}
              }});
            </script>
        """
        async with _host(tmp_path, markup) as (fresh, load, _):
            return await run_browser_observation_trial(
                fresh, load, storage_key="stage", expected_value="accepted", observation="pixels",
                history_depth=2, observation_budget=budget,
                memory=FiniteOutcomeMemory(tmp_path / "learning.sqlite3", scope="same-owner"),
            )

    async def run():
        original = await trial([0, 1, 2])
        assert original["status"] == "verified" and original["route_retained"]
        later = await trial([0, 1, 2], shift=70, budget=4)
        assert later["status"] == "verified", later
        assert later["acquisition"]["route_search"] == {"proposed": 2, "projected_probes": 1, "refuted": 1}
        assert later["replay"]["observations"][0] == original["replay"]["observations"][0]
        assert later["replay"]["observations"][1] != original["replay"]["observations"][1]
        moved = await trial([1, 2, 0], budget=4)
        assert moved["status"] == "verified", moved
        assert moved["replay"]["actions"] == original["replay"]["actions"]
        assert all(left != right for left, right in zip(
            moved["replay"]["observations"][:2], original["replay"]["observations"][:2], strict=True,
        ))
        assert moved["acquisition"]["route_search"] == {"proposed": 2, "projected_probes": 2, "refuted": 0}
        # The first action now shows a different second target. Its old
        # appearance cannot authorize the continuation at its old location.
        changed = await trial([2, 0, 1], changed=True)
        assert changed["status"] == "verified"
        assert changed["acquisition"]["route_search"]["projected_probes"] == 1
        assert changed["acquisition"]["route_search"]["refuted"] == 1
        assert changed["replay"]["actions"][-1] != original["replay"]["actions"][-1]
        ambiguous = await trial([2, 1, 0], duplicate=True)
        assert ambiguous["acquisition"]["route_search"]["proposed"] == 0
        assert ambiguous["status"] == "verified"

    asyncio.run(run())


def test_one_goal_survives_a_switch_from_native_controls_to_pixels_and_back(tmp_path):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        markup = """
          <button id="first">Load swatches</button>
          <script>
          document.getElementById('first').onclick = () => {
            document.body.innerHTML = '<canvas width=430 height=150>Complete</canvas>';
            const canvas = document.querySelector('canvas');
            canvas.getContext('2d').fillRect(140,40,60,55);
            canvas.onclick = e => {
              if (e.offsetX > 140 && e.offsetX < 200 && e.offsetY > 40 && e.offsetY < 95) {
                document.body.innerHTML = '<button id="last">Keep selection</button>';
                document.getElementById('last').onclick = () => document.body.innerHTML = '<p>Complete</p>';
              }
            };
          };
          </script>
        """
        goal = VisibleTextGoal(kind="visible_text", text="Complete")
        async with _host(tmp_path, markup) as (fresh, load, _):
            receipt = await run_browser_observation_trial(
                fresh, load, surface_goal=goal, history_depth=3, observation="adaptive",
            )
            assert receipt["status"] == "verified", receipt
            assert receipt["replay"]["reason"] == "goal_confirmed"
            assert receipt["instrument"] == "adaptive"
            assert receipt["action_instruments"] == ["controls", "pixels", "controls"]
            assert receipt["acquisition"]["model"]["status"] == "unresolved"
            assert receipt["require_closed_inventory"] is False

    asyncio.run(run())


@pytest.mark.parametrize("style", [
    "p { color:transparent }",
    "p { color:white }",
    "body { background:#888 } p { color:#888 }",
    "div { position:fixed; inset:155px 0 0; background:black; pointer-events:none }",
    "p { position:absolute; top:150vh }",
    "div { position:fixed; top:155px; left:0; right:0; bottom:0; background:black }",
])
def test_visible_goal_on_an_unlisted_surface_cannot_be_met_by_hidden_text(tmp_path, style):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        markup = """
          <canvas onclick="document.querySelector('p').textContent='Approved'"></canvas>
          <p>Pending</p><div></div>
          <script>document.querySelector('canvas').getContext('2d').fillRect(40,40,60,55)</script>
        """
        markup += f"<style>{style}</style>"
        goal = VisibleTextGoal(kind="visible_text", text="Approved")
        async with _host(tmp_path, markup) as (fresh, load, _):
            receipt = await run_browser_observation_trial(
                fresh, load, surface_goal=goal, history_depth=1, observation="adaptive",
            )
            assert receipt["status"] == "unresolved" and "route_retained" not in receipt
            assert receipt["reason"] == "visible_text_appearance_unconfirmed"

    asyncio.run(run())

@pytest.mark.parametrize("style", ['aria-hidden="true"', 'inert', 'hidden style="display:inline"'])
def test_visibly_negated_goal_cannot_drop_an_accessibility_excluded_word(tmp_path, style):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        markup = f"""
          <p><span {style}>Not </span><em>Pending</em></p>
          <button onclick="document.querySelector('em').textContent='Approved'; this.disabled=true">Check</button>
        """
        goal = VisibleTextGoal(kind="visible_text", text="Approved")
        async with _host(tmp_path, markup) as (fresh, load, _):
            receipt = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=1)
            assert receipt["status"] == "unresolved"

    asyncio.run(run())


def test_pixel_hover_rechecks_the_frame_before_pressing(tmp_path):
    from core.cognition.browser_observation_trials import _PixelEpisode

    async def run():
        document = """
            <canvas onpointermove="this.getContext('2d').clearRect(30,20,140,110)"
                    onpointerdown="localStorage.setItem('out','1')"></canvas>
            <script>document.querySelector('canvas').getContext('2d').fillRect(50,50,80,45)</script>
        """
        async with _host(tmp_path, document) as (fresh, load, _):
            episode = _PixelEpisode(fresh, load, "out", "1")
            async with episode.resources:
                sample = await episode.reset()
                action, = sample.action_hints
                with pytest.raises(TraceReadStopped, match="stale_control"):
                    await episode.attempt(action)
                assert not await episode.matches_stored_goal()

    asyncio.run(run())


def test_goal_confirmation_keeps_the_terminal_surface_bound(tmp_path):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        document = """
            <button onclick="document.body.innerHTML='<p>Saved</p><p>Batch A</p>'">Commit</button>
        """
        async with _host(tmp_path, document) as (fresh, load, runs):
            episode = _Episode(fresh, load, None, None, surface_goal=VisibleTextGoal(kind="visible_text", text="Saved"))
            async with episode.resources:
                sample = await episode.reset()
                action, = sample.reading.legal_actions
                await episode.attempt(action)
                assert await episode.confirm()
                await get_page_gateway().read(
                    runs[-1], page_script("() => {document.querySelector('p:last-child').textContent='Batch B'}"),
                    source="test.browser_trial",
                )
                assert not await episode.confirm()

    asyncio.run(run())


def test_reacquire_separately_authored_workflows_from_a_goal_and_page(tmp_path):
    import json

    from core.cognition.finite_outcome_memory import FiniteOutcomeMemory
    from core.cognition.surface_goal import read_surface_goal

    async def trial(case):
        goal = read_surface_goal(case["goal"])
        async with _host(tmp_path, case["document"].removeprefix("<!doctype html>")) as (fresh, load, _):
            result = await run_browser_observation_trial(
                fresh, load, observation="adaptive", surface_goal=goal, history_depth=4,
                observation_budget=24, transition_budget=64,
                memory=FiniteOutcomeMemory(tmp_path / "routes.sqlite3", scope="owner"),
            )
            assert result["status"] == "verified", (case["title"], result["reason"])
            assert result["replay"]["reason"] == "goal_confirmed"
            assert len(result["replay"]["actions"]) == case["min_actions"]
            assert result["acquisition"]["model"]["status"] == "unresolved"
            return result

    async def run():
        cases = Path(__file__).parent / "fixtures" / "browser_workflows.json"
        for case in json.loads(cases.read_text(encoding="utf-8")):
            cold = await trial(case)
            assert cold["route_retained"] and cold["acquisition"]["route_search"]["proposed"] == 0
            warm = await trial(case)
            assert warm["replay"]["actions"] == cold["replay"]["actions"]
            assert warm["acquisition"]["route_search"] == {"proposed": case["min_actions"], "refuted": 0}
            assert warm["acquisition"]["visits"] <= cold["acquisition"]["visits"]

    asyncio.run(run())


def test_pixel_color_goal_reads_connected_area_and_canonical_rgb():
    import io
    from PIL import Image, ImageDraw
    from core.cognition.pixel_goal import PixelColorGoal, pixel_goal_matches, read_pixel_goal

    goal = read_pixel_goal("The viewport should contain a connected region of color #AA3300 covering at least 1200 pixels.")
    assert goal == PixelColorGoal(kind="pixel_color_region", color="#aa3300", minimum_pixels=1200)
    image = Image.new("RGB", (100, 100), "#ffffff")
    draw = ImageDraw.Draw(image)
    draw.rectangle((4, 4, 29, 29), fill="#aa3300")
    draw.rectangle((64, 64, 90, 90), fill="#aa3300")

    def png():
        stream = io.BytesIO()
        image.save(stream, format="PNG")
        return stream.getvalue()

    # The total area exceeds 1200. Neither connected region does.
    assert not pixel_goal_matches(png(), (100, 100), goal)
    draw.rectangle((3, 3, 39, 37), fill="#aa3300")
    assert pixel_goal_matches(png(), (100, 100), goal)
    with pytest.raises(ValueError, match="dimensions"):
        pixel_goal_matches(png(), (101, 100), goal)
    for bad in ("The page should show #aa3300.", "The page should not show a region of #aa3300 of at least 1200 pixels.",
                "The page should contain a region of #aa3300 covering at least 0 pixels."):
        with pytest.raises(ValueError):
            read_pixel_goal(bad)


def test_acquires_and_replays_a_route_to_a_pixel_only_terminal_condition(tmp_path):
    from core.cognition.pixel_goal import read_pixel_goal

    async def run():
        markup = """
            <canvas width=450 height=200></canvas>
            <script>
            const canvas = document.querySelector('canvas'), ctx=canvas.getContext('2d');
            const paint = (x,y,w,h,color) => {ctx.fillStyle=color;ctx.fillRect(x,y,w,h);};
            let step=0;
            paint(32,40,60,60,'#3355cc'); paint(260,40,60,60,'#449955');
            function blocked(){
                ctx.clearRect(0,0,450,200);
                paint(20,30,34,34,'#ea3511'); paint(350,30,34,34,'#ea3511');
            }
            canvas.onclick=e=>{
                if(step===0 && e.offsetX>260 && e.offsetX<320){
                    step=1; ctx.clearRect(0,0,450,200);
                    paint(90,45,70,70,'#ab4488');
                    paint(300,45,60,60,'#224488');
                }else if(step===1 && e.offsetX>90 && e.offsetX<160){
                    step=2; ctx.clearRect(0,0,450,200);
                    paint(120,35,76,76,'#ea3511');
                }else{step=3;blocked();}
            };
            </script>"""
        goal = read_pixel_goal("The screen must show a region of #ea3511 covering at least 2000 pixels.")
        async with _host(tmp_path, markup) as (fresh, load, _):
            result = await run_browser_observation_trial(fresh, load, observation="pixels", surface_goal=goal)
            assert result["status"] == "verified", result
            assert result["instrument"] == "viewport_pixels" and result["goal_observation"] == "pixel_color_region"
            assert result["replay"]["reason"] == "goal_confirmed" and len(result["replay"]["actions"]) == 2
            assert result["acquisition"]["model"]["status"] == "unresolved"
            assert result["goal_sha256"] == canonical_request_hash(goal.model_dump(mode="json"))
            with pytest.raises(ValueError, match="screenshot instrument"):
                await run_browser_observation_trial(fresh, load, observation="controls", surface_goal=goal)

    asyncio.run(run())


@pytest.mark.parametrize("status, expected", [("Calibrated", "verified"), ("Service needed", "unresolved")])
def test_delayed_surface_is_read_after_its_pending_update(tmp_path, status, expected):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        # The same text is briefly displayed in both versions. Only the
        # current result after the declared update may become a terminal.
        markup = """
        <main><p>Ready to start</p><button onclick="calibrate()">Calibrate</button></main>
        <script>
        function calibrate() {
            const main = document.querySelector('main');
            main.setAttribute('aria-busy', 'true');
            main.textContent = 'Calibrated';
            setTimeout(() => {
                main.textContent = FINAL_STATUS;
                main.removeAttribute('aria-busy');
            }, 160);
        }
        </script>
        """.replace("FINAL_STATUS", repr(status))
        async with _host(tmp_path, markup) as (fresh, load, _):
            goal = VisibleTextGoal(kind="visible_text", text="Calibrated")
            result = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=1)
            assert result["status"] == expected, result
            if expected == "verified":
                assert result["replay"]["reason"] == "goal_confirmed"
                assert len(result["replay"]["actions"]) == 1

    asyncio.run(run())


def test_unfinished_update_keeps_the_inventory_and_goal_open(tmp_path):
    from core.cognition.surface_goal import VisibleTextGoal

    async def run():
        markup = """<main aria-busy="true">
                     <p>Calibrated</p><button onclick="localStorage.setItem('out','1')">Save</button>
                    </main>"""
        async with _host(tmp_path, markup) as (fresh, load, _):
            goal = VisibleTextGoal(kind="visible_text", text="Calibrated")
            result = await run_browser_observation_trial(fresh, load, surface_goal=goal, history_depth=1)
            assert result["status"] == "unresolved" and result["reason"] == "surface_busy", result
            assert result["acquisition"]["instrument_activity"]["accepted_actions"] == 0

    asyncio.run(run())


def test_update_after_observation_withholds_the_retained_control(tmp_path):
    async def run():
        markup = """<button onclick="localStorage.setItem('out','1')">Save</button>"""
        async with _host(tmp_path, markup) as (fresh, load, runs):
            episode = _Episode(fresh, load, "out", "1")
            async with episode.resources:
                before = await episode.reset()
                action, = before.reading.legal_actions
                await get_page_gateway().read(
                    runs[-1], page_script("() => document.body.setAttribute('aria-busy','true')"),
                    source="test.browser_trial",
                )
                with pytest.raises(TraceReadStopped, match="surface_busy"):
                    await episode.attempt(action)
                assert not await episode.matches_stored_goal()

    asyncio.run(run())
