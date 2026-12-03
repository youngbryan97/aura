from __future__ import annotations

from core.runtime.os_automation_effects import (
    DesktopSnapshot,
    EffectContract,
    EffectKind,
    EffectRequirement,
    FileFact,
    build_effect_contract,
    canonical_app_target,
    evaluate_effect_contract,
    extract_direct_application_targets,
    extract_target_apps,
    observe_paths,
)


def _snapshot(**overrides: object) -> DesktopSnapshot:
    values: dict[str, object] = {
        "frontmost_app": "Google Chrome",
        "frontmost_window": "Aura proof",
        "window_frame": (300, 100, 1100, 800),
        "desktop_frame": (0, 0, 1920, 1080),
        "window_minimized": False,
        "focused_value_excerpt": "",
        "browser_url": "https://example.com/start",
        "screen_text": "",
        "clipboard_excerpt": "",
        "running_apps": ("Finder", "Google Chrome"),
    }
    values.update(overrides)
    return DesktopSnapshot.from_mapping(values)


def test_file_observations_distinguish_absence_from_an_unreadable_path(tmp_path, monkeypatch):
    from core.runtime import os_automation_effects as effects

    missing = str(tmp_path / "missing.txt")
    unverified = str(tmp_path / "unreadable.txt")
    link = tmp_path / "linked.txt"
    link.symlink_to(missing)
    lstat = effects.os.lstat

    def read(path, *args, **kwargs):
        if str(path) == unverified:
            raise PermissionError(path)
        return lstat(path, *args, **kwargs)

    monkeypatch.setattr(effects.os, "lstat", read)
    absent, unknown, link_entry = observe_paths((missing, unverified, str(link)))
    assert absent.exists is False
    assert unknown.exists is None and unknown.error == "PermissionError"
    assert link_entry.exists is True and not link_entry.content_complete


def test_file_effect_verifies_exact_text_against_a_measured_baseline(tmp_path):
    path = str(tmp_path / "case::artifact.txt")
    content = "Section A\n  Exact Value"
    requirement = EffectRequirement("text", EffectKind.FILE_CONTAINS, content, "requested content", path=path)
    contract = EffectContract("file", "write exact content", (requirement,))
    assert contract.observed_paths == (path,)
    missing = _snapshot(files=observe_paths((path,)))

    artifact = tmp_path / "case::artifact.txt"
    artifact.write_text("Section A exact value", encoding="utf-8")
    assert not evaluate_effect_contract(contract, missing, _snapshot(files=observe_paths((path,)))).verified

    artifact.write_text(content, encoding="utf-8")
    after = _snapshot(files=observe_paths((path,)))
    unknown = _snapshot(files=(FileFact(path, error="PermissionError"),))
    assert evaluate_effect_contract(contract, missing, after).verified
    assert not evaluate_effect_contract(contract, unknown, after).verified
    assert not evaluate_effect_contract(contract, after, after).verified


def test_a_changed_file_cannot_turn_an_already_present_witness_into_an_effect(tmp_path):
    path = tmp_path / "report.txt"
    target = str(path)
    text = "requested text"
    contract = EffectContract("file", "add text", (
        EffectRequirement("body", EffectKind.FILE_CONTAINS, text, "content", path=target),
        EffectRequirement("size", EffectKind.FILE_NONEMPTY, target, "size"),
    ))
    path.write_text(text)
    before = _snapshot(files=observe_paths((target,)))
    path.write_text(text + "\nA different change")
    after = _snapshot(files=observe_paths((target,)))

    verdict = evaluate_effect_contract(contract, before, after)
    assert verdict.checks[0].passed and not verdict.checks[0].strong
    assert verdict.checks[1].strong
    assert not verdict.verified


def test_window_contract_rejects_generic_foreground_state() -> None:
    contract = build_effect_contract(
        "Resize the current browser window and arrange it on the left side of the screen."
    )
    before = _snapshot()
    unchanged = _snapshot()

    verdict = evaluate_effect_contract(contract, before, unchanged)

    assert contract.verifiable is True
    assert {item.kind for item in contract.requirements} == {
        EffectKind.APP_FRONTMOST,
        EffectKind.WINDOW_REGION,
    }
    assert verdict.verified is False
    assert any("expected window region" in reason for reason in verdict.failure_reasons)


def test_window_contract_verifies_requested_region_against_desktop_geometry() -> None:
    contract = build_effect_contract(
        "Resize the current browser window and arrange it on the left side of the screen."
    )
    before = _snapshot()
    partial_move = _snapshot(window_frame=(0, 24, 230, 408))
    after = _snapshot(window_frame=(0, 24, 940, 1030))

    partial_verdict = evaluate_effect_contract(contract, before, partial_move)
    verdict = evaluate_effect_contract(contract, before, after)

    assert partial_verdict.verified is False
    assert verdict.verified is True
    assert any("window_region=left_half" in evidence for evidence in verdict.evidence)


def test_text_contract_requires_visible_readback_not_clipboard_content() -> None:
    contract = build_effect_contract(
        "Open Notes and write the requested status note.",
        text_payload="Daily reliability review complete.",
    )
    before = _snapshot(frontmost_app="Finder")
    clipboard_only = _snapshot(
        frontmost_app="Notes",
        clipboard_excerpt="Daily reliability review complete.",
    )

    clipboard_verdict = evaluate_effect_contract(contract, before, clipboard_only)
    visible_verdict = evaluate_effect_contract(
        contract,
        before,
        _snapshot(
            frontmost_app="Notes",
            focused_value_excerpt="Daily reliability review complete.",
            clipboard_excerpt="Daily reliability review complete.",
        ),
    )

    assert clipboard_verdict.verified is False
    assert visible_verdict.verified is True


def test_user_app_wording_resolves_to_launchservices_identity() -> None:
    assert canonical_app_target("my Note app") == "Notes"
    contract = build_effect_contract("Open my Note app and write Hello.")
    assert {
        item.expected
        for item in contract.requirements
        if item.kind == EffectKind.APP_FRONTMOST
    } == {"Notes"}


def test_app_target_language_separates_apps_from_browser_surfaces() -> None:
    assert extract_target_apps(
        "Open the application DefinitelyNotInstalledAuraProbe."
    ) == ("DefinitelyNotInstalledAuraProbe",)
    assert extract_target_apps("Launch the app named Remote Studio.") == (
        "Remote Studio",
    )
    assert extract_target_apps("Open a tab for Google Docs.") == ()
    assert extract_target_apps("Open Google Docs and start typing.") == ()


def test_direct_application_targets_are_typed_without_an_installed_name_list() -> None:
    assert extract_direct_application_targets(
        "Open DefinitelyNotInstalledAuraProbe."
    ) == ("DefinitelyNotInstalledAuraProbe",)
    assert extract_direct_application_targets(
        "Can you open DefinitelyNotInstalledAuraProbe?"
    ) == ("DefinitelyNotInstalledAuraProbe",)
    assert extract_direct_application_targets("Launch the app named Remote Studio.") == (
        "Remote Studio",
    )


def test_direct_application_targets_reject_ordinary_objects() -> None:
    for request_text in (
        "Open your mind to the possibility.",
        "Open the question for discussion.",
        "Close the gap in our reasoning.",
    ):
        assert extract_direct_application_targets(request_text) == ()


def test_search_contract_verifies_active_browser_destination() -> None:
    contract = build_effect_contract(
        "Search Google for Aura causal verification.",
        expected_url="https://www.google.com/search?q=Aura+causal+verification",
    )
    verdict = evaluate_effect_contract(
        contract,
        _snapshot(browser_url="https://example.com/start"),
        _snapshot(browser_url="https://www.google.com/search?q=Aura%20causal%20verification"),
    )

    assert verdict.verified is True


def test_calculator_contract_requires_visible_expected_result() -> None:
    contract = build_effect_contract("Open Calculator and click 2 plus 3 equals.")
    wrong = evaluate_effect_contract(
        contract,
        _snapshot(frontmost_app="Finder"),
        _snapshot(frontmost_app="Calculator", focused_value_excerpt="4"),
    )
    correct = evaluate_effect_contract(
        contract,
        _snapshot(frontmost_app="Finder"),
        _snapshot(frontmost_app="Calculator", focused_value_excerpt="5"),
    )

    assert wrong.verified is False
    assert correct.verified is True
    assert any("calculation_result=5" in evidence for evidence in correct.evidence)


def test_named_interaction_requires_target_presence_and_visible_state_change() -> None:
    contract = build_effect_contract("Click the Continue button.")
    before = _snapshot(screen_text="Setup\nContinue")
    unchanged = _snapshot(screen_text="Setup\nContinue")
    changed = _snapshot(screen_text="Account details")

    assert evaluate_effect_contract(contract, before, unchanged).verified is False
    assert evaluate_effect_contract(contract, before, changed).verified is True


def test_unbounded_interaction_is_declared_unverifiable() -> None:
    contract = build_effect_contract("Click around until it works.")

    assert contract.verifiable is False
    assert contract.unsupported_reasons


def test_quit_app_requires_running_app_readback() -> None:
    contract = build_effect_contract("Quit the Preview app.")
    before = _snapshot(running_apps=("Finder", "Preview"))
    after = _snapshot(frontmost_app="Finder", running_apps=("Finder",))

    verdict = evaluate_effect_contract(contract, before, after)

    assert verdict.verified is True
    assert any("app_not_running=Preview" in evidence for evidence in verdict.evidence)


def test_close_window_is_not_misrepresented_as_process_termination() -> None:
    contract = build_effect_contract("Close the Preview app.")

    assert contract.verifiable is False
    assert any("window-closure" in reason for reason in contract.unsupported_reasons)


def test_generic_app_descriptor_does_not_become_a_fake_application_name() -> None:
    contract = build_effect_contract("Open a visible app and prepare a short note.")

    assert contract.verifiable is False
    assert contract.requirements == ()


def test_incidental_app_name_in_content_is_not_an_execution_target() -> None:
    contract = build_effect_contract(
        "Write a report about Chrome into Notes.",
        text_payload="Chrome release notes",
    )

    targets = {
        item.expected
        for item in contract.requirements
        if item.kind == EffectKind.APP_FRONTMOST
    }
    assert targets == {"Notes"}


def test_supported_prefix_cannot_hide_unverified_destructive_suffix() -> None:
    contract = build_effect_contract("Open Notes and delete the current note.")

    assert contract.verifiable is False
    assert any("deletion" in reason for reason in contract.unsupported_reasons)


def test_connector_variants_cannot_hide_unverified_destructive_suffix() -> None:
    for goal in (
        "Open Notes to delete the current note.",
        "Open Notes where you should delete the current note.",
        "Open Notes; please delete the current note.",
    ):
        contract = build_effect_contract(goal)
        assert contract.verifiable is False
        assert any("deletion" in reason for reason in contract.unsupported_reasons)


def test_action_target_stops_before_then_or_to_connector() -> None:
    then_contract = build_effect_contract(
        'Open Notes then type "Daily review complete".'
    )
    to_contract = build_effect_contract(
        'Open Notes to type "Daily review complete".'
    )

    assert {
        item.expected
        for item in then_contract.requirements
        if item.kind == EffectKind.APP_FRONTMOST
    } == {"Notes"}
    assert {
        item.expected
        for item in to_contract.requirements
        if item.kind == EffectKind.APP_FRONTMOST
    } == {"Notes"}
