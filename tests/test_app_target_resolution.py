from __future__ import annotations

from core.runtime.app_target_resolution import (
    InstalledApp,
    exact_installed_app,
    resolve_installed_app_target,
)


def test_alias_is_grounded_in_the_installed_app_inventory() -> None:
    result = resolve_installed_app_target(
        "my Note app",
        installed_apps=(InstalledApp("Notes", "/System/Applications/Notes.app"),),
    )

    assert result.resolved == "Notes"
    assert result.app_path == "/System/Applications/Notes.app"
    assert result.method == "installed_exact"
    assert result.corrected is True


def test_unique_inflection_is_corrected_without_guessing() -> None:
    result = resolve_installed_app_target(
        "Reminder",
        installed_apps=(
            InstalledApp("Reminders", "/System/Applications/Reminders.app"),
            InstalledApp("Notes", "/System/Applications/Notes.app"),
        ),
    )

    assert result.resolved == "Reminders"
    assert result.method == "installed_inflection"


def test_ambiguous_or_weak_similarity_is_not_launchable_without_os_evidence() -> None:
    result = resolve_installed_app_target(
        "Studio",
        installed_apps=(
            InstalledApp("Audio Studio", "/Applications/Audio Studio.app"),
            InstalledApp("Video Studio", "/Applications/Video Studio.app"),
        ),
        launchservices_lookup=lambda _name: "",
    )

    assert result.resolved == ""
    assert result.app_path == ""
    assert result.method == "application_not_found"
    assert result.alternatives


def test_launchservices_can_ground_an_app_outside_the_bounded_inventory() -> None:
    result = resolve_installed_app_target(
        "Remote Studio",
        installed_apps=(InstalledApp("Notes", "/Applications/Notes.app"),),
        launchservices_lookup=lambda name: (
            "/Volumes/Apps/Remote Studio.app" if name == "Remote Studio" else ""
        ),
    )

    assert result.resolved == "Remote Studio"
    assert result.app_path == "/Volumes/Apps/Remote Studio.app"
    assert result.method == "launchservices_exact"


def test_generic_app_word_is_not_launchable() -> None:
    result = resolve_installed_app_target(
        "the app",
        installed_apps=(InstalledApp("Notes", "/System/Applications/Notes.app"),),
    )

    assert result.launchable is False
    assert result.method == "missing_target"


def test_a_path_names_the_app_at_that_place_and_no_other(tmp_path) -> None:
    here, elsewhere = tmp_path / "Applications" / "Glaze.app", tmp_path / "Downloads" / "Glaze.app"
    for bundle in (here, elsewhere):
        bundle.mkdir(parents=True)
    installed = (InstalledApp(name="Glaze", path=str(here)),)

    assert exact_installed_app(str(here), installed_apps=installed) == installed[0]
    assert exact_installed_app(f"{here}/", installed_apps=installed) == installed[0]
    # The same name in another folder is another program.
    assert exact_installed_app(str(elsewhere), installed_apps=installed) is None
    assert exact_installed_app("Glaze", installed_apps=installed) == installed[0]


def test_an_app_opened_as_a_file_gets_the_check_an_app_gets() -> None:
    from core.skills.sovereign_terminal import TerminalInput

    assert TerminalInput(action="open_file", target="/tmp/Glaze.app").action == "open_app"
    assert TerminalInput(action="open_file", target="/tmp/glaze.pdf").action == "open_file"
    assert TerminalInput(action="view_file", target="/tmp/notes.app.txt").action == "view_file"
