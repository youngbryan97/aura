from core.security.constitutional_guard import ConstitutionalGuard


def test_literal_file_admission_uses_resolved_directory_ownership(tmp_path, monkeypatch):
    import tempfile

    work = tmp_path / "workspace"
    external = tmp_path / "unrelated"
    scratch = tmp_path / "scratch"
    for directory in (work, external, scratch):
        directory.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(scratch))
    # These fixture paths exercise the directory contract without accessing
    # the referenced file or running the submitted source.
    guard = ConstitutionalGuard()
    assert guard.check_code("open('./owned.txt')")["safe"]
    assert guard.check_code(f"open({str(scratch / 'owned.txt')!r})")["safe"]
    assert not guard._allowed_literal_file(str(external.relative_to(tmp_path) / "other.txt"))
    assert not guard.check_action("file_operation", {"action": "delete", "path": ""})
    assert guard.check_action("file_operation", {"action": "delete", "path": str(work / "owned.txt")})
