"""The source tab must show the page that supplied the applied image."""

from tools.browser_research_demo_proof import _receipt_evidence, _same_file


def _receipt(action, **result):
    return {"action": action, "ok": True, "result": result}


def _read(*receipts):
    return _receipt_evidence({"desktop_result": {"receipts": receipts}}, "report.pdf")


def test_wallpaper_proof_follows_the_selected_file_to_its_source_page(tmp_path):
    image = str(tmp_path / "chosen.png")
    source = "https://example.org/collections/cephalopods/42"
    wrong = "https://en.wikipedia.org/wiki/Squid"
    chosen = _receipt("fetch_topic_image", path=image, page_url=source, effect_verified=True)
    other = _receipt("fetch_topic_image", path=str(tmp_path / "other.png"), page_url=wrong, effect_verified=True)
    wallpaper = _receipt("system_control", domain="wallpaper", value=image, effect_verified=True)
    source_tab = _receipt("open_url", url=source, active_url=source, effect_verified=True)
    redirected_tab = _receipt("open_url", url=source, active_url=wrong, effect_verified=True)
    assert not _read(chosen, other, wallpaper, redirected_tab)["source_tab_opened"]
    assert not _read(chosen, other, wallpaper, _receipt("open_url", url=source))["source_tab_opened"]
    assert not _read(source_tab, chosen, wallpaper)["source_tab_opened"]
    verified = _read(chosen, other, wallpaper, source_tab)
    assert verified["source_tab_opened"]
    assert verified["wallpaper_source_url"] == source


def test_wallpaper_readback_requires_the_full_path(tmp_path):
    assert not _same_file(str(tmp_path / "other" / "same.png"), str(tmp_path / "same.png"))
    assert _same_file(str(tmp_path / "same.png"), str(tmp_path / "same.png"))
