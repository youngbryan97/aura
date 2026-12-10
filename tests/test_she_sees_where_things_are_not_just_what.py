"""The OS handed her the layout and it was thrown away one line before use.

macOS Vision computes the position of every recognized text run: each
VNRecognizedTextObservation carries a boundingBox. ``_ocr_image_text`` read
``.string()`` off the top candidate and discarded the geometry, returning
``"\\n".join(lines)``.

So the flat text a caller received was not what the OS produced — it was what
survived. Anything laid out in two dimensions arrived as a column of strings in
reading order: a table lost its columns, a form lost which label belonged to
which field, a grid lost the grid. Any task that needs to know WHERE something
is was unreachable, and the cause was invisible because OCR appeared to be
working perfectly.

This was never a missing capability. It was a dropped field.
"""
from __future__ import annotations

import pytest

from core.capabilities.host_automation import AutomationReceipt


def test_a_perception_receipt_can_carry_layout():
    """`result` is the words; `layout` is the same reading with geometry."""
    receipt = AutomationReceipt(
        action="get_screen_text",
        target="",
        adapter="ocr",
        success=True,
        result="Score 2048",
        layout=[{"text": "Score", "x": 0.1, "y": 0.2}],
    )

    assert receipt.layout[0]["text"] == "Score"


def test_layout_defaults_to_empty_rather_than_none():
    """Callers iterate it; None would make every reader defensive."""
    receipt = AutomationReceipt(
        action="x", target="", adapter="ocr", success=True, result=""
    )

    assert receipt.layout == []


def test_two_receipts_do_not_share_one_layout_list():
    """A mutable default would leak one screen's geometry into the next."""
    first = AutomationReceipt(action="a", target="", adapter="ocr", success=True)
    second = AutomationReceipt(action="b", target="", adapter="ocr", success=True)

    first.layout.append({"text": "only mine"})

    assert second.layout == []


def test_regions_are_read_in_the_same_pass_as_the_text():
    """One screenshot is recognized once, even when a text box is unreadable."""
    import sys
    from types import SimpleNamespace

    from core.capabilities.host_automation import HostAutomationProvider as HostAutomation

    def candidate(text):
        return SimpleNamespace(string=lambda: text, confidence=lambda: 0.95)

    def observation(text, bounds):
        return SimpleNamespace(topCandidates_=lambda _count: [candidate(text)], boundingBox=lambda: bounds)

    bounds = SimpleNamespace(origin=SimpleNamespace(x=0.25, y=0.25), size=SimpleNamespace(width=0.5, height=0.125))
    request = SimpleNamespace(
        setRecognitionLevel_=lambda _level: None,
        setUsesLanguageCorrection_=lambda _uses: None,
        results=lambda: [observation("Located", bounds), observation("No geometry", None)],
    )
    calls = []

    def perform(requests, _error):
        calls.extend(requests)
        return True, None

    handler = SimpleNamespace(performRequests_error_=perform)
    modules = {
        "Foundation": SimpleNamespace(NSURL=SimpleNamespace(fileURLWithPath_=str)),
        "Quartz": SimpleNamespace(CGImageSourceCreateWithURL=lambda *_args: object(),
                                 CGImageSourceCreateImageAtIndex=lambda *_args: object()),
        "Vision": SimpleNamespace(
            VNRecognizeTextRequest=SimpleNamespace(alloc=lambda: SimpleNamespace(init=lambda: request)),
            VNImageRequestHandler=SimpleNamespace(
                alloc=lambda: SimpleNamespace(initWithCGImage_options_=lambda *_args: handler)),
            VNRequestTextRecognitionLevelAccurate=1,
        ),
    }
    with pytest.MonkeyPatch.context() as monkeypatch:
        for module, replacement in modules.items():
            monkeypatch.setitem(sys.modules, module, replacement)
        text, layout = HostAutomation._ocr_image_reading("screen.png")
    assert calls == [request]
    assert text == "Located\nNo geometry"
    assert layout == [{"text": "Located", "x": 0.25, "y": 0.625, "width": 0.5, "height": 0.125,
                       "center_x": 0.5, "center_y": 0.6875, "confidence": 0.95}]


@pytest.mark.parametrize(
    "field_name", ["x", "y", "width", "height", "center_x", "center_y", "confidence"]
)
def test_a_region_carries_everything_a_click_needs(field_name):
    """Enough to point at the thing, not merely to know it exists."""
    import inspect

    from core.capabilities.host_automation import HostAutomationProvider as HostAutomation

    source = inspect.getsource(HostAutomation._ocr_image_reading)

    assert f'"{field_name}"' in source


def test_the_origin_is_converted_to_top_left():
    """Vision measures up from the bottom; everything else measures down.

    Leaving that mismatch for each caller to remember is how a click lands at
    the wrong end of the screen.
    """
    import inspect

    from core.capabilities.host_automation import HostAutomationProvider as HostAutomation

    source = inspect.getsource(HostAutomation._ocr_image_reading)

    assert "1.0 - (y + h)" in source
