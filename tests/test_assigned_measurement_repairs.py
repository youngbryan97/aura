"""A local numeral replacement carries no authority beyond its caller's grammar."""

import pytest

from core.language.measured_speech import measured_speech


@pytest.mark.parametrize("separator", ["=", ":"])
def test_only_a_named_integer_reader_may_mask_a_repair_attached_to_an_assignment(separator):
    source = f"level{separator}18 — sorry, 13."
    assert measured_speech(source).text == source
    reading = measured_speech(source, assignments=True)
    (start, middle, end), = reading.repairs
    assert source[start:middle] == "18 — sorry, " and source[middle:end] == "13"
    assert reading.text[:start] == source[:start] and reading.text[middle:] == source[middle:]
    assert not measured_speech("level=i18 — sorry, 13.", assignments=True).repairs
    for option in ("lists", "lengths"):
        with pytest.raises(ValueError):
            measured_speech(source, assignments=True, **{option: True})
