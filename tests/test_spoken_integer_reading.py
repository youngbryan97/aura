"""Check exact spoken number readings without evaluating wider prose."""
from random import Random

from core.voice.duplex.spoken_form import number_words, read_spoken_integer, spoken_integer_spans


def test_spoken_integer_reading_inverts_the_existing_voice_formatter():
    random = Random(31)
    values = (*range(-999, 1000), *[random.randint(-999_999_999_999, 999_999_999_999) for _ in range(250)])
    for value in values:
        assert read_spoken_integer(number_words(value)) == value
    assert read_spoken_integer("Negative forty two") == -42
    assert read_spoken_integer("One hundred five") == 105


def test_spoken_integer_spans_exclude_ranges_and_preserve_the_accepted_words():
    said = "Use forty-two throws and a scale offset of minus thirteen. Anything from three to six disagrees."
    spans = spoken_integer_spans(said)
    assert [(said[a:b], value) for a, b, value in spans] == [("forty-two", 42), ("minus thirteen", -13)]
    for incomplete in ("Seven point one", "twenty-seven or eight", "one million million", "a quarter", "twelve-ish",
                       "2forty", "seven1"):
        assert read_spoken_integer(incomplete) is None
        assert not spoken_integer_spans(incomplete)
