"""What "do it" means is what was last put between them (core/understanding/what_is_meant.py): what they asked her for,
or what she offered. Every line here is invented."""
import pytest

from core.language.what_she_is_asked_to_do import the_acts_asked_of_her
from core.understanding.examples import Turn
from core.understanding.steps_of_a_promise import what_she_offers, what_she_undertakes
from core.understanding.what_is_meant import names_something, what_it_goes_on_from

pytest.importorskip("spacy")


def _parsed() -> bool:
    from core.language.english_grammar import parse

    return parse("Open it.") is not None


pytestmark = pytest.mark.skipif(not _parsed(), reason="no grammar to read them by here")


def they(said):
    return Turn("user", said)


def she(said):
    return Turn("assistant", said)


@pytest.mark.parametrize(("said", "offered"), [
    ("Shall I book the kiln for Thursday?", ["Book the kiln for Thursday"]),
    ("Should I water the fern?", ["Water the fern"]),
    ("Do you want me to put the recital on your calendar?", ["Put the recital on your calendar"]),
    ("Would you like me to look for a later ferry?", ["Look for a later ferry"]),
    ("Want me to send it to Priya?", ["Send it to Priya"]),
    ("Let me know if you want me to move the photos.", ["Move the photos"]),
    ("Could I look through the ferry times and pick one?", ["Look through the ferry times", "Pick one"]),
    ("I can draft the notice and post it once you've read it.", ["Draft the notice", "Post it once you've read it"]),
    ("I'd be happy to post it to the gardening board myself.", ["Post it to the gardening board myself"]),
    # What she puts to them is what they answer.
    ("I can see why you'd say that. Shall I water the fern?", ["Water the fern"]),
    ("Shall I water the fern? I could also book the kiln.", ["Water the fern"]),
])
def test_what_she_offers_is_read_from_how_she_says_it(said, offered):
    assert what_she_offers(said) == offered


@pytest.mark.parametrize("said", [
    "I could never eat a whole lobster.", "I can't open that page.", "You could ask Priya to send it.", "I want you to choose.",
    "Do you want to choose the kiln?", "I'd love to. The kiln's free on Thursday.", "It might rain. I should know.",
    "I'll book the kiln.", "The kiln's hot.", "Let me know.", "Priya could send it.", "",
])
def test_what_is_no_offer_of_hers_offers_nothing(said):
    assert what_she_offers(said) == []


def test_only_what_she_puts_to_them_is_given_where_that_is_asked():
    assert what_she_offers("I'd want to ask Priya first.", put=True) == []
    assert what_she_offers("I could water the fern.") == ["Water the fern"] and what_she_offers("I could water the fern.", put=True) == []


def test_what_she_asks_to_do_is_not_what_she_says_she_will():
    assert what_she_undertakes("I'll look up the tides and book the kiln.") == ["Look up the tides", "Book the kiln"]
    assert what_she_undertakes("Shall I book the kiln?") == [] and what_she_undertakes("I won't book the kiln.") == []


@pytest.mark.parametrize(("said", "asked"), [
    ("Could you water the fern?", ["Water the fern"]),
    ("I want you to post the notice to the gardening board yourself", ["Post the notice to the gardening board yourself"]),
    ("You should send Priya the photos", ["Send Priya the photos"]),
    ("You can post the notice yourself.", ["Post the notice yourself"]),
    ("I watered the fern.", []), ("Don't open the page.", []), ("The fern is dry.", []),
])
def test_the_acts_asked_of_her_are_the_acts_alone(said, asked):
    assert the_acts_asked_of_her(said) == asked


@pytest.mark.parametrize("said", ["Do it.", "Yes, go ahead.", "Go for it", "ok you do it yourself then", "Please do.", "Yeah, sure, why not",
                                  "Go on then, you've got this", "You can post it yourself.", "Yes!"])
def test_a_turn_that_names_nothing_goes_on_from_what_was_asked(said):
    before = [they("I want you to post the notice to the gardening board yourself."), she("I'd need to say who it's from."),
              they("I agree, say whatever you like."), she("Thank you. That helps.")]
    meant = what_it_goes_on_from(said, before)
    assert names_something(said) is False
    assert meant is not None and meant.acts == meant.theirs == ("Post the notice to the gardening board yourself",)


@pytest.mark.parametrize("said", ["Do the thing", "Use the blue kettle.", "It's at harbour.example.org", "go ahead with Thursday", "Make it 3"])
def test_a_turn_that_names_something_is_taken_as_it_is(said):
    assert names_something(said) is True
    assert what_it_goes_on_from(said, [they("Water the fern."), she("Shall I book the kiln?")]) is None


def test_the_latest_that_says_what_to_do_is_meant_whoever_said_it():
    asked, offered = they("Water the fern."), she("Shall I book the kiln for Thursday?")
    assert what_it_goes_on_from("Do it", [asked, offered]).acts == ("Book the kiln for Thursday",)
    assert what_it_goes_on_from("Do it", [offered, asked]).acts == ("Water the fern",)
    assert what_it_goes_on_from("Do it", [asked, they("And do that soon.")]).acts == ("Water the fern",)
    assert what_it_goes_on_from("Do it", [they("I had soup."), she("Was it good?")]) is None
    assert what_it_goes_on_from("Do it", []) is None


def test_what_she_offered_is_not_what_they_said():
    meant = what_it_goes_on_from("Yes please", [they("It's hot. The board's at board.example.org"), she("Shall I write to kiln@example.org?")])
    assert meant.acts == ("Write to kiln@example.org",)
    assert meant.theirs == ("https://board.example.org",)


def test_of_an_address_only_where_it_is_is_taken():
    before = [they("The board is at https://sam:heron-77@board.example.org:8443/new?key=abc#x and the old one was board.example.net/post."),
              she("See https://hers.example.org"), they("Post the notice."), they("It moved to https://next.example.org")]
    assert what_it_goes_on_from("Do it.", before).theirs == (
        "Post the notice", "https://next.example.org", "https://board.example.org:8443/new", "https://board.example.net/post")


def test_what_is_marked_as_a_password_is_not_taken_with_the_act():
    """The grammar leaves the mark out, so it is taken out before the grammar reads it."""
    for said in ("Sign in with password: heron-77 and post the notice.", "Post the notice with token=heron-77"):
        meant = what_it_goes_on_from("Do it.", [they(said)])
        assert meant is not None and "heron-77" not in repr(meant)


def test_nothing_else_that_was_said_is_taken():
    before = [they("My locker is 4471 and the fern is dying."), she("Poor fern."), they("Water the fern."), she("I'd want to ask Priya first.")]
    meant = what_it_goes_on_from("Do it", before)
    assert meant.acts == meant.theirs == ("Water the fern",)
