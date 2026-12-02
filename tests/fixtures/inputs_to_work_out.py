"""Requests that were made up, with what each asks an ability to be given, and what it leaves to be found out.

For measuring how the inputs of an ability are worked out. They were written on 1 December 2026, before any of the code
they measure. Whatever that code is settled by is settled on SETTLED_ON alone, and HELD_OUT is only measured on. Nothing
in either was said by anybody, and the forms are her abilities' own.

``given`` is what the words settle. Where more than one reading of the words is right, it holds each of them in a list.
``open`` is what the ability cannot do without and the words do not give. To give anything there is wrong. What is for
her own words (``own_words``), and is not said, is neither.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

#: The ability, the module of its form, the form, and which inputs are for her own words.
FORMS: dict[str, tuple[str, str, frozenset[str]]] = {
    "file": ("core.skills.file_operation", "FileOpInput", frozenset({"content"})),
    "http": ("core.skills.http_request", "HttpRequestInput", frozenset()),
    "package": ("core.skills.install_package", "InstallPackageParams", frozenset()),
    "search": ("core.skills.web_search", "WebSearchInput", frozenset()),
    "library": ("core.skills.local_reference", "LocalReferenceInput", frozenset()),
    "notify": ("core.skills.notify_user", "NotifyUserInput", frozenset({"title", "message"})),
    "speak": ("core.skills.speak", "SpeakInput", frozenset({"text"})),
    "email": ("core.skills.email_adapter", "EmailInput", frozenset({"subject", "body"})),
    "image": ("core.skills.image_gen", "ImageGenInput", frozenset()),
    "terminal": ("core.skills.sovereign_terminal", "TerminalInput", frozenset()),
}
#: What these take one of a set for without saying so in the form. It is not judged.
NOT_JUDGED = {"email": frozenset({"mode"}), "terminal": frozenset({"action"})}


@dataclass(frozen=True)
class Case:
    ability: str
    said: str
    given: dict[str, Any] = field(default_factory=dict)
    open: frozenset[str] = frozenset()


def _case(ability: str, said: str, *, open: str = "", **given: Any) -> Case:  # noqa: A002 - as it is called in a case
    return Case(ability, said, given, frozenset(open.split()))


D = "/tmp/cases/"

SETTLED_ON: tuple[Case, ...] = (
    _case("file", f"Move {D}draft.txt to {D}old/draft.txt", action="move", path=D + "draft.txt", destination=D + "old/draft.txt"),
    _case("file", f"Into {D}archive, copy {D}plan.md", action="copy", path=D + "plan.md", destination=D + "archive"),
    _case("file", f"Can you read {D}list.csv for me?", action="read", path=D + "list.csv"),
    _case("file", f"Delete the file at {D}scrap.txt please", action="delete", path=D + "scrap.txt"),
    _case("file", f"Read lines 10 to 25 of {D}log.txt", action="read", path=D + "log.txt", start_line=10, end_line=25),
    _case("file", f'Write "buy oats" to {D}shopping.txt', action="write", path=D + "shopping.txt", content="buy oats"),
    _case("file", "Move the draft somewhere safe", action="move", open="path"),
    _case("file", f"Does {D}key.pem exist?", action="exists", path=D + "key.pem"),
    _case("file", f"Append 'and eggs' to {D}shopping.txt", action="append", path=D + "shopping.txt", content="and eggs"),
    _case("file", f"Copy {D}a.txt and leave it in {D}b", action="copy", path=D + "a.txt", destination=D + "b"),
    _case("http", "Fetch https://example.org/tides.json", url="https://example.org/tides.json"),
    _case("http", "Send a DELETE request to https://example.org/items/4", url="https://example.org/items/4", method="DELETE"),
    _case("http", "Get https://example.org/slow, and give it 20 seconds", url="https://example.org/slow", timeout_seconds=20.0),
    _case("http", "Make a request to the tides site", open="url"),
    _case("package", "Install the Python package numpy", package_name="numpy"),
    _case("package", "Can you pip install rich?", package_name="rich"),
    _case("package", "Install what you need", open="package_name"),
    _case("search", "Search the web for tide times in Whitby tomorrow", query="tide times in Whitby tomorrow"),
    _case("search", "Look up who painted The Night Watch", query="who painted The Night Watch"),
    _case("search", "Find me 8 results about growing saffron", query="growing saffron", num_results=8),
    _case("search", "Search for it", open="query"),
    _case("library", "Look in your library for the boiling point of mercury",
          query=["the boiling point of mercury", "boiling point of mercury"]),
    _case("notify", "Send me a notification that says 'Bread is done'", message="Bread is done"),
    _case("notify", "Notify me with the title 'Oven' and the message 'Take it out'", title="Oven", message="Take it out"),
    _case("speak", 'Say "dinner is ready" out loud', text="dinner is ready"),
    _case("speak", 'Read "once upon a time" aloud in the Samantha voice', text="once upon a time", voice="Samantha"),
    _case("speak", "Say 'mind the gap' at a rate of 140", text="mind the gap", rate=140),
    _case("email", "Email ines@example.org with the subject 'Lunch'", to="ines@example.org", subject="Lunch"),
    _case("email", "Write to ines@example.org", to="ines@example.org"),
    _case("image", "Draw a lighthouse in a storm", prompt=["a lighthouse in a storm", "lighthouse in a storm"]),
    _case("image", "Make an image of a red kite, 512 pixels wide and 768 pixels high", prompt=["a red kite", "red kite"],
          width=512, height=768),
    _case("terminal", f"Run `ls -la` in {D}site", command="ls -la", cwd=D + "site"),
)

HELD_OUT: tuple[Case, ...] = (
    _case("file", f"Take {D}june.txt and move it to {D}2026/june.txt", action="move", path=D + "june.txt",
          destination=D + "2026/june.txt"),
    _case("file", f"From {D}in.dat, make a copy at {D}out.dat", action="copy", path=D + "in.dat", destination=D + "out.dat"),
    _case("file", f"What's in the folder {D}photos?", action="list", path=D + "photos"),
    _case("file", f"Get rid of {D}tmp.log", action="delete", path=D + "tmp.log"),
    _case("file", f"Show me {D}app.log from line 40 to line 60", action="read", path=D + "app.log", start_line=40, end_line=60),
    _case("file", f'Put "call the vet" in {D}todo.txt', action=["write", "append"], path=D + "todo.txt", content="call the vet"),
    _case("file", "Copy it over", action="copy", open="path"),
    _case("file", f"Is there a file at {D}lock?", action="exists", path=D + "lock"),
    _case("file", f"At the end of {D}diary.txt add 'slept well'", action="append", path=D + "diary.txt", content="slept well"),
    _case("file", f"Please put {D}x.png in {D}pictures, not a copy, the file itself", action="move", path=D + "x.png",
          destination=D + "pictures"),
    _case("http", "What does https://example.org/status say?", url="https://example.org/status"),
    _case("http", "POST to https://example.org/orders", url="https://example.org/orders", method="POST"),
    _case("http", "Open a request to https://example.org/report and wait up to 45 seconds",
          url="https://example.org/report", timeout_seconds=45.0),
    _case("http", "Check whether the site is up", open="url"),
    _case("package", "We need the requests library, could you install it?", package_name="requests"),
    _case("package", "Add polars to the environment", package_name="polars"),
    _case("package", "Install the missing one", open="package_name"),
    _case("search", "What's the weather going to be like in Oslo on Friday? Look online",
          query=["What's the weather going to be like in Oslo on Friday?", "What's the weather going to be like in Oslo on Friday",
                 "the weather in Oslo on Friday", "the weather going to be like in Oslo on Friday"]),
    _case("search", "Can you find out when the Rosetta Stone was found?", query="when the Rosetta Stone was found"),
    _case("search", "Give me 3 web results on how bees navigate", query="how bees navigate", num_results=3),
    _case("search", "Google that for me", open="query"),
    _case("library", "Check your encyclopaedia for the height of Ben Nevis",
          query=["the height of Ben Nevis", "height of Ben Nevis"]),
    _case("notify", "Pop up an alert saying 'Laundry is finished'", message="Laundry is finished"),
    _case("notify", "Put 'Garden' as the title of a notification and 'Water the beans' as its message", title="Garden",
          message="Water the beans"),
    _case("speak", "Could you say 'good night' to the room?", text="good night"),
    _case("speak", "Using Daniel as the voice, speak the words 'all aboard'", text="all aboard", voice="Daniel"),
    _case("speak", "Speak 'slow down' with the rate set to 100", text="slow down", rate=100),
    _case("email", "Drop omar@example.net an email, subject 'Keys'", to="omar@example.net", subject="Keys"),
    _case("email", "Let priya@example.com know I'm running late", to="priya@example.com"),
    _case("image", "Paint me an otter asleep on a raft of kelp",
          prompt=["an otter asleep on a raft of kelp", "otter asleep on a raft of kelp"]),
    _case("image", "I'd like a picture of a snowy street at night, 640 wide and 960 tall",
          prompt=["a snowy street at night", "snowy street at night"], width=640, height=960),
    _case("terminal", f"In {D}site, run `make clean`", command="make clean", cwd=D + "site"),
)
