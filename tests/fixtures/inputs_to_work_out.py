"""Requests that were made up, with what each asks an ability to be given, and what it leaves to be found out.

For measuring how the inputs of an ability are worked out. SETTLED_ON and HELD_OUT were written on 1 December 2026,
before any of the code they measure, and BLIND on 2 December. Whatever that code is settled by is settled on SETTLED_ON
alone, and the others are only measured on. Nothing in any of them was said by anybody, and the forms are her abilities'
own.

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

#: Written and labelled on 2 December 2026, before any change was made to the code they measure and after HELD_OUT had
#: been read case by case while it was worked on, so HELD_OUT was no longer blind. While the code is worked on, only how
#: many of these come out exact, short and wrong is looked at, never which ones (tools/measure_what_each_input_is.py
#: --blind). The same author wrote them and the changes, so they may still be nearer the code than others' words are.
BLIND: tuple[Case, ...] = (
    _case("file", f"Rename {D}notes.md to {D}notes-old.md", action="move", path=D + "notes.md", destination=D + "notes-old.md"),
    _case("file", f"Duplicate {D}report.pdf as {D}report-copy.pdf", action="copy", path=D + "report.pdf",
          destination=D + "report-copy.pdf"),
    _case("file", f"Open {D}readme.md and show me what it says", action="read", path=D + "readme.md"),
    _case("file", f"List everything inside {D}downloads", action="list", path=D + "downloads"),
    _case("file", f"Erase {D}old/cache.bin", action="delete", path=D + "old/cache.bin"),
    _case("file", f"Overwrite {D}status.txt with the words 'all clear'", action="write", path=D + "status.txt",
          content="all clear"),
    _case("file", f"Tack 'see you Monday' onto the end of {D}memo.txt", action="append", path=D + "memo.txt",
          content="see you Monday"),
    _case("file", f"Check if {D}config.yaml is there", action="exists", path=D + "config.yaml"),
    _case("file", f"Print lines 5 through 12 of {D}poem.txt", action="read", path=D + "poem.txt", start_line=5, end_line=12),
    _case("file", f"Send {D}scan.jpg over to {D}inbox, and don't keep the original", action="move", path=D + "scan.jpg",
          destination=D + "inbox"),
    _case("file", f"Back up {D}db.sqlite into {D}backups", action="copy", path=D + "db.sqlite", destination=D + "backups"),
    _case("file", "Delete it", action="delete", open="path"),
    _case("file", f"Write something nice to {D}card.txt", action="write", path=D + "card.txt"),
    _case("file", f"From line 100 onward, read {D}big.log", action="read", path=D + "big.log", start_line=100),
    _case("file", f"I have a file at {D}temp.txt. Please delete it.", action="delete", path=D + "temp.txt"),
    _case("http", "Download https://example.com/data.csv", url="https://example.com/data.csv"),
    _case("http", "Do a HEAD request on https://example.com/page", url="https://example.com/page", method="HEAD"),
    _case("http", "PUT https://example.com/profile with a 10 second timeout", url="https://example.com/profile", method="PUT",
          timeout_seconds=10.0),
    _case("http", "Ping the weather API for me", open="url"),
    _case("http", "Hit https://example.com/health and tell me the status code", url="https://example.com/health"),
    _case("package", "pip install beautifulsoup4 please", package_name="beautifulsoup4"),
    _case("package", "Get the scikit-learn package set up", package_name="scikit-learn"),
    _case("package", "Could you install a plotting library?", open="package_name"),
    _case("package", "Install torch", package_name="torch"),
    _case("search", "Search online for the best time to plant garlic",
          query=["the best time to plant garlic", "best time to plant garlic"]),
    _case("search", "Who won the 1966 World Cup? Search the web", query=["Who won the 1966 World Cup?", "Who won the 1966 World Cup"]),
    _case("search", "Look up 10 articles on coral bleaching", query="coral bleaching", num_results=10),
    _case("search", "Find information about the history of the bicycle on the internet",
          query=["the history of the bicycle", "history of the bicycle"]),
    _case("search", "Search that", open="query"),
    _case("library", "In your reference books, look up the melting point of gold",
          query=["the melting point of gold", "melting point of gold"]),
    _case("library", "Find 3 entries in your library on glaciers", query="glaciers", limit=3),
    _case("library", "What does your local encyclopaedia say about Ada Lovelace?", query="Ada Lovelace"),
    _case("notify", "Notify me: 'Meeting in five minutes'", message="Meeting in five minutes"),
    _case("notify", "Show a notification titled 'Backup' that reads 'Backup complete'", title="Backup", message="Backup complete"),
    _case("notify", "Give me a notification with the Basso sound saying 'Build failed'", sound="Basso", message="Build failed"),
    _case("notify", "Remind me with a notification"),
    _case("speak", "Say 'happy birthday' in the Karen voice", text="happy birthday", voice="Karen"),
    _case("speak", "Read out 'the oven is hot' slowly, at rate 90", text="the oven is hot", rate=90),
    _case("speak", "Announce 'lunch is served' with Alex's voice", text="lunch is served", voice="Alex"),
    _case("speak", "Speak up and tell everyone hello"),
    _case("email", "Send an email to sam@example.com saying 'See you at 3'", to="sam@example.com", body="See you at 3"),
    _case("email", "Email lee@example.org with 'Rent due' as the subject", to="lee@example.org", subject="Rent due"),
    _case("email", "Write an email to kim@example.net", to="kim@example.net"),
    _case("email", "Send mo@example.com the subject line 'Invoice' and the text 'Attached below'", to="mo@example.com",
          subject="Invoice", body="Attached below"),
    _case("image", "Generate a picture of a fox curled up in the snow",
          prompt=["a fox curled up in the snow", "fox curled up in the snow"]),
    _case("image", "Draw a castle on a hill, 1024 by 512", prompt=["a castle on a hill", "castle on a hill"], width=1024,
          height=512),
    _case("image", "Create an image of a teapot in oil painting style, without any people", prompt=["a teapot", "teapot"],
          style=["oil painting", "oil painting style"], negative_prompt=["people", "any people"]),
    _case("image", "Make a picture with seed 42 of a lighthouse at dawn", prompt=["a lighthouse at dawn", "lighthouse at dawn"],
          seed=42),
    _case("image", "Draw me something", open="prompt"),
    _case("terminal", "Run `git status`", command="git status"),
    _case("terminal", f"Execute `npm test` inside {D}web", command="npm test", cwd=D + "web"),
    _case("terminal", f"Open {D}notes.txt in the terminal", target=D + "notes.txt"),
)
