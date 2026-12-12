"""The code an app on this Mac carries, where it can be read: its pages, its scripts and the files it plays, read as a
page's programs are (core/perception/reading_a_program.py).

An app is a bundle of files, and some of them are its program as written. One made of web pages (a page in a window
of its own, as 2048.app is, or a browser of its own, as an Electron app is) carries its pages and the scripts they run.
One compiled for the processor may still carry scripts it runs itself: Chess.com's app keeps its rules of chess as
JavaScript beside its machine code. What language a file is in is read from pygments, one reference for hundreds of
languages; it is a program here where it is in a language her reader of programs reads, or is a Flash file by its own
first bytes. An Electron app keeps its files in an archive of its own (app.asar), which is read as its format is
written. A script of a package the app depends on (under node_modules, as npm keeps them) is the package's, not the
app's, and is counted and not read. A page is a program where it runs a script, written in it or loaded by it; one that
runs none is a document (Pages carries some fourteen thousand of its help), and is counted and not read.

An app is read as one program is, to the length her reader reads one program to, in the order it runs: its pages, then
the scripts they load in the order they load them, then the scripts no page loads, which its machine code runs itself.

What cannot be read is said: an app whose code is all compiled carries no statement as written, and its executables
are named for whatever reads compiled code. An app that says in its property list that it opens the web's addresses (a
browser) shows pages, and what one of its windows shows is a page's program, read as a page's is
(core/skills/sovereign_browser_the_program.py); its own is not read for it. Nothing is run. Nothing here names an app
or a language.
"""
from __future__ import annotations

import functools
import json
import logging
import os
import plistlib
import posixpath
import re
import struct
from collections.abc import Iterator
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from core.perception.reading_a_program import ProgramRead

logger = logging.getLogger("Aura.TheCodeAnAppCarries")

__all__ = ["AProgram", "TheCodeAnAppCarries", "read_what_the_app_runs", "the_bundle_of", "the_code_it_carries"]

#: The first four bytes of a Mach-O file, thin or universal, either byte order (<mach-o/loader.h>, <mach-o/fat.h>).
_MACH_O = frozenset(struct.pack(order, magic) for order in ("<I", ">I")
                    for magic in (0xFEEDFACE, 0xFEEDFACF, 0xCAFEBABE, 0xCAFEBABF))
#: The directory npm keeps the packages a program depends on in.
_PACKAGES = "node_modules"
#: The archive an Electron app keeps its files in.
_ARCHIVE_SUFFIX = ".asar"
#: The schemes of the web's own addresses (RFC 9110).
_THE_WEB = frozenset({"http", "https"})
#: What in a page's bytes can run a program, by the HTML standard: a script element, an embedded object, or an event
#: handler attribute (every one is named "on" and its event). A page with none of these runs nothing.
_CAN_RUN = re.compile(rb"<(?:script|embed|object)\b|\son[a-z]+\s*=", re.IGNORECASE)


@dataclass(frozen=True)
class AProgram:
    """One file of an app's program: where it is in the bundle (``archive!inside`` for a file kept in an archive), the
    language it is in, and its size in bytes."""

    where: str
    language: str
    size: int
    #: For a page: the programs it loads, by where they are in the bundle.
    loads: tuple[str, ...] = ()
    #: For a file kept in an archive: where its bytes begin in the archive.
    at: int = -1


@dataclass
class TheCodeAnAppCarries:
    """What an app's bundle holds of its program: the programs it carries that can be read, how many of its packages'
    scripts were left unread, and its executables compiled for the processor."""

    bundle: str
    identifier: str = ""
    version: str = ""
    programs: list[AProgram] = field(default_factory=list)
    packages: int = 0
    documents: int = 0
    compiled: list[str] = field(default_factory=list)
    #: Whether it says it opens the web's addresses: a browser, whose windows show pages.
    opens_the_web: bool = False

    def bytes_of(self, program: AProgram) -> bytes:
        """The program's bytes, read from the bundle, or from the archive it is kept in."""
        if "!" in program.where:
            archive = program.where.split("!", 1)[0]
            with (Path(self.bundle) / archive).open("rb") as handle:
                handle.seek(program.at)
                return handle.read(program.size)
        return (Path(self.bundle) / program.where).read_bytes()

    def says(self) -> str:
        """In plain words, what it holds."""
        if self.programs:
            languages = ", ".join(dict.fromkeys(p.language for p in self.programs))
            return f"{len(self.programs)} program file(s) it runs as written ({languages})"
        if self.compiled:
            return "only code compiled for the processor, which keeps no statement as written"
        return "no program"


def the_bundle_of(app: str) -> Path | None:
    """The bundle of the app named ``app``: the one running, where two installed apps share the name, else the only
    one; None where none is installed by that name."""
    from core.runtime.app_target_resolution import installed_app_inventory, installed_app_is_running

    wanted = app.strip().casefold().removesuffix(".app")
    named = [a for a in installed_app_inventory() if a.name.casefold() == wanted]
    if len(named) > 1:
        named = [a for a in named if installed_app_is_running(a)] or named
    return Path(named[0].path) if len(named) == 1 else None


@functools.lru_cache(maxsize=4096)
def _language_named(name: str) -> str:
    """The language a file of this name is in, as pygments names it; "" where pygments knows none."""
    from pygments.lexers import get_lexer_for_filename
    from pygments.util import ClassNotFound

    try:
        return str(get_lexer_for_filename(name).name)
    except ClassNotFound:
        return ""


def _language_of(name: str) -> str:
    # The lexers are found by a file's name pattern, nearly always its suffix: asked once a suffix, not once a file.
    suffix = os.path.splitext(name)[1]
    return _language_named(f"a{suffix}" if suffix else name)


def _in_the_archive(path: Path) -> Iterator[tuple[str, int, int]]:
    """Each file an asar archive keeps: its name inside, where its bytes begin in the archive, and how many there are.

    The archive begins with two pickles (electron/asar): the first holds the size of the second, the second the JSON
    index of every file, each with its offset from the end of the header. A file kept unpacked is beside the archive,
    in a folder of its own, and is read there."""
    try:
        with path.open("rb") as handle:
            _four, header, _payload, length = struct.unpack("<4I", handle.read(16))
            index = json.loads(handle.read(length).decode("utf-8"))
    except (OSError, struct.error, UnicodeDecodeError, ValueError) as exc:
        logger.info("the archive %s could not be read: %s", path, exc)
        return
    begins = 8 + header

    def walk(node: dict, prefix: str) -> Iterator[tuple[str, int, int]]:
        for name, entry in (node.get("files") or {}).items():
            if not isinstance(entry, dict):
                continue
            if "files" in entry:
                yield from walk(entry, f"{prefix}{name}/")
            elif "offset" in entry and not entry.get("unpacked"):
                yield f"{prefix}{name}", begins + int(entry["offset"]), int(entry.get("size") or 0)

    yield from walk(index, "")


class _WhatAPageRuns(HTMLParser):
    """The scripts a page writes in itself, and the programs it loads: a script's source, a file it embeds."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.written, self.loads, self._in_script = False, [], False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        named = {k: v for k, v in attrs if v}
        self.written = self.written or any(k.startswith("on") for k in named)
        if tag == "script":
            self._in_script = True
            if named.get("src"):
                self.loads.append(named["src"])
        elif tag in ("embed", "object") and (named.get("src") or named.get("data")):
            self.loads.append(named.get("src") or named.get("data") or "")

    def handle_endtag(self, tag: str) -> None:
        if tag == "script":
            self._in_script = False

    def handle_data(self, data: str) -> None:
        self.written = self.written or (self._in_script and bool(data.strip()))


def _beside(page: str, address: str) -> str:
    """Where in the bundle ``address``, as a page at ``page`` names it, is: beside the page, in its archive if it is in
    one."""
    archive, inside = page.split("!", 1) if "!" in page else ("", page)
    joined = posixpath.normpath(posixpath.join(posixpath.dirname(inside), address))
    return f"{archive}!{joined}" if archive else joined


def _what_it_runs(page: str, data: bytes) -> tuple[bool, tuple[str, ...]]:
    """Whether a page runs a script, and where in the bundle each program it loads is; an address off the bundle
    (one with a scheme or a host) is the web's, not the app's, and is left out."""
    if not _CAN_RUN.search(data):
        return False, ()
    reader = _WhatAPageRuns()
    try:
        reader.feed(data.decode("utf-8", "replace"))
        reader.close()
    except (AssertionError, ValueError) as exc:  # HTMLParser raises these on markup it cannot take
        logger.info("the page %s could not be read: %s", page, exc)
        return False, ()
    loads = []
    for address in reader.loads:
        address = address.split("#", 1)[0].split("?", 1)[0]
        if address and "//" not in address and ":" not in address.split("/", 1)[0]:
            loads.append(_beside(page, address))
    return bool(reader.written or reader.loads), tuple(dict.fromkeys(loads))


def _whose(where: str) -> bool:
    """Whether a file is a package's the app depends on, by where npm keeps them."""
    return _PACKAGES in where.replace("!", "/").split("/")


def the_code_it_carries(bundle: Path) -> TheCodeAnAppCarries:
    """What ``bundle`` holds of its program (see the module's docstring), its programs in the order it runs them; read
    once for each bundle as it is installed, since an update puts a new bundle in its place."""
    bundle = Path(bundle)
    try:
        held = bundle.stat()
    except OSError:
        return TheCodeAnAppCarries(bundle=str(bundle))
    return _the_code_it_carries(str(bundle), held.st_ino, held.st_mtime_ns)


@functools.lru_cache(maxsize=32)
def _the_code_it_carries(bundle_path: str, _inode: int, _changed: int) -> TheCodeAnAppCarries:
    from core.perception.reading_a_flash_program import is_flash
    from core.perception.reading_a_program import LANGUAGES

    bundle = Path(bundle_path)
    out = TheCodeAnAppCarries(bundle=bundle_path)
    found: list[AProgram] = []
    plists: list[Path] = []
    for directory, folders, names in os.walk(bundle, followlinks=False):
        folders.sort()
        for name in sorted(names):
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file():
                continue
            where = str(path.relative_to(bundle))
            if name == "Info.plist":
                plists.append(path)
            if name.endswith(_ARCHIVE_SUFFIX):
                for inside, at, size in _in_the_archive(path):
                    language = _language_of(inside)
                    if language in LANGUAGES:
                        if _whose(inside):
                            out.packages += 1
                        else:
                            found.append(AProgram(f"{where}!{inside}", language, size, at=at))
                continue
            language = _language_of(name)
            if language in LANGUAGES:
                if _whose(where):
                    out.packages += 1
                else:
                    found.append(AProgram(where, language, path.stat().st_size))
                continue
            try:
                with path.open("rb") as handle:
                    head = handle.read(4)
            except OSError:
                continue
            if head in _MACH_O:
                out.compiled.append(where)
            elif is_flash(head) and not _whose(where):
                found.append(AProgram(where, "Flash", path.stat().st_size))
    pages: list[AProgram] = []
    scripts: dict[str, AProgram] = {}
    for program in found:
        if program.language != "HTML":
            scripts[program.where] = program
            continue
        try:
            runs, loads = _what_it_runs(program.where, out.bytes_of(program))
        except OSError as exc:
            logger.info("the page %s could not be read: %s", program.where, exc)
            continue
        if runs:
            pages.append(AProgram(program.where, program.language, program.size, loads, program.at))
        else:
            out.documents += 1
    loaded = [scripts.pop(w) for page in pages for w in page.loads if w in scripts]
    out.programs = [*pages, *loaded, *scripts.values()]
    # The app's own property list is the one nearest the top: those deeper belong to what it embeds.
    for plist in sorted(plists, key=lambda p: len(p.parts))[:1]:
        try:
            data = plistlib.loads(plist.read_bytes())
        except (OSError, plistlib.InvalidFileException, ValueError) as exc:
            logger.info("the property list %s could not be read: %s", plist, exc)
            continue
        out.identifier = str(data.get("CFBundleIdentifier") or "")
        out.version = str(data.get("CFBundleShortVersionString") or "")
        schemes = {str(s).lower() for kind in data.get("CFBundleURLTypes") or [] if isinstance(kind, dict)
                   for s in kind.get("CFBundleURLSchemes") or []}
        out.opens_the_web = bool(schemes & _THE_WEB)
    return out


def read_what_the_app_runs(app: str) -> ProgramRead:
    """What the program an app carries says of how it is worked, read as a page's programs are, to the length one
    program is read to, in the order the app runs them; an empty read where the app is not installed or carries
    nothing that can be read."""
    from core.perception.reading_a_program import MOST_TEXT, ProgramRead, merged, read_program

    bundle = the_bundle_of(app)
    if bundle is None:
        return ProgramRead()
    carried = the_code_it_carries(bundle)
    if carried.opens_the_web:
        logger.info("%s opens the web's addresses: what its windows show is a page's program, not its own", app)
        return ProgramRead()
    reads, left, read_whole = [], MOST_TEXT, 0
    for program in carried.programs:
        if left <= 0:
            break
        try:
            data = carried.bytes_of(program)
        except OSError as exc:
            logger.info("%s: %s could not be read: %s", app, program.where, exc)
            continue
        if program.language != "Flash":
            data = data[:left]
        left -= len(data)
        read_whole += left >= 0
        try:
            read = read_program(data, program.where)
        except (ValueError, MemoryError) as exc:
            logger.info("%s: %s could not be read as a program: %s", app, program.where, exc)
            continue
        if read:
            reads.append(read)
    logger.info("%s carries %s; %d read whole, %d package script(s) and %d document(s) not read", app,
                carried.says(), read_whole, carried.packages, carried.documents)
    return merged(reads) if reads else ProgramRead()
