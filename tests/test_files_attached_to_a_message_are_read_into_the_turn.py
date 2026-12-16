"""A file the person attaches is kept, read for what it says, and handed to the turn of the message it came with.

8 November 2026: Bryan wanted her thoughts on his paper, as a PDF or a Word file, "also, general file upload. not
limited to those two". The window had no way to give her a file.
"""
from __future__ import annotations

import asyncio
import io
import stat
import zipfile

import pytest

from core.conversation import attachments


@pytest.fixture
def kept_in(tmp_path, monkeypatch):
    monkeypatch.setattr(attachments, "attachments_dir", lambda: tmp_path / "attachments")
    return tmp_path / "attachments"


def _pdf(pages: list[str]) -> bytes:
    import fitz

    document = fitz.open()
    for text in pages:
        document.new_page().insert_text((72, 72), text)
    data = document.tobytes()
    document.close()
    return data


def _docx(paragraphs: list[str]) -> bytes:
    import docx

    document = docx.Document()
    for text in paragraphs:
        document.add_paragraph(text)
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Seed"
    table.rows[0].cells[1].text = "97"
    out = io.BytesIO()
    document.save(out)
    return out.getvalue()


def _xlsx(strings: list[str]) -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as package:
        cells = "".join(f"<si><t>{text}</t></si>" for text in strings)
        package.writestr("xl/sharedStrings.xml", f"<sst>{cells}</sst>")
        package.writestr("xl/worksheets/sheet1.xml", "<worksheet><sheetData/></worksheet>")
    return out.getvalue()


def test_a_pdf_is_read_page_by_page():
    kind, text = attachments.read_text("paper.pdf", _pdf(["Integrated information", "The bridge at parity"]))
    assert kind == "pdf"
    assert "[page 1]\nIntegrated information" in text and "[page 2]\nThe bridge at parity" in text


def test_a_word_file_is_read_with_its_tables():
    kind, text = attachments.read_text("paper.docx", _docx(["Abstract", "We measure what she reports."]))
    assert kind == "document"
    assert "We measure what she reports." in text and "Seed | 97" in text


@pytest.mark.parametrize("returncode", [0, 1])
def test_the_converter_input_uses_a_private_governed_write(monkeypatch, returncode):
    from pathlib import Path
    from types import SimpleNamespace

    from core.governance_context import get_active_governance
    from core.runtime import atomic_writer, subprocess_gateway
    from core.runtime.file_write_gateway import get_file_write_gateway

    monkeypatch.setenv("AURA_GOVERNANCE_MODE", "enforce")
    data, inputs, writes, synced = b"a small private document", [], [], []
    gateway = get_file_write_gateway()
    write_bytes = gateway.write_bytes

    def observe_write(path, payload, **kwargs):
        token = get_active_governance()
        assert token is not None and token.domain == "state_mutation"
        writes.append((path, payload, kwargs))
        return write_bytes(path, payload, **kwargs)

    class Converter:
        def run(self, argv, **kwargs):
            source = Path(argv[-1])
            inputs.append(source)
            assert source.read_bytes() == data
            assert stat.S_IMODE(source.stat().st_mode) == 0o600
            assert stat.S_IMODE(source.parent.stat().st_mode) == 0o700
            assert kwargs["read_only"] and kwargs["accelerator_capability"] == "none"
            return SimpleNamespace(returncode=returncode, stdout=b"Converted document.")

    monkeypatch.setattr(gateway, "write_bytes", observe_write)
    monkeypatch.setattr(atomic_writer, "_fsync_file", lambda *args, **kwargs: synced.append("file"))
    monkeypatch.setattr(atomic_writer, "_fsync_dir", lambda *args, **kwargs: synced.append("directory"))
    monkeypatch.setattr(subprocess_gateway, "get_subprocess_gateway", lambda: Converter())
    text = attachments._converted_by_textutil(data, ".rtf")
    assert text == ("Converted document." if returncode == 0 else "")
    assert len(writes) == 1 and writes[0][1] == data
    assert inputs and not inputs[0].parent.exists()
    assert not synced, "a converter input discarded on return needs no crash durability"


def test_a_spreadsheet_is_read_from_its_parts():
    kind, text = attachments.read_text("runs.xlsx", _xlsx(["seed", "verdict"]))
    assert kind == "spreadsheet" and "seed verdict" in text


@pytest.mark.parametrize("suffix,part", [
    (".xlsx", "xl/sharedStrings.xml"), (".pptx", "ppt/slides/slide1.xml"),
    (".ods", "content.xml"), (".odp", "content.xml"), (".docx", "word/document.xml"),
])
def test_an_office_archive_is_checked_before_its_parts_are_read(monkeypatch, suffix, part):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.writestr(part, b"x" * 2048)
    data = out.getvalue()
    assert len(data) < 1024
    monkeypatch.setattr(attachments, "MOST_EXPANDED_BYTES", 1024, raising=False)
    read, opened = zipfile.ZipFile.read, []

    def observe(package, *args, **kwargs):
        opened.append(args[0])
        return read(package, *args, **kwargs)

    monkeypatch.setattr(zipfile.ZipFile, "read", observe)
    with pytest.raises(attachments.AttachmentRefused, match="expanded"):
        attachments.read_text("attached" + suffix, data)
    assert not opened


@pytest.mark.parametrize("limited_by", ["total_bytes", "members"])
def test_the_office_archive_budget_applies_to_all_members(monkeypatch, limited_by):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED) as package:
        package.writestr("xl/sharedStrings.xml", "<t>Kept</t>")
        for number in range(3):
            package.writestr(f"media/picture{number}.bin", b"x" * 512)
    monkeypatch.setattr(attachments, "MOST_EXPANDED_BYTES", 1024 if limited_by == "total_bytes" else 4096,
                        raising=False)
    monkeypatch.setattr(attachments, "MOST_ARCHIVE_MEMBERS", 3 if limited_by == "members" else 10, raising=False)
    with pytest.raises(attachments.AttachmentRefused, match="expanded|members"):
        attachments.read_text("attached.xlsx", out.getvalue())


def test_an_over_budget_archive_is_kept_whole_and_marked_unreadable(kept_in, monkeypatch):
    data = _xlsx(["x" * 2048])
    monkeypatch.setattr(attachments, "MOST_EXPANDED_BYTES", 1024)
    note = asyncio.run(attachments.keep("attached.xlsx", data))
    assert note["kind"] == "unreadable" and not note["readable"] and note["chars"] == 0
    assert (kept_in / note["id"] / "original.xlsx").read_bytes() == data
    assert attachments.kept(note["id"]) == (note, "")


@pytest.mark.parametrize("suffix", [".xlsx", ".docx"])
def test_archive_metadata_is_bounded_before_constructing_members(monkeypatch, suffix):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as package:
        for number in range(20):
            package.writestr(f"part-{number}-{'x' * 80}.xml", "")
    monkeypatch.setattr(attachments, "MOST_ARCHIVE_METADATA_BYTES", 1024, raising=False)
    zip_info, made = zipfile.ZipInfo, []

    def observe(*args, **kwargs):
        made.append(args[0])
        return zip_info(*args, **kwargs)

    monkeypatch.setattr(zipfile, "ZipInfo", observe)
    with pytest.raises(attachments.AttachmentRefused, match="metadata"):
        attachments.read_text("attached" + suffix, out.getvalue())
    assert not made, "the metadata read must be refused before allocating each member"


def test_admitted_archive_content_can_exceed_its_metadata_read_limit(monkeypatch):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as package:
        package.writestr("xl/sharedStrings.xml", "<t>" + "x" * 4096 + "</t>")
    monkeypatch.setattr(attachments, "MOST_ARCHIVE_METADATA_BYTES", 1024, raising=False)
    kind, text = attachments.read_text("attached.xlsx", out.getvalue())
    assert kind == "spreadsheet" and "x" * 4096 in text


def test_the_archive_budget_has_a_registered_invariant_and_validation():
    from core.organism.model_validation import ValidationSuite, _install_repair_executor_claims

    assert attachments._archive_budget_invariant() == ()
    suite = ValidationSuite()
    _install_repair_executor_claims(suite)
    check = next(test for test in suite.tests() if test.name == "office_archive_expansion_budget")
    assert check.predict(None) is True
    assert any(claim.test == check.name for claim in suite.claims())


@pytest.mark.parametrize(("name", "data", "kind"), [
    ("notes.md", "# Notes\nsomething".encode(), "text"),
    ("run.py", b"print('hi')\n", "text"),
    ("data.bin", b"\x00\x01\x02" * 10, "binary"),
])
def test_any_other_file_is_read_as_text_or_said_to_have_none(name, data, kind):
    assert attachments.read_text(name, data)[0] == kind


def test_a_long_file_is_given_by_its_opening_and_the_passages_nearest_the_message_with_the_rest_marked():
    paragraphs = [f"Paragraph {n} is about weather and gardens." for n in range(200)]
    paragraphs[150] = "Paragraph 150 says the bridge crossed at parity on seed 97."
    text = "\n\n".join(paragraphs)
    given = attachments.fitted(text, 1500, "Did the bridge cross at parity?")
    assert given.startswith("Paragraph 0 ")
    assert "the bridge crossed at parity on seed 97" in given
    assert "characters of the file not read here" in given
    assert len(given) < 1800


def test_a_file_that_fits_is_given_whole():
    assert attachments.fitted("short", 100, "anything") == "short"


def test_a_kept_file_is_handed_to_the_turn_and_an_unreadable_one_is_described(kept_in):
    paper = asyncio.run(attachments.keep("paper.pdf", _pdf(["Our claim is narrow."]), "application/pdf"))
    blob = asyncio.run(attachments.keep("weights.bin", b"\x00" * 64, "application/octet-stream"))
    assert paper["readable"] and not blob["readable"]
    assert (kept_in / paper["id"] / "original.pdf").read_bytes().startswith(b"%PDF-")

    block, given = attachments.context_block([paper["id"], blob["id"], "not-an-id"], query="claim", room=4000)
    assert [name for name, _ in given] == ["paper.pdf", "weights.bin"] or [name for name, _ in given] == [
        "weights.bin", "paper.pdf"]
    assert "=== ATTACHED FILE: paper.pdf ===" in block and "Our claim is narrow." in block
    assert "Nothing could be read from this file. It is a binary file of 64 bytes" in block


@pytest.mark.parametrize("expire_after", ["original", "text"])
def test_each_attachment_file_gets_its_own_write_grant(kept_in, monkeypatch, expire_after):
    from core.governance_context import get_active_governance
    from core.runtime.file_write_gateway import get_file_write_gateway

    monkeypatch.setenv("AURA_GOVERNANCE_MODE", "enforce")
    gateway = get_file_write_gateway()
    grants, expired = [], []

    def observe(write):
        async def write_then_expire(path, body, **kwargs):
            token = get_active_governance()
            result = await write(path, body, **kwargs)
            assert token is not None and token.domain == "state_mutation"
            grants.append(token.lease_id)
            if ((expire_after == "original" and path.name.startswith("original"))
                    or (expire_after == "text" and path.name == "text.txt")):
                token.mono_timestamp -= token.ttl + 1
                expired.append(token.lease_id)
            return result
        return write_then_expire

    monkeypatch.setattr(gateway, "write_bytes_async", observe(gateway.write_bytes_async))
    monkeypatch.setattr(gateway, "write_text_async", observe(gateway.write_text_async))
    data = b"Notes from the person.\n"
    note = asyncio.run(attachments.keep("notes.txt", data, "text/plain"))
    restored = attachments.kept(note["id"])
    assert restored == (note, data.decode())
    folder = kept_in / note["id"]
    assert (folder / "original.txt").read_bytes() == data
    assert stat.S_IMODE(folder.stat().st_mode) == 0o700
    assert all(stat.S_IMODE(path.stat().st_mode) == 0o600 for path in folder.iterdir())
    assert expired and len(grants) == len(set(grants)) == 3


def test_an_empty_or_oversized_file_is_refused(kept_in, monkeypatch):
    with pytest.raises(attachments.AttachmentRefused):
        asyncio.run(attachments.keep("empty.txt", b""))
    monkeypatch.setattr(attachments, "MOST_BYTES", 10)
    with pytest.raises(attachments.AttachmentRefused):
        asyncio.run(attachments.keep("big.txt", b"x" * 11))


def test_a_name_cannot_leave_its_folder():
    assert attachments.safe_name("../../etc/passwd") == "passwd"
    assert attachments.safe_name("") == "file"


#: The window's own function that sends a message, run as it is shipped, with what it calls stood in for. What it would
#: have sent is what it says.
_SENDS = """
const script = require('fs').readFileSync(process.argv[1], 'utf8');
const from = script.indexOf('async function postChatDelivery(');
const ends = script.indexOf('\\n}\\n', from);
if (from < 0 || ends < 0) throw new Error('the function that sends a message is not there');
let sent = null;
const send = new Function('state', 'window', 'conversationLaneRequestTimeoutMs', 'auraDesktopHeaders', 'fetch',
    'readChatDeliveryResponse', script.slice(from, ends + 2) + '; return postChatDelivery;')(
    {}, { setTimeout, clearTimeout }, () => 1000, headers => headers,
    async (url, how) => { sent = { url, body: JSON.parse(how.body) }; return {}; }, async () => ({}));
send(JSON.parse(process.argv[2]), 'hello').then(() => console.log(JSON.stringify(sent)));
"""


@pytest.mark.parametrize(("item", "body"), [
    ({"attachments": ["0123456789abcdef"]}, {"message": "hello", "attachments": ["0123456789abcdef"]}),
    ({"attachments": []}, {"message": "hello"}),
    # Nothing pasted is said where it is known. Where it is not known it is left out, and Bryan's yes is not for it.
    ({"attachments": [], "pasted": []}, {"message": "hello", "pasted": []}),
    ({"attachments": ["0123456789abcdef"], "pasted": [[0, 2]]},
     {"message": "hello", "attachments": ["0123456789abcdef"], "pasted": [[0, 2]]}),
    ({"pasted": None}, {"message": "hello"}),
    ({"pasted": "none"}, {"message": "hello"}),
])
def test_the_window_sends_the_ids_with_the_message(item, body):
    import json
    import shutil
    import subprocess
    from pathlib import Path

    if shutil.which("node") is None:
        pytest.skip("node is needed to run what the window sends with")
    script = Path(__file__).resolve().parents[1] / "interface" / "static" / "aura.js"
    out = subprocess.run(["node", "-e", _SENDS, str(script), json.dumps(item)], capture_output=True, text=True, timeout=60)
    assert out.returncode == 0, out.stderr[-800:]
    assert json.loads(out.stdout) == {"url": "/api/chat", "body": body}


def test_the_window_can_have_a_file_attached():
    from pathlib import Path

    script = Path("interface/static/aura.js").read_text(encoding="utf-8")
    page = Path("interface/static/index.html").read_text(encoding="utf-8")
    assert "fetch('/api/attachments'" in script
    assert 'id="attach-btn"' in page and 'id="attach-input" multiple' in page


def test_the_turn_reads_what_was_attached():
    import inspect

    from interface.routes import chat_preflight

    source = inspect.getsource(chat_preflight)
    assert "context_block, _attached, query=_original_user_message" in source


def test_her_window_shows_the_file_picker_the_attach_button_asks_for():
    """LIVE 8 November 2026: the paperclip did nothing. A file input asks the app's WKUIDelegate to run the open
    panel, and the launcher had no handler for it, so WebKit chose no files and showed nothing."""
    from pathlib import Path

    launcher = Path("scripts/AuraLauncher.swift").read_text(encoding="utf-8")
    handler = launcher.split("runOpenPanelWith parameters: WKOpenPanelParameters", 1)[1].split("\n    }\n", 1)[0]
    assert "isLocalRuntimeOrigin(frame.securityOrigin)" in handler
    assert "NSOpenPanel()" in handler and "parameters.allowsMultipleSelection" in handler
    assert "completionHandler(response == .OK ? panel.urls : nil)" in handler


@pytest.mark.asyncio
async def test_explicit_followup_binds_to_the_attachment_of_a_delivered_exchange(
    kept_in, service_container, monkeypatch, tmp_path,
):
    from core.conversation.our_shared_past import SharedPastScope, bind_shared_past_scope
    from core.conversation.persistence import ConversationPersistence
    from interface.routes import chat_memory_state, chat_preflight, chat_what_is_asked

    persistence = ConversationPersistence(tmp_path / "with-documents.sqlite3")
    service_container.register_instance("persistence", persistence)
    monkeypatch.setattr(chat_preflight, "_keep_what_she_said_of_herself", lambda *args: None)
    one = await attachments.keep("Cedar inventory.csv", b"bench,count\ncedar,4", "text/csv")
    other = await attachments.keep("Lake inventory.csv", b"bench,count\nlake,22", "text/csv")
    shorter = await attachments.keep("inventory.csv", b"bench,count\nother,1", "text/csv")
    first = await attachments.keep("Maple inventory.csv", b"bench,count\nmaple,5", "text/csv")
    second = await attachments.keep("Maple inventory.csv", b"bench,count\nmaple,8", "text/csv")
    own = SharedPastScope("workshop", "alice", "owner")
    capture, capture_token = chat_preflight.bind_terminal_exchanges(session_id=own.session_id)
    owner_token = chat_preflight._CHAT_REQUEST_PRINCIPAL.set(own.principal_id)
    surface_token = chat_preflight._CHAT_REQUEST_SURFACE.set(own.principal_surface)
    try:
        with bind_shared_past_scope(own):
            exchange_id = await chat_preflight._begin_logged_exchange(
                "Please read this.", session_id=own.session_id,
            )
            chat_preflight.capture_supplied_attachments(
                exchange_id, tuple(file["id"] for file in (one, other, shorter, first, second)),
            )
            assert await chat_preflight.finalize_terminal_exchanges(
                capture, {"response": "I have both worksheets.", "turn_id": "attached-turn", "status": "sealed"},
            )
    finally:
        chat_preflight._CHAT_REQUEST_SURFACE.reset(surface_token)
        chat_preflight._CHAT_REQUEST_PRINCIPAL.reset(owner_token)
        chat_preflight.reset_terminal_exchanges(capture_token)

    # Read through the persisted transcript after losing the process-local log.
    monkeypatch.setattr(chat_memory_state, "_conversation_log", [])
    query = "What does Cedar inventory.csv say about the benches?"
    from core.runtime.what_this_turn_asks import Asked
    from core.understanding import requests_of_her

    class LegacyFiles:
        def given(self, _session_id):
            pytest.fail("An unresolved named document must not substitute the last file.")

    monkeypatch.setattr(requests_of_her, "get_requests_of_her", LegacyFiles)
    with bind_shared_past_scope(SharedPastScope("workshop", "alice", "owner")):
        asked = Asked("Read the missing document.", "document_read", "act")
        assert not await chat_what_is_asked.files_meant(asked, "workshop", [], typed="Read Missing Notes.pdf.")
        assert await chat_what_is_asked.files_meant(None, "workshop", [], typed=query) == [one["id"]]
        renamed = "What does Cedar inventory.csv.bak say about the benches?"
        assert not await chat_what_is_asked.files_meant(asked, "workshop", [], typed=renamed)
        comparison = "What do Lake inventory.csv and Cedar inventory.csv say?"
        assert await chat_what_is_asked.files_meant(None, "workshop", [], typed=comparison) == [other["id"], one["id"]]
        ambiguous = "What does Maple inventory.csv say?"
        assert not await chat_what_is_asked.files_meant(None, "workshop", [], typed=ambiguous)
        assert not await chat_what_is_asked.files_meant(None, "workshop", [], typed="I noticed Cedar inventory.csv.")
    with bind_shared_past_scope(SharedPastScope("workshop", "another", "paired_device")):
        assert not await chat_what_is_asked.files_meant(None, "workshop", [], typed=query)
