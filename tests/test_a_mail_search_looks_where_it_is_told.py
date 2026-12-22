"""A mail search looks through the mail it was told to look through.

The form offered a choice between unread mail and all of it, and the search never looked at the choice. "Search my unread mail for
the invoice" went through everything, and "search all my mail" was written down as the unread mail.
"""
from __future__ import annotations

import asyncio
from email.message import EmailMessage

import pytest

from core.skills import email_adapter
from core.skills.email_adapter import EmailAdapterSkill, EmailInput

pytestmark = pytest.mark.unit


@pytest.fixture
def asked_of_the_server(monkeypatch):
    sent: list[tuple] = []

    class Inbox:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def login(self, *_):
            return "OK", []

        def select(self, mailbox, *, readonly):
            assert mailbox == "INBOX" and readonly
            return "OK", []

        def uid(self, *parts):
            sent.append(parts)
            return "OK", [b"7"]

    found = EmailMessage()
    found["From"], found["Subject"] = "billing@example.org", "Invoice"
    monkeypatch.setattr(email_adapter.imaplib, "IMAP4_SSL", lambda *_a, **_k: Inbox())
    monkeypatch.setattr(email_adapter, "headers_by_uid", lambda _mail, uids, _fields: dict.fromkeys(uids, found))
    monkeypatch.setattr(EmailAdapterSkill, "_get_creds", lambda _self: ("owner@example.org", "test-password"))
    return sent


@pytest.mark.parametrize(("told", "keys", "looked_in"), [
    ({}, ("SUBJECT", b'"invoice"'), "all"),
    ({"mailbox_selection": "all"}, ("SUBJECT", b'"invoice"'), "all"),
    ({"mailbox_selection": "unread"}, ("UNSEEN", "SUBJECT", b'"invoice"'), "unread"),
])
def test_a_search_goes_through_the_mail_it_was_told_to(asked_of_the_server, told, keys, looked_in):
    given = EmailInput(mode="search", query="invoice", **told)
    result = asyncio.run(EmailAdapterSkill()._handle_search(given))
    assert result["ok"] and result["mailbox_selection"] == looked_in
    assert asked_of_the_server == [("SEARCH", "CHARSET", "UTF-8", *keys)]


def test_what_is_not_said_is_settled_by_what_is_done():
    assert EmailInput(mode="check").mailbox_selection == "unread"
    assert EmailInput(mode="search", query="invoice").mailbox_selection == "all"
    # Which messages to look at means nothing for one that is sent.
    assert EmailInput(mode="send", to="bo@example.org", subject="Van", body="It is parked.").mailbox_selection is None
    # Settled once, it stays when the inputs are checked again on their way to the tool.
    again = EmailInput(**EmailInput(mode="search", query="invoice").model_dump())
    assert again.mailbox_selection == "all"


def test_a_reply_about_a_search_needs_the_search_that_was_asked_for():
    from interface.routes.chat_bound_operation import _inbox_search_output

    asked = EmailInput(mode="search", query="invoice", mailbox_selection="unread").model_dump()
    came = {"query": "invoice", "search_field": None, "received_month": None, "received_year": None, "total": 1,
            "results": [{"from": "billing@example.org", "subject": "Invoice"}], "effect_verified": True}
    assert "Invoice" in _inbox_search_output(asked, came | {"mailbox_selection": "unread"}, body_limit=500).text
    other = _inbox_search_output(asked, came | {"mailbox_selection": "all"}, body_limit=500)
    assert other.status == "operation_output_unavailable"
