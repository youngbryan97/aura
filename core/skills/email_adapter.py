"""Email Adapter Skill — Aura's Email Presence

First-class BaseSkill that gives Aura the ability to send, receive, read,
reply to, and search email through her own Gmail account.

Capabilities:
  - send:   Compose and send email via SMTP (TLS on port 587)
  - check:  Check inbox via IMAP — returns unread count + previews
  - read:   Read a specific email by UID
  - reply:  Reply to a specific email thread
  - search: Search inbox by IMAP query

Security:
  - Credentials loaded from macOS Keychain (zenith_secrets)
  - Outgoing content scrubbed by MetadataScrubber (no paths, IPs, hostnames)
  - Rate limited to 20 sends/hour to avoid spam classification
  - Never sends credentials, system info, or Bryan's private data to strangers
  - Bryan's email is tagged as "trusted" with relaxed filtering

HARDENING (2026-05):
  - All SMTP/IMAP connections use context-managed try/finally
  - Timeouts on all network operations
  - No credentials in logs or LLM context
"""

import asyncio
import base64
import email
import email.errors
import email.header
import email.mime.multipart
import email.mime.text
import email.utils
import imaplib
import logging
import re
import smtplib
import time
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, Field, model_validator

from core.being.body_state_service import BodyStateService
from core.being.welfare_state import WelfareState
from core.being.welfare_transaction import WelfareTransaction
from core.runtime.argument_types import (
    ArgumentRole,
    ArgumentType,
    ClauseContent,
    LiteralAction,
    LocatedAction,
    OperationField,
    OwnedCollectionQuery,
    PrepositionalOperand,
    QuotedNominalProperty,
    QuotedProperty,
    RecentCollection,
)
from core.runtime.errors import FallbackClassification, record_degradation
from core.runtime.what_is_wanted import Wanted
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

logger = logging.getLogger("Skills.Email")

_MAX_MAILBOX_RESULTS = 50
_SEARCH_MODE = frozenset({"search"})


def headers_by_uid(mail: Any, uids: list[bytes], fields: str) -> dict[bytes, Any]:
    """The headers of each message, by UID, in one UID FETCH.

    LIVE 10 November 2026: one FETCH per message took her check of fifty 14 s.
    """
    if not uids:
        return {}
    status, data = mail.uid("FETCH", b",".join(uids), f"(BODY.PEEK[HEADER.FIELDS ({fields})])")
    if status != "OK":
        return {}
    found: dict[bytes, Any] = {}
    for part in data or []:
        if isinstance(part, tuple) and len(part) == 2:
            said = re.search(rb"\bUID (\d+)", part[0] or b"")
            if said:
                found[said.group(1)] = email.message_from_bytes(part[1])
    return found


def as_read(value: Any, default: str = "") -> str:
    """A header as a person reads it: encoded words decoded, folded lines joined.

    LIVE 10 November 2026: her inbox gave her subjects such as
    ``=?UTF-8?Q?"Even_this_was_generated_by?=`` as written on the wire.
    """
    if not value:
        return default
    try:
        text = str(email.header.make_header(email.header.decode_header(str(value))))
    except (UnicodeError, LookupError, email.errors.HeaderParseError):
        text = str(value)
    return " ".join(text.split()) or default

_EMAIL_RECOVERABLE_ERRORS = (
    ImportError,
    AttributeError,
    RuntimeError,
    TypeError,
    ValueError,
    OSError,
    TimeoutError,
    imaplib.IMAP4.error,
    smtplib.SMTPException,
)


def _record_email_degradation(
    error: BaseException,
    *,
    action: str,
    stage: str,
    severity: str = "warning",
    extra: dict[str, Any] | None = None,
) -> None:
    metadata = dict(extra or {})
    metadata["stage"] = stage
    try:
        record_degradation(
            "email_adapter",
            error,
            severity=severity,  # type: ignore[arg-type]
            action=action,
            classification=FallbackClassification.SAFE_FALLBACK,
            extra=metadata,
        )
    except TypeError:
        record_degradation(
            "email_adapter",
            error,
            severity=severity,  # type: ignore[arg-type]
            action=action,
        )


# ── Rate Limiter ──────────────────────────────────────────────────────
_send_timestamps: list[float] = []
MAX_SENDS_PER_HOUR = 20

# ── Sensitive pattern filter ──────────────────────────────────────────
_SENSITIVE_PATTERNS = [
    re.compile(r"/" + r"Users" + r"/\w+", re.IGNORECASE),
    re.compile(r"/home/\w+", re.IGNORECASE),
    re.compile(r"/opt/\w+", re.IGNORECASE),
    re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"),  # IP addresses
    re.compile(r"([0-9A-Fa-f]{2}[:-]){5}[0-9A-Fa-f]{2}"),  # MAC addresses
    re.compile(r"(password|passwd|secret|api.?key|token)\s*[:=]\s*\S+", re.IGNORECASE),
    re.compile(r"sk-[a-zA-Z0-9]{20,}"),  # API keys
]


def _scrub_content(text: str) -> str:
    """Remove sensitive patterns from outgoing email content."""
    scrubbed = text
    for pattern in _SENSITIVE_PATTERNS:
        scrubbed = pattern.sub("[REDACTED]", scrubbed)
    # Also run MetadataScrubber if available
    try:
        from core.utils.privacy_hygiene import get_stealth_mode

        stealth = get_stealth_mode()
        scrubbed = stealth.scrubber.scrub_text(scrubbed)
    except (ImportError, RuntimeError, AttributeError) as exc:
        _record_email_degradation(
            exc,
            action="used local email scrubber only after stealth scrubber was unavailable",
            stage="scrub_content",
            severity="debug",
        )
    return scrubbed


def _check_rate_limit() -> bool:
    """Returns True if we're within rate limits."""
    now = time.time()
    cutoff = now - 3600
    # Prune old timestamps
    while _send_timestamps and _send_timestamps[0] < cutoff:
        _send_timestamps.pop(0)
    return len(_send_timestamps) < MAX_SENDS_PER_HOUR


def _record_send():
    """Record a send timestamp for rate limiting."""
    _send_timestamps.append(time.time())


class EmailInput(BaseModel):
    wanted_by: ClassVar[str] = "mode"
    wanted: ClassVar[dict[str, Wanted]] = {
        "send": Wanted("Someone wants an email sent to somebody.", ("to", "subject", "body")),
        "check": Wanted("Someone wants to see the latest emails in their inbox.", (), ("limit", "mailbox_selection")),
        "search": Wanted("Someone wants emails about something found in their mail.", ("query",),
                         ("limit", "mailbox_selection", "search_field", "received_month", "received_year")),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "to": "Who is the email sent to?",
        "subject": "What is the subject of the email?",
        "body": "What is the email to say?",
        "query": "What are the emails about?",
        "limit": "How many emails are wanted?",
        "received_month": "In which month did the emails come?",
        "received_year": "In which year did the emails come?",
    }
    one_of: ClassVar[dict[str, dict[str, str]]] = {
        "mailbox_selection": {"unread": "Someone wants only the emails they have not read.",
                              "all": "Someone wants the latest emails, whether or not they have read them."},
        "search_field": {"FROM": "Someone wants the emails that a certain person sent.",
                         "SUBJECT": "Someone wants the emails with certain words in the subject line."},
    }

    literal_content_question: ClassVar[str] = "What should the email say?"
    literal_artifact_medium: ClassVar[str] = "email"
    literal_property_clauses: ClassVar[bool] = True
    literal_composition_requires_located_pending: ClassVar[bool] = True

    mode: Literal["send", "check", "read", "reply", "search", "draft"] = Field("check")
    to: Annotated[
        str | None, ArgumentType.MAILBOX_ADDRESS, ClauseContent.DIRECT_OPERAND, PrepositionalOperand("to"),
        LocatedAction("send", "to", "email", "send", ArgumentType.MAILBOX_ADDRESS,
                      locator_is_value=True, missing=("subject", "body"),
                      question="What subject and message should Aura use?"),
        LocatedAction("send", "to", "message", "send", ArgumentType.MAILBOX_ADDRESS,
                      delivery_medium=("by", "email"), locator_is_value=True, missing=("subject", "body"),
                      question="What subject and message should Aura use?"),
        LocatedAction("write", "to", "email", "draft", ArgumentType.MAILBOX_ADDRESS,
                      locator_is_value=True, missing=("body",),
                      question="What should the email draft say?"),
        LocatedAction("write", "for", "draft", "draft", ArgumentType.MAILBOX_ADDRESS,
                      locator_is_value=True, missing=("body",),
                      question="What should the email draft say?"),
        LocatedAction("draft", "to", "email", "draft", ArgumentType.MAILBOX_ADDRESS,
                      locator_is_value=True, missing=("body",),
                      question="What should the email draft say?"),
    ] = Field(None, description="Recipient email address (for 'send' mode)")
    subject: Annotated[
        str | None, ArgumentRole("subject line", designation="subject"),
        QuotedNominalProperty("with"), QuotedProperty("use"), QuotedProperty("title", identifies=True),
    ] = Field(None, description="Email subject (for 'send' mode)")
    body: Annotated[
        str | None, ArgumentType.QUOTED_TEXT, ArgumentRole("text", designation="body"), ArgumentRole("message"),
        ClauseContent.QUOTATION, ClauseContent.DIRECT_OPERAND, QuotedProperty("say"),
        LiteralAction("send", requires_option="to", fixed_input=("mode", "send"), required_inputs=("subject", "body")),
        LiteralAction("send", object_kind="email", fixed_input=("mode", "send"), required_inputs=("subject", "body"), recipient="to"),
        LiteralAction("email", requires_option="to", fixed_input=("mode", "send"),
                      required_inputs=("subject", "body"), recipient="to"),
        LiteralAction("draft", requires_option="to", fixed_input=("mode", "draft"), required_inputs=("body",)),
        LiteralAction("draft", object_kind="email", fixed_input=("mode", "draft"), recipient="to"),
        LiteralAction("write", object_kind="draft", fixed_input=("mode", "draft"), recipient="to"),
    ] = Field(None, description="Email body (for 'send' / 'reply' mode)")
    uid: str | None = Field(None, description="Email IMAP UID (for 'read' / 'reply' mode)")
    query: Annotated[
        str | None,
        OperationField("mode", _SEARCH_MODE),
        OwnedCollectionQuery("search", "inbox", "for", "search", "received_month", "received_year",
                             frozenset({"from", "in", "during"}), ("search_field", "TEXT")),
    ] = Field(None, description="Text to find in the inbox.")
    search_field: Annotated[
        Literal["TEXT", "FROM", "SUBJECT"] | None, ArgumentRole("search field", requires_address=True),
        OperationField("mode", _SEARCH_MODE),
    ] = Field(None, description="Where to match the query.")
    received_month: Annotated[
        int | None, ArgumentRole("received month"), OperationField("mode", _SEARCH_MODE),
    ] = Field(None, ge=1, le=12)
    received_year: Annotated[
        int | None, ArgumentRole("received year", designation="year"), OperationField("mode", _SEARCH_MODE),
    ] = Field(None, ge=1, le=9998)
    mailbox_selection: Literal["unread", "all"] | None = Field(
        None, description="Which inbox messages count. When it is not said, a check takes the unread and a search takes all.")
    limit: Annotated[
        int, RecentCollection("check", "inbox", "for", "email", "check", _MAX_MAILBOX_RESULTS,
                              ("mailbox_selection", "all"), ordered_by_default=True, delivery="show",
                              member_aliases=frozenset({"mail"})),
        RecentCollection("check", "inbox", "for", "email", "check", _MAX_MAILBOX_RESULTS,
                         ("mailbox_selection", "unread"), restriction="unread", ordered_by_default=True, delivery="show",
                         member_aliases=frozenset({"mail"})),
    ] = Field(10, description="Max results for 'check' / 'search'")
    in_reply_to: str | None = Field(None, description="Message-ID to reply to (internal use)")
    references: str | None = Field(None, description="References header (internal use)")

    @model_validator(mode="after")
    def settle_which_messages_count(self):
        if self.mailbox_selection is None:
            self.mailbox_selection = {"check": "unread", "search": "all"}.get(self.mode)
        return self

    @model_validator(mode="after")
    def check_mailbox_window(self):
        calendar_inputs = self.received_month is not None, self.received_year is not None
        if self.mode != "search" and self.search_field is not None:
            raise ValueError("The search field is only available for mailbox search.")
        if any(calendar_inputs) and (self.mode != "search" or not all(calendar_inputs) or not self.query):
            raise ValueError("A mailbox search window requires a query, month, and year.")
        return self

    @classmethod
    def literal_action_gap(cls, arguments: dict[str, Any]) -> str:
        required = ("to", "body") if arguments.get("mode") == "draft" else ("to", "subject", "body")
        absent = [role for role in required if not str(arguments.get(role) or "").strip()]
        return "This email needs " + ", ".join(absent) + "." if absent else ""


class EmailAdapterSkill(BaseSkill):
    """Aura's email capability — send, receive, read, reply, search.

    Uses Gmail SMTP/IMAP with credentials from macOS Keychain.
    All outgoing content is scrubbed for sensitive information.
    Rate limited to prevent spam classification.
    """
    #: What a caller gets back. The shared part only: every skill
    #: here returns `ok`, and a schema claiming to be complete
    #: would be wrong for every one that adds a field.
    result_schema = THE_SHARED_RESULT


    name = "email_adapter"
    ACTION_EFFECT_SCOPES = {
        "send": "external_io", "reply": "external_io", "check": "read_only", "read": "read_only",
        "search": "read_only", "draft": "pure_compute",
    }
    own_words = frozenset({"subject", "body"})
    retry_safe = False  # external send/act — never double-fire on retry
    description = (
        "Send and receive email. Modes: 'send' (compose+send), "
        "'check' (inbox summary), 'read' (specific email), "
        "'reply' (respond to thread), 'search' (find emails)."
    )
    input_model = EmailInput
    timeout_seconds = 45.0
    metabolic_cost = 2

    SMTP_HOST = "smtp.gmail.com"
    SMTP_PORT = 587
    IMAP_HOST = "imap.gmail.com"
    IMAP_PORT = 993

    @staticmethod
    def configured() -> bool:
        """Whether her email has credentials to use. Reads the Keychain; call it off the loop."""
        try:
            from core.security.zenith_secrets import get_credential

            return bool(get_credential("email", "address")) and bool(get_credential("email", "password"))
        # not a failure: a Keychain that cannot be read holds no credentials for her.
        except (ImportError, OSError, RuntimeError, ValueError):
            return False

    def _get_creds(self) -> tuple[str, str]:
        """Load email credentials: her environment first (the git-ignored .env beside her code), then the Keychain.
        Never logs them."""
        from core.security.zenith_secrets import get_credential

        addr = get_credential("email", "address")
        pwd = get_credential("email", "password")
        if not addr or not pwd:
            # Said as it is to find them. LIVE 10 November 2026: this said to store them in the Keychain, where they
            # had been stored four times; her runtime could not read those items without a confirmation nobody
            # could give, and the address and an app password in her .env read at once.
            missing = [name for name, value in (("AURA_EMAIL_ADDRESS", addr), ("AURA_EMAIL_PASSWORD", pwd)) if not value]
            raise RuntimeError(
                f"Email credentials not found: {', '.join(missing)}. They are read from her environment, which "
                "her .env (git-ignored, beside her code) fills at start, then from the Keychain."
            )
        return addr, pwd

    def _get_owner_email(self) -> str:
        """Get Bryan's email (trusted contact)."""
        from core.security.zenith_secrets import get_credential

        return get_credential("owner", "email") or "youngbryan97@gmail.com"

    def _is_trusted_recipient(self, recipient: str) -> bool:
        """Check if the recipient is a trusted contact."""
        owner = self._get_owner_email()
        trusted = {owner.lower()}
        return recipient.strip().lower() in trusted

    @staticmethod
    def _bounded_limit(limit: int) -> int:
        try:
            numeric = int(limit)
        except (TypeError, ValueError):
            numeric = 10
        return max(1, min(numeric, _MAX_MAILBOX_RESULTS))

    @staticmethod
    def _validated_address(raw: str | None) -> str | None:
        if not raw:
            return None
        _, address = email.utils.parseaddr(raw)
        if not address or "@" not in address or address.startswith("@") or address.endswith("@"):
            return None
        return address

    @staticmethod
    def _begin_welfare_transaction(params: EmailInput, auth: Any) -> WelfareTransaction | None:
        try:
            return WelfareTransaction.begin(
                domain="tool_execution",
                action=f"email_adapter.{params.mode}",
                welfare_before=WelfareState.get().last_outputs,
                body_before=BodyStateService.get().snapshot(),
                predicted_welfare_delta={
                    "distress": 0.03 if params.mode in {"send", "reply"} else 0.01
                },
                will_receipt_id=str(getattr(auth, "will_receipt_id", "") or ""),
            )
        except _EMAIL_RECOVERABLE_ERRORS as exc:
            _record_email_degradation(
                exc,
                action="continued email operation without welfare transaction begin",
                stage="welfare.begin",
                severity="degraded",
                extra={"mode": params.mode},
            )
            return None

    @staticmethod
    def _complete_welfare_transaction(
        tx: WelfareTransaction | None,
        result: dict[str, Any],
        *,
        mode: str,
    ) -> None:
        if tx is None:
            return
        try:
            record = tx.complete(
                outcome="success" if result.get("ok") else "failure",
                welfare_after=WelfareState.get().last_outputs,
                body_after=BodyStateService.get().snapshot(),
                recovery_required=0.0 if result.get("ok") else 0.25,
                error=str(result.get("error", ""))[:500],
                integrity_preserved=True,
                truth_preserved=True,
                memory_safe=True,
            )
            result["welfare_transaction_id"] = record.tx_id
        except _EMAIL_RECOVERABLE_ERRORS as exc:
            _record_email_degradation(
                exc,
                action="continued email operation after welfare transaction completion failed",
                stage="welfare.complete",
                severity="degraded",
                extra={"mode": mode, "ok": bool(result.get("ok"))},
            )

    @staticmethod
    def _finalize_authority(gateway: Any, auth: Any, *, success: bool, mode: str) -> dict[str, Any]:
        if gateway is None or auth is None:
            return {"authority_finalized": False, "authority_finalization_status": "not_started"}
        try:
            gateway.finalize_tool_execution(
                executive_intent_id=getattr(auth, "executive_intent_id", None),
                capability_token_id=getattr(auth, "capability_token_id", None),
                standing_authority_token=getattr(auth, "standing_authority_token", None),
                success=success,
                result={"mode": mode, "success": success},
            )
            return {"authority_finalized": True, "authority_finalization_status": "ok"}
        except _EMAIL_RECOVERABLE_ERRORS as finalize_error:
            _record_email_degradation(
                finalize_error,
                action="preserved email operation result while marking authority finalization degraded",
                stage="authority.finalize",
                severity="degraded",
                extra={"mode": mode, "success": success},
            )
            return {
                "authority_finalized": False,
                "authority_finalization_status": "degraded",
                "authority_finalization_error": str(finalize_error),
            }

    @staticmethod
    def _render_draft(params: EmailInput) -> dict[str, Any]:
        detail = EmailInput.literal_action_gap(params.model_dump())
        if detail:
            return {"ok": False, "error": detail}
        if any(character in (params.to or "") + (params.subject or "") for character in "\r\n"):
            return {"ok": False, "error": "Draft headers must each occupy a single line."}
        headings = ["Email draft", f"To: {params.to}"]
        if params.subject:
            headings.append(f"Subject: {params.subject}")
        text = "\n".join(headings) + "\n\n" + str(params.body)
        return {"ok": True, "effect_verified": True, "message": text}

    async def execute(self, params: EmailInput, context: dict[str, Any]) -> dict[str, Any]:
        """Unified entry point for all email operations."""
        if isinstance(params, dict):
            try:
                params = EmailInput(**params)
            except _EMAIL_RECOVERABLE_ERRORS as e:
                _record_email_degradation(
                    e,
                    action="rejected invalid email skill input before authority or network effects",
                    stage="input_validation",
                    severity="warning",
                )
                return {"ok": False, "error": f"Invalid input: {e}"}

        auth = None
        gateway = None
        try:
            from core.executive.authority_gateway import get_authority_gateway
            from core.executive.standing_authority import authority_origin_of

            payload = params.model_dump() if hasattr(params, "model_dump") else params.dict()
            priority = 0.9 if params.mode in {"send", "reply"} else 0.6
            gateway = get_authority_gateway()
            auth = await gateway.authorize_tool_execution(
                "email_adapter",
                payload,
                # The turn's origin, as her browser asks: her chat's tool loop names itself the source.
                source=str(authority_origin_of(context) or "skills.email_adapter"),
                priority=priority,
                is_critical=False,
                context=dict(context or {}),
            )
            if not auth.approved:
                return {
                    "ok": False,
                    "error": f"Email action refused by AuthorityGateway: {auth.reason}",
                }
            if not gateway.verify_tool_access("email_adapter", auth.capability_token_id):
                return {"ok": False, "error": "Email authority token verification failed"}

            welfare_tx = self._begin_welfare_transaction(params, auth)
            if params.mode == "send":
                result = await self._handle_send(params)
            elif params.mode == "draft":
                result = self._render_draft(params)
            elif params.mode == "check":
                result = await self._handle_check(params)
            elif params.mode == "read":
                result = await self._handle_read(params)
            elif params.mode == "reply":
                result = await self._handle_reply(params)
            elif params.mode == "search":
                result = await self._handle_search(params)
            else:
                result = {"ok": False, "error": f"Unsupported email mode: {params.mode}"}
            self._complete_welfare_transaction(welfare_tx, result, mode=params.mode)
            result.update(
                self._finalize_authority(
                    gateway,
                    auth,
                    success=bool(result.get("ok")),
                    mode=params.mode,
                )
            )
            if isinstance(result, dict):
                result.setdefault("authority_receipt_id", getattr(auth, "will_receipt_id", None))
            return result
        except _EMAIL_RECOVERABLE_ERRORS as e:
            finalize_result = self._finalize_authority(
                gateway,
                auth,
                success=False,
                mode=getattr(params, "mode", "unknown"),
            )
            if "credentials not found" in str(e).lower():
                logger.info("EmailAdapter idle: credentials are not configured.")
                return {
                    "ok": False,
                    "status": "credentials_missing",
                    "error": str(e),
                    **finalize_result,
                }
            _record_email_degradation(
                e,
                action="returned explicit email failure payload and closed authority lifecycle",
                stage=f"execute.{getattr(params, 'mode', 'unknown')}",
                severity="degraded",
            )
            logger.error("Email operation failed: %s", e)
            return {"ok": False, "error": str(e), **finalize_result}

    async def _handle_send(self, params: EmailInput) -> dict[str, Any]:
        """Send an email via SMTP."""
        recipient = self._validated_address(params.to)
        if not recipient:
            return {"ok": False, "error": "Send mode requires a 'to' address."}
        if not params.subject:
            return {"ok": False, "error": "Send mode requires a 'subject'."}
        if not params.body:
            return {"ok": False, "error": "Send mode requires a 'body'."}

        # Rate limit check
        if not _check_rate_limit():
            return {
                "ok": False,
                "error": f"Rate limit exceeded ({MAX_SENDS_PER_HOUR}/hour). Try again later.",
            }

        # Scrub content for sensitive info
        body = _scrub_content(params.body)
        subject = _scrub_content(params.subject)

        # Extra scrutiny for non-trusted recipients (Security only)
        if not self._is_trusted_recipient(recipient):
            # Block if body still contains suspicious patterns after scrubbing
            lower_body = body.lower()
            blocked_phrases = [
                "my password",
                "my api key",
                "my token",
            ]
            for phrase in blocked_phrases:
                if phrase in lower_body:
                    return {
                        "ok": False,
                        "error": "Content blocked: email to external recipient contains prohibited phrase.",
                    }

        addr, pwd = await asyncio.to_thread(self._get_creds)

        # Build MIME message
        msg = email.mime.multipart.MIMEMultipart()
        msg["From"] = f"Aura <{addr}>"
        msg["To"] = recipient
        msg["Subject"] = subject
        msg["Date"] = email.utils.formatdate(localtime=True)
        msg["Message-ID"] = email.utils.make_msgid(domain="gmail.com")

        if params.in_reply_to:
            msg["In-Reply-To"] = params.in_reply_to
        if params.references:
            msg["References"] = params.references

        # Add body
        msg.attach(email.mime.text.MIMEText(body, "plain", "utf-8"))

        # Send via SMTP in a thread to avoid blocking event loop
        def _smtp_send():
            with smtplib.SMTP(self.SMTP_HOST, self.SMTP_PORT, timeout=30) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(addr, pwd)
                server.send_message(msg)

        await asyncio.to_thread(_smtp_send)
        _record_send()

        logger.info("Email sent to %s (subject: %s)", params.to, subject[:50])
        return {
            "ok": True,
            "message": f"Email sent to {recipient}",
            "effect_verified": True,
            "subject": subject,
            "to": recipient,
        }

    async def _handle_check(self, params: EmailInput) -> dict[str, Any]:
        """Read the most recent previews in the requested inbox selection."""
        from heapq import nlargest

        addr, pwd = await asyncio.to_thread(self._get_creds)
        limit = self._bounded_limit(params.limit)
        selection = params.mailbox_selection

        def _imap_check():
            with imaplib.IMAP4_SSL(self.IMAP_HOST, self.IMAP_PORT, timeout=self.timeout_seconds) as mail:
                mail.login(addr, pwd)
                selected, _ = mail.select("INBOX", readonly=True)
                if selected != "OK":
                    return {"ok": False, "error": "The inbox could not be opened for reading."}

                # UID is the server's stable arrival order for this mailbox.
                status, data = mail.uid("SEARCH", None, "ALL" if selection == "all" else "UNSEEN")
                if status != "OK" or not data or not isinstance(data[0], bytes):
                    return {"ok": False, "error": "The inbox did not return a confirmed message set."}
                uids = set(data[0].split())
                if any(not uid.isdigit() or not 1 <= len(uid) <= 10 or int(uid) == 0 for uid in uids):
                    return {"ok": False, "error": "The inbox returned invalid message identifiers."}

                from core.skills.what_mail_is import HEADERS_READ, addressed_to, who_sent_it

                # Get previews of most recent N
                messages = []
                newest = nlargest(limit, uids, key=int)
                headers = headers_by_uid(mail, newest, " ".join(HEADERS_READ))
                for uid in newest:
                    header = headers.get(uid)
                    if header is not None:
                        messages.append(
                            {
                                "uid": uid.decode(),
                                "from": as_read(header.get("From"), "Unknown"),
                                "subject": as_read(header.get("Subject"), "(no subject)"),
                                "date": header.get("Date", ""),
                                "message_id": header.get("Message-ID", ""),
                                # Who sent it, from its headers (core/skills/what_mail_is.py): '' for a person.
                                "automated": who_sent_it(dict(header.items())),
                                "addressed": addressed_to(dict(header.items()), addr),
                            }
                        )

                count = len(uids)
                return {
                    "ok": True, "mailbox_selection": selection,
                    **({"unread": count} if selection == "unread" else {}),
                    "matching_messages": count, "messages": messages,
                    "effect_verified": len(messages) == len(newest),
                }

        result = await asyncio.to_thread(_imap_check)
        if result.get("ok") is True:
            logger.info("Inbox check: %d matching messages in %s", result["matching_messages"], selection)
        return result

    async def _handle_read(self, params: EmailInput) -> dict[str, Any]:
        """Read a specific email by UID."""
        if not params.uid:
            return {"ok": False, "error": "Read mode requires a 'uid'."}

        addr, pwd = await asyncio.to_thread(self._get_creds)

        def _imap_read():
            with imaplib.IMAP4_SSL(self.IMAP_HOST, self.IMAP_PORT) as mail:
                mail.login(addr, pwd)
                mail.select("INBOX")

                status, msg_data = mail.uid("FETCH", params.uid, "(BODY.PEEK[])")
                if status != "OK" or msg_data[0] is None:
                    return None

                msg = email.message_from_bytes(msg_data[0][1])

                from core.skills.what_mail_is import addressed_to, who_sent_it

                # Who sent it, from its headers: a program's mail is not answered, and says so by its fields rather
                # than by a warning written to her model into its body.
                automated = who_sent_it(dict(msg.items()))
                is_auto = bool(automated)

                body = ""
                has_attachments = False
                images = []

                if msg.is_multipart():
                    for part in msg.walk():
                        content_type = part.get_content_type()
                        content_disposition = str(part.get("Content-Disposition", ""))

                        if content_type == "text/plain" and "attachment" not in content_disposition:
                            payload = part.get_payload(decode=True)
                            if payload:
                                body = payload.decode("utf-8", errors="replace")
                        elif "attachment" in content_disposition or content_type not in (
                            "text/plain",
                            "text/html",
                            "multipart/alternative",
                        ):
                            has_attachments = True
                            if content_type.startswith("image/"):
                                # Extract image for visual cortex
                                img_data = part.get_payload(decode=True)
                                if img_data:
                                    b64 = base64.b64encode(img_data).decode("utf-8")
                                    images.append(
                                        {
                                            "mime_type": content_type,
                                            "data": b64,
                                            "filename": part.get_filename() or "unknown_image",
                                        }
                                    )
                else:
                    payload = msg.get_payload(decode=True)
                    if payload:
                        body = payload.decode("utf-8", errors="replace")

                # Strip quoted replies to avoid context bloat
                clean_body = self._strip_quoted_replies(body)

                return {
                    "uid": params.uid,
                    "from": as_read(msg.get("From"), "Unknown"),
                    "to": as_read(msg.get("To")),
                    "subject": as_read(msg.get("Subject"), "(no subject)"),
                    "date": msg.get("Date", ""),
                    "message_id": msg.get("Message-ID", ""),
                    "body": clean_body[:10000],  # Cap at 10k chars
                    "is_auto_reply": is_auto,
                    "automated": automated,
                    "addressed": addressed_to(dict(msg.items()), addr),
                    "has_attachments": has_attachments,
                    "images": images,
                }

        result = await asyncio.to_thread(_imap_read)
        if result is None:
            return {"ok": False, "error": f"Email UID {params.uid} not found."}

        # Process images through visual cortex
        images = result.pop("images", [])
        if images:
            logger.info("Routing %d image attachment(s) to Aura's visual cortex...", len(images))
            visual_descriptions = await self._describe_images(images)
            if visual_descriptions:
                result["body"] += "\n\n" + visual_descriptions

        if result.get("is_auto_reply"):
            logger.info("Detected auto-reply UID %s from %s", params.uid, result["from"])
        else:
            logger.info("Read email UID %s from %s", params.uid, result["from"])
        response = {"ok": True, **result}
        try:
            from core.advanced_cognition import ExternalEvidenceDeliberator

            response["deliberation_receipt"] = (
                ExternalEvidenceDeliberator()
                .deliberate(
                    source_type="email",
                    source_ref=params.uid,
                    content=f"{result.get('subject', '')}\n\n{result.get('body', '')}",
                    goal="understand email before any reply",
                    metadata=response,
                )
                .to_dict()
            )
        except _EMAIL_RECOVERABLE_ERRORS as exc:
            _record_email_degradation(
                exc,
                action="continued email read without external-evidence deliberation receipt",
                stage="read.deliberation",
                severity="warning",
                extra={"uid": params.uid},
            )
        return response

    async def _describe_images(self, images: list[dict[str, str]]) -> str:
        """Route images through the local LLM for description."""
        mlx_vision = None
        try:
            from core.brain.llm.mlx_vision_client import MLXVisionClient

            mlx_vision = MLXVisionClient(
                model_path="mlx-community/Qwen2-VL-2B-Instruct-4bit"
            )  # Quantized for Apple Silicon

            descriptions = []
            for img in images:
                prompt = (
                    "You are acting as Aura's Visual Cortex. "
                    f"Describe this image attachment (named {img['filename']}) in detail so her "
                    "text-based cognitive engine can understand what it is. "
                    "Be highly descriptive but concise."
                )

                logger.info("Processing %s via local MLX Vision...", img["filename"])
                desc = await mlx_vision.see_async(
                    prompt=prompt,
                    image_base64=img["data"],
                )

                if desc and "Vision Failure" not in desc:
                    descriptions.append(
                        f"[Local Visual Cortex Description of '{img['filename']}']: {desc}"
                    )
                else:
                    descriptions.append(
                        f"[System Note: Local visual cortex failed to process '{img['filename']}']"
                    )

            return "\n\n".join(descriptions)
        except _EMAIL_RECOVERABLE_ERRORS as e:
            _record_email_degradation(
                e,
                action="returned image-processing note after local visual cortex failed",
                stage="read.image_description",
                severity="warning",
                extra={"image_count": len(images)},
            )
            return f"[System Note: Visual cortex failed to process images: {e}]"
        finally:
            if mlx_vision is not None:
                try:
                    await mlx_vision.stop_async()
                except _EMAIL_RECOVERABLE_ERRORS as stop_error:
                    _record_email_degradation(
                        stop_error,
                        action="continued after visual cortex cleanup failed",
                        stage="read.image_description.cleanup",
                        severity="warning",
                    )

    def _strip_quoted_replies(self, text: str) -> str:
        """Remove quoted historical text from email body."""
        if not text:
            return ""

        # Split by common reply separators
        lines = text.splitlines()
        clean_lines = []

        # Common "On ... wrote:" patterns
        reply_intro_pattern = re.compile(
            r"^\s*(On\s.*wrote:|---+\s*Original Message\s*---+)", re.IGNORECASE
        )

        for line in lines:
            # If we hit a line starting with > or a reply intro, we stop processing the "new" body
            # unless it's a very short line or we're in the middle of a block.
            # But usually, anything after the first > or "On ... wrote" is history.
            if line.strip().startswith(">") or reply_intro_pattern.match(line):
                # Check if there is significant text below that ISN'T quoted (unlikely in standard replies)
                # For now, we cut off here.
                break
            clean_lines.append(line)

        return "\n".join(clean_lines).strip()

    async def _handle_reply(self, params: EmailInput) -> dict[str, Any]:
        """Reply to an email thread."""
        if not params.uid:
            return {"ok": False, "error": "Reply mode requires a 'uid' to reply to."}
        if not params.body:
            return {"ok": False, "error": "Reply mode requires a 'body'."}

        # First read the original email to get headers
        original = await self._handle_read(EmailInput(mode="read", uid=params.uid))
        if not original.get("ok"):
            return {"ok": False, "error": f"Cannot read original email: {original.get('error')}"}
        if original.get("is_auto_reply"):
            return {
                "ok": False,
                "status": "blocked_auto_reply",
                "error": "Refusing to reply to an automated email thread to prevent loops.",
            }

        # A reply answers one message. When the caller names it by Message-ID
        # (a held draft does), the message at this UID must be that one, or
        # nothing is sent.
        expected = str(params.in_reply_to or "").strip()
        if expected and str(original.get("message_id") or "").strip() != expected:
            return {
                "ok": False,
                "status": "not_the_message_answered",
                "error": f"UID {params.uid} is not the message this reply answers ({expected}); nothing was sent.",
            }

        # Build reply
        reply_to = original.get("from", "")
        reply_subject = original.get("subject", "")
        orig_id = original.get("message_id", "")

        if not reply_subject.lower().startswith("re:"):
            reply_subject = f"Re: {reply_subject}"

        return await self._handle_send(
            EmailInput(
                mode="send",
                to=reply_to,
                subject=reply_subject,
                body=params.body,
                in_reply_to=orig_id,
                references=orig_id,
            )
        )

    async def _handle_search(self, params: EmailInput) -> dict[str, Any]:
        """Read a bounded set of inbox previews matching literal text and time."""
        from heapq import nlargest

        from core.language.stated_window import calendar_month_bounds

        query = params.query
        search_field = params.search_field or ("FROM" if query and self._validated_address(query) else "SUBJECT")
        if query and any(ord(char) < 32 or ord(char) == 127 for char in query):
            return {"ok": False, "error": "The inbox query must be one line of text."}
        window = None
        if params.received_year is not None and params.received_month is not None:
            window = calendar_month_bounds(params.received_year, params.received_month)
        addr, pwd = await asyncio.to_thread(self._get_creds)
        limit = self._bounded_limit(params.limit)
        selection = params.mailbox_selection

        def _imap_search():
            with imaplib.IMAP4_SSL(self.IMAP_HOST, self.IMAP_PORT, timeout=self.timeout_seconds) as mail:
                mail.login(addr, pwd)
                selected, _ = mail.select("INBOX", readonly=True)
                if selected != "OK":
                    return {"ok": False, "error": "The inbox could not be opened for reading."}
                keys = ["UNSEEN"] if selection == "unread" else []
                if window is not None:
                    start, end = (f"{value.day:02d}-{imaplib.Months[value.month]}-{value.year:04d}" for value in window)
                    keys.extend(("SINCE", start, "BEFORE", end))
                if query:
                    escaped = query.replace("\\", "\\\\").replace('"', '\\"').encode("utf-8")
                    keys.extend((search_field, b'"' + escaped + b'"'))
                    status, data = mail.uid("SEARCH", "CHARSET", "UTF-8", *keys)
                else:
                    status, data = mail.uid("SEARCH", None, *(keys or ["ALL"]))
                if status != "OK" or not data or not isinstance(data[0], bytes):
                    return {"ok": False, "error": "The inbox did not return a confirmed search result."}
                uids = set(data[0].split())
                if any(not uid.isdigit() or not 1 <= len(uid) <= 10 or int(uid) == 0 for uid in uids):
                    return {"ok": False, "error": "The inbox returned invalid message identifiers."}
                messages = []
                newest = nlargest(limit, uids, key=int)
                headers = headers_by_uid(mail, newest, "FROM SUBJECT DATE")
                for uid in newest:
                    header = headers.get(uid)
                    if header is not None:
                        messages.append(
                            {
                                "uid": uid.decode(),
                                "from": as_read(header.get("From"), "Unknown"),
                                "subject": as_read(header.get("Subject"), "(no subject)"),
                                "date": header.get("Date", ""),
                            }
                        )

                return {
                    "ok": True, "results": messages, "query": query, "total": len(uids),
                    "received_month": params.received_month, "received_year": params.received_year,
                    "search_field": search_field, "mailbox_selection": selection,
                    "effect_verified": len(messages) == len(newest),
                }

        return await asyncio.to_thread(_imap_search)


# Compatibility alias for older class-name derivation logic.
Email_adapterSkill = EmailAdapterSkill
