"""Fetch a URL and return what came back.

LIVE GAP, 2026-08-20. Given an API endpoint and asked to work out how to call
it, she reached for ``web_search`` — the closest thing on offer — and answered
"let's make a request", because among seventy-five skills not one could make
one. Reading a document at a URL is the primitive under learning an unfamiliar
API, checking a company's own filings, and driving a service that has no
skill of its own; without it each of those degrades into searching for
somebody else's description of the thing.

Two rules keep this cheap and safe:

* **A read is a read.** GET and HEAD are ``read_only``. Every other method can
  change something on a server that is not ours, so they carry ``external_io``
  and reach the dispatch only when the turn is allowed that far.
* **Private address space is not the web.** A URL that resolves to loopback,
  a private range, or a cloud metadata endpoint is refused. The runtime's own
  API listens on loopback, and a fetch skill that can reach it is a way to
  drive Aura by asking her to read a link.
"""

from __future__ import annotations

import ipaddress
import json
import logging
import re
import socket
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Annotated, Any, ClassVar, Literal
from urllib.parse import urlencode, urlparse, urlsplit, urlunsplit

from pydantic import BaseModel, Field, ValidationError, model_validator

from core.engineering.units import QuantityInput
from core.runtime.argument_types import (
    ArgumentRole,
    ClauseContent,
    OperationBudget,
    OperationDeadline,
    OperationField,
    OperationInput,
    OperationObservation,
    OperationPayload,
    PrepositionalOperand,
    UnresolvedEndpoint,
    WebAddress,
)
from core.runtime.errors import record_degradation
from core.runtime.public_http_transport import request_public_http
from core.runtime.tool_result_contracts import literal_tool_output
from core.runtime.what_is_wanted import Wanted
from core.skills.base_skill import BaseSkill
from core.skills.what_every_skill_gives_back import THE_SHARED_RESULT

#: Methods that only ask a server a question.
READ_METHODS: tuple[str, ...] = ("GET", "HEAD")

#: Methods that ask it to change something.
WRITE_METHODS: tuple[str, ...] = ("POST", "PUT", "PATCH", "DELETE")

#: Enough of a response to read and reason about, not enough to fill memory.
MAX_BODY_BYTES = 512 * 1024
_HEADER_OUTPUT_LIMIT = 12_000
_HEADER_FIELD_NAME = re.compile(r"[!#$%&'*+.^_`|~0-9A-Za-z-]+")

#: Past this the caller wanted a download, which is a different skill.
MAX_TIMEOUT_SECONDS = 45.0

#: Cloud instance-metadata services, which hand out credentials to anything
#: inside the host that asks.
_METADATA_HOSTS = frozenset({"169.254.169.254", "metadata.google.internal", "metadata.goog"})


@dataclass(frozen=True, slots=True)
class HttpResponseEvidence:
    status: int
    content_type: str
    body: str
    limited: bool
    succeeded: bool
    headers: str | None = None
    headers_limited: bool = False

    def render(self, *, body_limit: int = 0, mutation_unverified: bool = False, show_headers: bool = False) -> str:
        """Report the measured response before any text supplied by the server."""
        lines = [f"HTTP {self.status}"]
        if show_headers and self.headers is not None:
            lines.extend(("", "```text", self.headers or "(No response headers)", "```"))
        elif show_headers:
            lines.append("The transport did not supply a header record.")
        elif self.content_type:
            lines.append(self.content_type)
        if self.succeeded and body_limit > 0 and self.body:
            displayed = self.body[:body_limit]
            lines.extend(("", literal_tool_output(displayed)))
            if len(displayed) < len(self.body):
                lines.extend(("", "The displayed response body is truncated."))
        if self.limited:
            lines.extend(("", "The response reached the reader’s output limit."))
        if mutation_unverified:
            lines.extend(("", "The server responded. Its resulting state is unverified."))
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class ObservedHttpText:
    """A complete, strictly decoded HTTP body bound to its original request."""

    requested_url: str
    response_url: str
    status: int
    content_sha256: str
    text: str


def observed_http_text(result: Mapping[str, Any], *, requested_url: str) -> ObservedHttpText | None:
    from hashlib import sha256

    from core.runtime.tool_result_contracts import tool_receipt_is_unconfirmed

    response = observed_http_response(result)
    response_url = result.get("url")
    if (response is None or not response.succeeded or response.status != 200
            or result.get("effect_verified") is not True or tool_receipt_is_unconfirmed(result)
            or result.get("requested_url") != requested_url or result.get("request_method") != "GET"
            or result.get("truncated") is not False or result.get("utf8_valid") is not True
            or not isinstance(response_url, str) or _parse_web_address(response_url)[1]
            or not isinstance(result.get("text"), str) or type(result.get("bytes")) is not int):
        return None
    try:
        content = response.body.encode("utf-8")
    except UnicodeEncodeError:
        return None
    if len(content) != result["bytes"]:
        return None
    return ObservedHttpText(requested_url, response_url, response.status, sha256(content).hexdigest(), response.body)


def observed_http_response(result: object) -> HttpResponseEvidence | None:
    """Project a transport observation independently of effect success."""
    from core.runtime.tool_result_contracts import tool_requires_reconciliation

    if not isinstance(result, Mapping) or result.get("response_received") is not True:
        return None
    status = result.get("status")
    if (type(status) is not int or not 100 <= status <= 599 or result.get("input_dispatched") is False
            or tool_requires_reconciliation(result)):
        return None
    media = result.get("content_type")
    body = result.get("text")
    limited = result.get("truncated") is True
    headers = result.get("headers")
    header_text, headers_limited = _render_headers(headers) if isinstance(headers, Mapping) else (None, False)
    return HttpResponseEvidence(
        status=status,
        content_type=" ".join(media.split())[:256] if isinstance(media, str) else "",
        body=body if isinstance(body, str) else "",
        limited=limited,
        succeeded=result.get("ok") is True and not limited,
        headers=header_text,
        headers_limited=headers_limited,
    )


def _render_headers(headers: Mapping[str, Any]) -> tuple[str, bool]:
    """Keep server-supplied header bytes inside a bounded plaintext block."""
    lines = []
    length = 0
    for name, value in headers.items():
        if not isinstance(name, str) or not _HEADER_FIELD_NAME.fullmatch(name) or not isinstance(value, str):
            continue
        name = name.replace("`", r"\u0060")
        escaped = json.dumps(value, ensure_ascii=True)[1:-1].replace("`", r"\u0060")
        line = f"{name}: {escaped}"
        length += len(line) + 1
        if length > _HEADER_OUTPUT_LIMIT:
            lines.append("(More response headers exceeded the output limit.)")
            return "\n".join(lines), True
        lines.append(line)
    return "\n".join(lines), False


class HttpRequestInput(OperationInput):
    wanted_by: ClassVar[str] = "method"
    wanted: ClassVar[dict[str, Wanted]] = {
        "GET": Wanted("Someone wants a GET request made to a web address.", ("url",), ("headers", "params", "timeout_seconds")),
        "HEAD": Wanted("Someone wants a HEAD request made to a web address.", ("url",), ("headers", "params", "timeout_seconds")),
        "POST": Wanted("Someone wants a POST request made to a web address.", ("url",), ("json_body", "headers", "params", "timeout_seconds")),
        "PUT": Wanted("Someone wants a PUT request made to a web address.", ("url",), ("json_body", "headers", "params", "timeout_seconds")),
        "PATCH": Wanted("Someone wants a PATCH request made to a web address.", ("url",), ("json_body", "headers", "params", "timeout_seconds")),
        "DELETE": Wanted("Someone wants a DELETE request made to a web address.", ("url",), ("headers", "params", "timeout_seconds")),
    }
    asked_for: ClassVar[dict[str, str]] = {
        "url": "Which web address is it sent to?",
        "timeout_seconds": "How many seconds may it take?",
        "json_body": "What data is sent with it?",
        "headers": "Which headers are sent with it?",
        "params": "Which parameters are added to the address?",
    }

    foreground_operation_binding: ClassVar[bool] = True
    direct_default_predicate: ClassVar[str] = "fetch"
    operation_carriers: ClassVar[frozenset[str]] = frozenset({"do", "make", "perform", "issue", "send", "use"})
    operation_protocol: ClassVar[str] = "HTTP"
    operation_endpoint_instrument: ClassVar[tuple[str, str]] = ("check", "with")
    operation_property_fields: ClassVar[frozenset[str]] = frozenset({"timeout_seconds"})

    @staticmethod
    def excludes_operation_effect(positive: str, denied: str) -> bool:
        """The bound request sends exactly the selected HTTP method."""
        return positive != denied

    url: Annotated[
        WebAddress, ClauseContent.DIRECT_OPERAND, PrepositionalOperand("on"), PrepositionalOperand("to"),
        PrepositionalOperand("against"), PrepositionalOperand("for"), PrepositionalOperand("at"),
        UnresolvedEndpoint("ping", "api"), UnresolvedEndpoint("ping", "endpoint"),
        OperationObservation("header", "HEAD", result_field="headers", source_predicate="return"),
        OperationObservation("header", "HEAD", result_field="headers", source_predicate="report"),
        OperationObservation("status code", "GET", result_field="status_code", source_predicate="return"),
        OperationObservation("status code", "GET", result_field="status_code", source_predicate="report"),
        OperationObservation("status code", "GET", relation="for", result_field="status_code", request_predicate="get"),
    ] = Field(
        ..., description="Absolute http:// or https:// URL to request."
    )
    method: Annotated[Literal["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"], ArgumentRole("request")] = Field(
        "GET", description="HTTP method. GET and HEAD only read; the rest change server state.",
        # What each method does, in the order they are listed.
        json_schema_extra={"enumDescriptions": [
            "Asks for what is at the address and changes nothing.",
            "Asks only for the headers of what is at the address.",
            "Sends something new to the address.",
            "Puts something at the address in place of what is there.",
            "Changes part of what is at the address.",
            "Removes what is at the address.",
        ]},
    )
    params: dict[str, Any] | None = Field(
        None, description="Query-string parameters, appended to the URL."
    )
    headers: dict[str, str] | None = Field(None, description="Request headers.")
    json_body: Annotated[
        dict[str, Any] | list[Any] | None, OperationPayload("JSON", "to", envelope="body"),
        OperationField("method", frozenset(WRITE_METHODS)),
    ] = Field(
        None, description="JSON request body, for methods that take one."
    )
    timeout_seconds: Annotated[
        float | None, QuantityInput("s"), ArgumentRole("timeout", designation="time limit"),
        PrepositionalOperand("with", anchor="url"), OperationDeadline("give", "up"), OperationDeadline("stop"),
        OperationDeadline("time", "out"), OperationBudget("give", anchor="url"), OperationBudget("allow", anchor="url"),
    ] = Field(
        None, gt=0, le=MAX_TIMEOUT_SECONDS, description=f"Seconds to wait, up to {MAX_TIMEOUT_SECONDS}."
    )

    @model_validator(mode="after")
    def _requirements_for_operation(self) -> HttpRequestInput:
        return self.validate_operation("method")


def _resolved_addresses(host: str) -> list[str]:
    """Every address the host resolves to, so none of them can be a surprise."""
    try:
        infos = socket.getaddrinfo(host, None)
    except (socket.gaierror, UnicodeError, OSError):
        return []
    return sorted({str(info[4][0]) for info in infos})


def _address_is_public(address: str) -> bool:
    try:
        parsed = ipaddress.ip_address(address)
    # not a failure: something that is not an IP address is not a public one, which is
    # the refusing direction here.
    except ValueError:
        return False
    return not (
        parsed.is_private
        or parsed.is_loopback
        or parsed.is_link_local
        or parsed.is_reserved
        or parsed.is_multicast
        or parsed.is_unspecified
    )


def _parse_web_address(url: str) -> tuple[str, str]:
    """Validate the literal without consulting the network."""
    text = str(url or "").strip()
    if not text:
        return "", "no URL given"
    try:
        parsed = urlparse(text)
    except ValueError as exc:
        return "", f"invalid web address: {exc}"
    if parsed.scheme not in {"http", "https"}:
        return "", f"only http and https are fetched, not {parsed.scheme or 'a bare path'}"
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return "", "the URL names no host"
    if host in _METADATA_HOSTS:
        return "", "that address hands out host credentials"
    try:
        ipaddress.ip_address(host)
    except ValueError:
        return text, ""
    if not _address_is_public(host):
        return "", f"{host} is inside this machine's own network"
    return text, ""


def check_url(url: str) -> tuple[str, str]:
    """Diagnose a URL and its current DNS answers without making a request."""
    text, problem = _parse_web_address(url)
    if problem:
        return "", problem
    host = urlparse(text).hostname or ""
    addresses = _resolved_addresses(host)
    if not addresses:
        return "", f"{host} does not resolve"
    private = [address for address in addresses if not _address_is_public(address)]
    if private:
        return "", f"{host} resolves inside this machine's own network ({private[0]})"
    return text, ""


class HttpRequestResult(BaseModel):
    """The status of a request and its headers, when the transport observed them."""

    ok: bool
    headers: dict[str, str] | None = None
    status_code: Annotated[int, Field(ge=100, le=599)] | None = None

    @model_validator(mode="after")
    def validate_header_names(self) -> HttpRequestResult:
        if self.headers is not None and any(not _HEADER_FIELD_NAME.fullmatch(name) for name in self.headers):
            raise ValueError("invalid response header field name")
        return self


class HttpRequestSkill(BaseSkill):
    result_schema = {
        **THE_SHARED_RESULT,
        "properties": {
            **THE_SHARED_RESULT["properties"],
            "headers": HttpRequestResult.model_json_schema()["properties"]["headers"],
        },
    }
    result_model = HttpRequestResult

    name = "http_request"
    description = (
        "Fetch a URL over http or https and return the status, headers and body. "
        "Use this to read an API endpoint, a documentation page, a JSON feed or any "
        "web document directly, rather than searching for a description of it."
    )

    #: GET and HEAD ask a question; the rest change something on a server that
    #: is not ours, and the dispatch refuses them unless the turn reaches that
    #: far.
    ACTION_EFFECT_SCOPES = {
        "get": "read_only",
        "head": "read_only",
        "post": "external_io",
        "put": "external_io",
        "patch": "external_io",
        "delete": "external_io",
    }
    #: The skill's own scope is its worst action, as elsewhere; the per-action
    #: table above is what lets a GET be offered to a turn that may only read.
    effect_scope = "external_io"
    input_model = HttpRequestInput
    timeout_seconds = 50.0
    metabolic_cost = 1
    retry_safe = False

    async def execute(
        self, params: HttpRequestInput | dict[str, Any], context: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        if isinstance(params, dict):
            try:
                params = HttpRequestInput(**params)
            except ValidationError as exc:
                return {"ok": False, "error": "; ".join(error["msg"] for error in exc.errors(include_input=False))}
            except (TypeError, ValueError) as exc:
                record_degradation("http_request", exc, severity="debug")
                return {"ok": False, "error": f"Invalid input: {exc}"}

        # The public transport resolves and pins every hop in its IO worker.
        url, refusal = _parse_web_address(params.url)
        if refusal:
            return {"ok": False, "error": refusal, "url": str(params.url or "")}

        method = str(params.method or "GET").upper()
        timeout = min(float(params.timeout_seconds or 20.0), MAX_TIMEOUT_SECONDS)

        headers = {"User-Agent": "Aura/1.0 (+local research agent)"}
        headers.update({str(k): str(v) for k, v in (params.headers or {}).items()})

        if params.params:
            parsed = urlsplit(url)
            query = urlencode(params.params, doseq=True)
            url = urlunsplit(
                (
                    parsed.scheme,
                    parsed.netloc,
                    parsed.path,
                    "&".join(part for part in (parsed.query, query) if part),
                    parsed.fragment,
                )
            )

        body_payload: bytes | None = None
        if method in WRITE_METHODS and params.json_body is not None:
            body_payload = json.dumps(
                params.json_body,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            headers.setdefault("Content-Type", "application/json")

        try:
            response = await request_public_http(
                method,
                url,
                headers=headers,
                data=body_payload,
                timeout_s=timeout,
                source=f"skill.http_request.{method.casefold()}",
                max_response_bytes=MAX_BODY_BYTES,
            )
            body = bytes(response.get("content", b""))
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation(
                "http_request", exc, severity="info", action="the request did not complete"
            )
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "url": url}

        response_headers = {
            str(key).casefold(): str(value)
            for key, value in dict(response.get("headers") or {}).items()
        }
        content_type = response_headers.get("content-type", "").casefold()
        try:
            text = body.decode("utf-8")
            utf8_valid = True
        except UnicodeDecodeError:
            text = body.decode("utf-8", errors="replace")
            utf8_valid = False
        status_code = response.get("status_code")
        status = status_code if type(status_code) is int and 100 <= status_code <= 599 else 0
        final_url = str(response.get("url") or url)
        bounded = response.get("response_body_limit_exceeded") is True
        result: dict[str, Any] = {
            "ok": bool(response.get("ok")) and 100 <= status < 400 and not bounded,
            "url": final_url,
            "requested_url": params.url,
            "request_method": method,
            "status": status,
            "response_received": status != 0,
            "content_type": content_type,
            "bytes": len(body),
            "truncated": bounded,
            "utf8_valid": utf8_valid,
            "text": text,
        }
        if method == "HEAD":
            result["headers"] = response_headers
        if result["ok"] and self.ACTION_EFFECT_SCOPES.get(method.casefold()) == "read_only":
            # The bounded transport response witnesses the read. A response
            # to a mutation does not witness the new state of the resource.
            result.update(effect_verified=True, evidence=f"HTTP {status} observed")
        if "json" in content_type or text.lstrip()[:1] in {"{", "["}:
            try:
                result["json"] = json.loads(text)
            # not a failure: a body that looked like JSON and is not still
            # reaches the caller as text, which is the field it reads.
            except (json.JSONDecodeError, ValueError):
                pass
        if not result["ok"]:
            result["error"] = str(response.get("error") or f"HTTP {status}")
            # What was actually requested. Without it a 400 is unattributable:
            # live 2026-08-20 the model narrated "something about the longitude
            # parameter" to the person because that was the only guess
            # available to it, and the log said only "HTTP 400".
            logging.getLogger("Skills.http_request").warning(
                "http_request %s %s -> %d; body begins %r",
                method,
                final_url[:300],
                status,
                text[:200],
            )
        return result
