"""Her sign-ins: each is kept in this Mac's Keychain for one site, and is given to that site and to nothing else.

Bryan, 30 November 2026, of signing in: she should do it herself. Her system does it (core/skills/signing_in_on_a_page.py).
Her model is never given a password, and cannot type into a field that holds one. None is in her chat, her log, her
record or her source. A sign-in is kept by whoever it belongs to, in a terminal, with ``tools/keep_a_sign_in.py``.

- A site is its origin: how it is reached, its host and its port. Another host is another site, whether it only looks
  like it, is above it or is below it. A site is reached by https. Only this Mac itself can be reached by http.
- A sign-in is read from the Keychain and from nowhere else. An environment variable or a file can be set by whatever
  can write one, and either could stand in for it.
- What holds a password says nothing of it when it is printed, logged or put into an error.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from urllib.parse import urlsplit

__all__ = ["ASignIn", "keep_a_sign_in", "site_of", "the_sign_in_for"]

#: What an item of the Keychain that holds a sign-in is named by, before the site it is for.
KEPT_AS = "AURA_SIGN_IN "
#: This Mac, reached from itself.
_HERE = frozenset({"localhost", "127.0.0.1", "::1"})
_PORTS = {"https": 443, "http": 80}


@dataclass(frozen=True)
class ASignIn:
    """A way into one site. Its password is in no printing of it."""

    site: str
    name: str = field(repr=False)
    password: str = field(repr=False)

    def __str__(self) -> str:
        return f"a sign-in for {self.site}"


def site_of(address: str) -> str | None:
    """The site an address is at, as one form of its origin; None where it is at none she may sign in to."""
    try:
        at = urlsplit(str(address).strip())
        scheme, host, port = at.scheme.casefold(), at.hostname, at.port
        # A host can be written in letters that look like another's. Its one form is what a connection is made to.
        host = host.encode("idna").decode("ascii").casefold() if host and ":" not in host else (host or "").casefold()
    # not a failure: an address that cannot be read is at no site.
    except (ValueError, UnicodeError):
        return None
    # A browser holds a host with a dot after it to be another site.
    if not host or host.endswith(".") or at.username is not None or at.password is not None or scheme not in _PORTS:
        return None
    if scheme != "https" and host not in _HERE:
        return None
    shown = f"[{host}]" if ":" in host else host
    return f"{scheme}://{shown}" if port in (None, _PORTS[scheme]) else f"{scheme}://{shown}:{port}"


def keep_a_sign_in(address: str, name: str, password: str) -> str:
    """Keep a sign-in for the site ``address`` is at, in the Keychain, in place of one kept for it before; the site.
    Raises where the address is at none, where either is missing, and where the Keychain does not keep it."""
    from core.security.zenith_secrets import _KEYCHAIN_SERVICE, require_keychain_backend

    site = site_of(address)
    if site is None:
        raise ValueError("it has to be the address of a site, reached by https")
    if not name.strip() or not password:
        raise ValueError("a sign-in has a name and a password")
    kept = json.dumps({"name": name.strip(), "password": password})
    if not require_keychain_backend().set_password(_KEYCHAIN_SERVICE, KEPT_AS + site, kept):
        raise RuntimeError("the Keychain did not keep it")
    return site


def the_sign_in_for(address: str) -> ASignIn | None:
    """The sign-in kept for exactly the site ``address`` is at; None where there is none, or the Keychain cannot be read.
    What is kept is not said where it cannot be read, so nothing of it is in an error."""
    from core.security.zenith_secrets import (
        _KEYCHAIN_RECOVERABLE_ERRORS,
        _KEYCHAIN_SERVICE,
        require_keychain_backend,
    )

    site = site_of(address)
    if site is None:
        return None
    try:
        kept = json.loads(require_keychain_backend().get_password(_KEYCHAIN_SERVICE, KEPT_AS + site) or "{}")
        name, password = kept.get("name"), kept.get("password")
    # not a failure: with no Keychain, or nothing it can give, there is no sign-in.
    except (*_KEYCHAIN_RECOVERABLE_ERRORS, AttributeError):
        return None
    return ASignIn(site, name, password) if isinstance(name, str) and isinstance(password, str) and name and password else None
