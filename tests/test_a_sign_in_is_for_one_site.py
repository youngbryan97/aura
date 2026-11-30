"""A sign-in is kept for one site, read from the Keychain alone, and shown nowhere (core/security/signing_in.py). Every name
and password here is made up, and the Keychain is a stand-in."""
import logging
import subprocess
import sys
from pathlib import Path

import pytest

from core.security import zenith_secrets
from core.security.signing_in import KEPT_AS, ASignIn, keep_a_sign_in, site_of, the_sign_in_for

SECRET = "heron-lantern-7731"


class _Keychain:
    def __init__(self):
        self.kept, self.keeps = {}, True

    def get_password(self, service, account):
        return self.kept.get((service, account))

    def set_password(self, service, account, password):
        if self.keeps:
            self.kept[(service, account)] = password
        return self.keeps


@pytest.fixture
def keychain(monkeypatch):
    stand_in = _Keychain()
    monkeypatch.setattr(zenith_secrets, "_KEYCHAIN_BACKEND", stand_in)
    return stand_in


@pytest.mark.parametrize(("address", "site"), [
    ("https://www.example.org/login?next=/", "https://www.example.org"),
    ("HTTPS://WWW.Example.org:443/", "https://www.example.org"),
    ("https://www.example.org:8443", "https://www.example.org:8443"),
    ("http://localhost:9000/x", "http://localhost:9000"), ("http://127.0.0.1", "http://127.0.0.1"), ("http://[::1]:80/", "http://[::1]"),
])
def test_a_site_is_its_origin(address, site):
    assert site_of(address) == site == site_of(site)


@pytest.mark.parametrize("address", [
    "http://www.example.org", "http://localhost.example.org", "http://127.0.0.1.example.org", "https://sam:pw@example.org",
    "https://example.org@evil.example", "https://example.org.", "javascript:alert(1)", "file:///etc/hosts", "data:text/html,x",
    "https://", "https://example.org:99999", "example.org", "", "//example.org",
])
def test_what_is_at_no_site_she_may_sign_in_to_is_at_none(address, keychain):
    assert site_of(address) is None and the_sign_in_for(address) is None
    with pytest.raises(ValueError, match="reached by https"):
        keep_a_sign_in(address, "heron", SECRET)
    assert not keychain.kept


def test_it_is_given_to_the_site_it_is_kept_for(keychain):
    assert keep_a_sign_in("https://www.example.org/login", " heron ", SECRET) == "https://www.example.org"
    found = the_sign_in_for("https://www.example.org/anything?at=all#here")
    assert found == ASignIn("https://www.example.org", "heron", SECRET)
    keep_a_sign_in("https://www.example.org", "heron", "another-one")
    assert the_sign_in_for("https://www.example.org").password == "another-one" and len(keychain.kept) == 1


@pytest.mark.parametrize("address", [
    "https://example.org", "https://login.www.example.org", "https://www.example.org.evil.example", "https://www.example.org:8443",
    "http://www.example.org", "https://www.exаmple.org", "https://wwwexample.org", "https://www.example.org.",
])
def test_it_is_given_to_no_other_site(address, keychain):
    keep_a_sign_in("https://www.example.org", "heron", SECRET)
    assert the_sign_in_for(address) is None


def test_it_is_read_from_the_keychain_and_from_nowhere_else(keychain, monkeypatch):
    site = "https://www.example.org"
    for name in (KEPT_AS + site, site):
        monkeypatch.setitem(zenith_secrets.os.environ, name, '{"name": "heron", "password": "planted"}')
    assert the_sign_in_for(site) is None
    keychain.kept[(zenith_secrets._KEYCHAIN_SERVICE, KEPT_AS + site)] = '{"name": "heron", "password": "kept"}'
    assert the_sign_in_for(site).password == "kept"


@pytest.mark.parametrize("held", ["not json " + SECRET, "[]", "null", '{"name": "heron"}', '{"name": "", "password": "x"}',
                                  '{"name": "heron", "password": ""}', '{"name": 1, "password": 2}', ""])
def test_what_is_kept_wrongly_is_no_sign_in_and_is_not_said(held, keychain, caplog):
    caplog.set_level(logging.DEBUG)
    keychain.kept[(zenith_secrets._KEYCHAIN_SERVICE, KEPT_AS + "https://example.org")] = held
    assert the_sign_in_for("https://example.org") is None
    assert SECRET not in caplog.text


def test_with_no_keychain_there_is_none_and_nothing_is_kept_anywhere_else(monkeypatch):
    def unavailable():
        raise zenith_secrets.KeychainUnavailableError("there is no Keychain here")

    monkeypatch.setattr(zenith_secrets, "require_keychain_backend", unavailable)
    before = dict(zenith_secrets.os.environ)
    assert the_sign_in_for("https://example.org") is None
    with pytest.raises(zenith_secrets.KeychainUnavailableError):
        keep_a_sign_in("https://example.org", "heron", SECRET)
    assert dict(zenith_secrets.os.environ) == before


def test_one_the_keychain_does_not_keep_is_said_not_to_be_kept(keychain):
    keychain.keeps = False
    with pytest.raises(RuntimeError, match="did not keep it") as failed:
        keep_a_sign_in("https://example.org", "heron", SECRET)
    assert SECRET not in str(failed.value)
    for name, password in (("", SECRET), ("  ", SECRET), ("heron", "")):
        with pytest.raises(ValueError, match="a name and a password") as missing:
            keep_a_sign_in("https://example.org", name, password)
        assert SECRET not in str(missing.value)


def test_no_printing_of_it_holds_it(keychain, caplog):
    caplog.set_level(logging.DEBUG)
    keep_a_sign_in("https://example.org", "heron", SECRET)
    found = the_sign_in_for("https://example.org")
    logging.getLogger("test").info("%s %r %s", found, found, [found])
    for shown in (str(found), repr(found), f"{found}", str([found]), str({"it": found}), caplog.text):
        assert SECRET not in shown and "heron" not in shown.replace(SECRET, "")


def test_the_tool_takes_no_password_in_its_command():
    tool = Path(__file__).resolve().parents[1] / "tools" / "keep_a_sign_in.py"
    for given in ([], ["http://example.org"], ["https://example.org", "heron", SECRET]):
        ran = subprocess.run([sys.executable, str(tool), *given], capture_output=True, text=True, timeout=60, stdin=subprocess.DEVNULL)
        assert ran.returncode == 2 and SECRET not in ran.stdout + ran.stderr
