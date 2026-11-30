#!/usr/bin/env python3
"""Keep a sign-in for Aura, for one site, in this Mac's Keychain (core/security/signing_in.py).

    .venv/bin/python tools/keep_a_sign_in.py https://www.example.org

It asks for the name and the password. The password is not shown as it is typed, and is not in the command, so it is not
in the shell's history. Run it again to replace what is kept. Keychain Access shows it under "AuraAutonomyEngine", where
it can be removed.
"""
from __future__ import annotations

import getpass
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str]) -> int:
    from core.security.signing_in import keep_a_sign_in, site_of

    site = site_of(argv[1]) if len(argv) == 2 else None
    if site is None:
        print("Give the address of one site, reached by https, such as https://www.example.org", file=sys.stderr)
        return 2
    print(f"This is for {site} and no other site.")
    try:
        keep_a_sign_in(site, input("Name or email: "), getpass.getpass("Password: "))
    except (KeyboardInterrupt, EOFError):
        print("\nNothing was kept.", file=sys.stderr)
        return 130
    except (RuntimeError, ValueError) as why:
        # These say what went wrong, and never what was typed.
        print(f"Nothing was kept: {why}", file=sys.stderr)
        return 1
    print(f"Kept for {site}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
