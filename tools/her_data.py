#!/usr/bin/env python3
"""Her data exported, or removed, for real: by the stores her backup takes (tools/state_backup.py).

Until 1 December 2026 `make data-export`, `memory-export`, `data-purge`, `memory-purge` and `identity-reset` slept and
printed that they were done. Nothing was exported, removed or reset (found in an outside review).

- export: a verified archive of every store her backup takes, written to ~/.aura/exports. Every SQLite store is
  copied through SQLite's backup API, so a store she is writing to is copied whole, and the archive is checked as her
  backups are: every file hashed against the manifest, every store read.
- purge: refused while she runs. Otherwise a backup is made first, kept apart from the backup ring so nothing prunes
  it, and verified. Then every file that archive holds is removed from where it came from, with the WAL and SHM files
  of each store, and nothing else. What her backup leaves out (a file over its size bound, its excluded folders, links)
  is left where it is, and named. `make restore BACKUP=<archive>` puts back what was removed. It asks for its phrase
  typed out.
- purge-logs: refused while she runs; her logs archived, then removed, as purge does.

What it cannot do: tell her memories from her other stores, or the stores that hold who she has become from the rest.
Nothing in her code names which store is which. `memory-purge` and `identity-reset` refuse rather than remove more than
they say they will.

Exit codes: 0 done, 1 refused or failed.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import tarfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools import state_backup  # noqa: E402

EXPORTS = Path.home() / ".aura" / "exports"
BEFORE_PURGE = Path.home() / ".aura" / "backups" / "before-purge"
#: What must be typed to remove her data, and her logs.
PURGE_PHRASE = "remove all her data"
LOG_PHRASE = "remove her logs"
#: No ring is pruned here: an export or the backup a purge rests on is kept until somebody removes it.
NEVER_PRUNED = sys.maxsize


def she_is_running() -> bool:
    """Her app serving on its port, or her process alive under any port."""
    if state_backup._port_serving():
        return True
    try:
        found = subprocess.run(["pgrep", "-f", "aura_main.py"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return True            # not known to be stopped is not stopped
    return bool(found.stdout.strip())


def export(out_dir: Path = EXPORTS, *, root: Path = REPO_ROOT, live_data: Path | None = None) -> Path | None:
    """A verified archive of her data in ``out_dir``; None where it could not be verified."""
    archive = state_backup.create_backup(root, out_dir, keep=NEVER_PRUNED, live_data=live_data)
    if state_backup.verify_backup(out_dir, archive) != 0:
        print(f"the export {archive} did not verify; it is not an export")
        return None
    print(f"her data, exported and verified: {archive}")
    return archive


def _where_it_came_from(name: str, root: Path, live_data: Path | None) -> Path | None:
    arc = state_backup.LIVE_DATA_ARCNAME
    if name == arc or name.startswith(arc + "/"):
        return None if live_data is None else live_data / Path(name).relative_to(arc)
    return root / name


def files_held(archive: Path, root: Path, live_data: Path | None) -> list[Path]:
    """Every file ``archive`` holds, at the place it was copied from."""
    with tarfile.open(archive, "r:gz") as tar:
        names = [m.name for m in tar.getmembers() if m.isfile()]
    return [p for p in (_where_it_came_from(n, root, live_data) for n in names) if p is not None]


def purge(confirm: str, *, root: Path = REPO_ROOT, live_data: Path | None = None,
          backups: Path = BEFORE_PURGE, running=she_is_running) -> int:
    """Remove every file of hers that a verified backup holds, the backup made first; see the module's account."""
    if confirm != PURGE_PHRASE:
        print(f'refused: type the phrase to remove all her data: CONFIRM="{PURGE_PHRASE}"')
        return 1
    if running():
        print("refused: she is running. Close her app first; her stores are open while she runs.")
        return 1
    archive = state_backup.create_backup(root, backups, keep=NEVER_PRUNED, live_data=live_data)
    if state_backup.verify_backup(backups, archive) != 0:
        print(f"refused: the backup {archive} did not verify, and nothing was removed")
        return 1
    held = files_held(archive, root, live_data)
    removed: list[Path] = []
    for path in held:
        for one in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            if one.is_file() and not one.is_symlink():
                one.unlink()
                removed.append(one)
    left = [p for p in removed if p.exists()]
    if left:
        print(f"{len(left)} files could not be removed, among them {left[0]}; the backup is {archive}")
        return 1
    print(f"removed {len(removed)} files of hers, every one of them in {archive}")
    print(f"to put them back: make restore BACKUP={archive}")
    entry = state_backup._manifest_entry_for(backups, archive) or {}
    for skipped in entry.get("skipped_over_bound") or []:
        print(f"left where it is, over the backup's size bound: {skipped['path']}")
    print(f"left where they are, as her backup leaves them out: {', '.join(state_backup.EXCLUDE_RELATIVE)}")
    return 0


def log_dir() -> Path:
    from core.observability.logging_config import _resolve_log_dir

    return Path(_resolve_log_dir(None))


def purge_logs(confirm: str, *, logs: Path | None = None, backups: Path = BEFORE_PURGE, running=she_is_running) -> int:
    """Her logs archived, then removed."""
    if confirm != LOG_PHRASE:
        print(f'refused: type the phrase to remove her logs: CONFIRM="{LOG_PHRASE}"')
        return 1
    if running():
        print("refused: she is running and writing to them. Close her app first.")
        return 1
    logs = logs or log_dir()
    files = [p for p in sorted(logs.rglob("*")) if p.is_file() and not p.is_symlink()] if logs.is_dir() else []
    if not files:
        print(f"no logs in {logs}")
        return 0
    backups.mkdir(parents=True, exist_ok=True)
    archive = backups / f"aura_logs_{time.strftime('%Y%m%d_%H%M%S')}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for path in files:
            tar.add(path, arcname=str(path.relative_to(logs)))
    with tarfile.open(archive, "r:gz") as tar:
        kept = {m.name for m in tar.getmembers() if m.isfile()}
    missing = [p for p in files if str(p.relative_to(logs)) not in kept]
    if missing:
        print(f"refused: {len(missing)} logs did not reach {archive}, and nothing was removed")
        return 1
    for path in files:
        path.unlink()
    print(f"removed {len(files)} log files from {logs}, every one of them in {archive}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("export", help="a verified archive of her data in ~/.aura/exports")
    for name, phrase in (("purge", PURGE_PHRASE), ("purge-logs", LOG_PHRASE)):
        one = sub.add_parser(name)
        one.add_argument("--confirm", default="", help=f'the phrase "{phrase}", typed out')
    args = parser.parse_args(argv)
    if args.cmd == "export":
        return 0 if export(live_data=state_backup.live_data_dir()) is not None else 1
    if args.cmd == "purge":
        return purge(args.confirm, live_data=state_backup.live_data_dir())
    return purge_logs(args.confirm)


if __name__ == "__main__":
    raise SystemExit(main())
