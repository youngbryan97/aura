"""tools/knowledge_substrate/ingest_wikipedia.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Stream a Wikipedia pages-articles dump (.xml.bz2) into the local corpus.

One command, bounded, resumable:

    .venv/bin/python tools/knowledge_substrate/ingest_wikipedia.py \
        --dump ~/.aura/knowledge/corpora/enwiki-latest-pages-articles-multistream.xml.bz2 \
        [--max-pages N] [--deadline-minutes M] [--resume]

- a multistream dump is thousands of bz2 streams of a hundred pages each, so
  it is read by several processes at once and written in the dump's own order
- any other dump goes bz2 → xml.etree.iterparse: the ~100GB decompressed
  stream is never materialized; memory stays flat
- namespace-0 articles only; redirects skipped
- wikitext cleaned with a deliberately simple, honest pass (templates,
  tables, refs, markup) — BM25 retrieval tolerates residual markup, and
  no cleaner short of a full parser is lossless; snippets may show
  occasional artifacts
- resumable: pages_processed persists in corpus meta; --resume fast-skips
  that many pages (parse-only) before inserting again
- bounded: --max-pages and --deadline-minutes both stop the run cleanly,
  flushing the current batch and recording progress
- --rebuild takes a newer dump. It builds a new library beside hers, carries
  over the pages she kept herself, indexes it, and then changes the two over.
  The old one is left beside it as <name>.before
- --rebuild --stay-beside stops before the change-over, so the new library can
  be checked while she goes on using hers. --finish then carries over what she
  has kept since, indexes that, and changes the two over
"""
from __future__ import annotations

import argparse
import bz2
import logging
import mmap
import multiprocessing
import re
import shutil
import sqlite3
import sys
import time
from collections import deque
from collections.abc import Iterator
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.knowledge.local_corpus import LocalCorpusStore, default_corpus_db_path

logger = logging.getLogger("Aura.Knowledge.WikipediaIngest")

_BATCH_SIZE = 4000
#: What a bz2 stream opens with: its header, and the mark of its first block. How many streams one process reads at a time.
_STREAM = b"BZh91AY&SY"
_STREAMS_AT_ONCE = 8
_MIN_BODY_CHARS = 200          # stubs below this add index noise, not knowledge
_MAX_BODY_CHARS = 60_000       # cap pathological pages; FTS rows stay bounded

_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)
_REF_RE = re.compile(r"<ref[^>/]*/>|<ref[^>]*>.*?</ref>", re.DOTALL | re.IGNORECASE)
_TAG_RE = re.compile(r"</?[a-zA-Z][^>]*>")
_FILE_LINK_RE = re.compile(r"\[\[(?:File|Image|Category):[^\]]*\]\]", re.IGNORECASE)
_PIPED_LINK_RE = re.compile(r"\[\[[^\]|]*\|([^\]]+)\]\]")
_PLAIN_LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
_EXT_LINK_RE = re.compile(r"\[https?://[^\s\]]+\s+([^\]]+)\]")
_BARE_EXT_LINK_RE = re.compile(r"\[https?://[^\]]+\]")
_HEADING_RE = re.compile(r"^=+\s*(.*?)\s*=+\s*$", re.MULTILINE)
_BOLD_ITALIC_RE = re.compile(r"'{2,}")
_MULTI_BLANK_RE = re.compile(r"\n{3,}")


def strip_templates(text: str) -> str:
    """Remove {{...}} template calls, handling nesting iteratively."""
    # Innermost-first passes; bounded iterations guard against pathology.
    pattern = re.compile(r"\{\{[^{}]*\}\}")
    for _ in range(12):
        text, n = pattern.subn("", text)
        if n == 0:
            break
    return text


def strip_tables(text: str) -> str:
    """Remove {| ... |} wiki tables (non-nested pass, iterated)."""
    pattern = re.compile(r"\{\|.*?\|\}", re.DOTALL)
    for _ in range(6):
        text, n = pattern.subn("", text)
        if n == 0:
            break
    return text


def clean_wikitext(raw: str) -> str:
    """Reduce wikitext to plain-ish prose for BM25 indexing."""
    text = _COMMENT_RE.sub("", raw)
    text = _REF_RE.sub("", text)
    text = strip_templates(text)
    text = strip_tables(text)
    text = _FILE_LINK_RE.sub("", text)
    text = _PIPED_LINK_RE.sub(r"\1", text)
    text = _PLAIN_LINK_RE.sub(r"\1", text)
    text = _EXT_LINK_RE.sub(r"\1", text)
    text = _BARE_EXT_LINK_RE.sub("", text)
    text = _HEADING_RE.sub(r"\1.", text)
    text = _TAG_RE.sub("", text)
    text = _BOLD_ITALIC_RE.sub("", text)
    text = _MULTI_BLANK_RE.sub("\n\n", text)
    return text.strip()


def iter_articles(dump_path: Path):
    """Yield (title, wikitext) for namespace-0, non-redirect pages."""
    stream = bz2.BZ2File(dump_path)
    context = ElementTree.iterparse(stream, events=("end",))
    for _event, elem in context:
        if not elem.tag.endswith("}page"):
            continue
        ns = elem.tag[: elem.tag.rindex("}") + 1]
        try:
            if (article := _article(elem, ns)) is not None:
                yield article
        finally:
            elem.clear()


def _article(page: ElementTree.Element, ns: str) -> tuple[str, str] | None:
    """The title and wikitext of a page, or None where it is no article: another namespace, or a redirect."""
    if (page.findtext(f"{ns}ns") or "").strip() != "0" or page.find(f"{ns}redirect") is not None:
        return None
    title = (page.findtext(f"{ns}title") or "").strip()
    text = page.findtext(f"{ns}revision/{ns}text") or ""
    return (title, text) if title and text else None


def _body(wikitext: str) -> str:
    """The prose of an article, or empty where there is too little of it to keep."""
    body = clean_wikitext(wikitext)
    return body[:_MAX_BODY_CHARS] if len(body) >= _MIN_BODY_CHARS else ""


def _streams(dump_path: Path) -> list[int]:
    """Where each bz2 stream of the dump begins: the header a stream opens with, and the mark of its first block straight after."""
    found: list[int] = []
    with dump_path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as whole:
        at = whole.find(_STREAM)
        while at >= 0:
            found.append(at)
            at = whole.find(_STREAM, at + len(_STREAM))
    return [*found, dump_path.stat().st_size]


def _read_streams(dump_path: Path, start: int, end: int) -> list[tuple[str, str]]:
    """(title, body) of each article in the streams of one stretch of the dump. Read in a process of its own."""
    with dump_path.open("rb") as handle:
        handle.seek(start)
        pages = bz2.decompress(handle.read(end - start))
    # The first stream opens <mediawiki> and the last closes it, and neither has a page.
    first, last = pages.find(b"<page>"), pages.rfind(b"</page>")
    if first < 0:
        return []
    root = ElementTree.fromstring(b"<pages>" + pages[first:last + len(b"</page>")] + b"</pages>")
    return [(article[0], _body(article[1])) for page in root.iter("page") if (article := _article(page, "")) is not None]


def _articles_in_order(dump_path: Path, workers: int) -> Iterator[tuple[str, str]]:
    """(title, body) of every article in the order of the dump, the body empty where it is too short to keep."""
    at = _streams(dump_path) if workers > 1 else []
    if len(at) <= 2:
        yield from ((title, _body(text)) for title, text in iter_articles(dump_path))
        return
    edges = [*at[:-1:_STREAMS_AT_ONCE], at[-1]]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        # A few stretches ahead of the writing and no more, so what is read and not yet written stays small.
        ahead: deque[Future[list[tuple[str, str]]]] = deque()
        for start, end in zip(edges, edges[1:], strict=False):
            ahead.append(pool.submit(_read_streams, dump_path, start, end))
            if len(ahead) >= 3 * workers:
                yield from ahead.popleft().result()
        while ahead:
            yield from ahead.popleft().result()


def ingest(
    dump_path: Path,
    *,
    db_path: Path | None = None,
    max_pages: int = 0,
    deadline_minutes: float = 0.0,
    resume: bool = False,
    source_label: str = "wikipedia",
    workers: int = 1,
) -> dict:
    """Run the bounded, resumable ingest. Returns a summary dict."""
    store = LocalCorpusStore(db_path or default_corpus_db_path())
    skip = 0
    if resume:
        skip = int(store.get_meta(f"{source_label}_pages_processed", "0") or 0)
        if skip:
            logger.info("Resuming: fast-skipping %d already-processed pages", skip)

    deadline = time.monotonic() + deadline_minutes * 60 if deadline_minutes > 0 else None
    processed = skip
    inserted_total = 0
    skipped_short = 0
    batch: list[tuple[str, str, str]] = []
    started = time.monotonic()
    stop_reason = "dump_exhausted"

    def flush() -> None:
        nonlocal inserted_total, batch
        if batch:
            inserted_total += store.add_documents(batch)
            batch = []
        store.set_meta(f"{source_label}_pages_processed", str(processed))
        store.set_meta("sources", source_label)

    try:
        for index, (title, body) in enumerate(_articles_in_order(dump_path, workers)):
            if index < skip:
                continue
            processed = index + 1
            if not body:
                skipped_short += 1
            else:
                batch.append((title, body, source_label))
                if len(batch) >= _BATCH_SIZE:
                    flush()
            if max_pages and (processed - skip) >= max_pages:
                stop_reason = "max_pages"
                break
            if deadline and time.monotonic() > deadline:
                stop_reason = "deadline"
                break
            if processed % 20_000 == 0:
                elapsed = time.monotonic() - started
                logger.info(
                    "ingest progress: %d pages, %d indexed, %.0fs elapsed",
                    processed, inserted_total, elapsed,
                )
    finally:
        flush()

    return {
        "pages_processed": processed,
        "documents_indexed": inserted_total,
        "skipped_short": skipped_short,
        "stop_reason": stop_reason,
        "elapsed_s": round(time.monotonic() - started, 1),
        "corpus": store.status(),
    }


#: What an ingest records about the dump itself. A new copy has its own.
_OF_THE_DUMP = ("schema_version", "sources", "snapshot")


def carry_what_she_kept(old_db: Path, new_db: Path, *, source_label: str = "wikipedia") -> int:
    """Copy into a new library every document of the old one that no dump gave it: the pages her searches kept, with when and where
    each was read. All of them or none. Returns how many. Those it has already are not carried twice, so it can be run again for
    what she kept while the new library lay beside hers."""
    store = LocalCorpusStore(new_db)
    if not old_db.exists():
        return 0
    store.set_meta("sources", source_label)
    conn = sqlite3.connect(f"file:{new_db}", uri=True, timeout=30.0)
    try:
        conn.execute("ATTACH DATABASE ? AS old", (f"file:{old_db}?mode=ro",))
        conn.execute("BEGIN IMMEDIATE")
        # A library made before publications were recorded has no table of them.
        publications = conn.execute("SELECT 1 FROM old.sqlite_master WHERE name = 'published_passages'").fetchone()
        became: dict[str, str] = {}
        kept = conn.execute("SELECT id, title, source, ingested_at FROM old.docs WHERE source != ? ORDER BY id", (source_label,)).fetchall()
        has = set(conn.execute("SELECT title, source, ingested_at FROM docs WHERE source != ?", (source_label,)))
        for was, title, source, when in kept:
            if (title, source, when) in has:
                continue
            now = conn.execute("INSERT INTO docs(title, source, ingested_at) VALUES(?,?,?)", (title, source, when)).lastrowid
            conn.execute("INSERT INTO docs_fts(rowid, title, body) SELECT ?, title, body FROM old.docs_fts WHERE rowid = ?", (now, was))
            if publications:
                conn.execute("INSERT INTO published_passages SELECT ?, fetched_at, observation FROM old.published_passages WHERE doc_id = ?", (now, was))
            became[str(was)] = str(now)
        # A record of what she kept names its document by number, and the numbers are new.
        for key, value in conn.execute("SELECT key, value FROM old.meta").fetchall():
            if key not in _OF_THE_DUMP and not key.endswith("_pages_processed"):
                how = "REPLACE" if value in became else "IGNORE"
                conn.execute(f"INSERT OR {how} INTO meta(key, value) VALUES(?,?)", (key, became.get(value, value)))
        conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES('kept_pages_carried', ?)", (str(len(kept)),))
        conn.commit()
        return len(became)
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def change_over(new_db: Path, new_index: Path, db: Path, index: Path) -> None:
    """Put a new library and its index where the old ones are, and leave the old ones beside them as <name>.before."""
    for one in (new_db, db):
        if one.exists():
            conn = sqlite3.connect(one, timeout=30.0)
            try:
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
            finally:
                conn.close()
            log = Path(f"{one}-wal")
            if log.exists() and log.stat().st_size:
                raise RuntimeError(f"{one} is being written to; nothing was changed over")
    if not new_index.is_dir():
        raise RuntimeError(f"{new_index} is not built; nothing was changed over")
    for old in (db, index):
        if (before := Path(f"{old}.before")).exists():
            raise RuntimeError(f"{before} is still there from the last time; nothing was changed over")
    for new, old in ((new_index, index), (new_db, db)):
        if old.exists():
            old.rename(f"{old}.before")
        new.rename(old)


def finish(new_db: Path, new_index: Path, db: Path, index: Path, *, stay_beside: bool = False) -> int:
    """Everything after the dump is read: her own pages, the index, and the change-over. Returns how many of her pages were carried."""
    from core.knowledge.passage_index import build

    if not new_db.exists():
        raise RuntimeError(f"{new_db} is not built; nothing was changed over")
    carried = carry_what_she_kept(db, new_db)
    logger.info("carried over %d pages she kept", carried)
    logger.info("indexed: %s", build(new_db, new_index, on_progress=lambda so_far: logger.info("indexing: %s", so_far)))
    if stay_beside:
        logger.info("built beside the live corpus, not changed over: %s and %s", new_db, new_index)
    else:
        change_over(new_db, new_index, db, index)
        logger.info("rebuild swapped into place: %s", db)
    return carried


def _taken_on(dump: Path) -> str:
    """The day a dump was taken, from the name Wikimedia gives it (enwiki-20261201-...), as an ISO date; empty where it has none."""
    found = re.search(r"-(\d{4})(\d{2})(\d{2})-", dump.name)
    return "-".join(found.groups()) if found else ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dump", type=Path, help="needed for everything but --finish")
    parser.add_argument("--db", type=Path, default=None)
    parser.add_argument("--max-pages", type=int, default=0)
    parser.add_argument("--deadline-minutes", type=float, default=0.0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=8, help="processes that read a multistream dump")
    parser.add_argument(
        "--rebuild", action="store_true",
        help=(
            "Refresh mode for a NEW dump: ingest into <db>.rebuild.tmp, carry "
            "over the pages she kept, index it, and change the two over only "
            "on full completion. Run it with Aura closed. A failed rebuild "
            "leaves the live corpus untouched."
        ),
    )
    parser.add_argument("--stay-beside", action="store_true",
                        help="with --rebuild: stop before the change-over, so the new copy can be checked first")
    parser.add_argument("--finish", action="store_true",
                        help="carry over what she kept since a --stay-beside, index it, and change the two over; run it with Aura closed")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
    )
    target_db = args.db or default_corpus_db_path()
    if args.rebuild or args.finish:
        from core.knowledge.passage_index import default_passage_index_path

        rebuild_db = Path(str(target_db) + ".rebuild.tmp")
        index = target_db.with_name("paragraphs.tantivy") if args.db else default_passage_index_path()
        rebuild_index = Path(str(index) + ".rebuild.tmp")
    if args.finish:
        finish(rebuild_db, rebuild_index, target_db, index)
        return 0
    if args.dump is None or not args.dump.exists():
        logger.error("dump not found: %s", args.dump)
        return 2
    if args.rebuild:
        if not args.resume:
            rebuild_db.unlink(missing_ok=True)
            shutil.rmtree(rebuild_index, ignore_errors=True)
        summary = ingest(
            args.dump,
            db_path=rebuild_db,
            max_pages=args.max_pages,
            deadline_minutes=args.deadline_minutes,
            resume=args.resume,
            workers=args.workers,
        )
        if summary["stop_reason"] != "dump_exhausted":
            logger.warning(
                "rebuild stopped early (%s) — live corpus untouched; rerun "
                "with --rebuild --resume to continue", summary["stop_reason"],
            )
            logger.info("ingest summary: %s", summary)
            return 3
        if taken := _taken_on(args.dump):
            LocalCorpusStore(rebuild_db).set_meta("snapshot", taken)
        finish(rebuild_db, rebuild_index, target_db, index, stay_beside=args.stay_beside)
        logger.info("ingest summary: %s", summary)
        return 0
    summary = ingest(
        args.dump,
        db_path=target_db,
        max_pages=args.max_pages,
        deadline_minutes=args.deadline_minutes,
        resume=args.resume,
        workers=args.workers,
    )
    logger.info("ingest summary: %s", summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
