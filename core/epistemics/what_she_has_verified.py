"""What she has verified, kept: facts she checked online, held as verified only when reputable sources agree (L10).

A claim she checks online (core/epistemics/epistemic_reach.py) used to correct one reply and be forgotten. Here each
check is kept as an attestation (the source, its tier, what it said, when it was read), and a claim's standing is
read from all of its attestations together:

- **verified** when at least two independent sources support it, at least one of them a reference, official or
  primary source, and no source of the same standing or higher contradicts it; or when a program computes it;
- **disputed** when independently published material of that standing disagrees;
- **single source** while only one counted source supports it, which is not verified;
- **refuted** when two independent sources contradict it and no counted source supports it.

Sources rank by what they are: reference, official and primary above news, and news above blogs, forums and social
media, which are kept but never counted toward the two. Two sources are independent when different publishers
hold different material. Only checkable factual claims are kept. A dated fact (one that names the present,
such as a current price) is assessed from readings of the requested day.

Offline first: the store is a file read without the network, and with the network blocked everything here still
answers; only a new check needs a source.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import re
import time
import tokenize
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Literal
from unicodedata import normalize
from urllib.parse import urlparse

from core.reasoning.mechanisms import arithmetic_equality_terms, arithmetic_equality_values
from core.runtime.lockdep import checked_lock
from core.utils.readable_text import source_text_digest as source_text_digest

logger = logging.getLogger("Aura.Epistemics.Verified")

SUPPORTED, CONTRADICTED, INCONCLUSIVE = "SUPPORTED", "CONTRADICTED", "INCONCLUSIVE"
VERIFIED, DISPUTED, SINGLE_SOURCE, REFUTED, UNSETTLED = "verified", "disputed", "single_source", "refuted", "unsettled"
_PUBLICATION_BASIS_VERSION = 1

#: What a source is, by its publisher. Reference, official and primary sources stand above news; news above the rest.
_REFERENCE = ("wikipedia.org", "britannica.com", "merriam-webster.com", "oxfordreference.com", "dictionary.com",
              "encyclopedia.com", "worldatlas.com", "nationalgeographic.com", "si.edu")
_PRIMARY = ("doi.org", "nature.com", "science.org", "sciencedirect.com", "springer.com", "link.springer.com", "arxiv.org",
            "jstor.org", "plos.org", "cell.com", "nejm.org", "thelancet.com", "ieee.org", "acm.org", "pnas.org",
            "bmj.com", "wiley.com")
_NEWS = ("reuters.com", "apnews.com", "bbc.co.uk", "bbc.com", "nytimes.com", "theguardian.com", "washingtonpost.com",
         "wsj.com", "ft.com", "npr.org", "aljazeera.com", "cnn.com", "bloomberg.com", "economist.com", "pbs.org")
_SOCIAL = ("reddit.com", "quora.com", "medium.com", "substack.com", "x.com", "twitter.com", "facebook.com",
           "instagram.com", "tiktok.com", "youtube.com", "stackexchange.com", "stackoverflow.com", "blogspot.com",
           "wordpress.com", "tumblr.com", "pinterest.com", "fandom.com", "linkedin.com")
_STANDING = {"computed": 4, "reference": 3, "official": 3, "primary": 3, "news": 2, "statement": 1, "preprint": 1,
             "blog_forum_social": 1, "unranked": 1}
#: Tiers whose sources count toward the two; the rest are kept, and counted for nothing.
_COUNTED = {"computed", "reference", "official", "primary", "news"}
#: A page on a university's host that is one person's: a home directory, a people or student page.
_ONE_PERSONS = re.compile(r"^/(?:~|%7e)|^/(?:users?|people|students?|personal|home)/[^/]+", re.I)
#: The offices people are elected to, whose pages are what they say: kept as statements, not as fact.
_ELECTED = ("house.gov", "senate.gov", "whitehouse.gov")
#: The second level of a country's domain that a government holds (gov.uk, gouv.fr, gob.mx, go.jp, gc.ca, admin.ch).
_A_GOVERNMENT = {"gov", "gouv", "gob", "go", "govt", "gc", "admin", "bund", "mil", "gv"}
#: The second level of a country's domain that is not a publisher (bbc.co.uk is the BBC, not "co.uk").
_SECOND_LEVELS = {"co", "ac", "gov", "gouv", "org", "com", "net", "edu", "gob", "go", "or", "ne", "govt", "nic", "mil", "gc"}


def _host(url: str) -> str:
    return (urlparse(str(url or "")).hostname or "").lower().removeprefix("www.")


#: Domains one publisher holds under different names: Wikipedia cannot vouch for itself through Wikidata.
_ONE_PUBLISHER = {"wikipedia.org": "wikimedia", "wikidata.org": "wikimedia", "wikimedia.org": "wikimedia",
                  "wiktionary.org": "wikimedia", "wikisource.org": "wikimedia", "wikiquote.org": "wikimedia",
                  "dbpedia.org": "wikimedia", "bbc.co.uk": "bbc", "bbc.com": "bbc"}


def publisher(url: str) -> str:
    """Who holds a source: its registrable domain (en.wikipedia.org and de.wikipedia.org are one publisher), and one
    name for the domains one publisher holds (Wikipedia and Wikidata; DBpedia, read from Wikipedia, with them)."""
    labels = _host(url).split(".")
    if len(labels) >= 3 and labels[-2] in _SECOND_LEVELS and len(labels[-1]) == 2:
        domain = ".".join(labels[-3:])
    else:
        domain = ".".join(labels[-2:])
    return _ONE_PUBLISHER.get(domain, domain)


def counts(tier: str) -> bool:
    """Whether a source of this tier counts toward the two that verify a claim."""
    return tier in _COUNTED


def best_to_read_first(urls: Sequence[str]) -> list[str]:
    """Pages a search found, in the order to read them for something two independent sources have to say: one page of
    each publisher that counts, the best standing first; then each one's other pages; then what does not count. Within
    that, the search's own order."""
    seen: Counter[str] = Counter()
    ranked = []
    for place, url in enumerate(urls):
        owner, tier = publisher(url), tier_of(url)
        ranked.append((not counts(tier), seen[owner], -_STANDING.get(tier, 0), place, url))
        seen[owner] += 1
    return [url for *_rank, url in sorted(ranked)]


PassageScope = Literal["read_day", "timeless"]


@dataclass(frozen=True, slots=True)
class SourceReading:
    """Material received from a source and the excerpt examined for a claim."""

    excerpt: str
    url: str
    material_digest: str
    canonical_url: str = ""
    read_at: str = ""
    related_urls: tuple[str, ...] = ()
    scope: PassageScope = "read_day"
    material: str = field(default="", repr=False, compare=False)

    @classmethod
    def from_material(cls, material: str, url: str, *, excerpt: str | None = None,
                      canonical_url: str = "", read_at: str = "",
                      related_urls: tuple[str, ...] = (), scope: PassageScope = "read_day") -> SourceReading:
        return cls(material if excerpt is None else excerpt, url, source_text_digest(material),
                   canonical_url, read_at, related_urls, scope, material)


def tier_of(url: str) -> str:
    """What a source is: reference, official, primary, news, statement, preprint, blog_forum_social, or unranked.

    The operator's list of reputable sources says first (config/reputable_sources.json), and its classes are checked:
    on a university's host a home directory or person's page is one person's, and on a government host an elected
    office's pages are its statements. Then what a host's name says."""
    host = _host(url)
    if url.startswith("program:"):
        return "computed"
    from core.skills.reputable_sources import listed

    on = listed(host)
    if on is not None:
        path = urlparse(str(url or "")).path or "/"
        if on.tier == "primary" and on.checked and _ONE_PERSONS.search(path):
            return "unranked"
        if on.tier == "official" and any(host == e or host.endswith("." + e) for e in _ELECTED):
            return "statement"
        return on.tier

    def under(names: tuple[str, ...]) -> bool:
        return any(host == n or host.endswith("." + n) for n in names)

    labels = host.split(".")
    governs = len(labels) >= 2 and len(labels[-1]) == 2 and labels[-2] in _A_GOVERNMENT
    if host.endswith((".gov", ".mil", ".int")) or governs or host.endswith(("europa.eu", "un.org", "who.int", "canada.ca")):
        return "official"
    if under(_REFERENCE):
        return "reference"
    if under(_PRIMARY) or host.endswith(".edu") or "ac" in labels[-3:-1]:
        return "primary"
    if under(_NEWS):
        return "news"
    if under(_SOCIAL):
        return "blog_forum_social"
    return "unranked"


_NOT_A_FACT = re.compile(
    r"\b(?:i|we|you)\s+(?:think|believe|feel|guess|suppose|reckon|prefer|love|hate|like)\b|\bin my (?:view|opinion)\b|"
    r"\b(?:should|ought|must|best|worst|better|worse|beautiful|ugly|amazing|terrible|awful|boring|overrated|"
    r"underrated|favou?rite|greatest|nicest|wonderful|horrible|delicious|disgusting)\b|"
    r"\b(?:will|going to|likely|unlikely|probably|might|may|could|forecast|expected to|predicted to)\b", re.I)
_NAMES_SOMETHING = re.compile(r"\d|\b[A-Z][a-z]+")
_DATED = re.compile(r"\b(?:current(?:ly)?|now|today|latest|recent(?:ly)?|as of|this year|incumbent|president|"
                    r"prime minister|ceo|chair(?:man|woman|person)?|population|record|champion|price|rate|ranked)\b", re.I)


def checkable(claim: str) -> bool:
    """A factual claim a source can settle: it names something, or says what is so of a kind of thing in general, and it is
    not an opinion, an evaluation, a prediction or a preference, nor a question."""
    from core.epistemics.what_a_sentence_says import is_of_a_kind_in_general

    text = " ".join(str(claim or "").split())
    if not text or text.endswith("?") or _NOT_A_FACT.search(text):
        return False
    return bool(_NAMES_SOMETHING.search(text[1:] if text[:1].isupper() else text)) or is_of_a_kind_in_general(text)


def dated(claim: str) -> bool:
    """Whether a claim names the present, so that it may have changed since it was read."""
    return bool(_DATED.search(str(claim or "")))


_ARITHMETIC_SOURCE = "program:arithmetic"


def _arithmetic_attestation(claim: str) -> Attestation | None:
    terms = arithmetic_equality_terms(claim)
    values = arithmetic_equality_values(terms) if terms is not None else None
    if values is None:
        return None
    left, right = values
    quote = f"The two sides evaluate exactly to {left} and {right}."
    return Attestation(_ARITHMETIC_SOURCE, SUPPORTED if left == right else CONTRADICTED, quote)


def computed(claim: str) -> str:
    """The verdict from a complete numeric equality, or empty without a computation."""
    reading = _arithmetic_attestation(claim)
    return reading.verdict if reading is not None else ""


def _words_of(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", str(text or "").lower()))


def key_of(claim: str) -> str:
    """Identify the complete proposition, including case and punctuation."""
    terms = arithmetic_equality_terms(claim)
    if terms is not None:
        try:
            terms_tokens = [[token.string for token in tokenize.generate_tokens(io.StringIO(term).readline)
                             if token.type not in {tokenize.NEWLINE, tokenize.ENDMARKER}]
                            for term in terms]
        except (tokenize.TokenError, IndentationError):
            terms_tokens = list(terms)
        return "arithmetic:" + json.dumps(terms_tokens)
    return "claim:" + normalize("NFC", claim.strip())


def _claim_identity(claim: str) -> str:
    return hashlib.sha256(key_of(claim).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class Attestation:
    """What one source said of a claim, and when it was read."""

    url: str
    verdict: str
    quote: str = ""
    read_at: str = field(default_factory=lambda: time.strftime("%Y-%m-%d"))
    source_digest: str = ""
    claim_identity: str = ""
    canonical_url: str = ""
    related_urls: tuple[str, ...] = ()
    basis_version: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "related_urls", tuple(self.related_urls))

    @classmethod
    def from_publication(cls, reading: SourceReading, verdict: str, quote: str) -> Attestation:
        """Keep the same passage identity for fresh checks and retained assessments."""
        return cls(reading.url, verdict, quote, reading.read_at, reading.material_digest,
                   canonical_url=reading.canonical_url, related_urls=reading.related_urls,
                   basis_version=_PUBLICATION_BASIS_VERSION)

    @property
    def tier(self) -> str:
        return tier_of(self.url)

    @property
    def publisher(self) -> str:
        return "program" if self.url.startswith("program:") else publisher(self.url)


@dataclass(frozen=True)
class Assessment:
    status: str
    basis: tuple[Attestation, ...] = ()


@dataclass(frozen=True, slots=True)
class FactDispute:
    claim: str
    claim_identity: str
    supports: Attestation
    contradicts: Attestation


@dataclass
class Fact:
    """A claim she checked, with everything that was read of it."""

    claim: str
    attestations: list[Attestation] = field(default_factory=list)
    require_claim_binding: bool = False

    @property
    def dated(self) -> bool:
        return dated(self.claim)

    @property
    def status(self) -> str:
        return self.assessment().status

    def assessment(self, today: str | None = None) -> Assessment:
        return _assess(self.readings_on(today))

    def readings_on(self, today: str | None = None) -> list[Attestation]:
        identity = _claim_identity(self.claim) if self.require_claim_binding else ""
        readings = [reading for reading in self.attestations
                    if not identity or reading.claim_identity == identity]
        if self.require_claim_binding:
            # Historical web verdicts retain provenance. A passage rating
            # from an older verifier cannot participate in decisions.
            readings = [
                replace(reading, verdict=INCONCLUSIVE)
                if reading.url != _ARITHMETIC_SOURCE and reading.basis_version != _PUBLICATION_BASIS_VERSION else reading
                for reading in readings
            ]
        if not self.dated:
            return readings
        day = today or time.strftime("%Y-%m-%d")
        return [reading for reading in readings if reading.read_at == day]

    @property
    def last_read(self) -> str:
        return max((a.read_at for a in self.attestations if not self.require_claim_binding
                    or a.claim_identity == _claim_identity(self.claim)), default="")

    def due_again(self, today: str | None = None) -> bool:
        """A dated fact is read again before it is used on a later day than it was last read."""
        return self.dated and not self.readings_on(today)


def _keep_once(fact: Fact, reading: Attestation) -> None:
    """One page read on one day is one attestation; the later reading's quote stands for it.

    LIVE 20 October 2026 her check read Wikipedia's page twice for one claim, and her store kept it twice: her
    evidence then listed the same source twice beside one claim. A reading on a later day is kept beside the earlier
    one, since a dated claim is read again for that.
    """
    for index, earlier in enumerate(fact.attestations):
        if (earlier.url, earlier.verdict, earlier.read_at, earlier.claim_identity) == (
                reading.url, reading.verdict, reading.read_at, reading.claim_identity):
            if reading.quote or reading.source_digest:
                # Keep the quote and its material identity from the same observation.
                if reading.source_digest or not earlier.source_digest:
                    if reading.source_digest and reading.source_digest == earlier.source_digest:
                        aliases = dict.fromkeys((*earlier.related_urls, earlier.canonical_url, *reading.related_urls))
                        reading = replace(reading, related_urls=tuple(
                            url for url in aliases if url and url != reading.canonical_url
                        ))
                    fact.attestations[index] = reading
            return
    fact.attestations.append(reading)


def _independent_pair(ranked: list[tuple[int, Attestation]], origins: dict[Attestation, str]) -> tuple[Attestation, ...]:
    """Find the strongest actual pair, with distinct publishers and material."""
    distinct = {}
    for tier, reading in ranked:
        owner, material = reading.publisher, origins.get(reading)
        if owner and material:
            distinct.setdefault((owner, material), (tier, reading))
    owners = Counter(owner for owner, _ in distinct)
    materials = Counter(material for _, material in distinct)
    for (owner, material), (tier, reading) in distinct.items():
        if tier < _STANDING["reference"]:
            break
        if len(distinct) > owners[owner] + materials[material] - 1:
            partner = next(other for (who, digest), (_, other) in distinct.items() if who != owner and digest != material)
            return reading, partner
    return ()


def _independent_disagreement(
    supporting: list[tuple[int, Attestation]], opposing: list[tuple[int, Attestation]],
    origins: dict[Attestation, str],
) -> tuple[Attestation, Attestation] | None:
    for rank in dict.fromkeys(rank for rank, _ in opposing):
        publishers = {}
        for standing, row in opposing:
            material = origins.get(row)
            if standing == rank and row.publisher and material:
                publishers.setdefault(row.publisher, row)
        if not publishers:
            continue
        for standing, source in supporting:
            owner, material = source.publisher, origins.get(source)
            if standing > rank or not owner or not material:
                continue
            if len(publishers) > int(owner in publishers):
                other = next(row for who, row in publishers.items() if who != owner)
                return source, other
    return None


def _web_identity(url: str) -> str:
    try:
        parts = urlparse(url)
        if parts.scheme in {"http", "https"} and parts.hostname and not (parts.username or parts.password):
            return parts._replace(netloc=parts.netloc.lower(), path=parts.path or "/", fragment="").geturl()
    except ValueError:
        return ""
    return ""


def material_origins[T: (Attestation, SourceReading)](readings: Sequence[T]) -> dict[T, str]:
    """Group observations sharing material, a declared origin, or the same substantive passage.

    An exact passage match removes separate evidence credit. The matching
    words do not establish who wrote them first. A short shared phrase is
    insufficient to group two sources.
    """
    roots: dict[str, str] = {}

    def root(key: str) -> str:
        roots.setdefault(key, key)
        while roots[key] != key:
            roots[key] = roots[roots[key]]
            key = roots[key]
        return key

    materials = {}
    for reading in readings:
        digest = reading.source_digest if isinstance(reading, Attestation) else reading.material_digest
        if not digest:
            continue
        material = "digest:" + digest
        materials[reading] = material
        passage = reading.quote if isinstance(reading, Attestation) else reading.excerpt
        if isinstance(passage, str) and (
            not isinstance(reading, Attestation) or reading.basis_version == _PUBLICATION_BASIS_VERSION
        ):
            # A complete supporting passage may be reproduced inside pages
            # with different introductions, footers or unrelated material.
            sample = passage.split(maxsplit=19)
            if len(sample) == 20:
                passage_key = "passage:" + source_text_digest(passage)
                roots[root(passage_key)] = root(material)
        for candidate in (reading.url, reading.canonical_url, *reading.related_urls):
            if address := _web_identity(candidate):
                roots[root(address)] = root(material)
    return {reading: root(material) for reading, material in materials.items()}


def _assess(attestations: list[Attestation]) -> Assessment:
    """Resolve a set of contemporaneous observations and return its deciding evidence."""
    for reading in attestations:
        if reading.url == _ARITHMETIC_SOURCE:
            return Assessment(VERIFIED if reading.verdict == SUPPORTED else REFUTED, (reading,))
    sides: dict[str, list[tuple[int, Attestation]]] = {SUPPORTED: [], CONTRADICTED: []}
    for reading in attestations:
        tier = reading.tier
        if tier in _COUNTED and tier != "computed" and reading.verdict in sides:
            sides[reading.verdict].append((_STANDING[tier], reading))
    for side in sides.values():
        side.sort(key=lambda item: item[0], reverse=True)
    for_it, against = sides[SUPPORTED], sides[CONTRADICTED]
    observed = for_it + against
    origins = material_origins(attestations)
    # A conflicting interpretation of one underlying document cannot
    # corroborate either side, even when the mirrors have different ranks.
    # Keep every reading for the standing veto and the original history.
    ambiguous = {origins[row] for _, row in for_it if row in origins} & {
        origins[row] for _, row in against if row in origins
    }
    eligible = {row: material for row, material in origins.items() if material not in ambiguous}
    best_for = for_it[0][0] if for_it else 0
    best_against = against[0][0] if against else 0
    strong = _STANDING["reference"]
    if for_it and against and best_against >= best_for:
        if pair := _independent_disagreement(for_it, against, eligible):
            return Assessment(DISPUTED, pair)
        return Assessment(UNSETTLED)
    if best_for >= strong and (pair := _independent_pair(for_it, eligible)):
        return Assessment(VERIFIED, pair)
    if not for_it and best_against >= strong and (pair := _independent_pair(against, eligible)):
        return Assessment(REFUTED, pair)
    if ambiguous:
        return Assessment(UNSETTLED)
    if observed and _source_count(observed, origins) == 1:
        return Assessment(SINGLE_SOURCE, (observed[0][1],))
    return Assessment(UNSETTLED)


def _source_count(readings: list[tuple[int, Attestation]], origins: dict[Attestation, str]) -> int:
    publishers = {reading.publisher for _, reading in readings}
    materials = {origins.get(reading) for _, reading in readings}
    if len(publishers) == 1 or (len(materials) == 1 and None not in materials):
        return 1
    return len(publishers)


class VerifiedFacts:
    """Her store of checked claims: a file, read without the network."""

    def __init__(self, path: Path | None = None) -> None:
        if path is None:
            from core.config import config

            path = Path(config.paths.data_dir) / "epistemics" / "verified_facts.json"
        self.path = path
        self._lock = checked_lock("what_she_has_verified.facts")
        self._facts: dict[str, Fact] = {}
        self._disputes_day: str | None = None
        self._disputes: tuple[FactDispute, ...] = ()
        self._load()

    def _load(self) -> None:
        try:
            rows = json.loads(self.path.read_text(encoding="utf-8"))
        # not a failure: no store yet, before anything she checked has been kept.
        except FileNotFoundError:
            return
        except (OSError, ValueError) as exc:
            # A store that is there and will not read is lost when this one is saved over it: said where it is seen.
            logger.warning("Her verified facts at %s could not be read (%s: %s); starting from none.", self.path,
                           type(exc).__name__, exc)
            return
        for row in rows if isinstance(rows, list) else []:
            fact = Fact(claim=str(row.get("claim") or ""), require_claim_binding=True)
            had_computation = False
            for kept in row.get("attestations") or []:
                reading = Attestation(**kept)
                if reading.url == _ARITHMETIC_SOURCE:
                    had_computation = True
                else:
                    _keep_once(fact, reading)
            if had_computation:
                reading = _arithmetic_attestation(fact.claim)
                if reading is not None:
                    _keep_once(fact, replace(reading, claim_identity=_claim_identity(fact.claim)))
            if fact.claim:
                self._facts[key_of(fact.claim)] = fact

    def _as_text(self) -> str:
        """Read one coherent generation when the path writer owns the next write."""
        with self._lock:
            # Attestations are immutable. Only the containers can change
            # while the writer ranks the sources and encodes this snapshot.
            snapshot = [replace(f, attestations=list(f.attestations)) for f in self._facts.values()]
        rows = [{"claim": f.claim, "status": f.status, "attestations": [asdict(a) for a in f.attestations]}
                for f in snapshot]
        return json.dumps(rows, indent=1, ensure_ascii=False)

    def attest(self, claim: str, url: str, verdict: str, quote: str = "", *, source_digest: str = "",
               canonical_url: str = "", related_urls: tuple[str, ...] = ()) -> Fact | None:
        """Keep what a source said of a checkable claim; a program's own reading is attested with it where it can."""
        if (verdict not in (SUPPORTED, CONTRADICTED, INCONCLUSIVE)
                or (verdict == INCONCLUSIVE and not source_digest)
                or urlparse(url).scheme not in ("http", "https") or not checkable(claim)):
            return None
        source = Attestation(url=url, verdict=verdict, quote=" ".join(str(quote).split())[:300],
                             source_digest=source_digest, canonical_url=canonical_url, related_urls=related_urls,
                             basis_version=_PUBLICATION_BASIS_VERSION)
        reading = _arithmetic_attestation(claim)
        return self._record(claim, (source, reading) if reading is not None else (source,))

    def attest_arithmetic(self, claim: str) -> Attestation | None:
        """Compute and keep a receipt directly, without asking a source to say it first."""
        reading = _arithmetic_attestation(claim)
        if reading is not None:
            self._record(claim, (reading,))
        return reading

    def _save(self) -> None:
        # Saves can arrive in reverse order after unlocking. The path's
        # serial writer must read current state, never an earlier body.
        from core.runtime.atomic_writer import atomic_write_text_behind

        atomic_write_text_behind(self.path, self._as_text)

    def _record(self, claim: str, readings: tuple[Attestation, ...]) -> Fact:
        with self._lock:
            key = key_of(claim)
            fact = self._facts.setdefault(key, Fact(claim=normalize("NFC", claim.strip()), require_claim_binding=True))
            identity = _claim_identity(claim)
            for reading in readings:
                _keep_once(fact, replace(reading, claim_identity=identity))
            self._disputes_day = None
        self._save()
        return fact

    def get(self, claim: str) -> Fact | None:
        return self._facts.get(key_of(claim))

    def disputes(self, *, today: str | None = None) -> tuple[FactDispute, ...]:
        """Project the claims that still have independent opposing evidence."""
        today = today or time.strftime("%Y-%m-%d")
        with self._lock:
            if self._disputes_day != today:
                disputes = []
                for fact in self._facts.values():
                    assessment = fact.assessment(today)
                    if assessment.status == DISPUTED:
                        supports, contradicts = assessment.basis
                        disputes.append(FactDispute(
                            fact.claim, supports.claim_identity, supports, contradicts))
                self._disputes = tuple(disputes)
                self._disputes_day = today
            return self._disputes

    def bearing_on(self, text: str, *, at_most: int = 5) -> list[Fact]:
        """The settled facts a text is about, most closely first: what she knows of it.

        Judged by meaning where her embedder can say, against a boundary measured from declared pairs
        (``_BEARS_ON``); by the words a fact shares with the text where it cannot. Words alone missed the fact a
        question asks for: a question never holds the answer's figure or units, so "How fast does light travel in
        a vacuum, exactly?" shared 5 of the 13 words of her verified speed of light and got nothing (L10, 13 November
        2026).
        """
        settled = [fact for fact in self._facts.values() if fact.status in (VERIFIED, DISPUTED, REFUTED)]
        if not settled:
            return []
        meant = _bearing_by_meaning(text, [fact.claim for fact in settled])
        words = set(_words_of(text).split())
        scored = []
        for index, fact in enumerate(settled):
            mine = set(_words_of(fact.claim).split())
            shared = len(words & mine) / max(1, len(mine))
            decided, closeness = meant[index] if meant else (None, shared)
            if decided is True or (decided is None and shared >= 0.5):
                scored.append((closeness, fact))
        return [fact for _closeness, fact in sorted(scored, key=lambda pair: -pair[0])[:at_most]]

    def __len__(self) -> int:
        return len(self._facts)


def as_evidence(facts: list[Fact], *, today: str | None = None) -> str:
    """What she has verified that bears on a turn, as data: each claim, its standing, its sources and when read."""
    if not facts:
        return ""
    lines = ["[CHECKED FACTS, KEPT]"]
    today = today or time.strftime("%Y-%m-%d")
    for fact in facts:
        readings = fact.readings_on(today)
        status = _assess(readings).status
        if readings:
            sources = "; ".join(f"{a.publisher} ({a.tier}, {a.verdict.lower()}, read {a.read_at})" for a in readings)
            lines.append(f"- {fact.claim} — {status}. Sources: {sources}")
        else:
            date = f"; last historical reading {fact.last_read}" if fact.last_read else ""
            lines.append(f"- {fact.claim} — {status} ({today}{date}).")
    lines.append("[END CHECKED FACTS, KEPT]")
    return "\n".join(lines)


#: Requests that are about a claim, and requests that share its words or its kind but not its subject, across kinds
#: of fact. Where her embedder separates them is measured from these, never chosen; in the overlap the words decide.
_BEARS_ON = (
    ("How fast does light travel in a vacuum, exactly?",
     "the speed of light in a vacuum is exactly 299,792,458 metres per second"),
    ("What's the boiling point of water at sea level?",
     "water boils at 100 degrees Celsius at standard atmospheric pressure"),
    ("When did the Berlin Wall come down?", "the Berlin Wall fell on 9 November 1989"),
    ("How high is Everest?", "Mount Everest is 8,849 metres above sea level"),
    ("Which city is Australia's capital?", "Canberra is the capital city of Australia"),
    ("How many bones does a grown person have?", "an adult human skeleton has 206 bones"),
    ("Who's the author of Pride and Prejudice?", "Jane Austen wrote the novel Pride and Prejudice, published in 1813"),
    ("How far away is the Moon?", "the average distance from the Earth to the Moon is about 384,400 kilometres"),
)
_BEARS_ON_NOTHING_OF = (
    ("How fast can a cheetah run?", "the speed of light in a vacuum is exactly 299,792,458 metres per second"),
    ("What temperature should I bake bread at?",
     "water boils at 100 degrees Celsius at standard atmospheric pressure"),
    ("When was the Great Wall of China built?", "the Berlin Wall fell on 9 November 1989"),
    ("How tall is the Eiffel Tower?", "Mount Everest is 8,849 metres above sea level"),
    ("What is the capital of Austria?", "Canberra is the capital city of Australia"),
    ("How many teeth does an adult have?", "an adult human skeleton has 206 bones"),
    ("Who painted the Mona Lisa?", "Jane Austen wrote the novel Pride and Prejudice, published in 1813"),
    ("How far is Mars from the Sun?", "the average distance from the Earth to the Moon is about 384,400 kilometres"),
)
#: The boundary measured for each feature source, so it is measured once.
_BOUNDARY: dict = {}


def _bearing_boundary(features: Callable[[list[str]], Any]) -> object | None:
    """Where a request is about a claim and where it is not, measured once from the declared pairs."""
    from core.language.learned_matcher import Boundary, cosine

    if features in _BOUNDARY:
        return _BOUNDARY[features]
    pairs = (*_BEARS_ON, *_BEARS_ON_NOTHING_OF)
    vectors = features([sentence for pair in pairs for sentence in pair])
    if len(vectors) != 2 * len(pairs):
        return None
    scores = [cosine(vectors[2 * i], vectors[2 * i + 1]) for i in range(len(pairs))]
    about, not_about = scores[:len(_BEARS_ON)], scores[len(_BEARS_ON):]
    boundary = Boundary(decide_true_above=max(not_about), decide_false_below=min(about),
                        separable=min(about) > max(not_about))
    _BOUNDARY[features] = boundary
    return boundary


def _bearing_by_meaning(text: str, claims: list[str], features: Callable[[list[str]], Any] | None = None) -> list[tuple[bool | None, float]]:
    """For each claim, whether the text is about it by meaning (None in the overlap) and how close; [] unjudged."""
    from core.language.learned_matcher import cosine, embed_sentences

    features = features or embed_sentences
    boundary = _bearing_boundary(features)
    if boundary is None or not boundary.trustworthy:
        return []
    vectors = features([text, *claims])
    if len(vectors) != len(claims) + 1:
        return []
    return [(boundary.decide(score), score) for score in (cosine(vectors[0], vector) for vector in vectors[1:])]


_STORE: VerifiedFacts | None = None
_STORE_LOCK = checked_lock("what_she_has_verified.store")


def her_verified_facts() -> VerifiedFacts:
    """The one store for this process."""
    global _STORE
    if _STORE is None:
        # Open off the lock. A slower load must not displace a store
        # already in use by another caller.
        candidate = VerifiedFacts()
        with _STORE_LOCK:
            if _STORE is None:
                _STORE = candidate
    return _STORE
