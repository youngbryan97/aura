"""L10: what she checks online is kept, and held as verified only when independent, reputable sources agree; a
disagreement is held as disputed; only checkable factual claims are kept; the store answers with no network."""
from __future__ import annotations

import pytest
from core.epistemics.what_she_has_verified import source_text_digest

pytestmark = pytest.mark.unit

WIKI = "https://en.wikipedia.org/wiki/Mount_Everest"
NASA = "https://earthobservatory.nasa.gov/images/everest"
NEWS = "https://www.reuters.com/world/everest-height"
BLOG = "https://someone.medium.com/everest"
FORUM = "https://www.reddit.com/r/geography/everest"


def _attest(store, claim, url, verdict, quote=""):
    return store.attest(claim, url, verdict, quote, source_digest=source_text_digest(url + "\n" + quote))


def test_sources_are_ranked_by_what_they_are_and_grouped_by_who_holds_them():
    from core.epistemics.what_she_has_verified import publisher, tier_of

    assert [tier_of(u) for u in (WIKI, NASA, NEWS, BLOG, FORUM)] == [
        "reference", "official", "news", "blog_forum_social", "blog_forum_social"]
    assert tier_of("https://www.ons.gov.uk/x") == "official" and tier_of("https://www.ox.ac.uk/x") == "primary"
    assert {tier_of(u) for u in ("https://www.culture.gouv.fr/x", "https://www.inegi.gob.mx/x", "https://www.stat.go.jp/x",
                                 "https://www.statcan.gc.ca/x", "https://www.bfs.admin.ch/x")} == {"official"}
    assert publisher("https://www.culture.gouv.fr/x") == "culture.gouv.fr"
    assert tier_of("https://doi.org/10.1/x") == "primary" and tier_of("https://example.com/x") == "unranked"
    assert publisher("https://en.wikipedia.org/x") == publisher("https://de.wikipedia.org/y") == "wikimedia"
    assert publisher("https://www.wikidata.org/wiki/Q243") == "wikimedia"  # Wikipedia cannot vouch for itself
    assert publisher("https://www.bbc.co.uk/news") == publisher("https://www.bbc.com/news") == "bbc"


def test_only_checkable_factual_claims_are_kept():
    from core.epistemics.what_she_has_verified import checkable

    assert checkable("Mount Everest is 8849 metres tall.")
    assert checkable("Paris is the capital of France.")
    for not_a_fact in ("I think Everest is the best mountain.", "Everest will be taller in a million years.",
                       "Is Everest 8849 metres tall?", "everything is fine", "You should climb Everest."):
        assert not checkable(not_a_fact), not_a_fact


def test_a_claim_is_verified_only_when_two_independent_sources_agree_and_one_is_reputable(tmp_path):
    from core.epistemics.what_she_has_verified import (
        CONTRADICTED,
        DISPUTED,
        SINGLE_SOURCE,
        SUPPORTED,
        VERIFIED,
        VerifiedFacts,
    )

    store = VerifiedFacts(tmp_path / "facts.json")
    claim = "Mount Everest is 8849 metres tall."
    assert _attest(store, claim, WIKI, SUPPORTED, "Everest's height is 8,849 m").status == SINGLE_SOURCE
    assert _attest(store, claim, "https://de.wikipedia.org/wiki/Everest", SUPPORTED).status == SINGLE_SOURCE
    assert _attest(store, claim, "https://www.wikidata.org/wiki/Q513", SUPPORTED).status == SINGLE_SOURCE
    assert _attest(store, claim, BLOG, SUPPORTED).status == SINGLE_SOURCE
    assert _attest(store, claim, NASA, SUPPORTED).status == VERIFIED
    assert _attest(store, claim, NEWS, CONTRADICTED).status == VERIFIED
    assert _attest(store, claim, "https://www.usgs.gov/everest", CONTRADICTED).status == DISPUTED


def test_a_dispute_needs_independent_opposition_against_the_exact_claim(tmp_path):
    from core.epistemics.what_she_has_verified import (
        CONTRADICTED, DISPUTED, SUPPORTED, UNSETTLED, VerifiedFacts,
    )

    store = VerifiedFacts(tmp_path / "facts.json")
    claim = "Mount Everest is 8849 metres tall."
    material = source_text_digest("The shared published report.")
    store.attest(claim, WIKI, SUPPORTED, source_digest=material)
    assert store.attest(claim, NASA, CONTRADICTED, source_digest=material).status == UNSETTLED
    assert store.disputes() == ()
    assert _attest(store, claim, "https://de.wikipedia.org/wiki/Everest", SUPPORTED).status == UNSETTLED
    opposing = "https://www.usgs.gov/everest"
    assert _attest(store, claim, opposing, CONTRADICTED).status == DISPUTED
    (dispute,) = store.disputes()
    assert dispute.claim == claim
    assert dispute.supports.claim_identity == dispute.contradicts.claim_identity == dispute.claim_identity
    assert dispute.supports.publisher != dispute.contradicts.publisher
    assert dispute.supports.source_digest != dispute.contradicts.source_digest
    assert dispute.contradicts.url == opposing


def test_conflicting_copies_cannot_supply_a_deciding_source_at_any_rank():
    from itertools import permutations

    from core.epistemics.what_she_has_verified import (
        CONTRADICTED, SUPPORTED, UNSETTLED, VERIFIED, Attestation, Fact,
    )

    claim = "The observatory reopened for visitors in June."
    independent = Attestation(WIKI, SUPPORTED, source_digest="original")
    other = Attestation("https://www.noaa.gov/dates", SUPPORTED, source_digest="separate")
    for mirror, dissent in [(NASA, NEWS), (NEWS, "https://www.bbc.co.uk/story")]:
        yes = Attestation(mirror, SUPPORTED, source_digest="copied")
        no = Attestation(dissent, CONTRADICTED, source_digest="copied")
        for rows in permutations([yes, no, independent]):
            assessment = Fact(claim, list(rows)).assessment()
            assert assessment.status == UNSETTLED and not assessment.basis
        for rows in permutations([yes, no, independent, other]):
            assessment = Fact(claim, list(rows)).assessment()
            assert assessment.status == VERIFIED
            assert set(assessment.basis) == {independent, other}


def test_a_conflict_through_a_reposted_document_is_rechecked_after_reload(tmp_path, monkeypatch):
    from core.epistemics.epistemic_reach import _settled_verdict
    from core.epistemics.what_she_has_verified import (
        CONTRADICTED, INCONCLUSIVE, SUPPORTED, UNSETTLED, VerifiedFacts,
    )
    from core.runtime.atomic_writer import flush_writes_behind

    claim = "The observatory opened to visitors in 1937."
    path = tmp_path / "facts.json"
    store = VerifiedFacts(path)
    bridge = "https://archive.example.org/report"
    store.attest(claim, NASA, SUPPORTED, source_digest="report")
    store.attest(claim, bridge, INCONCLUSIVE, source_digest="archive", canonical_url=NASA)
    store.attest(claim, NEWS, CONTRADICTED, source_digest="repost", canonical_url=bridge)
    store.attest(claim, WIKI, SUPPORTED, source_digest="reference")
    flush_writes_behind()
    reopened = VerifiedFacts(path)
    monkeypatch.setattr("core.epistemics.what_she_has_verified.her_verified_facts", lambda: reopened)
    assert len(reopened.get(claim).attestations) == 4
    assert reopened.get(claim).status == UNSETTLED
    assert _settled_verdict(claim, "test", retained=True) is None
    # Only clean, independent readings can appear in the actual correction.
    reopened.attest(claim, "https://www.noaa.gov/history", SUPPORTED, source_digest="journal")
    verdict = _settled_verdict(claim, "test", retained=False)
    assert {row.source_digest for row in verdict.basis} == {"reference", "journal"}


@pytest.mark.asyncio
async def test_tension_projection_uses_disputes_and_expires_dated_readings(tmp_path, monkeypatch):
    import json
    import time
    from types import SimpleNamespace

    from core.agency import tension_engine
    from core.agency.tension_engine import Tension, TensionCategory, TensionEngine
    from core.epistemics.what_she_has_verified import CONTRADICTED, SUPPORTED, VerifiedFacts
    from core.runtime.atomic_writer import flush_writes_behind

    path = tmp_path / "tensions.json"
    legacy = Tension(
        id="old-valence", category=TensionCategory.BELIEF_CONTRADICTION,
        description="Two emotional reactions had different valences.",
        severity=1.0, source_subsystem="belief_revision_engine",
    )
    path.write_text(json.dumps([legacy.to_dict()]))
    engine = TensionEngine(path)
    assert engine.get_active_tensions() == []

    store = VerifiedFacts(tmp_path / "facts.json")
    claim = "The current height of Mount Everest is 8849 metres."
    day = time.strftime("%Y-%m-%d")
    snapshot_day = day
    monkeypatch.setattr(tension_engine, "her_verified_facts", lambda: SimpleNamespace(
        disputes=lambda: store.disputes(today=snapshot_day)
    ))
    _attest(store, claim, WIKI, SUPPORTED)
    _attest(store, claim, "https://de.wikipedia.org/wiki/Everest", CONTRADICTED)
    state = SimpleNamespace(cognition=SimpleNamespace(active_goals=[]))
    await engine.tick(state)
    assert engine.get_active_tensions() == []
    _attest(store, claim, NASA, CONTRADICTED)
    await engine.tick(state)
    (tension,) = engine.get_active_tensions()
    assert tension.source_subsystem == "verified_facts"
    (dispute,) = store.disputes(today=day)
    assert tension.related_beliefs == [dispute.claim_identity]
    assert engine.get_tension_pressure() == 0
    await engine.tick(state)
    assert engine.get_active_tensions() == [tension]
    snapshot_day = "2100-01-01"
    await engine.tick(state)
    assert engine.get_active_tensions() == []
    flush_writes_behind()
    assert json.loads(path.read_text()) == []


def test_a_program_settles_what_it_can_compute(tmp_path):
    from core.epistemics.what_she_has_verified import REFUTED, SUPPORTED, VERIFIED, VerifiedFacts

    store = VerifiedFacts(tmp_path / "facts.json")
    assert store.attest("17 x 23 = 391", WIKI, SUPPORTED).status == VERIFIED
    assert store.attest("17 x 23 = 392", WIKI, SUPPORTED).status == REFUTED


def test_exact_equality_identity_and_standing_survive_reopening(tmp_path):
    from core.epistemics.what_she_has_verified import REFUTED, VERIFIED, VerifiedFacts, computed
    from core.runtime.atomic_writer import flush_writes_behind

    path = tmp_path / "facts.json"
    store = VerifiedFacts(path)
    for claim in (
        "2 + 2 = 4", "2 − 2 = 4",
        "9,007,199,254,740,993 + 1 = 9,007,199,254,740,994",
        "(0.1 + 0.2) ÷ 0.3 = 1",
        "0.1000000000000000001 + 0.2 = 0.3",
    ):
        assert store.attest_arithmetic(claim) is not None
    flush_writes_behind()

    reopened = VerifiedFacts(path)
    assert reopened.get("2+2=4").status == VERIFIED
    assert reopened.get("2-2=4").status == REFUTED
    assert reopened.get("9007199254740993 + 1 = 9007199254740994").status == VERIFIED
    assert reopened.get("(0.1 + 0.2) / 0.3 = 1").status == VERIFIED
    assert reopened.get("0.1000000000000000001 + 0.2 = 0.3").status == REFUTED
    for incomplete in ("1/0=2", "9**9**9=1", "1e-999999999=0", "2+2=4 and the machine is running"):
        assert computed(incomplete) == ""


def test_legacy_arithmetic_receipt_is_recomputed_from_its_claim(tmp_path):
    import json

    from core.epistemics.what_she_has_verified import REFUTED, VerifiedFacts

    path = tmp_path / "facts.json"
    claim = "9007199254740993 + 1 = 9007199254740992"
    path.write_text(json.dumps([{"claim": claim, "attestations": [
        {"url": "program:arithmetic", "verdict": "SUPPORTED"},
    ]}]))
    assert VerifiedFacts(path).get(claim).status == REFUTED


def test_the_store_is_kept_and_answers_with_the_network_blocked(tmp_path, monkeypatch):
    import socket

    from core.epistemics.what_she_has_verified import (
        SUPPORTED,
        VERIFIED,
        VerifiedFacts,
        as_evidence,
    )

    store = VerifiedFacts(tmp_path / "facts.json")
    claim = "Mount Everest is 8849 metres tall."
    _attest(store, claim, WIKI, SUPPORTED)
    _attest(store, claim, NASA, SUPPORTED)

    def no_network(*_args, **_kwargs):
        raise OSError("the network is blocked")

    monkeypatch.setattr(socket, "create_connection", no_network)
    monkeypatch.setattr(socket.socket, "connect", no_network)
    again = VerifiedFacts(tmp_path / "facts.json")  # a new process, offline
    assert again.get(claim).status == VERIFIED
    known = again.bearing_on("How tall is Mount Everest, in metres?")
    assert [fact.claim for fact in known] == [claim]
    block = as_evidence(known, today="2026-10-19")
    assert "verified" in block and "wikimedia (reference, supported" in block and "nasa.gov (official" in block


def test_attestations_are_never_shared_by_claims_with_the_same_word_index(tmp_path):
    from core.epistemics.what_she_has_verified import SINGLE_SOURCE, SUPPORTED, VERIFIED, VerifiedFacts

    store = VerifiedFacts(tmp_path / "facts.json")
    tool = "The permitted limit for Tool A is 5–10 units."
    subtraction = "The permitted limit for Tool A is 5−10 units."
    _attest(store, tool, WIKI, SUPPORTED)
    _attest(store, subtraction, NASA, SUPPORTED)
    _attest(store, tool, NEWS, SUPPORTED)

    reopened = VerifiedFacts(store.path)
    assert reopened.get(tool).status == VERIFIED
    assert reopened.get(subtraction).status == SINGLE_SOURCE
    assert [reading.url for reading in reopened.get(subtraction).readings_on()] == [NASA]


def test_historical_source_rows_are_kept_without_assuming_their_claim_binding(tmp_path):
    import json

    from core.epistemics.what_she_has_verified import SINGLE_SOURCE, SUPPORTED, UNSETTLED, VERIFIED, VerifiedFacts

    path = tmp_path / "facts.json"
    path.write_text(json.dumps([{"claim": LIGHT, "attestations": [
        {"url": WIKI, "verdict": SUPPORTED, "source_digest": source_text_digest("historical wiki")},
        {"url": NASA, "verdict": SUPPORTED, "source_digest": source_text_digest("historical NASA")},
    ]}]))
    store = VerifiedFacts(path)
    historical = store.get(LIGHT)

    assert historical.status == UNSETTLED and len(historical.attestations) == 2
    assert _attest(store, LIGHT, WIKI, SUPPORTED, "Independent reading").status == SINGLE_SOURCE
    assert _attest(store, LIGHT, NASA, SUPPORTED, "Another independent reading").status == VERIFIED
    reopened = VerifiedFacts(path).get(LIGHT)
    assert reopened.status == VERIFIED and len(reopened.attestations) == 4
    assert len(reopened.readings_on()) == 2


def test_a_dated_fact_is_read_again_on_a_later_day(tmp_path):
    from core.epistemics.what_she_has_verified import SUPPORTED, VerifiedFacts

    store = VerifiedFacts(tmp_path / "facts.json")
    current = store.attest("The current population of Iceland is 383726.", WIKI, SUPPORTED)
    lasting = store.attest("Iceland joined NATO in 1949.", WIKI, SUPPORTED)
    later = "9999-12-31"
    assert current.due_again(later) and not current.due_again(current.last_read)
    assert not lasting.due_again(later)


def test_dated_claim_is_assessed_from_the_same_day_of_evidence():
    from core.epistemics.what_she_has_verified import (
        CONTRADICTED, SINGLE_SOURCE, SUPPORTED, VERIFIED, Attestation, Fact, as_evidence,
    )

    claim = "The current population of Iceland is 383726."
    yesterday, today = "2026-12-01", "2026-12-02"
    first, second = source_text_digest("First material"), source_text_digest("Second material")
    fact = Fact(claim, [
        Attestation(WIKI, SUPPORTED, read_at=yesterday, source_digest=first),
        Attestation(NASA, SUPPORTED, read_at=yesterday, source_digest=second),
        Attestation(WIKI, SUPPORTED, read_at=today, source_digest=first),
    ])
    assert fact.assessment(yesterday).status == VERIFIED
    assert fact.assessment(today).status == SINGLE_SOURCE
    block = as_evidence([fact], today=today)
    assert f"{SINGLE_SOURCE}." in block and yesterday not in block
    fact.attestations[1] = Attestation(NASA, CONTRADICTED, read_at=yesterday, source_digest=second)
    fact.attestations.append(Attestation(NASA, SUPPORTED, read_at=today, source_digest=second))
    assert fact.assessment(today).status == VERIFIED
    assert {reading.read_at for reading in fact.assessment(today).basis} == {today}


def test_unidentified_material_or_a_program_address_cannot_establish_a_verdict(tmp_path):
    from core.epistemics.what_she_has_verified import SUPPORTED, UNSETTLED, VERIFIED, VerifiedFacts

    claim = "Mount Everest is 8849 metres tall."
    store = VerifiedFacts(tmp_path / "facts.json")
    store.attest(claim, WIKI, SUPPORTED, "Unidentified historical reading")
    fact = _attest(store, claim, NASA, SUPPORTED)
    assert fact.status == UNSETTLED and len(fact.attestations) == 2
    assert store.attest(claim, "program:arithmetic", SUPPORTED) is None
    assert _attest(store, claim, WIKI, SUPPORTED).status == VERIFIED
    assert VerifiedFacts(store.path).get(claim).status == VERIFIED


@pytest.mark.parametrize(("url", "tier"), [
    ("https://www.britannica.com/science/boiling-point", "reference"),
    ("https://plato.stanford.edu/entries/truth/", "reference"),
    ("https://www.cdc.gov/flu/", "official"),
    ("https://www.ons.gov.uk/census", "official"),
    ("https://www.house.gov/representatives", "statement"),
    ("https://www.stanford.edu/research", "primary"),
    ("https://cs.stanford.edu/~someone/notes.html", "unranked"),
    ("https://www.nature.com/articles/x", "primary"),
    ("https://arxiv.org/abs/2410.00001", "preprint"),
    ("https://www.reuters.com/world/", "news"),
])
def test_a_source_is_what_the_operators_list_says_and_its_classes_are_checked(url, tier):
    from core.epistemics.what_she_has_verified import counts, tier_of

    assert tier_of(url) == tier
    assert counts(tier) is (tier in ("reference", "official", "primary", "news"))


def test_the_store_is_written_after_its_lock_is_let_go(tmp_path, monkeypatch):
    """LIVE 2026-11-10: 'LOCKDEP blocking_op_under_lock: fsync attempted while holding
    ['what_she_has_verified.facts']', and her runtime was tainted for it."""
    import json

    import core.runtime.atomic_writer as writer
    from core.epistemics.what_she_has_verified import VerifiedFacts
    from core.runtime import lockdep

    held: list[list[str]] = []
    original = writer.atomic_write_text_behind

    def probe(path, text, **kwargs):
        held.append(lockdep.get_validator().held_names())
        return original(path, text, **kwargs)

    monkeypatch.setattr(writer, "atomic_write_text_behind", probe)
    store = VerifiedFacts(tmp_path / "verified_facts.json")
    store.attest("The Eiffel Tower opened in 1889 in Paris.", "https://www.britannica.com/topic/Eiffel-Tower",
                 "SUPPORTED", "opened in 1889")
    assert held and all("what_she_has_verified.facts" not in names for names in held)
    assert json.loads((tmp_path / "verified_facts.json").read_text())[0]["claim"].startswith("The Eiffel Tower")


def test_one_page_read_twice_on_one_day_is_one_reading(tmp_path):
    """LIVE 2026-10-20: her check read Wikipedia's page twice for one claim and her store kept both, so her evidence
    named the same source twice. A later day's reading is kept beside it."""
    import json

    from core.epistemics.what_she_has_verified import (
        SUPPORTED,
        Attestation,
        VerifiedFacts,
        as_evidence,
    )

    path = tmp_path / "verified_facts.json"
    claim = "The speed of light in a vacuum is exactly 299,792,458 metres per second."
    page = "https://en.wikipedia.org/wiki/Speed_of_light"
    kept = {"url": page, "verdict": SUPPORTED, "quote": "exactly equ", "read_at": "2026-10-20"}
    path.write_text(json.dumps([{"claim": claim, "attestations": [kept, kept]}]))
    store = VerifiedFacts(path)
    assert len(store.get(claim).attestations) == 1  # the record she already holds reads as one reading
    store.attest(claim, page, SUPPORTED, "exactly equal to 299792458 m/s")
    store.attest(claim, page, SUPPORTED, "exactly equal to 299792458 m/s, the later quote")
    readings = store.get(claim).attestations
    assert [a.read_at for a in readings] == ["2026-10-20", Attestation(url=page, verdict=SUPPORTED).read_at]
    assert readings[-1].quote.endswith("the later quote")
    assert "2026-10-20" not in as_evidence([store.get(claim)])


LIGHT = "the speed of light in a vacuum is exactly 299,792,458 metres per second"


def _verified_light(tmp_path):
    from core.epistemics.what_she_has_verified import SUPPORTED, VerifiedFacts

    store = VerifiedFacts(tmp_path / "facts.json")
    _attest(store, LIGHT, WIKI, SUPPORTED)
    _attest(store, LIGHT, NASA, SUPPORTED)
    return store


def test_a_question_gets_the_fact_it_asks_for_though_it_holds_few_of_its_words(tmp_path):
    """L10, 13 November 2026: a question never holds the answer's figure or units, so by words alone her verified
    speed of light never reached "How fast does light travel in a vacuum, exactly?". Judged by meaning, it does, and
    a question about another speed does not."""
    from core.language.learned_matcher import embed_sentences

    if not embed_sentences(["a sentence"]):
        pytest.skip("no embedder in this process; the words decide, as the next test holds")
    store = _verified_light(tmp_path)
    assert [fact.claim for fact in store.bearing_on("How fast does light travel in a vacuum, exactly?")] == [LIGHT]
    assert store.bearing_on("How fast can a cheetah run?") == []
    assert store.bearing_on("What did you have for lunch?") == []


def test_where_meaning_cannot_judge_the_shared_words_decide(tmp_path, monkeypatch):
    from core.epistemics import what_she_has_verified

    monkeypatch.setattr(what_she_has_verified, "_bearing_by_meaning", lambda text, claims, features=None: [])
    store = _verified_light(tmp_path)
    assert [f.claim for f in store.bearing_on("Is the speed of light in a vacuum exactly 299,792,458 metres per second?")] == [LIGHT]
    assert store.bearing_on("How fast does light travel in a vacuum, exactly?") == []


def test_the_boundary_is_measured_from_the_declared_pairs():
    from core.epistemics import what_she_has_verified as w

    about = {sentence for pair in w._BEARS_ON for sentence in pair}

    def features(sentences):
        # A declared "about" pair lies along the first direction and every other declared sentence along the second,
        # so about-pairs score 1 and the rest 0; two undeclared requests lean towards and away from the claims.
        lean = {"towards": [1.0, 1.0], "away": [-1.0, 1.0]}
        return [[1.0, 0.0] if s in about else lean.get(s.split()[0], [0.0, 1.0]) for s in sentences]

    boundary = w._bearing_boundary(features)
    assert boundary.separable and (boundary.decide_true_above, boundary.decide_false_below) == (0.0, 1.0)
    claim = [w._BEARS_ON[0][1]]
    assert w._bearing_by_meaning("towards the claim", claim, features)[0][0] is True  # above every request not about it
    assert w._bearing_by_meaning("away from it", claim, features)[0][0] is False


def test_canonical_origin_joins_reformatted_copies_and_their_transitive_mirrors():
    from core.epistemics.what_she_has_verified import SINGLE_SOURCE, SUPPORTED, VERIFIED, Attestation, Fact

    claim = "The Shuttle launched in 1981."
    a = Attestation("https://earth.nasa.gov/report", SUPPORTED, source_digest="first",
                    related_urls=("https://example.org/copy",))
    b = Attestation("https://archive.noaa.gov/article", SUPPORTED, source_digest="reformatted",
                    canonical_url="https://example.org/copy#section")
    c = Attestation("https://en.wikipedia.org/wiki/Shuttle", SUPPORTED, source_digest="another format",
                    canonical_url="https://archive.noaa.gov/article")
    assert Fact(claim, [a, b, c]).status == SINGLE_SOURCE
    separate = Attestation(c.url, SUPPORTED, source_digest="independent evidence")
    assert Fact(claim, [a, b, separate]).status == VERIFIED


@pytest.mark.asyncio
async def test_explicit_check_preserves_canonical_ancestry_in_the_verified_store(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from core.epistemics.epistemic_reach import ReachVerdict, _keep_what_a_source_said
    from core.epistemics.searched_sources import OpenSearch
    from core.epistemics.what_she_has_verified import SINGLE_SOURCE, SUPPORTED, VerifiedFacts

    from core.runtime.atomic_writer import flush_writes_behind

    claim = "Mount Everest is 8,849 metres tall."
    agency = "https://www.nasa.gov/original"
    publisher = "https://www.reuters.com/reprinted"
    html = {
        agency: f"<head><title>Original report</title></head><p>{claim}</p>",
        publisher: f'<head><link rel="canonical" href="{agency}"></head><p>{claim} Reprinted today.</p>',
    }

    async def found(*_args):
        return [agency, publisher]

    async def get(url, **_kwargs):
        return SimpleNamespace(ok=True, body_preview=html[url], url=url)

    search = OpenSearch()
    gateway = SimpleNamespace(get=get, policy=SimpleNamespace(reads=lambda _host: True))
    monkeypatch.setattr(search, "found", found)
    store = VerifiedFacts(tmp_path / "facts.json")
    monkeypatch.setattr("core.epistemics.what_she_has_verified.her_verified_facts", lambda: store)
    readings = [reading async for reading in search.material_readings(gateway, ["Everest"], claim)]
    assert len(readings) == 2
    assert readings[0].material_digest != readings[1].material_digest
    assert readings[1].canonical_url == agency
    for reading in readings:
        verdict = ReachVerdict(SUPPORTED, claim, "test", source_url=reading.url, evidence_excerpt=reading.excerpt)
        _keep_what_a_source_said(verdict, reading)
    assert store.get(claim).status == SINGLE_SOURCE
    await asyncio.to_thread(flush_writes_behind)
    assert VerifiedFacts(store.path).get(claim).status == SINGLE_SOURCE


@pytest.mark.asyncio
async def test_redirected_search_hits_keep_one_observed_publisher_after_restart(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace

    from core.epistemics.epistemic_reach import ReachVerdict, _keep_what_a_source_said
    from core.epistemics.searched_sources import OpenSearch
    from core.epistemics.what_she_has_verified import SINGLE_SOURCE, SUPPORTED, VerifiedFacts
    from core.runtime.atomic_writer import flush_writes_behind
    from core.skills.reach_gateway import ReachGateway, ReachPolicy

    claim = "Mount Everest is 8,849 metres tall."
    original = "https://www.nasa.gov/article"
    search_hit = "https://www.reuters.com/reference"
    calls = []

    async def request(method, url, **kwargs):
        assert method == "GET" and kwargs["follow_redirects"] is False
        calls.append(url)
        if url == search_hit:
            return {"status_code": 302, "headers": {"Location": original}, "ok": False}
        return {"status_code": 200, "ok": True, "content": f"<p>{claim}</p>".encode()}

    async def found(*_args):
        return [search_hit, original]

    monkeypatch.setattr("core.skills.reach_gateway.get_network_gateway", lambda: SimpleNamespace(request_async=request))
    gateway = ReachGateway(policy=ReachPolicy(read_hosts=frozenset({"www.nasa.gov", "www.reuters.com"})))
    search = OpenSearch()
    monkeypatch.setattr(search, "found", found)
    store = VerifiedFacts(tmp_path / "facts.json")
    monkeypatch.setattr("core.epistemics.what_she_has_verified.her_verified_facts", lambda: store)

    (reading,) = [item async for item in search.material_readings(gateway, ["Everest"], claim)]
    assert calls == [search_hit, original]
    assert reading.url == original and reading.related_urls == (search_hit,)
    verdict = ReachVerdict(SUPPORTED, claim, "test", source_url=reading.url, evidence_excerpt=reading.excerpt)
    _keep_what_a_source_said(verdict, reading)
    store.attest(claim, original, SUPPORTED, reading.excerpt, source_digest=reading.material_digest)
    await asyncio.to_thread(flush_writes_behind)
    retained = VerifiedFacts(store.path).get(claim)
    assert retained.status == SINGLE_SOURCE
    assert retained.attestations[0].url == original and retained.attestations[0].related_urls == (search_hit,)


def test_inconclusive_material_preserves_lineage_without_casting_a_vote(tmp_path):
    from core.epistemics.what_she_has_verified import INCONCLUSIVE, SINGLE_SOURCE, SUPPORTED, UNSETTLED, VerifiedFacts
    from core.runtime.atomic_writer import flush_writes_behind

    claim = "Mount Everest is 8,849 metres tall."
    original = "https://www.nasa.gov/original"
    bridge = "https://www.noaa.gov/intermediate"
    copy = "https://www.reuters.com/reprint"
    store = VerifiedFacts(tmp_path / "facts.json")
    assert store.attest(claim, bridge, INCONCLUSIVE, source_digest="intermediate", canonical_url=original).status == UNSETTLED
    store.attest(claim, original, SUPPORTED, source_digest="original")
    store.attest(claim, copy, SUPPORTED, source_digest="reprint", canonical_url=bridge)
    flush_writes_behind()

    observed = VerifiedFacts(store.path).get(claim).assessment()
    assert observed.status == SINGLE_SOURCE
    assert tuple(reading.url for reading in observed.basis) == (original,)


def test_old_claim_bound_ratings_remain_history_without_a_deciding_vote(tmp_path):
    import json
    from dataclasses import asdict

    from core.epistemics.what_she_has_verified import SUPPORTED, UNSETTLED, VERIFIED, VerifiedFacts
    from core.runtime.atomic_writer import flush_writes_behind

    path = tmp_path / "verified.json"
    store = VerifiedFacts(path)
    _attest(store, LIGHT, WIKI, SUPPORTED, "account one")
    fact = _attest(store, LIGHT, NASA, SUPPORTED, "account two")
    flush_writes_behind()
    assert fact.status == VERIFIED
    old = [asdict(row) for row in fact.attestations]
    for row in old:
        row.pop("basis_version")
    path.write_text(json.dumps([{"claim": LIGHT, "attestations": old}]))
    reopened = VerifiedFacts(path)
    retained = reopened.get(LIGHT)
    assert retained.status == UNSETTLED
    assert len(retained.attestations) == 2 and all(row.verdict == SUPPORTED for row in retained.attestations)
    _attest(reopened, LIGHT, WIKI, SUPPORTED, "new account one")
    assert _attest(reopened, LIGHT, NASA, SUPPORTED, "new account two").status == VERIFIED
    flush_writes_behind()
    assert VerifiedFacts(path).get(LIGHT).status == VERIFIED


def test_republished_supporting_passage_cannot_corroborate_itself(tmp_path):
    from core.epistemics.what_she_has_verified import SINGLE_SOURCE, SUPPORTED, VERIFIED, VerifiedFacts

    store = VerifiedFacts(tmp_path / "facts.json")
    claim = "The observatory reopened for visitors in June."
    copied = (
        "The observatory reopened for visitors in June after a renovation that repaired the dome, "
        "restored the original telescope, and improved the accessible entrance."
    )
    first = store.attest(claim, "https://science.nasa.gov/notice", SUPPORTED, copied, source_digest="first-page")
    assert first.status == SINGLE_SOURCE
    repost = store.attest(
        claim, "https://www.noaa.gov/notice", SUPPORTED, copied.replace(" after ", "\n after "),
        source_digest="second-page",
    )
    assert repost.status == SINGLE_SOURCE
    new = store.attest(
        claim, "https://en.wikipedia.org/wiki/observatory", SUPPORTED,
        "Public tours resumed in June according to the opening-day schedule.", source_digest="independent-page",
    )
    assert new.status == VERIFIED
