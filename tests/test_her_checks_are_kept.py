"""L10 through her own check (core/epistemics/epistemic_reach.py): every permitted source is read and its verdict
kept; a claim two independent reputable sources support is verified; checked again, it is answered from what she
kept, with nothing fetched."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.unit

CLAIM = "The Eiffel Tower opened in 1889 in Paris."


class _Source:
    def __init__(self, name: str, url: str, evidence: str) -> None:
        self.NAME, self.url, self.evidence, self.asked = name, url, evidence, 0

    def is_permitted(self, _policy) -> bool:
        return True

    async def lookup_material(self, _gateway, _terms, *, claim):
        from core.epistemics.what_she_has_verified import SourceReading

        self.asked += 1
        return SourceReading.from_material(self.evidence, self.url)


def test_an_excerpt_only_adapter_cannot_supply_corroboration():
    from core.epistemics.epistemic_reach import EpistemicReachEngine, check_asked
    from core.epistemics.what_she_has_verified import SINGLE_SOURCE, her_verified_facts

    class ExcerptOnly:
        def is_permitted(self, _policy):
            return True

        async def lookup(self, *_args):
            pytest.fail("A passage without its retrieved material cannot enter verification.")

    original = _Source("reference", "https://en.wikipedia.org/wiki/Eiffel_Tower", CLAIM)
    engine = EpistemicReachEngine(
        gateway=SimpleNamespace(policy=None), sources=[original, ExcerptOnly()],
    )
    assert len(check_asked(CLAIM, timeout_s=5, reach=engine)) == 1
    assert her_verified_facts().get(CLAIM).status == SINGLE_SOURCE


def test_two_independent_sources_verify_a_claim_and_it_is_not_fetched_again():
    from core.epistemics.epistemic_reach import VERDICT_SUPPORTED, EpistemicReachEngine, check_asked
    from core.epistemics.what_she_has_verified import VERIFIED, her_verified_facts

    sources = [_Source("wikipedia", "https://en.wikipedia.org/wiki/Eiffel_Tower",
                       "The Eiffel Tower is a wrought-iron tower in Paris, opened in 1889."),
               _Source("culture ministry", "https://www.culture.gouv.fr/eiffel",
                       "In Paris the Eiffel Tower opened to the public in 1889.")]
    gateway = SimpleNamespace(policy=SimpleNamespace(read_hosts=frozenset(), mutate_hosts=frozenset()))
    engine = EpistemicReachEngine(gateway=gateway, sources=sources)
    first = check_asked(CLAIM, timeout_s=5, reach=engine)
    assert [reading.verdict for reading in first] == [VERDICT_SUPPORTED, VERDICT_SUPPORTED]
    assert [s.asked for s in sources] == [1, 1]
    kept = her_verified_facts().get(CLAIM)
    assert kept.status == VERIFIED and {a.publisher for a in kept.attestations} == {"wikimedia", "culture.gouv.fr"}

    again, = check_asked(CLAIM, timeout_s=5, reach=engine)
    assert again.verdict == VERDICT_SUPPORTED and again.from_retained_readings
    assert [s.asked for s in sources] == [1, 1]  # answered from what she kept: nothing fetched


def test_one_source_alone_is_kept_and_not_verified():
    from core.epistemics.epistemic_reach import VERDICT_SUPPORTED, EpistemicReachEngine, check_asked
    from core.epistemics.what_she_has_verified import SINGLE_SOURCE, her_verified_facts

    source = _Source("wikipedia", "https://en.wikipedia.org/wiki/Eiffel_Tower",
                     "The Eiffel Tower is a wrought-iron tower in Paris, opened in 1889.")
    gateway = SimpleNamespace(policy=SimpleNamespace(read_hosts=frozenset(), mutate_hosts=frozenset()))
    engine = EpistemicReachEngine(gateway=gateway, sources=[source])
    reading, = check_asked(CLAIM, timeout_s=5, reach=engine)
    assert reading.verdict == VERDICT_SUPPORTED and not reading.basis
    assert her_verified_facts().get(CLAIM).status == SINGLE_SOURCE
    check_asked(CLAIM, timeout_s=5, reach=engine)
    assert source.asked == 2  # a single source settles nothing, so it is read again


def test_background_verdict_uses_the_deciding_evidence_even_when_the_first_source_disagrees(monkeypatch):
    from core.epistemics.epistemic_reach import (
        VERDICT_CONTRADICTED, VERDICT_SUPPORTED, EpistemicReachEngine, ReachVerdict, check_asked,
    )

    contrary = _Source("news", "https://www.reuters.com/eiffel", "Report with an incorrect date")
    first = _Source("wiki", "https://en.wikipedia.org/wiki/Eiffel_Tower", "First independent account")
    second = _Source("culture", "https://www.culture.gouv.fr/eiffel", "Second independent account")

    def judge(claim, evidence, url, *, fingerprint):
        verdict = VERDICT_CONTRADICTED if url == contrary.url else VERDICT_SUPPORTED
        return ReachVerdict(verdict, claim, fingerprint, source_url=url, evidence_excerpt=evidence)

    monkeypatch.setattr(EpistemicReachEngine, "judge", staticmethod(judge))
    gateway = SimpleNamespace(policy=SimpleNamespace(read_hosts=frozenset(), mutate_hosts=frozenset()))
    engine = EpistemicReachEngine(gateway=gateway, sources=[contrary, first, second])
    felt = SimpleNamespace(fingerprint="f1", spikes=[])
    assert asyncio.run(engine._verify_async(CLAIM, felt)) is None
    assert not any(source.asked for source in (contrary, first, second))
    assert len(check_asked(CLAIM, timeout_s=5, reach=engine)) == 3
    retained = asyncio.run(engine._verify_async(CLAIM, felt))
    assert retained.verdict == VERDICT_SUPPORTED and retained.from_retained_readings
    assert [reading.url for reading in retained.basis] == [first.url, second.url]
    assert [source.asked for source in (contrary, first, second)] == [1, 1, 1]


def test_what_she_verified_reaches_her_next_turn_on_it():
    from core.brain.what_she_brings_to_a_turn import grounding_she_brings
    from core.epistemics.what_she_has_verified import SUPPORTED, her_verified_facts, source_text_digest

    store = her_verified_facts()
    store.attest(CLAIM, "https://en.wikipedia.org/wiki/Eiffel_Tower", SUPPORTED, source_digest=source_text_digest("account 1"))
    store.attest(CLAIM, "https://www.culture.gouv.fr/eiffel", SUPPORTED, source_digest=source_text_digest("account 2"))
    blocks = grounding_she_brings({}, "When did the Eiffel Tower open in Paris?")
    assert len(blocks) == 1 and CLAIM in blocks[0] and "verified" in blocks[0]
    assert grounding_she_brings({}, "What is a good name for a cat?") == []


class _AllowlistGateway:
    """Stands in for the reach gateway: only allowlisted hosts answer, each with a canned page."""

    def __init__(self, read_hosts: set[str], pages: dict[str, str]) -> None:
        self.policy = SimpleNamespace(read_hosts=frozenset(read_hosts), mutate_hosts=frozenset())
        self.pages, self.asked = pages, []

    async def get(self, url: str, **_kw):
        from urllib.parse import urlparse

        self.asked.append(url)
        if urlparse(url).hostname not in self.policy.read_hosts:
            return SimpleNamespace(ok=False, body_preview="", status=0)
        body = next((page for fragment, page in self.pages.items() if fragment in url), None)
        return SimpleNamespace(ok=body is not None, body_preview=body or "", status=200 if body else 404, url=url)


def test_claim_readers_identify_retrieved_material_before_selecting_passage():
    import json

    from core.epistemics.epistemic_reach import WikipediaSource
    from core.epistemics.searched_sources import OpenSearch
    from core.epistemics.what_she_has_verified import source_text_digest

    address = "https://www.britannica.com/topic/Eiffel-Tower"
    material = f"An account of the exposition. {CLAIM} Two people kept diaries. The diaries are now archived."
    gateway = _AllowlistGateway(
        {"en.wikipedia.org", "html.duckduckgo.com", "www.britannica.com"},
        {
            "action=opensearch": json.dumps(["q", ["Eiffel Tower"], [], []]),
            "prop=extracts": json.dumps({"query": {"pages": {"1": {"extract": material}}}}),
            "html.duckduckgo.com": f'<a class="result__a" href="{address}">Eiffel Tower</a>',
            "britannica.com/topic": f"<html><body><p>{material}</p></body></html>",
        },
    )

    async def read():
        wiki = await WikipediaSource().lookup_material(gateway, ["Eiffel", "Tower"], CLAIM)
        web = [reading async for reading in OpenSearch().material_readings(gateway, ["Eiffel", "Tower"], CLAIM)]
        return wiki, web

    wiki, web = asyncio.run(read())

    assert wiki is not None and len(web) == 1
    for reading in (wiki, *web):
        assert CLAIM in reading.excerpt and reading.excerpt != material
        assert reading.material_digest == source_text_digest(material)


def test_a_reputable_site_on_the_allowlist_is_a_second_publisher_and_a_claim_is_verified():
    import json

    from core.epistemics.epistemic_reach import VERDICT_SUPPORTED, EpistemicReachEngine, check_asked
    from core.epistemics.searched_sources import searched_sources
    from core.epistemics.what_she_has_verified import VERIFIED, her_verified_facts

    britannica = "https://www.britannica.com/topic/Eiffel-Tower"
    pages = {
        "action=opensearch": json.dumps(["q", ["Eiffel Tower"], [], []]),
        "/page/summary/": json.dumps({"extract": "The Eiffel Tower is a wrought-iron tower in Paris, opened in 1889.",
                                      "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Eiffel_Tower"}}}),
        "html.duckduckgo.com": ('<a class="result__a" href="https://www.reddit.com/r/paris/eiffel">Eiffel?</a>'
                                f'<a class="result__a" href="{britannica}">Eiffel Tower | Britannica</a>'),
        "britannica.com/topic": "<html><body><p>The Eiffel Tower, in Paris, was opened in 1889 for the fair.</p></body></html>",
    }
    hosts = {"en.wikipedia.org", "html.duckduckgo.com", "www.britannica.com", "www.reddit.com"}
    gateway = _AllowlistGateway(hosts, pages)
    assert [s.NAME for s in searched_sources(gateway.policy)] == ["searched:open"]

    engine = EpistemicReachEngine(gateway=gateway)
    verdicts = check_asked(CLAIM, timeout_s=5, reach=engine)
    assert any(verdict.verdict == VERDICT_SUPPORTED for verdict in verdicts)
    kept = her_verified_facts().get(CLAIM)
    assert kept.status == VERIFIED and {a.publisher for a in kept.attestations} == {"wikimedia", "britannica.com"}
    from urllib.parse import urlparse

    assert {urlparse(u).hostname for u in gateway.asked} <= gateway.policy.read_hosts  # nothing off the allowlist asked
    assert not any("reddit" in u for u in gateway.asked), "a forum the engine found is not read, allowlisted or not"


def test_with_no_search_engine_allowlisted_a_site_is_not_searched():
    from core.epistemics.searched_sources import searched_sources

    policy = SimpleNamespace(read_hosts=frozenset({"www.britannica.com"}), mutate_hosts=frozenset())
    assert searched_sources(policy) == []


def test_the_operators_reputable_list_admits_its_hosts_and_what_is_under_them_for_reading_only(monkeypatch):
    from core.skills.reach_gateway import ReachPolicy

    monkeypatch.setenv("AURA_REACH_READ_HOSTS", "@reputable,example.org")
    policy = ReachPolicy()
    assert policy.reads("www.cdc.gov") and policy.reads("www.britannica.com") and policy.reads("plato.stanford.edu")
    assert policy.reads("html.duckduckgo.com") and policy.reads("example.org")
    assert not policy.reads("www.reddit.com") and not policy.reads("britannica.com.evil.net")
    assert policy.decide("POST", "www.cdc.gov")[0] is False
    monkeypatch.setenv("AURA_REACH_READ_HOSTS", "en.wikipedia.org")
    assert not ReachPolicy().reads("www.cdc.gov"), "without @reputable the list is not read"


def test_an_explicit_check_reads_past_duplicate_sources():
    from core.epistemics.epistemic_reach import VERDICT_SUPPORTED, EpistemicReachEngine, check_asked
    from core.epistemics.what_she_has_verified import VERIFIED, her_verified_facts

    found = ["https://www.britannica.com/topic/Eiffel-Tower", "https://www.culture.gouv.fr/eiffel",
             "https://www.nationalgeographic.com/eiffel", "https://www.reuters.com/eiffel"]
    page = "<html><body><p>The Eiffel Tower, in Paris, was opened in 1889 for the fair.</p></body></html>"
    independent = "<html><body><p>In 1889, the Eiffel Tower opened to the public in Paris.</p></body></html>"
    pages = {"html.duckduckgo.com": "".join(f'<a class="result__a" href="{u}">Eiffel</a>' for u in found),
             "britannica.com/": page, "culture.gouv.fr/": page, "nationalgeographic.com/": independent, "reuters.com/": page}
    gateway = _AllowlistGateway({"html.duckduckgo.com", "www.britannica.com", "www.culture.gouv.fr",
                                 "www.nationalgeographic.com", "www.reuters.com"}, pages)
    engine = EpistemicReachEngine(gateway=gateway)
    verdicts = check_asked(CLAIM, timeout_s=5, reach=engine)
    assert any(verdict.verdict == VERDICT_SUPPORTED for verdict in verdicts)
    assert her_verified_facts().get(CLAIM).status == VERIFIED
    assert any("nationalgeographic" in u for u in gateway.asked), "the second page was a copy"


def test_a_passage_with_every_word_of_a_claim_that_does_not_state_it_does_not_support_it():
    """LIVE 19 October 2026: "Sydney is the capital of Australia" was held verified by two passages holding every
    word of it. Read by the entailment reader, the passage says otherwise."""
    from core.epistemics.epistemic_reach import (
        VERDICT_CONTRADICTED,
        VERDICT_SUPPORTED,
        EpistemicReachEngine,
    )
    from core.epistemics.how_a_source_reads import how_it_reads

    passage = "Sydney is the capital of the state of New South Wales and the largest city in Australia."
    if how_it_reads(passage, "Sydney is the capital of Australia.") is None:
        pytest.skip("no entailment reader on this machine")
    judged = EpistemicReachEngine.judge("Sydney is the capital of Australia.", passage, "https://en.wikipedia.org/wiki/Sydney")
    assert judged.verdict == VERDICT_CONTRADICTED
    stated = EpistemicReachEngine.judge("Mount Everest is 8,849 metres tall.",
                                        "Mount Everest's elevation of 8,849 m (29,032 ft) was most recently established in 2020.",
                                        "https://en.wikipedia.org/wiki/Mount_Everest")
    assert stated.verdict == VERDICT_SUPPORTED, "stated in other words: elevation for tall, m for metres"


def test_a_figure_rounded_as_the_claim_rounds_it_is_the_claims_figure():
    from core.epistemics.epistemic_reach import _figures_borne_out

    assert _figures_borne_out("Everest is 8,849 metres tall.", "Its elevation is 8,848.86 m.")
    assert not _figures_borne_out("Everest is 8,849 metres tall.", "Its elevation is 8,611 m.")
    assert _figures_borne_out("Pi is about 3.14.", "Pi is 3.14159.") and not _figures_borne_out("Pi is 3.15.", "Pi is 3.14159.")


def test_an_engine_that_finds_too_few_reputable_pages_is_followed_by_the_next(monkeypatch):
    """LIVE 2026-10-20: one engine's answer for the speed of light held no reputable page besides Wikipedia; the same
    search a minute later had NIST's, last of eleven."""
    from core.epistemics.searched_sources import OpenSearch
    from core.skills import looking_it_up

    def listing(*urls):
        return lambda _text: [("result", url) for url in urls]

    monkeypatch.setattr(looking_it_up, "ENGINES", (
        ("first", "https://first.test/?q={q}", listing("https://en.wikipedia.org/wiki/Eiffel_Tower",
                                                      "https://www.reddit.com/r/paris/eiffel")),
        ("second", "https://second.test/?q={q}", listing("https://www.britannica.com/topic/Eiffel-Tower",
                                                        "https://www.culture.gouv.fr/eiffel")),
        ("third", "https://third.test/?q={q}", listing("https://www.nationalgeographic.com/eiffel"))))
    gateway = _AllowlistGateway({"first.test", "second.test", "third.test", "en.wikipedia.org", "www.britannica.com",
                                 "www.culture.gouv.fr", "www.nationalgeographic.com"},
                                {"first.test": "<html/>", "second.test": "<html/>", "third.test": "<html/>"})
    found = asyncio.run(OpenSearch().found(gateway, ["eiffel", "tower"], CLAIM))
    assert "https://www.britannica.com/topic/Eiffel-Tower" in found and "https://www.culture.gouv.fr/eiffel" in found
    assert not any("third.test" in url for url in gateway.asked), "two of standing besides Wikipedia: no third engine"


def test_a_dictionarys_entry_for_a_word_of_the_claim_is_not_read_for_it():
    """LIVE 2026-10-20: searched for the speed of light, an engine gave the entries for "exactly" in two dictionaries."""
    from core.epistemics.searched_sources import _a_words_entry

    claim = "the speed of light in a vacuum is exactly 299,792,458 metres per second"
    assert _a_words_entry("https://www.merriam-webster.com/dictionary/exactly", claim)
    assert _a_words_entry("https://dictionary.cambridge.org/dictionary/english/exactly", claim)
    assert not _a_words_entry("https://physics.nist.gov/cgi-bin/cuu/Value?c", claim)
    assert not _a_words_entry("https://www.merriam-webster.com/dictionary/exactly", "'exactly' means precisely")


def test_her_ordinary_app_reads_the_reputable_sources():
    """Bryan's standing yes, 10 November 2026: launched as he launches her, she may read the reputable list, its
    search engines among them. LIVE 12 November her app, started by Aura.app's own launcher, which runs aura_main.py
    directly, read nothing when asked to check a claim: the yes lived only in launch_aura.sh. It is set where every
    launch passes, and a value something else set still wins."""
    import ast
    from pathlib import Path

    from core.runtime.standing_defaults import STANDING_DEFAULTS, apply_standing_defaults

    env: dict[str, str] = {}
    apply_standing_defaults(env)
    assert "@reputable" in env["AURA_REACH_READ_HOSTS"].split(",") and env["AURA_EPISTEMIC_REACH"] == "1"
    chosen = {"AURA_REACH_READ_HOSTS": "en.wikipedia.org"}
    apply_standing_defaults(chosen)
    assert chosen["AURA_REACH_READ_HOSTS"] == "en.wikipedia.org"

    root = Path(__file__).resolve().parents[1]
    main = ast.parse((root / "aura_main.py").read_text(encoding="utf-8"))
    called = [n for n in main.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)
              and getattr(n.value.func, "id", "") == "apply_standing_defaults"]
    assert called, "aura_main.py applies the standing defaults at module level, before anything reads them"
    shell = (root / "launch_aura.sh").read_text(encoding="utf-8")
    assert not any(f"{name}:=" in shell for name in STANDING_DEFAULTS), "one owner: launch_aura.sh defers to it"


def test_an_engine_is_asked_the_claim_as_it_was_said_first_and_a_challenge_is_not_an_answer(monkeypatch):
    """LIVE 2026-11-10: asked "speed light vacuum exactly 299,792,458 metres second" an engine gave content farms, and
    asked the sentence, Britannica and NIST; then DuckDuckGo answered 202 with a challenge for a human, which was read as
    a search that found nothing."""
    from urllib.parse import parse_qs, urlparse

    from core.epistemics.searched_sources import OpenSearch
    from core.skills import looking_it_up

    challenge = ("<html><body>Unfortunately, bots use DuckDuckGo too. Please complete the following challenge to "
                 "confirm this search was made by a human.</body></html>")
    monkeypatch.setattr(looking_it_up, "ENGINES", (
        ("asks", "https://asks.test/?q={q}", lambda _text: [("result", "https://www.britannica.com/x")]),
        ("answers", "https://answers.test/?q={q}", lambda _text: [("result", "https://www.nist.gov/c"),
                                                                  ("result", "https://www.britannica.com/c")])))
    gateway = _AllowlistGateway({"asks.test", "answers.test", "www.britannica.com", "www.nist.gov"},
                                {"asks.test": challenge, "answers.test": "<html/>"})
    claim = "the speed of light in a vacuum is exactly 299,792,458 metres per second"
    found = asyncio.run(OpenSearch().found(gateway, ["speed", "light"], claim))
    assert "https://www.britannica.com/x" not in found  # what a challenge page lists is not read as results
    assert found == ["https://www.nist.gov/c", "https://www.britannica.com/c"]
    first_answered = next(url for url in gateway.asked if "answers.test" in url)
    assert parse_qs(urlparse(first_answered).query)["q"] == [claim]


def test_what_a_request_bears_on_is_worked_out_off_her_event_loop(monkeypatch):
    """Lockdep, 15 November 2026: her desktop turn held the encoder's lock 127 ms on her event loop, judging what the
    request bore on."""
    import asyncio
    import threading

    from core.brain import what_she_brings_to_a_turn as brings

    ran_on: list[int] = []

    def judged(context, request):
        ran_on.append(threading.get_ident())
        return ["a checked fact"]

    monkeypatch.setattr(brings, "grounding_she_brings", judged)

    async def her_turn():
        return threading.get_ident(), await brings.grounding_she_brings_off_the_loop({}, "how fast is light?")

    loop_thread, blocks = asyncio.run(her_turn())

    assert blocks == ["a checked fact"]
    assert ran_on and ran_on[0] != loop_thread
