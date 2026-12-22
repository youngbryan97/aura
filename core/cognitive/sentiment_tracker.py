"""core/cognitive/sentiment_tracker.py

The tone of a text, from a word list and the operating system's language framework.

One part of her still uses it: core/brain/inference_feedback.py, which weighs
the tone of a draft of hers against what she feels. What a person expresses is
read by her own reader (core/kernel/turn_door.py, what_they_expressed), which has the
direction right on 1,249 of 1,400 held-out comments where this has 668.
"""
from __future__ import annotations

import logging
import math
import platform
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

logger = logging.getLogger("Aura.SentimentTracker")

__all__ = [
    "TextSentimentEvidence",
    "analyze_text_sentiment",
]


# ---------------------------------------------------------------------------
# What was read, and from what
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TextSentimentEvidence:
    """Stateless, provenance-bearing valence evidence for one text.

    ``grounded`` means the score came from a supported local semantic model or
    from explicit contextual lexical evidence.  Callers that can durably alter
    state must check it; ``0.0`` alone is not evidence of neutrality.
    """

    valence: float
    grounded: bool
    method: str
    backend_identity: str
    evidence_units: int
    total_units: int
    coverage: float
    truncated: bool = False
    reason: str = ""

    def as_dict(self) -> dict[str, object]:
        return {
            "valence": round(self.valence, 4),
            "grounded": self.grounded,
            "method": self.method,
            "backend_identity": self.backend_identity,
            "evidence_units": self.evidence_units,
            "total_units": self.total_units,
            "coverage": round(self.coverage, 4),
            "truncated": self.truncated,
            "reason": self.reason,
        }


# ---------------------------------------------------------------------------
# Built-in AFINN-style lexicon (~250 high-signal words)
# ---------------------------------------------------------------------------
# Valence scores: negative = bad, positive = good, magnitude = intensity.
# Range roughly -5 to +5. Words chosen for high signal in chat contexts.

_LEXICON: dict[str, float] = {
    # --- strongly negative (-5 to -3) ---
    "abandon": -3, "abhor": -4, "abuse": -4, "agony": -4, "annihilate": -4,
    "appalling": -4, "assault": -4, "atrocious": -5, "awful": -3, "bastard": -5,
    "betray": -4, "bitter": -3, "brutal": -4, "catastrophe": -4, "crap": -3,
    "cruel": -4, "damn": -3, "dead": -3, "destroy": -4, "despair": -4,
    "despise": -4, "devastating": -4, "disaster": -4, "disgusting": -4,
    "dreadful": -4, "enemy": -3, "enrage": -4, "evil": -4, "fail": -3,
    "failure": -3, "fatal": -4, "fear": -3, "filthy": -3, "fool": -3,
    "fraud": -4, "furious": -4, "grief": -4, "grim": -3, "gross": -3,
    "guilt": -3, "harm": -3, "hate": -4, "hatred": -5, "hell": -3,
    "helpless": -3, "horrible": -4, "horrify": -4, "hostile": -3, "hurt": -3,
    "idiot": -4, "ignorant": -3, "incompetent": -3, "infuriate": -4,
    "insult": -3, "irritate": -3, "jerk": -3, "kill": -4, "livid": -4,
    "loathe": -4, "lonely": -3, "lose": -3, "lousy": -3, "miserable": -4,
    "moron": -4, "murder": -5, "nasty": -3, "negate": -3, "nightmare": -4,
    "obnoxious": -3, "offend": -3, "outrage": -4, "pain": -3, "panic": -3,
    "pathetic": -3, "piss": -3, "poison": -3, "pollute": -3, "poor": -2,
    "rage": -4, "reject": -3, "repulsive": -4, "resent": -3, "rotten": -3,
    "rude": -3, "ruin": -3, "sad": -2, "scam": -4, "scare": -3,
    "scream": -3, "selfish": -3, "shit": -4, "shock": -2, "sick": -2,
    "slaughter": -5, "sorrow": -3, "spam": -3, "stupid": -3, "suck": -3,
    "suffer": -3, "terrible": -4, "terrify": -4, "threat": -3, "toxic": -4,
    "tragic": -4, "trash": -3, "ugly": -3, "unacceptable": -3, "unfair": -3,
    "unfortunate": -2, "unhappy": -2, "upset": -2, "useless": -3, "vile": -4,
    "violent": -4, "waste": -3, "weak": -2, "wicked": -3, "worse": -3,
    "worst": -4, "worthless": -4, "wrong": -2, "wtf": -4,

    # --- mildly negative (-2 to -1) ---
    "annoying": -2, "anxious": -2, "awkward": -2, "bad": -2, "bland": -1,
    "bored": -2, "boring": -2, "broken": -2, "bug": -2, "busy": -1,
    "complain": -2, "complex": -1, "concern": -1, "confuse": -2,
    "confused": -2, "confusing": -2, "crash": -2, "criticism": -2,
    "delay": -2, "difficult": -2, "disappoint": -2, "disappointed": -2,
    "disconnect": -2, "doubt": -2, "downgrade": -2, "drag": -1, "dull": -2,
    "error": -2, "exhausted": -2, "expensive": -2, "frustrate": -2,
    "frustrated": -2, "frustrating": -2, "glitch": -2, "hard": -1,
    "hassle": -2, "headache": -2, "hesitant": -1, "ignore": -2,
    "impatient": -2, "impossible": -2, "inconvenient": -2, "lag": -2,
    "limited": -1, "mediocre": -2, "mess": -2, "missing": -2, "mundane": -1,
    "nah": -1, "negative": -2, "nope": -1, "nothing": -1, "outdated": -2,
    "overpriced": -2, "overwhelmed": -2, "problem": -2, "questionable": -1,
    "regret": -2, "risk": -1, "rough": -2, "slow": -2, "sluggish": -2,
    "struggle": -2, "stuck": -2, "tedious": -2, "tired": -2, "trouble": -2,
    "unclear": -1, "uncomfortable": -2, "underwhelming": -2,
    "unexpected": -1, "unfamiliar": -1, "unfortunately": -2, "unhelpful": -2,
    "unreliable": -2, "unsure": -1, "wait": -1, "worried": -2, "worry": -2,

    # --- mildly positive (+1 to +2) ---
    "accept": 1, "accessible": 1, "adequate": 1, "agree": 1, "alright": 1,
    "approve": 2, "assist": 2, "better": 2, "calm": 2, "capable": 2,
    "certain": 1, "clean": 2, "clear": 2, "comfortable": 2, "convenient": 2,
    "cool": 2, "correct": 2, "decent": 2, "easy": 2, "effective": 2,
    "efficient": 2, "enjoy": 2, "fair": 2, "familiar": 1, "fine": 1,
    "fix": 1, "fixed": 2, "flexible": 2, "friendly": 2, "fun": 2,
    "generous": 2, "gentle": 2, "glad": 2, "good": 2, "grateful": 2,
    "handy": 2, "happy": 2, "healthy": 2, "helpful": 2, "honest": 2,
    "hope": 2, "improve": 2, "improved": 2, "informative": 2, "innovative": 2,
    "inspire": 2, "interest": 1, "interesting": 2, "intuitive": 2, "joy": 2,
    "keen": 2, "kind": 2, "learn": 1, "light": 1, "like": 2, "lively": 2,
    "logical": 1, "love": 2, "lucky": 2, "meaningful": 2, "neat": 2,
    "nice": 2, "ok": 1, "okay": 1, "open": 1, "optimistic": 2,
    "organized": 2, "patient": 2, "peace": 2, "pleasant": 2, "pleased": 2,
    "polite": 2, "positive": 2, "practical": 1, "pretty": 1, "progress": 2,
    "promise": 2, "proper": 1, "proud": 2, "quick": 2, "quiet": 1,
    "ready": 1, "recommend": 2, "relax": 2, "reliable": 2, "respect": 2,
    "responsive": 2, "safe": 2, "satisfy": 2, "secure": 2, "simple": 2,
    "sincere": 2, "smart": 2, "smooth": 2, "solid": 2, "solution": 2,
    "stable": 2, "straightforward": 2, "strong": 2, "succeed": 2,
    "success": 2, "support": 2, "sweet": 2, "swift": 2, "thankful": 2,
    "thanks": 2, "thank": 2, "thoughtful": 2, "tidy": 1, "top": 1,
    "trust": 2, "understand": 2, "upgrade": 2, "useful": 2, "valuable": 2,
    "welcome": 2, "well": 1, "win": 2, "wise": 2, "wonderful": 2,
    "work": 1, "works": 2, "yes": 1, "yep": 1, "yeah": 1,

    # --- strongly positive (+3 to +5) ---
    "amazing": 4, "awesome": 4, "beautiful": 3, "best": 3, "blessed": 3,
    "bliss": 4, "brilliant": 4, "celebrate": 3, "champion": 3, "charming": 3,
    "cherish": 3, "delight": 3, "ecstatic": 5, "elegant": 3, "epic": 3,
    "euphoria": 5, "excellent": 4, "exceptional": 4, "excited": 3,
    "exciting": 3, "extraordinary": 4, "fabulous": 4, "fantastic": 4,
    "flawless": 4, "genius": 4, "glorious": 4, "gorgeous": 4, "graceful": 3,
    "grand": 3, "great": 3, "greatest": 4, "heavenly": 4, "heroic": 3,
    "hilarious": 3, "ideal": 3, "impressive": 3, "incredible": 4,
    "magnificent": 4, "marvelous": 4, "masterpiece": 5, "miracle": 4,
    "outstanding": 4, "paradise": 4, "perfect": 4, "phenomenal": 4,
    "remarkable": 3, "sensational": 4, "spectacular": 4, "splendid": 3,
    "stellar": 4, "stunning": 4, "superb": 4, "superior": 3, "supreme": 3,
    "terrific": 4, "thrilled": 4, "thrilling": 4, "top-notch": 4,
    "tremendous": 4, "triumph": 4, "ultimate": 3, "unbelievable": 3,
    "victorious": 3, "wow": 4,
}

# Negation words that flip valence of the next word
_NEGATORS: set[str] = {
    "not", "no", "never", "neither", "nobody", "nothing", "nowhere",
    "nor", "cannot", "can't", "won't", "don't", "didn't", "doesn't",
    "isn't", "aren't", "wasn't", "weren't", "hardly", "barely",
    "scarcely", "seldom", "without",
}

# Intensifiers that amplify the next word's valence
_INTENSIFIERS: dict[str, float] = {
    "very": 1.4, "really": 1.4, "extremely": 1.6, "incredibly": 1.6,
    "absolutely": 1.5, "totally": 1.4, "utterly": 1.5, "completely": 1.4,
    "super": 1.4, "so": 1.3, "highly": 1.4, "deeply": 1.4,
    "truly": 1.3, "especially": 1.3, "particularly": 1.3,
}

# Diminishers that weaken the next word's valence
_DIMINISHERS: dict[str, float] = {
    "slightly": 0.5, "somewhat": 0.6, "barely": 0.4, "hardly": 0.4,
    "sort of": 0.6, "kind of": 0.6, "a bit": 0.6, "a little": 0.6,
    "fairly": 0.7, "rather": 0.7, "mildly": 0.5,
}

_CONTRAST_BOUNDARIES: set[str] = {
    "but", "however", "although", "though", "yet", "except", "nevertheless",
}

_NATIVE_SENTIMENT_MAX_CHARS = 32_768
_NATIVE_SENTIMENT_CHUNK_CHARS = 2_048
_NATIVE_SENTIMENT_MIN_COVERAGE = 0.80


# Sarcasm phrase patterns (compiled once)
_SARCASM_PATTERNS: list[re.Pattern] = [
    re.compile(r'"sure"', re.IGNORECASE),
    re.compile(r'"great"', re.IGNORECASE),
    re.compile(r'"thanks"', re.IGNORECASE),
    re.compile(r'"fine"', re.IGNORECASE),
    re.compile(r'"perfect"', re.IGNORECASE),
    re.compile(r'"wonderful"', re.IGNORECASE),
    re.compile(r'"amazing"', re.IGNORECASE),
    re.compile(r'\boh great\b', re.IGNORECASE),
    re.compile(r'\boh wow\b', re.IGNORECASE),
    re.compile(r'\boh sure\b', re.IGNORECASE),
    re.compile(r'\boh perfect\b', re.IGNORECASE),
    re.compile(r'\byeah right\b', re.IGNORECASE),
    re.compile(r'\bsure+\.{2,}', re.IGNORECASE),       # sure... / sureeee...
    re.compile(r'\bthanks a lot\b', re.IGNORECASE),
    re.compile(r'\bvery helpful\b\.*$', re.IGNORECASE), # trailing "very helpful."
    re.compile(r'/s\b'),                                 # explicit sarcasm tag
]


# Pre-compiled regex for tokenizing text into words
_WORD_RE = re.compile(r"[a-z'\-]+", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> list[str]:
    """Split text into lowercase word tokens."""
    return [m.group().lower() for m in _WORD_RE.finditer(text)]


def _clamp(value: float, lo: float, hi: float) -> float:
    """Clamp a value to [lo, hi]."""
    return max(lo, min(hi, value))


def _compute_contextual_lexicon_valence(tokens: list[str]) -> tuple[float, int, int]:
    """Score text valence from the lexicon, respecting negation and intensifiers.

    Negation remains active for up to three content tokens and ends at an
    explicit contrast boundary.  This handles constructions such as ``not
    remotely safe, but stable`` without allowing the negation to leak into the
    second clause.  Returns ``(valence, scored_terms, negated_terms)``.
    """
    if not tokens:
        return 0.0, 0, 0

    total = 0.0
    count = 0
    negated_count = 0
    negation_budget = 0
    intensity_multiplier = 1.0

    for token in tokens:
        if token in _CONTRAST_BOUNDARIES:
            negation_budget = 0
            intensity_multiplier = 1.0
            continue

        if token in _NEGATORS:
            negation_budget = 3
            continue

        if token in _INTENSIFIERS:
            intensity_multiplier = _INTENSIFIERS[token]
            continue

        if token in _DIMINISHERS:
            intensity_multiplier = _DIMINISHERS[token]
            continue

        score = _LEXICON.get(token, 0.0)
        if score != 0.0:
            score *= intensity_multiplier
            if negation_budget > 0:
                score *= -0.75  # Negation flips but slightly weaker
                negated_count += 1
            total += score
            count += 1
            negation_budget = 0
        elif negation_budget > 0:
            negation_budget -= 1

        # Intensity modifies one scored or intervening content token only.
        intensity_multiplier = 1.0

    if count == 0:
        return 0.0, 0, 0

    # Normalize: average score mapped to [-1, 1] via tanh-like compression
    raw = total / count
    # Compress with a soft sigmoid so extreme texts don't saturate instantly
    return _clamp(math.tanh(raw / 3.0), -1.0, 1.0), count, negated_count


def _detect_sarcasm(text: str) -> float:
    """Return a sarcasm confidence score in [0, 1].

    Checks for air-quoted positive words, classic sarcastic phrases,
    and excessive punctuation after neutral/positive words.
    """
    hits = 0
    for pat in _SARCASM_PATTERNS:
        if pat.search(text):
            hits += 1

    # Excessive punctuation after words (e.g., "great!!!", "fine...")
    if re.search(r'\b\w+[!]{3,}', text):
        hits += 1
    if re.search(r'\b\w+\.{3,}', text):
        hits += 0.5

    # Ellipsis at end of short messages is suspicious
    stripped = text.strip()
    if stripped.endswith("...") and len(stripped) < 40:
        hits += 0.5

    return _clamp(hits / 3.0, 0.0, 1.0)


def _bounded_sentiment_chunks(text: str) -> tuple[list[str], int, bool]:
    """Return bounded local-model chunks without splitting through words."""
    normalized = unicodedata.normalize("NFKC", text or "").strip()
    if not normalized:
        return [], 0, False
    truncated = len(normalized) > _NATIVE_SENTIMENT_MAX_CHARS
    bounded = normalized[:_NATIVE_SENTIMENT_MAX_CHARS]
    chunks: list[str] = []
    cursor = 0
    while cursor < len(bounded):
        end = min(len(bounded), cursor + _NATIVE_SENTIMENT_CHUNK_CHARS)
        if end < len(bounded):
            boundary = max(
                bounded.rfind("\n", cursor, end),
                bounded.rfind(". ", cursor, end),
                bounded.rfind("! ", cursor, end),
                bounded.rfind("? ", cursor, end),
                bounded.rfind(" ", cursor, end),
            )
            if boundary > cursor:
                end = boundary + 1
        chunk = bounded[cursor:end].strip()
        if chunk:
            chunks.append(chunk)
        cursor = max(end, cursor + 1)
    return chunks, len(normalized), truncated


def _score_with_apple_natural_language(text: str) -> tuple[float | None, str, str]:
    """Score one chunk and identify its language with Apple's local models."""
    try:
        from NaturalLanguage import (  # type: ignore[import-not-found]
            NLLanguageRecognizer,
            NLTagger,
            NLTagSchemeSentimentScore,
            NLTokenUnitParagraph,
        )

        tagger = NLTagger.alloc().initWithTagSchemes_([NLTagSchemeSentimentScore])
        tagger.setString_(text)
        raw = tagger.tagAtIndex_unit_scheme_tokenRange_(
            0,
            NLTokenUnitParagraph,
            NLTagSchemeSentimentScore,
            None,
        )
        score = float(raw)
        if not math.isfinite(score):
            return None, "", "native_non_finite"
        language = str(NLLanguageRecognizer.dominantLanguageForString_(text) or "")
        return _clamp(score, -1.0, 1.0), language, ""
    except (ImportError, AttributeError):
        return None, "", "native_unavailable"
    except (TypeError, ValueError):
        # Apple's classifier returns labels such as ``Other`` when the text or
        # language is outside the model's supported sentiment surface.
        return None, "", "native_unsupported"
    except (RuntimeError, OSError) as exc:
        return None, "", f"native_failed:{type(exc).__name__}"


@lru_cache(maxsize=8)
def _neutral_baseline_for_language(language: str) -> float | None:
    """Measure the local model's language-specific neutral offset once.

    Apple's English model on current macOS releases can assign a sizeable
    negative before neutral technical prose. Subtracting a measured neutral
    anchor prevents that backend prior from masquerading as output valence.
    Unknown languages remain uncalibrated and are handled conservatively.
    """
    anchors = {
        "en": "This is a factual statement.",
        "es": "Esta es una afirmacion factual.",
        "fr": "Ceci est une declaration factuelle.",
        "de": "Dies ist eine sachliche Aussage.",
    }
    anchor = anchors.get(language)
    if anchor is None:
        return None
    score, detected_language, _reason = _score_with_apple_natural_language(anchor)
    if score is None or detected_language != language:
        return None
    return score


def analyze_text_sentiment(text: str) -> TextSentimentEvidence:
    """Return bounded local semantic valence evidence without mutating history.

    The primary path is Apple's on-device learned Natural Language model.  No
    prompt, response, or score crosses a network boundary.  A contextual
    negation/intensity/sarcasm analyzer is the portable fallback.  When neither
    path observes evidence, the function explicitly abstains rather than
    manufacturing neutral sentiment.
    """
    if not isinstance(text, str) or not text.strip():
        return TextSentimentEvidence(
            valence=0.0,
            grounded=False,
            method="unavailable",
            backend_identity="none",
            evidence_units=0,
            total_units=0,
            coverage=0.0,
            reason="empty_or_invalid_text",
        )

    chunks, _total_chars, truncated = _bounded_sentiment_chunks(text)
    tokens = _tokenize(text[:_NATIVE_SENTIMENT_MAX_CHARS])
    contextual_valence, scored_terms, _negated_terms = _compute_contextual_lexicon_valence(
        tokens
    )
    sarcasm = _detect_sarcasm(text[:_NATIVE_SENTIMENT_MAX_CHARS])
    if sarcasm > 0.3 and contextual_valence > 0:
        contextual_valence = _clamp(-contextual_valence * sarcasm, -1.0, 1.0)

    weighted_score = 0.0
    supported_chars = 0
    supported_chunks = 0
    native_languages: set[str] = set()
    native_reason = "native_unavailable"
    for chunk in chunks:
        score, language, reason = _score_with_apple_natural_language(chunk)
        if score is None:
            native_reason = reason or native_reason
            continue
        supported_chars += len(chunk)
        supported_chunks += 1
        weighted_score += score * len(chunk)
        if language:
            native_languages.add(language)

    analyzed_chars = sum(len(chunk) for chunk in chunks)
    native_coverage = supported_chars / max(1, analyzed_chars)
    native_complete = (
        supported_chars > 0
        and native_coverage >= _NATIVE_SENTIMENT_MIN_COVERAGE
        and not truncated
    )
    raw_native_valence = (
        _clamp(weighted_score / supported_chars, -1.0, 1.0)
        if supported_chars
        else 0.0
    )
    native_valence = raw_native_valence
    if native_languages == {"en"}:
        neutral_baseline = _neutral_baseline_for_language("en")
        if neutral_baseline is None:
            native_complete = False
            native_reason = "native_neutral_calibration_unavailable"
        else:
            native_valence = _clamp(raw_native_valence - neutral_baseline, -1.0, 1.0)
    non_english_native = bool(native_languages) and "en" not in native_languages
    if native_complete and non_english_native:
        return TextSentimentEvidence(
            valence=native_valence,
            grounded=True,
            method="apple_natural_language_sentiment_v1",
            backend_identity=(
                f"macos:{platform.mac_ver()[0] or 'unknown'}:"
                f"{','.join(sorted(native_languages))}"
            ),
            evidence_units=supported_chunks,
            total_units=len(chunks),
            coverage=native_coverage,
            truncated=False,
        )

    if native_complete and scored_terms > 0:
        conflict = (
            native_valence * contextual_valence < 0.0
            and abs(native_valence) >= 0.1
            and abs(contextual_valence) >= 0.1
        )
        if conflict:
            return TextSentimentEvidence(
                valence=0.0,
                grounded=False,
                method="conflicting_semantic_evidence",
                backend_identity=(
                    f"macos:{platform.mac_ver()[0] or 'unknown'}:"
                    "aura_contextual_lexicon_v2"
                ),
                evidence_units=supported_chunks + scored_terms,
                total_units=len(chunks) + len(tokens),
                coverage=min(native_coverage, scored_terms / max(1, len(tokens))),
                reason="native_contextual_polarity_conflict",
            )
        consensus = _clamp(
            native_valence * 0.65 + contextual_valence * 0.35,
            -1.0,
            1.0,
        )
        return TextSentimentEvidence(
            valence=consensus,
            grounded=True,
            method="semantic_context_consensus_v1",
            backend_identity=(
                f"macos:{platform.mac_ver()[0] or 'unknown'}:"
                "aura_contextual_lexicon_v2"
            ),
            evidence_units=supported_chunks + scored_terms,
            total_units=len(chunks) + len(tokens),
            coverage=min(native_coverage, scored_terms / max(1, len(tokens))),
            truncated=False,
        )

    if scored_terms > 0 and not truncated:
        return TextSentimentEvidence(
            valence=contextual_valence,
            grounded=True,
            method="contextual_lexicon_sentiment_v2",
            backend_identity="aura_contextual_lexicon_v2",
            evidence_units=scored_terms,
            total_units=len(tokens),
            coverage=scored_terms / max(1, len(tokens)),
            truncated=False,
            reason=native_reason,
        )

    if native_complete:
        return TextSentimentEvidence(
            valence=0.0,
            grounded=False,
            method="unavailable",
            backend_identity=f"macos:{platform.mac_ver()[0] or 'unknown'}",
            evidence_units=supported_chunks,
            total_units=len(chunks),
            coverage=native_coverage,
            reason="native_english_requires_contextual_support",
        )

    return TextSentimentEvidence(
        valence=0.0,
        grounded=False,
        method="unavailable",
        backend_identity="none",
        evidence_units=0,
        total_units=len(tokens),
        coverage=0.0,
        truncated=truncated,
        reason="input_truncated" if truncated else native_reason,
    )
