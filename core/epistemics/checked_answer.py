"""Exact answers with the deciding readings attached to the question."""
from __future__ import annotations

import re
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import date
from typing import TYPE_CHECKING, Any, Literal
from unicodedata import normalize

from core.epistemics.what_she_has_verified import _ARITHMETIC_SOURCE

if TYPE_CHECKING:
    from core.cognition.floor_execution import FloorAnswer
    from core.epistemics.what_she_has_verified import Attestation, SourceReading

_FLOOR_ADDRESS = "program:floor/"
_CALCULATION_ADDRESS = "program:exact-rational-calculation"
_SPECIALIST_ADDRESS = "program:registered-specialist/"
_RETAINED_FACT_SCHEMA = "aura.retained_fact_reading.v1"
_PUBLICATION_SCHEMA = "aura.publication_claim.v1"
_PASSAGE_LIMIT = 9_000


#: What stands in brackets inside a sentence: how a name is said, its plural, a footnote's number.
_ASIDE = re.compile(r"\([^()\[\]]*\)|\[[^()\[\]]*\]")
#: Space before a mark that closes or parts what stands before it, or before the "'s" of a name a page has set as a link.
_BEFORE_A_MARK = re.compile(r"(?<=\S)\s+(?=[,.;:!?](?:\s|$)|['’]s\b)")


def _past_asides(text: str) -> tuple[str, list[int]]:
    """``text`` without its asides in brackets or the space a page leaves before a mark ("Pablo Picasso ."), and where each
    character left stood in it."""
    while (blanked := _ASIDE.sub(lambda aside: " " * len(aside.group()), text)) != text:
        text = blanked
    loose = {at for gap in _BEFORE_A_MARK.finditer(text) for at in range(*gap.span())}
    places = [at for at, char in enumerate(text) if at not in loose and (not char.isspace() or at == 0 or not text[at - 1].isspace())]
    return "".join(" " if text[at].isspace() else text[at] for at in places), places


def publication_assertions(text: str, *, exact: str = "", containing: str = "") -> Iterator[Any]:
    """Read source assertions while preserving quotation boundaries."""
    return (sentence for sentence, _published in published_assertions(text, exact=exact, containing=containing))


def published_assertions(
    text: str, *, exact: str = "", containing: str = "", past_asides: bool = False,
) -> Iterator[tuple[Any, str]]:
    """Each assertion of a source, parsed, and its words as published. ``past_asides`` parses a sentence without what it
    has in brackets: "Granite (/ˈɡræn.ɪt/, GRAN-it) is a rock" was cut in two at the full stop inside them."""
    from core.language.english_grammar import parse
    from core.language.typography import quotation_spans

    material = normalize("NFC", text)
    quotations = quotation_spans(material, include_unclosed=True)
    start = 0
    passage = material[:_PASSAGE_LIMIT]
    # A specific sentence may be wrapped across lines in the source.
    blocks = (passage,) if exact else passage.splitlines(keepends=True)
    for block in blocks:
        offset, start = start, start + len(block)
        if not block.strip() or (exact and exact not in " ".join(block.split())) or (containing and containing.lower() not in block.lower()):
            continue
        read, places = _past_asides(block) if past_asides else (block, None)
        document = parse(read)
        if document is None:
            continue
        truncated_end = (
            offset + len(block.rstrip())
            if start == _PASSAGE_LIMIT and len(material) > start and not block.endswith(("\n", "\r")) else None
        )
        for sentence in document.sents:
            begins, ends = sentence.start_char, sentence.end_char
            if places is not None:
                begins, ends = places[begins], places[ends - 1] + 1
            begins, ends = offset + begins, offset + ends
            if truncated_end is not None and ends >= truncated_end:
                continue
            if any(low < ends and begins < high for low, high in quotations):
                continue
            if exact and " ".join(sentence.text.split()) != exact:
                continue
            yield sentence, " ".join(material[begins:ends].split())


@dataclass(frozen=True, slots=True)
class Reading:
    address: str
    digest: str
    excerpt: str = ""
    read_on: str = ""
    artifact: dict[str, Any] | None = None

    def supports(self, question: str) -> bool:
        return bool(self.address and self.digest) and (
            not self.address.startswith(_FLOOR_ADDRESS) or self._floor_answer(question) is not None
        )

    def _floor_answer(self, question: str) -> str | None:
        from core.cognition.floor_problem import (
            FloorProblemRequest,
            floor_proof_outcome,
            floor_receipt_matches,
        )
        from core.cognition.floor_result_text import floor_result_text
        from core.cognition.floor_source import floor_problem_from_message

        artifact = self.artifact
        if (not isinstance(artifact, dict) or artifact.get("receipt_sha256") != self.digest
                or not self.digest or self.address != _FLOOR_ADDRESS + self.digest
                or artifact.get("status") not in ("proved", "refuted")):
            return None
        source = floor_problem_from_message(question)
        if source is None:
            return None
        try:
            request = FloorProblemRequest.model_validate_json(source.data)
            if floor_receipt_matches(artifact, request):
                outcome = floor_proof_outcome(request, artifact)
                if outcome.complete:
                    return floor_result_text(request, artifact, outcome)
        except (KeyError, TypeError, ValueError, RecursionError):
            return None
        return None


@dataclass(frozen=True, slots=True)
class AnswerEvidence:
    """An answer and the readings that establish it for one exact question."""

    question: str
    answer: str
    readings: tuple[Reading, ...]
    valid_on: str = ""
    # Optional exact candidate value, distinct from the answer's explanation.
    candidate: str = ""
    claim_value: Literal["holds", "refuted"] | None = None

    def is_closed_computation(self) -> bool:
        """Whether the reading stands on fixed inputs whose answer cannot age."""
        return not self.valid_on and bool(self.readings) and all(
            reading.address in {_ARITHMETIC_SOURCE, _CALCULATION_ADDRESS}
            or reading.address.startswith((_FLOOR_ADDRESS, _SPECIALIST_ADDRESS))
            for reading in self.readings
        )

    def matches(self, question: str) -> bool:
        if (self.question != question or not isinstance(self.answer, str) or not self.answer.strip() or not self.readings
                or any(not isinstance(row.address, str) or not isinstance(row.read_on, str) for row in self.readings)
                or self.valid_on and self.valid_on != time.strftime("%Y-%m-%d")):
            return False
        if any(reading.address.startswith(_FLOOR_ADDRESS) for reading in self.readings):
            return self == self._project_floor_answer()
        if any(reading.address == _CALCULATION_ADDRESS for reading in self.readings):
            return self == answer_from_calculation(question)
        if any(reading.address.startswith(_SPECIALIST_ADDRESS) for reading in self.readings):
            return len(self.readings) == 1 and self == answer_from_specialist(question, self.readings[0].artifact)
        if any(reading.address == _ARITHMETIC_SOURCE for reading in self.readings):
            from core.epistemics.what_she_has_verified import SUPPORTED, _arithmetic_attestation

            computed = _arithmetic_attestation(question)
            return computed is not None and self == _arithmetic_answer(
                question, computed.quote, supported=computed.verdict == SUPPORTED,
            )
        if any(isinstance(reading.artifact, dict) and reading.artifact.get("schema") == _RETAINED_FACT_SCHEMA
               for reading in self.readings):
            return self == _answer_from_retained_fact(question) and all(
                reading.supports(question) for reading in self.readings
            )
        if any(reading.artifact is not None for reading in self.readings):
            return self == self._recheck_publications()
        # Older dated web verdicts lack the origin links required to
        # replay independence. A fresh inquiry can recover their witnesses.
        if any(row.read_on and row.address.lower().startswith(("http:", "https:")) for row in self.readings):
            return False
        return all(reading.supports(question) for reading in self.readings)

    def _recheck_publications(self) -> AnswerEvidence | None:
        """Reassess the deciding quotes, including any later disputes or common origins."""
        from core.epistemics.what_she_has_verified import SourceReading

        if len(self.readings) != 2 or self.claim_value not in ("holds", "refuted", None):
            return None
        basis = []
        for row in self.readings:
            note = row.artifact
            if not isinstance(note, dict) or note.get("schema") != _PUBLICATION_SCHEMA:
                return None
            related = note.get("related_urls")
            canonical = note.get("canonical_url")
            sense = note.get("sense_words")
            if (not isinstance(related, list) or not all(isinstance(url, str) for url in related)
                    or not isinstance(sense, list) or not all(isinstance(word, str) and word.split() == [word] for word in sense)
                    or not isinstance(canonical, str) or not isinstance(row.excerpt, str)
                    or not row.excerpt.strip() or note.get("scope") not in ("timeless", "read_day")):
                return None
            # Isolated tokens support the sense of a name. They cannot
            # become part of the sentence attributed to its publisher.
            excerpt = "\n".join((row.excerpt, *sense))
            basis.append(SourceReading(
                excerpt, row.address, row.digest, canonical, row.read_on, tuple(related), note["scope"],
            ))
        return checked_passage_answer(self.question, basis)

    def _project_floor_answer(self) -> AnswerEvidence | None:
        if len(self.readings) == 1 and (answer := self.readings[0]._floor_answer(self.question)) is not None:
            return AnswerEvidence(self.question, answer, (replace(self.readings[0], excerpt=answer),))
        return None

    @staticmethod
    def of(kept: dict[str, Any]) -> AnswerEvidence:
        evidence = AnswerEvidence(kept["question"], kept["answer"], tuple(Reading(**r) for r in kept["readings"]),
                                  kept.get("valid_on", ""), kept.get("candidate", ""), kept.get("claim_value"))
        if (len(evidence.readings) == 1 and isinstance(evidence.readings[0].address, str)
                and evidence.readings[0].address.startswith(_FLOOR_ADDRESS)):
            return evidence._project_floor_answer() or evidence
        return evidence


def answer_from_floor(question: str, result: FloorAnswer) -> AnswerEvidence | None:
    """Give a completed Floor result its request-bound evidence."""
    receipt = result.receipt
    if receipt is None or not result.complete:
        return None
    digest = receipt["receipt_sha256"]
    reading = Reading(f"{_FLOOR_ADDRESS}{digest}", digest, result.text, artifact=receipt)
    return AnswerEvidence(question, result.text, (reading,))


def answer_from_specialist(question: str, receipt: dict[str, Any] | None) -> AnswerEvidence | None:
    """Project a checked worker receipt only for the same input and registered specialist."""
    from hashlib import sha256

    from core.cognition.native_problem import (
        directed_equation_input,
        directive_notation_limit,
        native_directive_input,
        read_native_problem,
    )
    from core.runtime.chat_delivery_journal import canonical_request_hash

    if not isinstance(receipt, dict) or receipt.get("schema") != "aura.native_problem_result.v1":
        return None
    if receipt.get("status") != "checked" or receipt.get("complete") is not True:
        return None
    source = question
    source_digest = sha256(question.encode()).hexdigest()
    if receipt.get("source_sha256") != source_digest:
        from core.brain.tool_augmented_reasoning import read_equation_request

        roots = receipt.get("source_roots")
        if not isinstance(roots, (list, tuple)) or tuple(roots) != (source_digest,):
            return None
        source = native_directive_input(question)
        if source is None and (equation := read_equation_request(question)) is not None:
            source = directed_equation_input(equation)
        if source is None or receipt.get("source_sha256") != sha256(source.encode()).hexdigest():
            return None
    admitted = read_native_problem(source, max_chars=directive_notation_limit(question, source))
    if admitted is None or admitted != (receipt.get("backend"), receipt.get("way"), receipt.get("inputs")):
        return None
    asked, value, method = (receipt.get(field) for field in ("asked", "answer", "method"))
    if not all(isinstance(item, str) and item for item in (asked, value, method)):
        return None
    try:
        digest = canonical_request_hash({name: item for name, item in receipt.items() if name != "receipt_sha256"})
    except (TypeError, ValueError, RecursionError):
        return None
    if receipt.get("receipt_sha256") != digest:
        return None
    from core.cognition.worked_apart import passes_required_replay

    if not passes_required_replay(admitted[0], admitted[2], (asked, value, method, receipt.get("worker_evidence"))):
        return None
    text = f"{asked[0].upper()}{asked[1:]} yielded {value}. {method}"
    reading = Reading(_SPECIALIST_ADDRESS + digest, digest, text, artifact=receipt)
    return AnswerEvidence(question, text, (reading,), candidate=value)


def _arithmetic_answer(question: str, excerpt: str, *, supported: bool) -> AnswerEvidence:
    from core.epistemics.what_she_has_verified import source_text_digest

    result = "The equality holds." if supported else "The equality does not hold."
    reading = Reading(_ARITHMETIC_SOURCE, source_text_digest(f"{question}\n{excerpt}"), excerpt)
    return AnswerEvidence(question, f"{result} {excerpt}", (reading,), claim_value="holds" if supported else "refuted")


def answer_from_calculation(question: str) -> AnswerEvidence | None:
    """Use the same whole-question rational calculation in inquiry and goal pursuit."""
    from core.conversation.computable_math import complete_arithmetic_term
    from core.runtime.chat_delivery_journal import canonical_request_hash

    if (computed := complete_arithmetic_term(question)) is None:
        return None
    expression, value = computed
    exact = str(value)
    statement = f"{expression} = {exact}."
    proof = {
        "schema": "aura.exact_rational_calculation.v1",
        "request_sha256": canonical_request_hash({"request": question}),
        "expression": expression,
        "answer": exact,
        "status": "checked",
    }
    digest = canonical_request_hash(proof)
    proof["receipt_sha256"] = digest
    reading = Reading(_CALCULATION_ADDRESS, digest, statement, artifact=proof)
    return AnswerEvidence(question, statement, (reading,), candidate=exact)


def checked_answer(question: str) -> AnswerEvidence | None:
    """Read an exact computation or the deciding readings for the same retained claim."""
    from core.epistemics.epistemic_reach import check_arithmetic_claim
    from core.epistemics.what_she_has_verified import SUPPORTED

    if (calculated := answer_from_calculation(question)) is not None:
        return calculated
    computation = check_arithmetic_claim(question)
    if computation is not None:
        return _arithmetic_answer(question, computation.evidence_excerpt, supported=computation.verdict == SUPPORTED)
    return _answer_from_retained_fact(question)


def _answer_from_retained_fact(question: str) -> AnswerEvidence | None:
    """Rebuild a retained answer from today's deciding evidence without doing any work on the claim."""
    from core.epistemics.what_she_has_verified import REFUTED, VERIFIED, her_verified_facts

    fact = her_verified_facts().get(question)
    if fact is None:
        return None
    today = time.strftime("%Y-%m-%d")
    assessment = fact.assessment(today)
    if assessment.status not in (VERIFIED, REFUTED):
        return None
    readings = tuple(Reading(a.url, a.source_digest, a.quote, a.read_at, artifact={"schema": _RETAINED_FACT_SCHEMA})
                     for a in assessment.basis)
    result = "Independent sources support this claim." if assessment.status == VERIFIED else "Independent sources refute this claim."
    excerpts = " ".join(r.excerpt for r in readings if r.excerpt)
    claim_value = "holds" if assessment.status == VERIFIED else "refuted"
    return AnswerEvidence(
        question, f"{result} {excerpts}".strip(), readings, today if fact.dated else "", claim_value=claim_value,
    )


def published_library_reading(doc_id: int, *, note_digest: str = "") -> SourceReading | None:
    """Recover the original observation and check any caller's document witness."""
    from core.epistemics.what_she_has_verified import SourceReading, source_text_digest
    from core.knowledge.local_corpus import get_local_corpus_store

    if type(doc_id) is not int or doc_id < 1:
        return None
    original = get_local_corpus_store().published_passage(doc_id)
    if original is None:
        return None
    kept, note = original
    if (type(kept.fetched_at) not in (int, float) or not 0 < kept.fetched_at <= time.time()
            or (note_digest and note_digest != source_text_digest(note))):
        return None
    try:
        day = time.strftime("%Y-%m-%d", time.localtime(kept.fetched_at))
    except (OverflowError, OSError, ValueError):
        return None
    aliases = (kept.requested_url,) if kept.requested_url and kept.requested_url != kept.url else ()
    return SourceReading(kept.text, kept.url, kept.material_digest, kept.canonical_url, day, aliases)


def _asserted_proposition(question: str) -> str:
    """Admit a single, self-contained declarative clause for literal checking."""
    from core.language.english_grammar import parse

    claim = normalize("NFC", question.strip().removesuffix("."))
    if not claim or len(claim) > 500 or any(char in claim for char in '?!"“”'):
        return ""
    document = parse(claim)
    if document is None:
        return ""
    sentences = tuple(document.sents)
    if len(sentences) != 1:
        return ""
    root = sentences[0].root
    subjects = [token for token in root.children if token.dep_ in {"nsubj", "nsubjpass"}]
    if (root.pos_ not in {"VERB", "AUX"} or len(subjects) != 1
            or subjects[0].i > root.i):
        return ""
    if not any("Fin" in token.morph.get("VerbForm") for token in (root, *root.children)):
        return ""
    if any(token.pos_ == "PRON" or token.tag_ == "MD"
           or token.dep_ in {"advcl", "ccomp", "xcomp", "relcl", "parataxis", "mark"}
           for token in document):
        return ""
    return " ".join(claim.split())


def _nominal_clause_shape(sentence: Any) -> tuple | None:
    """Normalize movement of complete prepositional phrases on one finite predicate.

    Every other token stays in its original order. The dependency arcs
    identify predicate and nominal attachments, including repeated words.
    """
    root = sentence.root
    words = tuple(word for word in sentence if not word.is_space)
    subjects = [word for word in root.children if word.dep_ in {"nsubj", "nsubjpass"}]
    if len(subjects) != 1:
        return None
    subject, = subjects
    named = subject.pos_ == "PROPN" or (
        subject.pos_ == "NOUN"
        and any(word.dep_ == "compound" and word.pos_ == "PROPN" for word in subject.children)
        and any(word.dep_ == "det" and "Def" in word.morph.get("Definite") for word in subject.children)
    )
    if (not named or subject.i > root.i or root.pos_ not in {"VERB", "AUX"}
            or not any("Fin" in word.morph.get("VerbForm") for word in (root, *root.children))
            or any(word.pos_ == "PRON" or word.tag_ == "MD" or word.dep_ in {
                "advcl", "advmod", "ccomp", "xcomp", "relcl", "parataxis", "mark", "conj", "cc",
            } for word in words)):
        return None
    movable = []
    positions: set[int] = set()
    for phrase in (word for word in root.children if word.dep_ == "prep"):
        block = tuple(word for word in phrase.subtree if not word.is_space and not word.is_punct)
        if (len(block) < 2 or block[0] != phrase
                or tuple(word.i for word in block) != tuple(range(block[0].i, block[-1].i + 1))
                or any(word.pos_ in {"VERB", "AUX"} or word.dep_ == "neg" for word in block)):
            return None
        movable.append(block)
        positions.update(word.i for word in block)

    if not movable:
        return None
    punctuation = {block[-1].i + 1 for block in movable if block[-1].i < root.i}
    if words and words[-1].text == ".":
        punctuation.add(words[-1].i)
    core = tuple(word for word in words if word.i not in positions
                 and not (word.i in punctuation and word.text in {",", "."}))
    if any(word.is_punct for word in core):
        return None

    def description(block: tuple[Any, ...]) -> tuple:
        ports = {word.i: index for index, word in enumerate(block)}
        return tuple((word.dep_, word.lower_ if word.pos_ in {"ADP", "DET"} else word.text,
                      ports.get(word.head.i, -1)) for word in block)

    return description(core), tuple(sorted(description(block) for block in movable))


def publication_claim(question: str, material: str) -> tuple[Literal["holds", "refuted"] | None, str]:
    """Check a whole assertion and its eligible grammatical equivalents."""
    from core.language.english_grammar import parse

    if not (claim := _asserted_proposition(question)):
        return None, ""
    assertion = claim + "."
    supporting = next(publication_assertions(material, exact=assertion), None)
    document = parse(claim)
    if document is None:
        return None, ""
    sentence = next(iter(document.sents))
    root = sentence.root
    subject = next(child for child in root.children if child.dep_ in {"nsubj", "nsubjpass"})
    negatives = tuple(word for word in root.children if word.dep_ == "neg")
    # A finite copula with a named subject and a simple complement has
    # predicate negation. Leave quantified and coordinated scope to a reader
    # that can represent it explicitly.
    complement = ""
    if (root.lemma_ == "be" and "Fin" in root.morph.get("VerbForm") and subject.pos_ == "PROPN"
            and not any(word.dep_ in {"cc", "conj", "advmod", "aux", "auxpass"} for word in document)):
        if not negatives:
            end = root.idx + len(root.text)
            complement = claim[:end] + " not" + claim[end:] + "."
        elif len(negatives) == 1 and negatives[0].text == "not" and negatives[0].i == root.i + 1:
            negative, = negatives
            complement = claim[:negative.idx].rstrip() + claim[negative.idx + len(negative.text):] + "."
    opposing = next(publication_assertions(material, exact=complement), None) if complement else None
    support_quote = assertion if supporting is not None else ""
    opposition_quote = complement if opposing is not None else ""
    equivalent = _nominal_clause_shape(sentence)
    opposite_document = parse(complement) if complement else None
    opposite = _nominal_clause_shape(next(iter(opposite_document.sents))) if opposite_document is not None else None
    if ((equivalent is not None and not support_quote or opposite is not None and not opposition_quote)
            and root.text in material[:_PASSAGE_LIMIT]):
        for candidate in publication_assertions(material, containing=root.text):
            quote = " ".join(candidate.text.split())
            if candidate.root.text != root.text or not quote.endswith("."):
                continue
            shape = _nominal_clause_shape(candidate)
            if shape is None:
                continue
            if shape == equivalent and not support_quote:
                support_quote = quote
            if shape == opposite and not opposition_quote:
                opposition_quote = quote
            if support_quote and opposition_quote:
                break
    if support_quote and not opposition_quote:
        return "holds", support_quote
    if opposition_quote and not support_quote:
        return "refuted", opposition_quote
    return None, ""


def publication_text(reading: SourceReading, today: str) -> str | None:
    """Use the actual publication when available. Stored passages retain the full document's digest."""
    from core.epistemics.what_she_has_verified import _web_identity, source_text_digest

    try:
        if date.fromisoformat(reading.read_at).isoformat() != reading.read_at or reading.read_at > today:
            return None
    except (TypeError, ValueError):
        return None
    if (reading.scope not in ("read_day", "timeless") or not isinstance(reading.material_digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", reading.material_digest)
            or not isinstance(reading.url, str) or not _web_identity(reading.url)
            or not isinstance(reading.material, str)):
        return None
    if reading.material:
        if source_text_digest(reading.material) != reading.material_digest:
            return None
        return reading.material
    # Empty excerpts can still identify shared origins.
    return reading.excerpt if isinstance(reading.excerpt, str) else None


def _publication_reading(question: str, row: Attestation, *, timeless: bool, sense_words: tuple[str, ...] = ()) -> Reading:
    """Bind each deciding excerpt to its admitted document without copying the page into chat history."""
    from core.runtime.chat_delivery_journal import canonical_request_hash

    note = {
        "schema": _PUBLICATION_SCHEMA,
        "scope": "timeless" if timeless else "read_day",
        "canonical_url": row.canonical_url,
        "related_urls": list(row.related_urls),
        "sense_words": list(sense_words),
    }
    identity = canonical_request_hash({
        **note, "question": question, "address": row.url, "read_on": row.read_at,
        "document": row.source_digest, "excerpt": row.quote,
    })
    return Reading(row.url, row.source_digest, row.quote, row.read_at, {**note, "identity": identity})


def checked_passage_answer(question: str, readings: Sequence[SourceReading]) -> AnswerEvidence | None:
    """Check a literal proposition against independent, applicable publications.

    A reading can establish the proposition on its observation day. A caller
    with evidence that the proposition is timeless may declare that scope.
    Only an independent basis of timeless readings gives a lasting answer.
    """
    from core.epistemics.what_she_has_verified import (
        CONTRADICTED,
        INCONCLUSIVE,
        REFUTED,
        SUPPORTED,
        VERIFIED,
        Attestation,
        _assess,
        her_verified_facts,
    )
    if len(readings) < 2:
        return None
    if not _asserted_proposition(question):
        # A bare name asks what the thing is (core/epistemics/what_a_thing_is.py).
        from core.epistemics.what_a_thing_is import what_they_say_of_it

        return what_they_say_of_it(question, readings)
    today = time.strftime("%Y-%m-%d")
    observed: list[Attestation] = []
    timeless: list[Attestation] = []
    for reading in readings:
        if (material := publication_text(reading, today)) is None:
            continue
        applicable = reading.scope == "timeless" or reading.read_at == today
        value, quote = publication_claim(question, material) if applicable else (None, "")
        verdict = SUPPORTED if value == "holds" else CONTRADICTED if value == "refuted" else INCONCLUSIVE
        row = Attestation.from_publication(reading, verdict, quote)
        observed.append(row)
        timeless.append(row if reading.scope == "timeless" else replace(row, verdict=INCONCLUSIVE))

    current = _assess(observed)
    if current.status not in (VERIFIED, REFUTED):
        return None
    retained = her_verified_facts().get(question)
    if retained is not None:
        # A deciding pair must come from the supplied observations. Earlier
        # readings still connect copies and can raise a dispute.
        deciding_side = current.basis[0].verdict
        history = [replace(row, verdict=INCONCLUSIVE) if row.verdict == deciding_side else row
                   for row in retained.readings_on(today)]
        observed.extend(history)
        timeless.extend(history)
    assessment = _assess(observed)
    if assessment.status != current.status:
        return None
    lasting = _assess(timeless)
    if lasting.status == current.status:
        assessment, valid_on = lasting, ""
    else:
        valid_on = today
    evidence = tuple(_publication_reading(question, row, timeless=row in timeless) for row in assessment.basis)
    value = "holds" if assessment.status == VERIFIED else "refuted"
    action = "support" if value == "holds" else "refute"
    return AnswerEvidence(
        question, f"Independent sources {action} this claim. {evidence[0].excerpt}", evidence, valid_on,
        claim_value=value,
    )
