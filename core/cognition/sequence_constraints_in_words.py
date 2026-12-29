"""Read a finite sequence and its restrictions from grammatical roles.

A passage keeps one sequence domain. Its alphabet, size and inventory
must agree wherever they are stated. A count is produced only when all
tokens in all clauses have a role in that domain, request or predicate.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from core.cognition.stated_references import _marked_names
from core.cognition.words_of_numbers import asks_for, verb_is
from core.language.english_grammar import parse, prepositional_complements
from core.language.what_a_word_names import names_a_kind_of
from core.reasoning.finite_strings import Occurrences, StringSpace
from core.utils.english_cardinals import read_spoken_integer


class Unread(ValueError):
    """A constituent has no interpretation in this sequence domain."""


def _one(words: Any) -> Any:
    found = list(words)
    if len(found) != 1:
        raise Unread("one constituent is required")
    return found[0]


def _child(head: Any, *roles: str) -> Any:
    return _one(word for word in head.children if word.dep_ in roles)


def _kind(head: Any, name: str) -> bool:
    return head.lemma_ == name or names_a_kind_of(head.lemma_, name)


@dataclass
class SequenceDomain:
    alphabet: str | None = None
    size: int | None = None
    stock: str | None = None
    prefix: str = ""
    suffix: str = ""
    patterns: list[Occurrences] = field(default_factory=list)

    def set(self, name: str, value: str | int) -> None:
        before = getattr(self, name)
        if before not in (None, "", value):
            raise Unread("competing values for a sequence attribute")
        setattr(self, name, value)

    def space(self) -> StringSpace:
        if self.stock is not None:
            quantities = Counter(self.stock)
            if self.alphabet is not None and set(self.alphabet) != quantities.keys():
                raise Unread("the alphabet and inventory differ")
            if self.size not in (None, len(self.stock)):
                raise Unread("the inventory does not fill every position")
            return StringSpace("".join(quantities), len(self.stock), tuple(quantities.values()),
                               self.prefix, self.suffix, counts=tuple(self.patterns))
        if self.alphabet is None or self.size is None:
            raise Unread("open alphabet or sequence length")
        return StringSpace(self.alphabet, self.size, prefix=self.prefix, suffix=self.suffix,
                           counts=tuple(self.patterns))


class Clause:
    def __init__(self, sentence: Any, literals: dict[str, str], domain: SequenceDomain) -> None:
        self.sentence = sentence
        self.literals = literals
        self.domain = domain
        self.covered: set[int] = set()

    def use(self, *words: Any) -> None:
        self.covered.update(word.i for word in words)

    def finish(self) -> None:
        if any(word.i not in self.covered and not word.is_space and word.text not in ",.!?"
               for word in self.sentence):
            raise Unread("some words in the sequence description have no role")

    def literal(self, head: Any, *, only: bool = False) -> str:
        subtree = [word for word in head.subtree if word.i not in self.covered]
        exclusivity = [word for word in subtree if word.head == head and word.dep_ == "advmod" and word.lower_ == "only"]
        key = " ".join(word.lower_ for word in subtree if word not in exclusivity)
        if key not in self.literals or exclusivity and not only:
            raise Unread("a quoted literal is required")
        value = self.literals[key]
        if not value or not value.isascii() or not value.isalnum():
            raise Unread("the literal must be a sequence of letters or digits")
        self.use(*subtree)
        return value

    def nominal(self, head: Any, *, quantified: bool = False) -> None:
        self.use(head)
        self.use(*(word for word in head.children if
                   word.dep_ == "det" and (word.lower_ in {"a", "an", "the", "this", "these"}
                                          or quantified and word.lower_ in {"each", "every", "all"})
                   or word.dep_ == "amod" and word.lower_ in {"distinct", "different", "such"}))

    def collection(self, head: Any) -> None:
        if not (head.lemma_ == "word" or _kind(head, "sequence") or _kind(head, "arrangement")):
            raise Unread("the question does not quantify sequences")
        self.nominal(head, quantified=True)
        edges = [word for word in head.children if word.dep_ == "prep"]
        arrangement = _kind(head, "arrangement") and not _kind(head, "sequence")
        for edge in edges:
            if edge.i in self.covered:
                continue
            obj = _one(prepositional_complements(edge))
            if edge.lower_ == "of" and _kind(obj, "length"):
                self.domain.set("size", self.amount(obj))
                for source in (word for word in obj.children if word.dep_ == "prep" and word.lower_ in ("from", "over")):
                    self.source_alphabet(source)
            elif edge.lower_ == "in" and obj.lemma_ == "alphabet":
                self.nominal(obj)
            elif edge.lower_ in ("from", "over") and not arrangement:
                self.source_alphabet(edge)
            elif edge.lower_ == "of" and arrangement:
                if obj.lemma_ == "letter":
                    # A source phrase may be attached to "orderings" by the
                    # parser even where it supplies the letters' identity.
                    if any(word.dep_ == "prep" for word in obj.children):
                        stock = self.letters(obj)
                    else:
                        source = _one(word for word in edges if word.lower_ == "in")
                        stock = self.literal(_one(prepositional_complements(source)))
                        self.nominal(obj, quantified=True)
                        self.use(source)
                    self.domain.set("stock", stock)
                else:
                    self.domain.set("stock", self.literal(obj))
            else:
                continue
            self.use(edge)

    def source_alphabet(self, edge: Any) -> None:
        source = _one(prepositional_complements(edge))
        for relation in (word for word in source.children if word.dep_ == "prep" and word.lower_ == "of"):
            quantity = _one(prepositional_complements(relation))
            if _kind(quantity, "length"):
                self.domain.set("size", self.amount(quantity))
                self.use(relation)
        self.domain.set("alphabet", self.literal(source))
        self.use(edge)

    def letters(self, head: Any) -> str:
        if head.lemma_ != "letter":
            raise Unread("the objects are not letters")
        edge = _child(head, "prep")
        if edge.lower_ not in ("of", "in"):
            raise Unread("the source of the letters is unresolved")
        self.nominal(head, quantified=True)
        self.use(edge)
        return self.word_literal(_one(prepositional_complements(edge)))

    def word_literal(self, head: Any) -> str:
        # A type noun followed by a name denotes spelling. The dependency
        # parse can put the type or the name at the head of that phrase.
        if head.lemma_ == "word":
            noun, name = head, _child(head, "appos")
        else:
            types = [word for word in head.children if word.dep_ == "compound" and word.lemma_ == "word"]
            if not types:
                return self.literal(head)
            noun, name = _one(types), head
        self.use(noun)
        self.use(*(word for word in head.children if word.dep_ == "det" and word.lower_ == "the" and word.i < noun.i))
        if (name.i == noun.i + 1 and name.pos_ in {"NOUN", "PROPN"}
                and name.text.isascii() and name.text.isalpha()
                and (name.text.islower() or name.text.isupper())):
            self.use(name)
            return name.text
        return self.literal(name)

    def amount(self, head: Any) -> int:
        numeral = _child(head, "nummod")
        items = [word for word in numeral.subtree if word.dep_ != "advmod"]
        words = " ".join(word.text for word in items)
        value = int(words) if words.isascii() and words.isdigit() else read_spoken_integer(words)
        if type(value) is not int:
            raise Unread("the number is unresolved")
        self.use(head, *items)
        return value

    def fact(self, root: Any) -> None:
        existential = [word for word in root.children if word.dep_ == "expl" and word.lower_ == "there"]
        if existential and root.lemma_ == "be":
            size = _child(root, "attr")
            edge = _child(size, "prep")
            if size.lemma_ != "position" or edge.lower_ != "in":
                raise Unread("the positions do not belong to the sequence")
            self.collection(_one(prepositional_complements(edge)))
            self.use(root, edge, *existential)
            self.domain.set("size", self.amount(size))
            return
        subject = _child(root, "nsubj")
        value = _child(root, "dobj", "attr")
        self.use(root)
        if subject.lemma_ == "alphabet" or _kind(subject, "symbol") and any(w.lower_ == "only" for w in subject.children):
            if root.lemma_ != "be" and (not verb_is(root.lemma_, "contain")
                                       or not any(w.lower_ == "only" for w in value.subtree)):
                raise Unread("the alphabet is not stated exhaustively")
            self.nominal(subject)
            self.use(*(word for word in subject.children if word.dep_ == "amod" and word.lower_ == "only"))
            self.domain.set("alphabet", self.literal(value, only=True))
            return
        if not (verb_is(root.lemma_, "have") or verb_is(root.lemma_, "contain")) or not (
            _kind(value, "length") or _kind(value, "symbol")
        ):
            raise Unread("not a sequence attribute")
        self.collection(subject)
        self.domain.set("size", self.amount(value))

    def predicate(self, verb: Any) -> None:
        self.use(verb)
        if verb_is(verb.lemma_, "begin") or verb_is(verb.lemma_, "end"):
            edge = _child(verb, "prep")
            if edge.lower_ not in ("with", "in"):
                raise Unread("the boundary does not name a sequence")
            self.use(edge)
            literal = self.literal(_one(prepositional_complements(edge)))
            self.domain.set("prefix" if verb_is(verb.lemma_, "begin") else "suffix", literal)
        elif verb_is(verb.lemma_, "put") and any(word.lower_ in ("first", "last") for word in verb.children):
            place = _one(word for word in verb.children if word.lower_ in ("first", "last") and word.dep_ == "advmod")
            self.use(place)
            self.domain.set("prefix" if place.lower_ == "first" else "suffix", self.literal(_child(verb, "dobj")))
        elif verb.lemma_ == "have" or verb_is(verb.lemma_, "contain") or verb_is(verb.lemma_, "include"):
            obj = _child(verb, "dobj")
            negation = [word for word in verb.children if word.dep_ == "neg"]
            if obj.lemma_ in ("occurrence", "copy"):
                if negation:
                    raise Unread("negated occurrence count is unresolved")
                numeral = _child(obj, "nummod")
                for word in numeral.children:
                    if word.dep_ == "advmod" and word.lower_ in ("exactly", "precisely"):
                        self.use(word)
                count = self.amount(obj)
                edge = _child(obj, "prep")
                if edge.lower_ != "of":
                    raise Unread("occurrence has no selected literal")
                self.use(edge)
                self.domain.patterns.append(Occurrences(self.literal(_one(prepositional_complements(edge))), count, count))
            else:
                if negation:
                    self.use(*negation)
                    self.use(*(word for word in verb.children if word.dep_ == "aux" and word.lemma_ == "do"))
                self.domain.patterns.append(Occurrences(self.literal(obj), 0 if negation else 1, 0 if negation else None))
        else:
            raise Unread("the restriction is unresolved")

    def request(self, root: Any) -> None:
        many = [word for word in self.sentence if word.lower_ == "many" and
                any(child.lower_ == "how" and child.dep_ == "advmod" for child in word.children)]
        if many:
            marker = _one(many)
            target = marker.head
            self.use(marker, *(word for word in marker.children if word.lower_ == "how"))
            if target.dep_ in ("dative", "pobj") and verb_is(root.lemma_, "arrange") and _kind(target, "way"):
                self.nominal(target)
                self.use(root)
                self.use(*(word for word in root.children if word.lower_ in ("you", "one", "we", "can")
                           and word.dep_ in ("aux", "nsubj") or word.lower_ == "in" and word.dep_ == "prep" and word.head == root
                           and word.i < marker.i))
                self.arrange(root)
                return
            self.collection(target)
            if target != root:
                if target.dep_ == "nsubjpass" and target.head == root and _kind(target, "arrangement") and verb_is(root.lemma_, "put"):
                    source = _one(word for word in root.children if word.dep_ == "nsubjpass" and word != target)
                    particle = _one(word for word in root.children if word.dep_ == "prt" and word.lower_ == "in")
                    self.use(root, particle)
                    self.use(*(word for word in root.children if word.dep_ == "auxpass" and word.lemma_ == "be"
                               or word.dep_ == "aux" and word.lemma_ == "can"))
                    self.domain.set("stock", self.letters(source))
                    return
                if target.head != root or target.dep_ != "nsubj":
                    raise Unread("the counted sequence is not the subject of the restriction")
                self.predicates(root)
            return
        target = self.counted_subject(root)
        if _kind(target, "way"):
            action = _child(target, "relcl", "acl")
            if not verb_is(action.lemma_, "arrange"):
                raise Unread("the ways do not describe arrangements")
            infinitive = _one(w for w in action.children if w.tag_ == "TO" and w.dep_ in {"aux", "mark"})
            self.nominal(target)
            self.use(action, infinitive)
            self.arrange(action)
            return
        self.collection(target)
        for restrict in (word for word in target.children if word.dep_ == "relcl"):
            relative = _child(restrict, "nsubj")
            if relative.lower_ not in ("which", "that"):
                raise Unread("the restriction concerns a different subject")
            self.use(relative)
            self.predicates(restrict)

    def counted_subject(self, root: Any) -> Any:
        if root.lemma_ == "be":
            interrogative = _child(root, "attr")
            if interrogative.lemma_ != "what" or interrogative.tag_ != "WP":
                raise Unread("the question does not ask for the count")
            self.use(interrogative)
            target = _child(root, "nsubj")
        else:
            if root.tag_ != "VB" or any(word.dep_ == "nsubj" for word in root.children):
                raise Unread("the passage does not ask to count sequences")
            target = _child(root, "dobj")
            if verb_is(root.lemma_, "count") and target.lemma_ not in {"number", "cardinality"}:
                self.use(root)
                return target
            if not asks_for(root.lemma_):
                raise Unread("the operation on the collection is unresolved")
        if target.lemma_ not in {"number", "cardinality"}:
            raise Unread("the requested property is not a count")
        edge = _child(target, "prep")
        if edge.lower_ != "of":
            raise Unread("the counted collection is unresolved")
        self.nominal(target)
        self.use(root, edge)
        return _one(prepositional_complements(edge))

    def arrange(self, verb: Any) -> None:
        self.domain.set("stock", self.letters(_child(verb, "dobj")))
        for restrict in (word for word in verb.children if word.dep_ == "advcl"):
            subject = _child(restrict, "nsubj")
            if subject.lemma_ != "result":
                raise Unread("the restriction is not about the arrangement")
            self.nominal(subject)
            self.use(*(word for word in restrict.children if word.dep_ == "mark" and word.lower_ in ("so", "that")))
            self.predicates(restrict)

    def predicates(self, first: Any) -> None:
        for verb in (first, *first.conjuncts):
            if verb != first and any(word.dep_ == "nsubj" for word in verb.children):
                raise Unread("conjunction changes subjects")
            self.use(*(word for word in verb.children if word.dep_ == "cc" and word.lower_ == "and"))
            self.predicate(verb)


def sequence_space(text: str) -> StringSpace | None:
    """Recognize a whole passage anchored in a stated sequence domain."""
    if len(text) > 1200 or (names := _marked_names(text)) is None:
        return None
    marked, literals = names
    document = parse(marked)
    if document is None or not 1 <= len(sentences := tuple(document.sents)) <= 8:
        return None
    domain = SequenceDomain()
    try:
        for sentence in sentences[:-1]:
            clause = Clause(sentence, literals, domain)
            clause.fact(sentence.root)
            clause.finish()
        asked = Clause(sentences[-1], literals, domain)
        asked.request(sentences[-1].root)
        asked.finish()
        return domain.space()
    except Unread:
        return None
