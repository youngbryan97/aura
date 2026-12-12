"""Her questions asked in the words of the text that is to answer them.

Her board reader asks whether a sentence of hers follows from a page's own ("a piece moves one square diagonally
forward"). A page names its things its own way: one game's square is another's space, step or point. Its rules also say
what a piece may do, where hers say what it does. Her reader of what follows knows English and none of a page's names:
"a piece may move one space diagonally forward" bore out "a piece moves one square diagonally forward" at 0.03.

Each question is restated in the page's words where a sentence of the page says all that the question says, word for
word, but for the names it gives its own way and its verbs. The two are aligned word to word by their parses:

* A word of the question is read as a word of the sentence with its lemma. Where the sentence has that lemma more than
  once, it is read as the one whose attached words share most lemmas with its own.
* A noun every one of the questions has is named as the page names the noun that stands in its place: attached to a word
  read as one attached to it. Two parses can label one attachment differently and still agree it is there. Her "one
  square diagonally forward" is parsed with "square" an adjective on "one", and a page's "one point straight" with "one"
  a numeral on "point".
* A verb the question shares with the page takes the auxiliaries the page gives it ("may move"). A negation is not an
  auxiliary, and a verb the page denies lends none.

What the questions differ on is what is asked, and it is never renamed. Nor is a word the question took from the page
(``kept``), or a noun said of a thing ("the game is a draw"). One name is taken for one thing, and one mood for one verb,
for all the questions alike. A question with no other beside it is asked as it is, because all of it is what is asked.

Her structure mapper (core/cognition/structure_mapping.py) aligned these first, by relation labels. Her parser's labels
of her own sentences are where that went wrong: "one square diagonally forward" made "one" the object of "move", and the
mapper read her "one" as the page's "space" and her "square" as its "target square".
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

__all__ = ["asked_in_its_words", "restated_in_its_words"]

#: The classes of word that say what a question asks: a sentence restates the question only where it has each of them.
_SAYING = frozenset({"NOUN", "PROPN", "ADJ", "ADV", "NUM", "VERB"})

#: The relations her parser gives a noun said of a subject ("the game is a draw") rather than one that names a thing.
_PREDICATED = frozenset({"attr", "oprd"})


def asked_in_its_words(questions: Sequence[str], text: str, kept: Collection[str] = ()) -> list[str]:
    """Each of ``questions`` restated in the words of ``text``: its shared nouns as ``text`` names what stands in their
    place, and its verbs in ``text``'s mood. A question is returned as it is where nothing in it is named otherwise, and
    all of them are where there is no parser or fewer than two questions."""
    questions = [str(q) for q in questions]
    if len(questions) < 2:
        return questions
    return [q if said is None else said for q, said in zip(questions, _in_its_words(questions, text, kept), strict=True)]


def restated_in_its_words(questions: Sequence[str], text: str, kept: Collection[str] = ()) -> list[str | None]:
    """Each of ``questions`` restated in the words of ``text`` as ``asked_in_its_words`` restates it, or None where no
    sentence of ``text`` says all of it; a question alone is weighed too, its nouns kept as they are. A reader asks a
    question in names it has from elsewhere this way, so that it is asked of a sentence only where the sentence says what
    it says: asked of every sentence, a page-wide rename gives her reader of what follows one more chance to be wrong on
    each."""
    return _in_its_words([str(q) for q in questions], text, kept, said_only=True)


def _in_its_words(questions: list[str], text: str, kept: Collection[str], said_only: bool = False) -> list[str | None]:
    if not questions or not str(text or "").strip():
        return [None if said_only else q for q in questions]
    from core.language.english_grammar import LARGE, parse

    asked = [parse(q, LARGE) for q in questions]
    page = parse(str(text), LARGE)
    if page is None or any(doc is None for doc in asked):
        return [None if said_only else q for q in questions]
    keep = {w.lower() for k in kept for w in str(k).split()}
    lemmas = [{_lemma(t) for t in doc if _a_word(t) and not _kept(t, keep)} for doc in asked]
    # A word's class is read where the parser reads it as a noun in any of the questions: "one square forward" is parsed
    # with "square" as an adjective, and "one square in any direction" with it as a noun.
    named = {_lemma(t) for doc in asked for t in doc if t.pos_ == "NOUN"} & set.intersection(*lemmas) if len(asked) > 1 else set()
    sentences = [s for s in page.sents if any(_a_word(t) for t in s)]
    has = [{_lemma(t) for t in s if _a_word(t)} for s in sentences]
    names: dict[str, tuple[int, Any]] = {}
    moods: dict[str, tuple[int, str]] = {}
    restated: set[int] = set()
    for at, doc in enumerate(asked):
        # Only a sentence with every lemma the question must have can restate it.
        must = {_lemma(t) for t in doc if t.pos_ in _SAYING and t.pos_ != "VERB" and _lemma(t) not in named}
        best: tuple[int, dict[int, int], dict[int, Any], Any] | None = None
        for sentence, there in zip(sentences, has, strict=True):
            if not must <= there:
                continue
            to = _anchored(doc, sentence)
            renamed = {t.i: u for t in doc if _lemma(t) in named and not _kept(t, keep) and t.dep_ not in _PREDICATED
                       and (u := _in_its_place(t, to, sentence)) is not None and _lemma(u) != _lemma(t)}
            if _restates(doc, to, renamed, sentence) and (best is None or len(to) + len(renamed) > best[0]):
                best = (len(to) + len(renamed), to, renamed, sentence)
        if best is None:
            continue
        restated.add(at)
        strength, to, renamed, sentence = best
        for i, u in renamed.items():
            if _lemma(doc[i]) not in names or strength > names[_lemma(doc[i])][0]:
                names[_lemma(doc[i])] = (strength, u)
        for t in doc:
            v = sentence.doc[to[t.i]] if t.i in to else None
            # The page's mood is carried only where the page does not deny the verb: "cannot" is one word of a mood and its
            # negation, and its mood alone would say the opposite.
            if t.pos_ != "VERB" or v is None or any(c.dep_ == "neg" for c in v.children):
                continue
            said = [c.text for c in v.children if c.dep_ == "aux"]
            if said and (_lemma(t) not in moods or strength > moods[_lemma(t)][0]):
                moods[_lemma(t)] = (strength, " ".join([*said, v.text]))
    bound = {lemma: u for lemma, (_s, u) in names.items()}
    mooded = {lemma: said for lemma, (_s, said) in moods.items()}
    return [_restated(q, doc, bound, mooded, keep) if at in restated or not said_only else None
            for at, (q, doc) in enumerate(zip(questions, asked, strict=True))]


def _a_word(token: Any) -> bool:
    return not (token.is_punct or token.is_space)


def _lemma(token: Any) -> str:
    return str(token.lemma_).lower()


def _kept(token: Any, keep: set[str]) -> bool:
    return token.text.lower() in keep or _lemma(token) in keep


def _attached(token: Any) -> set[int]:
    """The words attached to ``token`` in its parse: the one it depends on and those that depend on it."""
    return {t.i for t in (token.head, *token.children) if _a_word(t)} - {token.i}


def _anchored(doc: Any, sentence: Any) -> dict[int, int]:
    """Each word of the question read as the word of ``sentence`` with its lemma, one to one. Where the sentence has the
    lemma more than once, it is read as the one whose attached words share most lemmas with the question word's own."""
    pairs = []
    for t in doc:
        if not _a_word(t):
            continue
        around = {_lemma(doc[n]) for n in _attached(t)}
        for u in sentence:
            if _a_word(u) and _lemma(u) == _lemma(t):
                shared = len(around & {_lemma(sentence.doc[n]) for n in _attached(u)})
                pairs.append((-shared, abs(t.i - (u.i - sentence.start)), t.i, u.i))
    to: dict[int, int] = {}
    taken: set[int] = set()
    for _shared, _apart, i, j in sorted(pairs):
        if i not in to and j not in taken:
            to[i] = j
            taken.add(j)
    return to


def _images(t: Any, to: dict[int, int]) -> set[int]:
    """The words of the sentence read as the words attached to ``t``."""
    return {to[n] for n in _attached(t) if n in to}


def _in_its_place(t: Any, to: dict[int, int], sentence: Any) -> Any | None:
    """The noun of ``sentence`` that stands where ``t`` stands, attached to words read as those attached to ``t``: the word
    ``t`` is read as, where it stands there; otherwise the noun attached to most of them, where one is, and is read as no
    other word of the question; otherwise none."""
    images = _images(t, to)
    own = sentence.doc[to[t.i]] if t.i in to else None
    if own is not None and _attached(own) & images:
        return own
    taken = set(to.values())
    there = {u.i: len(_attached(u) & images) for u in sentence
             if u.pos_ in {"NOUN", "PROPN"} and u.dep_ not in _PREDICATED and u.i not in taken}
    most = max(there.values(), default=0)
    best = [i for i, n in there.items() if n == most]
    return sentence.doc[best[0]] if most and len(best) == 1 else None


def _restates(doc: Any, to: dict[int, int], renamed: dict[int, Any], sentence: Any) -> bool:
    """Whether the sentence aligned by ``to`` says all that the question says, in its places: each word of it that says
    something is read as one of the sentence's by its lemma, and where the words attached to it are read as some of the
    sentence's, renamed or not, it is attached to one of them. The names the page gives its own way are its own, and so are the verbs,
    whose paraphrase her entailment reader reads. LIVE 11 December 2026 Dablot Prejjesne's "make multiple jumps in one
    turn even changing direction" has the "direction" of "in any direction", as what is changed."""
    read = {**to, **{i: u.i for i, u in renamed.items()}}
    for t in doc:
        if t.pos_ not in _SAYING or t.pos_ == "VERB" or t.i in renamed:
            continue
        if t.i not in to:
            return False
        images = _images(t, read)
        if images and not _attached(sentence.doc[to[t.i]]) & images:
            return False
    return True


def _form(u: Any, plural: bool) -> str:
    """The page's word ``u`` in the number asked for: as the page writes it where it does, and as English inflects it
    where it does not. A proper name keeps its own form."""
    if u.pos_ == "PROPN" or ("Plur" in u.morph.get("Number")) == plural:
        return str(u.text)
    for other in u.doc:
        if _lemma(other) == _lemma(u) and other.pos_ == u.pos_ and ("Plur" in other.morph.get("Number")) == plural:
            return str(other.text)
    return _inflected(str(u.lemma_), plural)


def _inflected(lemma: str, plural: bool) -> str:
    from core.language.english_grammar import plural as many

    return many(lemma) if plural else lemma


def _restated(question: str, doc: Any, bound: dict[str, Any], moods: dict[str, str], keep: set[str]) -> str:
    """``question`` with its shared nouns named as ``bound`` names them and its verbs in the moods of ``moods``."""
    words: dict[int, str] = {}
    dropped: set[int] = set()
    for t in doc:
        if _kept(t, keep) or t.dep_ in _PREDICATED:
            continue
        u = bound.get(_lemma(t))
        if u is not None:
            words[t.i] = _form(u, "Plur" in t.morph.get("Number"))
            # A proper name takes no determiner: "each side's pieces" said as "White's pieces".
            if u.pos_ == "PROPN":
                dropped |= {c.i for c in t.children if c.dep_ == "det"}
        elif t.pos_ == "VERB" and _lemma(t) in moods and not any(c.dep_ in {"aux", "auxpass"} for c in t.children):
            words[t.i] = moods[_lemma(t)]
    if not words:
        return question
    return "".join(words.get(t.i, t.text) + t.whitespace_ for t in doc if t.i not in dropped).strip()
