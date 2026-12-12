"""A game of pieces on a board of squares, played in turns, read from its rules: what the game piece of her engine
(core/making/pieces/game.js) is told it is made of.

Bryan, 9 December 2026: "those kits should be general. i didnt really want them of specific games. the idea is to be
able to build ANYTHING so building kits that only target one thing dont help, right?" The board kit held four games, and
what was asked was read as whichever of the four it was nearest: asked that day for a chess explorer, she built a game of
sliding numbered tiles. The game piece holds no game. It holds what games on squares are made of: who plays, what may be
put on the board, how each kind of piece may move and take, where the pieces begin, and how it ends. Draughts, four in a
row and reversi are each only what is said of these.

What it is made of is read from its rules. Where what was asked says how it is played, that is the rules. Where it names
a game and says nothing of how it is played, the rules are looked up: the web first, as a person who did not know them
would (asking_her_sources). Her model is not asked for them, and fills in nothing.

Each part is a plain sentence of how a game on squares may be played, and it is read by entailment
(core/epistemics/what_her_record_refutes.py, how_likely_each_follows): the part is taken where the sentence more likely
follows from the rules than not. Numbers are read the same way, each number the rules give tried in the sentence. Read
from a page, each sentence is held against the sentences of the page nearest it in meaning, each with the one before it,
for "They move diagonally" says nothing without the sentence that says what they are.

What cannot be read is named, and nothing is built of it: where no way to play, no board, no end or, for pieces that
move, no place to begin is read, the game is not one the piece can be told, and it is made as before.

Nothing here knows a game, a piece or a word of one.
"""
from __future__ import annotations

import functools
import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("Making.WhatABoardGameIs")

__all__ = ["ENDS_SAID", "PUT_SAID", "SIDES_SAID", "Reading", "course_of", "read", "rules_looked_up"]

#: Whether it is played by two, each against the other, or by one alone.
SIDES_SAID: dict[int, str] = {2: "Two players play against each other.", 1: "One person plays it alone."}

#: What a player may put on the board in a turn: anywhere empty, into a column where it falls, or only where it closes a line
#: of the other side's pieces, which turn over.
PUT_SAID: dict[str, str] = {
    "put": "On each turn, a player places a new piece on an empty square of the board.",
    "drop": "Players drop their pieces into the columns of the board.",
    "flank": "A piece may only be put where it traps a line of the opponent's pieces, and the trapped pieces change to the player's colour.",
}

#: How big the board is: tried with each number the rules give.
SIZE_SAID = "The board is {} by {}."
COLUMNS_SAID = "The board has {} columns."
ROWS_SAID = "The board has {} rows."

#: The word the sentences here say a playing piece with: what the rules say of it, they say of every kind.
A_PIECE = "piece"
#: The words the sentences above are said in. Such a word names no kind of its own: it is tried as one only where the rules
#: name no other, as where every piece is just a piece.
OWN_WORDS = frozenset(re.findall(r"[a-z]+", " ".join([*SIDES_SAID.values(), *PUT_SAID.values(), COLUMNS_SAID, ROWS_SAID,
                                                    "A piece is a playing piece."]).lower()))

#: How a kind of piece may move: each sentence says one way, and what it says in the game piece's own terms.
MOVES_SAID: dict[tuple[str, str], str] = {
    ("step", "forward"): "A {} moves one square forward.",
    ("step", "forward diagonal"): "A {} moves one square diagonally forward.",
    ("step", "diagonal"): "A {} moves one square diagonally, forwards or backwards.",
    ("step", "orthogonal"): "A {} moves one square up, down, left or right.",
    ("step", "all"): "A {} moves one square in any direction.",
    ("slide", "orthogonal"): "A {} moves any number of squares along a row or a column.",
    ("slide", "diagonal"): "A {} moves any number of squares diagonally.",
    ("slide", "all"): "A {} moves any number of squares in any direction.",
    ("leap", "1,2"): "A {} moves in an L shape: two squares one way and then one square to the side.",
    ("hop", "orthogonal"): "A {} jumps over a piece next to it, along a row or a column, into the empty square beyond it.",
    ("hop", "diagonal"): "A {} jumps diagonally over a piece next to it into the empty square beyond it.",
}

#: Whether a thing the rules name is one of the pieces the game is played with.
PIECE_SAID = "A {} is one of the playing pieces of the game."

#: Whether what is said of a kind is how it takes the other side's pieces.
TAKING_SAID = "A {} captures an opponent's piece."

#: How a kind of piece may take the other side's: by moving onto it, one square diagonally forward, or by jumping over it.
TAKES_SAID: dict[tuple[str, str], str] = {
    ("onto", ""): "A {} captures in the way it moves.",
    ("step", "forward diagonal"): "A {} captures diagonally forward.",
    ("step", "orthogonal"): "A {} captures up, down, left or right.",
    ("hop", "forward diagonal"): "A {} captures by jumping diagonally forward.",
    ("hop", "diagonal"): "A {} captures by jumping diagonally.",
    ("hop", "orthogonal"): "A {} captures by jumping up, down, left or right.",
}

#: What more may be so of a kind of piece.
FIRST_SAID = "On its first move, a {} may move two squares forward."
AGAIN_SAID = "A {} may jump again and again in the same turn while it can."
BECOMES_SAID = "A {} that reaches the far side of the board becomes a {}."
ROYAL_SAID = "A player whose {} is attacked and cannot escape loses the game."

#: Where each kind begins: on every square of so many rows nearest each player, or on the dark squares of them.
#: Each said two ways, of the rows nearest a side and of its back rows; what is read is the likelier.
ROWS_START_SAID = ("Each side has {} along the {} nearest it at the start.", "Each side's {} stand on its back {}.")
DARK_START_SAID = ("Each side has {} on the dark squares of the {} nearest it at the start.",
                   "Each side's {} stand on the dark squares of its back {}.")
_ROWS_SAID = {1: "row", 2: "two rows", 3: "three rows", 4: "four rows"}

#: Which row a kind begins on, counted from its own side; and where in that row: filling it, at both its ends, in its middle, on
#: every other square of it, or next to another kind on the same row. What a page says of a row is solved square by square
#: (``_placed``), the kinds said to stand next to one already placed taking the free squares beside it.
ROW_SAID = "Each side's {} begin on its {} row."
_ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth"}
IN_ROW_SAID: dict[str, str] = {
    "fill": "Each side's {} fill its {} row.",
    "ends": "Each side's {} begin at both ends of its {} row.",
    "middle": "Each side's {} begins in the middle of its {} row.",
    "every other": "Each side's {} begin on every other square of its {} row.",
}
BESIDE_SAID = "Each side's {} begin next to its {}."

#: Where the pieces begin where the board does not begin empty or with rows of them.
START_SAID: dict[str, str] = {
    "centre": "The game begins with four pieces in the centre of the board, two of each player's, placed diagonally.",
    "full but a corner": "The board begins full of pieces except for one empty square in a corner.",
    "full but the centre": "The board begins full of pieces except for the empty square in the middle.",
    "alternating": "The board begins full, with the two players' pieces on alternating squares like a checkerboard.",
}

#: The other ways the board may begin, against which those above are read.
BEGINS_OTHERWISE: dict[str, str] = {
    "empty": "The board begins empty.",
    "rows": "Each player's pieces begin on the rows nearest that player.",
}

#: Whether a player who can take must take.
MUST_TAKE_SAID = "A player who is able to capture must capture."

#: How it ends, in the game piece's own terms.
LINE_SAID = "A player who gets {} of their pieces in a row wins."
#: A draw by the same position so many times, which the board engine ends on ("repeats"). A draw by so many moves with nothing
#: taken is not read: rules count each player's moves without saying so (chess's "during the previous 50 moves" is fifty of
#: each), her reader takes "50 moves" for fifty in all (0.997, against 0.52 for fifty each), and a count read so would end a
#: game at half its length.
REPEATS_SAID = "The game is a draw when the same position occurs {} times."
#: No bound on how many: a repeat is whatever number the rules give for it.
INFINITE = float("inf")
ENDS_SAID: dict[str, tuple[dict[str, Any], str]] = {
    "no moves loses": ({"when": "no moves", "then": "loses"}, "A player who cannot make a move loses."),
    "no moves draws": ({"when": "no moves", "then": "draws"}, "If the player to move has no legal move, the game is a draw."),
    "none left loses": ({"when": "left", "n": 0, "then": "loses"}, "A player who has lost all of their pieces loses."),
    "all taken wins": ({"when": "left", "n": 0, "then": "loses"}, "A player who captures all of the opponent's pieces wins."),
    "reach wins": ({"when": "reach", "then": "wins"}, "A player who moves a piece to the far side of the board wins."),
    "full draws": ({"when": "full", "then": "draws"}, "If the board fills up and nobody has won, the game is a draw."),
    "most": ({"when": "full", "then": "most"}, "The winner is the player who has the most pieces of their colour on the board when the game ends."),
    "one left wins": ({"when": "left", "n": 1, "then": "wins"}, "The puzzle is solved when only one piece is left."),
}
#: Ends said of a puzzle one person solves alone, read only of a game played alone. LIVE 11 December 2026 Hexapawn's rules,
#: played by two, bore out "the puzzle is solved when only one piece is left" (0.61), and its course was won by losing pieces.
ENDS_OF_ONE_ALONE = frozenset({"one left wins"})

#: Numbers as words, for rules that say "eight rows" or "fifty moves": the language's own, not a game's. A number said as so
#: many times over ("threefold") is the number.
_NUMBER_WORDS = {w: n for n, w in enumerate(("zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
                                              "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen",
                                              "nineteen", "twenty"))}
_NUMBER_WORDS |= {w: 10 * n for n, w in enumerate(("thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"), start=3)}
_NUMBER_WORDS |= {"hundred": 100} | {f"{w}fold": n for w, n in list(_NUMBER_WORDS.items()) if 1 < n <= 20}

#: How many of a page's sentences nearest a part are read for it.
NEAREST = 6
#: The most squares across or down the game piece lays out.
MOST_SQUARES = 19


@dataclass
class Reading:
    """What the rules were read as: the course the game piece is told, what it was read from, and what could not be read."""

    course: dict[str, Any] | None
    said: list[str] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)
    where: list[str] = field(default_factory=list)


class _Rules:
    """The rules read: what was asked, and the sentences of any page looked up, each with the one before it."""

    def __init__(self, asked: str, pages: Sequence[str] = ()) -> None:
        self.asked = _by(" ".join(str(asked or "").split()))
        self.sentences = [_by(s) for s in _sentences(self.asked)] if self.asked else []
        self.windows: list[str] = []
        for text in pages:
            said = [_by(s) for s in _sentences(text)]
            self.windows.extend(f"{a} {b}".strip() for a, b in zip(["", *said], said, strict=False))
        self._vectors: Any = None
        self._words: Any = None
        self._cache: dict[tuple[str, str], float] = {}
        # What the rules say they call things ("eight rows (called ranks)"), read once (core/language/what_a_text_calls_things.py).
        from core.language.what_a_text_calls_things import names_given

        self.called = names_given([self.asked, *pages])
        self._in_its_names: dict[tuple[str, tuple[str, ...]], str] = {}

    def _near(self, hypotheses: Sequence[str], most: int = NEAREST, about: str = "") -> list[str]:
        """What was asked, and the ``most`` of the page's sentences nearest any of ``hypotheses`` in meaning and in words;
        where ``about`` is given, only those that speak of it as a thing."""
        own = [self.asked, *(s for s in self.sentences if s != self.asked)] if len(self.sentences) > 1 else [self.asked]
        if about:
            own = [s for s in own if _speaks_of(s, about)]
        if not self.windows:
            return own
        order = self._order(hypotheses)
        if about:
            words = self._by_words()
            order = [i for i in order if words.has(i, about)]
            found: list[int] = []
            for i in order:
                if len(found) >= most:
                    break
                if _speaks_of(self.windows[i], about):
                    found.append(i)
            return [*own, *(self.windows[i] for i in found)]
        return [*own, *(self.windows[i] for i in order[:most])]

    def _order(self, hypotheses: Sequence[str]) -> list[int]:
        """Every sentence of the page, nearest ``hypotheses`` first."""
        import numpy as np

        from core.language.learned_matcher import embed_sentences

        if self._vectors is None:
            vectors = embed_sentences(self.windows)
            self._vectors = np.asarray(vectors, dtype=np.float64) if len(vectors) == len(self.windows) else False
            if self._vectors is not False:
                self._vectors /= np.linalg.norm(self._vectors, axis=1, keepdims=True) + 1e-12
        by_words = self._by_words().ranked(hypotheses)
        if self._vectors is False:
            return by_words
        asked = np.asarray(embed_sentences(list(hypotheses)), dtype=np.float64)
        if asked.ndim != 2 or len(asked) != len(hypotheses):
            return by_words
        asked /= np.linalg.norm(asked, axis=1, keepdims=True) + 1e-12
        near = (self._vectors @ asked.T).max(axis=1)
        # Nearest in meaning and nearest in words, fused as her search fuses its rankings: a sentence that names the piece or
        # the end asked about is read, where meaning alone ranked it 17th of 515 (LIVE 11 December 2026, Chess's
        # fifty-move rule) behind sentences about other ends.
        from core.knowledge.passage_index import fused

        return fused([[int(i) for i in np.argsort(-near)], by_words], limit=len(self.windows))

    def _by_words(self) -> Any:
        from core.knowledge.passage_index import WordIndex

        if self._words is None:
            self._words = WordIndex(self.windows)
        return self._words

    def likely(self, hypotheses: Sequence[str], *, about: str = "", kept: Sequence[str] = ()) -> list[float] | None:
        """For each hypothesis, the most likely it follows from any of the rules nearest it; None without her reader. Where
        the hypotheses are of a thing, ``about``, only what speaks of it as a thing can bear them out. ``kept`` are the words
        the hypotheses took from the page, and ``about`` is one."""
        best = [0.0] * len(hypotheses)
        kept = [*kept, about] if about else list(kept)
        for premise in self._near(hypotheses, about=about):
            if not premise.strip():
                continue
            got = self.given(premise, hypotheses, kept=kept)
            if got is None:
                return None
            best = [max(b, p) for b, p in zip(best, got, strict=True)]
        return best

    def given(self, premise: str, hypotheses: Sequence[str], *, kept: Sequence[str] = ()) -> list[float] | None:
        """How likely each hypothesis follows from what ``premise`` says holds; None without her reader.

        Each is asked as it is and in the words of ``premise`` (core/language/asked_in_its_words.py), and is as likely as the
        likelier: what the hypotheses share named as the premise names it, and their verbs in its mood. LIVE 11 December
        2026 "a piece may move one space diagonally forward" bore out "a piece moves one square diagonally forward" at 0.03.
        ``kept`` are the words the hypotheses took from the page, and are never renamed.

        What the rules say they call a thing, a hypothesis is also asked by that name, of a premise with a sentence that says
        all it says: LIVE 12 December 2026 "a rook moves any number of squares along a row or a column" followed 0.027 from
        Chess's "a rook can move any number of squares along a rank or file", where the page had said its rows are called
        ranks. Asked of every premise, "players drop their pieces into the files of the board" followed 0.66 from a sentence
        of Chess that says nothing of dropping.

        A sentence that puts one clause as the condition of another says neither holds alone: "if one restricts the game with
        the rule that taking is compulsory, the result is another game" does not say taking is compulsory here. Where a
        hypothesis follows from such a condition by itself, the condition is what bore it out, and it is weighed by what the sentence says apart from the condition. A rule with a condition ("a
        player loses if they cannot move") is kept: its condition alone does not bear the rule out.

        A condition bears a hypothesis out by itself where it alone makes it more likely than not, the bar every reading here
        is taken at."""
        from core.language.asked_in_its_words import asked_in_its_words, restated_in_its_words

        plain = asked_in_its_words(hypotheses, premise, kept)
        named = [self._in_names_called(h, kept) for h in hypotheses]
        # A hypothesis said in the names the rules give is asked only of a sentence that says all it says.
        in_names = restated_in_its_words(named, premise, kept) if named != list(hypotheses) else []
        forms = [list(dict.fromkeys(f for f in (h, said, in_names[i] if in_names and named[i] != h else None) if f))
                 for i, (h, said) in enumerate(zip(hypotheses, plain, strict=True))]
        todo = list(dict.fromkeys(f for each in forms for f in each if (premise, f) not in self._cache))
        if todo:
            got = self._follows(premise, todo)
            if got is None:
                return None
            # Only what the whole sentence makes more likely than not can be taken from it, so only that is weighed apart.
            taken = [i for i, p in enumerate(got) if p > 0.5]
            for condition, rest in _supposed(premise) if taken else []:
                alone = self._follows(condition, [todo[i] for i in taken])
                if alone is None:
                    return None
                borne = [i for i, q in zip(taken, alone, strict=True) if q > 0.5]
                if borne:
                    apart = self._follows(rest, [todo[i] for i in borne]) if rest.strip() else [0.0] * len(borne)
                    if apart is None:
                        return None
                    for i, p in zip(borne, apart, strict=True):
                        got[i] = min(got[i], p)
            self._cache.update({(premise, h): p for h, p in zip(todo, got, strict=True)})
        return [max(self._cache[(premise, f)] for f in each) for each in forms]

    def _in_names_called(self, hypothesis: str, kept: Sequence[str]) -> str:
        if not self.called:
            return hypothesis
        key = (hypothesis, tuple(kept))
        if key not in self._in_its_names:
            from core.language.what_a_text_calls_things import in_the_names_given

            self._in_its_names[key] = in_the_names_given(hypothesis, self.called, kept)
        return self._in_its_names[key]

    def _follows(self, premise: str, hypotheses: Sequence[str]) -> list[float] | None:
        from core.epistemics.what_her_record_refutes import how_likely_each_follows

        got = how_likely_each_follows(premise, list(hypotheses))
        return None if got is None else list(got)


    def numbers(self, hypotheses: Sequence[str]) -> list[int]:
        """Every number the rules nearest ``hypotheses`` give, in figures or in words."""
        found: list[int] = []
        for text in self._near(hypotheses):
            for word in re.findall(r"[A-Za-z]+|\d+", text):
                n = int(word) if word.isdigit() else _NUMBER_WORDS.get(word.lower())
                if n is not None and n not in found:
                    found.append(n)
        return found


def _supposed(text: str) -> list[tuple[str, str]]:
    """Each clause ``text`` puts as the condition of another ("if ..."), with what the text says apart from it, read by her
    grammar; none where it cannot be parsed."""
    from core.language.english_grammar import LARGE, parse

    doc = parse(text, LARGE) if text.strip() else None
    if doc is None:
        return []
    out = []
    for clause in doc:
        if clause.dep_ == "advcl" and any(c.dep_ == "mark" and c.lower_ == "if" for c in clause.children):
            inside = {t.i for t in clause.subtree}
            beside = {clause.left_edge.i - 1, clause.right_edge.i + 1}
            condition = "".join(t.text_with_ws for t in clause.subtree if not (t.dep_ == "mark" and t.head.i == clause.i)).strip()
            rest = "".join(t.text_with_ws for t in doc if t.i not in inside and not (t.is_punct and t.i in beside and t.text != "."))
            out.append((condition, re.sub(r"\s+([.,;:!?])", r"\1", rest).strip()))
    return out



def _by(text: str) -> str:
    """A size written with a times sign, "8x8" or "15 × 15", in the words it is read as: "8 by 8"."""
    return re.sub(r"(\d+)\s*[x×X]\s*(\d+)", r"\1 by \2", text)


def _sentences(text: str) -> list[str]:
    from core.language.english_grammar import parse

    out: list[str] = []
    for line in str(text or "").splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        doc = parse(line)
        out.extend(w for s in (doc.sents if doc is not None else [line]) if (w := " ".join(str(getattr(s, "text", s)).split())))
    return out


def _followed(rules: _Rules, said: dict[Any, str], fill: str | None = None) -> dict[Any, float] | None:
    texts = [s.format(fill) if fill is not None else s for s in said.values()]
    got = rules.likely(texts, kept=[fill] if fill else [])
    return None if got is None else dict(zip(said, got, strict=True))


def _number(rules: _Rules, sentence: str, least: int, most: float) -> tuple[int | None, float]:
    """The number the rules most likely give in ``sentence``, where one more likely follows than not."""
    tried = [n for n in rules.numbers([sentence.format("some")]) if least <= n <= most]
    if not tried:
        return None, 0.0
    got = rules.likely([sentence.format(n) for n in tried])
    if not got:
        return None, 0.0
    best = max(range(len(tried)), key=got.__getitem__)
    return (tried[best], got[best]) if got[best] > 0.5 else (None, got[best])


def _size(rules: _Rules) -> tuple[int | None, int | None]:
    """The board's columns and rows as the rules most likely give them together, where that more likely follows than not."""
    tried = [n for n in rules.numbers([SIZE_SAID.format("some", "some")]) if 2 <= n <= MOST_SQUARES]
    pairs = [(c, r) for c in tried for r in tried]
    got = rules.likely([SIZE_SAID.format(c, r) for c, r in pairs]) if pairs else None
    if not got:
        return None, None
    best = max(range(len(pairs)), key=got.__getitem__)
    return pairs[best] if got[best] > 0.5 else (None, None)


def _named(rules: _Rules) -> list[str]:
    """The things the rules say do something, by grammar, each once, by what its words come to: what does it in a clause, or what
    somebody is told to do it to. Each may be a kind of piece; it is one where what it does reads as moving or taking. The words
    the reader's own sentences are said in come last, tried only where nothing else is a kind."""
    from core.language.english_grammar import LARGE, parse

    names: list[str] = []
    with_the_word_before: dict[str, str] = {}
    said = [s.format("piece") for s in (*MOVES_SAID.values(), *TAKES_SAID.values())]
    for text in [rules.asked, *rules._near(said, most=4 * NEAREST)]:
        doc = parse(text, LARGE)
        for token in (doc if doc is not None else []):
            lemma = token.lemma_.lower()
            if (token.pos_ == "NOUN" and lemma.isalpha() and len(lemma) > 1 and lemma not in names
                    and (token.dep_ in {"nsubj", "nsubjpass"} or (token.dep_ in {"dobj", "obj"} and token.head.pos_ == "VERB"))):
                names.append(lemma)
                if token.i > 0:
                    with_the_word_before[lemma] = f"{doc[token.i - 1].lemma_.lower()} {lemma}"
    who = _who_plays()
    # A kind of piece has a body. Her grammar cannot tell "ability" from "king" as what a moving verb is said of, and her
    # dictionary can: a noun none of whose senses names a physical thing is not a kind (core/language/what_a_word_names.py).
    # LIVE 11 December 2026 Russian draughts gave "ability" as a kind, and Dameo "positioning".
    from core.language.what_a_word_names import can_name_a_thing, senses_with_a_body

    def as_her_dictionary_has_it(name: str) -> str:
        # A word her grammar calls a noun and her dictionary has no noun for may be the end of a noun of two words her
        # dictionary has whole. Chess's "capturing en passant" gave "passant" as a kind; "en passant" is a capture.
        pair = with_the_word_before.get(name)
        if pair and senses_with_a_body(name) is None and senses_with_a_body(pair) is not None:
            return pair
        return name

    names = [n for n in names if n not in who and can_name_a_thing(as_her_dictionary_has_it(n)) is not False]
    return [n for n in names if n not in OWN_WORDS] + [n for n in names if n in OWN_WORDS]


@functools.cache
def _who_plays() -> frozenset[str]:
    """The reader's own word for those who play, read by her grammar from its own sentences of who plays: what does the
    playing in them. Those who play are not pieces, whatever a game's rules say they do: LIVE 11 December 2026 Kōnane's "a
    player captures an enemy piece by hopping over it with their own piece" made the player a piece that hops, and its
    pieces were never tried."""
    from core.language.english_grammar import LARGE, parse

    who: set[str] = set()
    for sentence in SIDES_SAID.values():
        doc = parse(sentence, LARGE)
        for token in (doc if doc is not None else []):
            if token.dep_ in {"nsubj", "nsubjpass"} and token.head.lemma_.lower() == "play":
                who.add(token.lemma_.lower())
    return frozenset(who)


@functools.lru_cache(maxsize=8192)
def _speaks_of(text: str, name: str) -> bool:
    """Whether ``text`` speaks of ``name`` as a thing: says it, by her grammar, as a noun. "Taking an opponent's camel" says
    "taking" as a doing, and "hostage-taking occurs" as a thing."""
    from core.language.english_grammar import LARGE, parse

    doc = parse(text, LARGE)
    return any(t.lemma_.lower() == name and t.pos_ in {"NOUN", "PROPN"} for t in (doc if doc is not None else []))


def _plural(name: str) -> str:
    """More than one of a kind, as English says it: "men", not "mans"."""
    from core.language.english_grammar import plural

    return plural(name)


def read(asked: str, pages: Sequence[str] = ()) -> Reading:
    """What the rules in ``asked`` and ``pages`` are read as; a course of None, with what could not be read, where the game
    piece cannot be told it."""
    rules = _Rules(asked, pages)
    said: list[str] = []
    gaps: list[str] = []
    sides = _followed(rules, SIDES_SAID)
    if sides is None:
        return Reading(None, gaps=["her reader of what follows could not be had"])
    two = 1 if sides[1] > 0.5 and sides[1] > sides[2] else 2
    said.append("played by two" if two == 2 else "played alone")

    # Both sides at once, as a size is most often said ("a 7 by 7 board"); where no size is read so, each side alone.
    columns, rows = _size(rules)
    if not columns:
        columns, _c = _number(rules, COLUMNS_SAID, 2, MOST_SQUARES)
        rows, _r = _number(rules, ROWS_SAID, 2, MOST_SQUARES)
    if columns and not rows:
        rows, columns_only = columns, True
    elif rows and not columns:
        columns, columns_only = rows, True
    else:
        columns_only = False
    if not columns or not rows:
        gaps.append("how big the board is")
    else:
        said.append(f"on a board {columns} by {rows}" + (", taken as square for only one side of it was read" if columns_only else ""))

    put = _followed(rules, PUT_SAID) or {}
    adds: list[dict[str, Any]] = []
    if put.get("drop", 0) > 0.5:
        adds.append({"kind": "piece", "drop": True})
        said.append("a piece dropped into a column falls")
    elif put.get("flank", 0) > 0.5:
        adds.append({"kind": "piece", "flank": True})
        said.append("a piece is put only where it traps a line of the other side's, which turn")
    elif put.get("put", 0) > 0.5:
        adds.append({"kind": "piece"})
        said.append("a piece is put on an empty square")

    kinds: list[dict[str, Any]] = [{"name": "piece"}] if adds else []
    start: list[dict[str, Any]] = []
    moving: list[str] = []
    nearest: dict[str, float] = {}
    for name in _named(rules):
        if name in OWN_WORDS and moving:
            continue
        kind, how, begins, nearest[name] = _moves_of(rules, name, two)
        if not kind["moves"]:
            continue
        kinds.append(kind)
        moving.append(name)
        said.append(f"a {name} {how}")
        if begins:
            start.append(begins)
    for kind in kinds[1 if adds else 0:]:
        others = {k["name"]: BECOMES_SAID.format(kind["name"], k["name"]) for k in kinds if k is not kind and k["name"] != "piece"}
        if others:
            became = rules.likely(list(others.values()), kept=[kind["name"]]) or []
            best = max(range(len(became)), key=became.__getitem__) if became else None
            if best is not None and became[best] > 0.5:
                kind["becomes"] = list(others)[best]
                said.append(f"a {kind['name']} reaching the far side becomes a {kind['becomes']}")
    if not adds and not moving:
        gaps.append("any way to play: nothing is put on the board and no piece is read as moving")
    # Where in its row each kind begins, where that is likelier than its filling the rows nearest its side.
    for name, (row, files, chance) in (_rows_of(rules, moving, columns) if moving and columns else {}).items():
        if chance > nearest.get(name, 0.0):
            start = [s for s in start if s.get("kind") != name] + [{"kind": name, "side": "both", "at": [[f, row] for f in sorted(files)]}]
            said.append(f"each side's {_plural(name)} begin on its {_ORDINALS[row + 1]} row")

    # How the board begins is one of its ways, the board empty and rows of pieces before each player among them: the likeliest,
    # where it more likely follows than not.
    begun = _followed(rules, {**START_SAID, **BEGINS_OTHERWISE}) or {}
    whole = max(begun, key=begun.get) if begun else None
    if whole in START_SAID and begun[whole] > 0.5:
        kind = kinds[0]["name"] if kinds else "piece"
        start = [s for s in start if s.get("kind") != kind] + _whole_start(whole, kind, columns or 0, rows or 0)
        said.append({"centre": "four begin in the centre", "full but a corner": "the board begins full but a corner",
                     "full but the centre": "the board begins full but its middle", "alternating": "the board begins full, the sides alternating"}[whole])
    # A kind the page counts begins on as many squares as it counts, whichever reading placed it. LIVE 11 December 2026
    # Minishogi's one pawn a side was read as filling the two rows nearest each side.
    counted = _counts(rules, list(dict.fromkeys(str(s.get("kind")) for s in start))) if start else {}
    start = [s for s in start if s.get("kind") not in counted or counted[s["kind"]] in _covered(s, columns or 0)]
    if moving and not start:
        gaps.append("where the pieces begin")

    ends: list[dict[str, Any]] = []
    line, _l = _number(rules, LINE_SAID, 3, max(columns or 0, rows or 0, 3))
    if line:
        ends.append({"when": "line", "n": line, "then": "wins"})
        said.append(f"{line} in a row wins")
    other = _followed(rules, {k: s for k, (_e, s) in ENDS_SAID.items()}) or {}
    for name, chance in other.items():
        if chance > 0.5 and (two == 1 or name not in ENDS_OF_ONE_ALONE):
            ends.append(dict(ENDS_SAID[name][0]))
            said.append(ENDS_SAID[name][1][:1].lower() + ENDS_SAID[name][1][1:].rstrip("."))
    if moving:
        again, _r = _number(rules, REPEATS_SAID, 2, INFINITE)
        if again:
            ends.append({"when": "repeats", "n": again, "then": "draws"})
            said.append(f"the same position {again} times draws")
    if any(k.get("royal") for k in kinds):
        stuck = [e for e in ends if e["when"] == "no moves"]
        ends = [e for e in ends if e["when"] != "no moves"] + [{"when": "no moves", "then": "loses",
                                                               "safe": "draws" if any(e["then"] == "draws" for e in stuck) else "loses"}]
    if not ends:
        gaps.append("how it ends")
    must = rules.likely([MUST_TAKE_SAID]) if moving else None
    if gaps:
        return Reading(None, said, gaps)
    course: dict[str, Any] = {"columns": columns, "rows": rows, "sides": two, "kinds": kinds, "start": start, "adds": adds, "ends": ends,
                              "checkered": any(s.get("squares") == "dark" for s in start)}
    if must and must[0] > 0.5:
        course["must_take"] = True
        said.append("a capture that can be made must be")
    return Reading(course, said, gaps)


def _moves_of(rules: _Rules, name: str, sides: int) -> tuple[dict[str, Any], str, dict[str, Any] | None, float]:
    """A kind of piece: how it moves and takes, and where it begins, read from the rules in one reading; and that said, and how
    likely it begins there."""
    # What it does is read a clause at a time: whether the clause is of how it takes, and then which way of moving or of taking it
    # says, the one it most likely says, where that more likely follows than not. A sentence read whole is read as every way
    # whose words it shares: "steps forward and captures diagonally forward" reads as moving diagonally.
    read_moves: list[tuple[str, str]] = []
    read_takes: list[tuple[str, str]] = []
    removes = False
    # What is said of a piece in general is said of each kind, and makes nothing a kind: LIVE 10 December 2026 a rules page of
    # Halma made a kind of piece of every noun it said anything of ("hop", "camp", "objective", "gameplay"), each moving as
    # "a piece" moves there. A kind is one the rules say is one of the pieces, and say something of, by its own name, that is
    # a way it moves or takes.
    own = set(_clauses(rules, name, own=True)) if name != A_PIECE else None
    if own is not None:
        # Only a sentence that speaks of the thing as a thing can say it is a piece. LIVE 11 December 2026 "an ability is one
        # of the playing pieces" followed 0.93 from a sentence of Russian draughts on offering a draw, which says nothing of
        # an ability, and "a taking is" 0.98 from Arimaa's "taking an opponent's camel hostage", which says "taking" as a
        # doing.
        typed = rules.likely([PIECE_SAID.format(name)], about=name)
        if not own or not typed or typed[0] <= 0.5:
            return {"name": name, "moves": []}, "", None, 0.0
    by_own = False
    for clause in _clauses(rules, name):
        taking = rules.given(clause, [TAKING_SAID.format(name)])
        said = TAKES_SAID if taking and taking[0] > 0.5 else MOVES_SAID
        chances = rules.given(clause, [s.format(name) for s in said.values()], kept=[name]) or []
        if not chances:
            continue
        best = max(range(len(chances)), key=chances.__getitem__)
        way = list(said)[best]
        if chances[best] <= 0.5 or way in (read_takes if said is TAKES_SAID else read_moves):
            continue
        (read_takes if said is TAKES_SAID else read_moves).append(way)
        by_own = by_own or own is None or clause in own
        if said is MOVES_SAID and way[0] == "hop":
            gone = rules.given(clause, [REMOVED_SAID])
            removes = removes or bool(gone and gone[0] > 0.5)
    # What is said to do nothing that moves or takes is no kind of piece, and nothing more is read of it; nor is what only a
    # piece in general is said to do.
    if (not read_moves and not read_takes) or not by_own:
        return {"name": name, "moves": []}, "", None, 0.0
    many = _plural(name)
    starts = {(n, dark, i): said.format(many, rows) for n, rows in _ROWS_SAID.items() for dark in (False, True)
              for i, said in enumerate(DARK_START_SAID if dark else ROWS_START_SAID)}
    asked = {("again",): AGAIN_SAID.format(name), ("first",): FIRST_SAID.format(name), ("royal",): ROYAL_SAID.format(name),
             **{("start", *k): s for k, s in starts.items()}}
    got = rules.likely(list(asked.values()), kept=[name]) or [0.0] * len(asked)
    p: dict[tuple[Any, ...], float] = {}
    for k, chance in zip(asked, got, strict=True):
        k = k[:3] if k[0] == "start" else k
        p[k] = max(p.get(k, 0.0), chance)
    # A piece takes by moving onto what it takes where it is said to, or where every way it is said to take is one of the ways it
    # moves; a way of taking beside them (one square diagonally ahead, for a piece that moves straight ahead), or a jump over
    # what is taken, is its own, and the piece moves only onto empty squares.
    goes = set().union(*(_ways(dirs) for how, dirs in read_moves if how != "leap")) if read_moves else set()
    beside = [t for t in read_takes if t[0] == "step" and not _ways(t[1]) <= goes]
    own_way = bool(beside) or any(t[0] == "hop" for t in read_takes)
    to = "empty" if own_way else "either"
    out: list[dict[str, Any]] = []
    for how, dirs in read_moves:
        if how == "hop":
            out.append({"how": "hop", "dirs": dirs, "over": "any", **({} if removes else {"takes": False})})
        else:
            out.append({"how": "leap", "by": [1, 2], "to": to} if how == "leap" else {"how": how, "dirs": dirs, "to": to})
    for how, dirs in read_takes:
        if (how, dirs) in beside:
            out.append({"how": "step", "dirs": dirs, "to": "rival"})
        elif how == "hop":
            out.append({"how": "hop", "dirs": dirs, **({"over": "any"} if sides == 1 else {}), **({"again": True} if p[("again",)] > 0.5 else {})})
    if p[("first",)] > 0.5:
        out.append({"how": "step", "dirs": "forward", "n": 2, "to": "empty", "first": True})
    kind: dict[str, Any] = {"name": name, "moves": out, **({"royal": True} if p[("royal",)] > 0.5 else {})}
    how = "; ".join(s.format(name).split(" ", 2)[2].rstrip(".") for s in [*(MOVES_SAID[m] for m in read_moves), *(TAKES_SAID[t] for t in read_takes)])
    # How many rows, by whichever is likelier of all their squares and their dark ones; and the dark ones only where that more
    # likely follows than not, for pieces on the dark squares of a row are along it too.
    best = max((k for k in p if k[0] == "start"), key=p.get)
    dark = p[("start", best[1], True)] > 0.5
    begins = {"kind": name, "side": "both", "rows": best[1], "squares": "dark" if dark else "all"} if p[best] > 0.5 else None
    return kind, how, begins, p[best]


def _clauses(rules: _Rules, name: str, *, own: bool = False) -> list[str]:
    """What the rules say a kind of piece does, a clause at a time, each a sentence of its own with the kind doing it: "A pawn
    moves one square forward and captures diagonally" is two. A clause said of "it" or "they" is said of the kind that did the
    sentence before; one said of a piece in general is said of every kind, as "a piece captures by moving onto ..."; and one
    that tells somebody to do it to the kind ("jump a peg over ...") is said as a player doing it. ``own``: only what is said of
    the kind by its own name, and nothing said of a piece in general.

    A clause whose subject names, with "the", what the sentence before said the kind did is said of the kind's deed: after "a
    knight moves to any of the closest squares ...", "the move forms an L-shape" is said as "a knight's move forms an
    L-shape". Words after a colon that have no verb of their own say more of the clause the colon ends, and are read as part
    of it: "an L-shape: two squares vertically and one square horizontally". LIVE 12 December 2026 Chess's knight read no way
    of moving: its own sentence says where it goes only by what those squares are not, and the next said the L of "the
    move"."""
    from core.language.english_grammar import LARGE, parse

    said = [s.format(name) for s in (*MOVES_SAID.values(), *TAKES_SAID.values())]
    texts = [rules.asked, *rules.sentences, *rules._near(said, most=2 * NEAREST)[1:]]
    # What a colon is followed by is a clause of its own: read across it, "A puzzle ...: jump a peg over ..." made the
    # puzzle what jumps (9 December 2026). What "it" or "they" after the colon is said of is the kind before it: "a pawn may
    # be moved in two different ways: it may be moved one square vertically forward, or it may capture a pawn one square
    # diagonally ahead of it" lost both of its ways, read apart (11 December 2026).
    parts = [(i, part) for i, text in enumerate(texts) for part in re.split(r":\s+", text) if part.strip()]
    out: list[str] = []
    before = None
    # The deeds the sentence before said a kind did, by the verb's lemma; and whether the part before ended on a clause.
    did: dict[str, str] = {}
    ended_on_one = False
    for at, (i, text) in enumerate(parts):
        if at == 0 or parts[at - 1][0] != i:
            before, did, ended_on_one = None, {}, False
        # The large model, which reads "moves ... and captures by moving onto it" as two doings where the medium one reads a
        # plural "captures" (9 December 2026).
        doc = parse(text, LARGE)
        if doc is None:
            ended_on_one = False
            continue
        sentences = list(doc.sents)
        if ended_on_one and sentences and not any(t.pos_ in {"VERB", "AUX"} for t in sentences[0]):
            out[-1] = f"{out[-1][:-1]}: {' '.join(sentences[0].text.split()).rstrip('.) ')}."
            sentences = sentences[1:]
        ended_on_one = False
        for sentence in sentences:
            this = None
            doing: dict[str, str] = {}
            read = False
            for verb in sentence:
                if verb.pos_ != "VERB":
                    continue
                subject, head = None, verb
                while subject is None:
                    subject = next((c for c in head.children if c.dep_ in {"nsubj", "nsubjpass"}), None)
                    if subject is not None or head.dep_ != "conj":
                        break
                    head = head.head
                who = subject.lemma_.lower() if subject is not None else ""
                deed = ""
                if subject is not None and subject.pos_ == "PRON":
                    who = before or ""
                elif subject is not None and subject.pos_ == "NOUN" and who in did and \
                        any(c.dep_ == "det" and c.morph.get("Definite") == ["Def"] for c in subject.children):
                    who, deed = did[who], who
                if subject is not None and subject.pos_ == "NOUN" and this is None and not deed:
                    this = who
                if who and not deed:
                    doing[verb.lemma_.lower()] = who
                skip = {t.i for c in verb.children if c.dep_ in {"nsubj", "nsubjpass", "conj", "cc", "punct"} for t in c.subtree}
                words = " ".join(t.text for t in verb.subtree if t.i not in skip).strip()
                if not words:
                    continue
                # What a player is to do to it, said with "to", is an aim and not a way of playing: "for a player to either
                # advance a pawn to the opposite end of the board" bore out moving one square any way (11 December 2026).
                aim = any(c.tag_ == "TO" or (c.dep_ in {"aux", "mark"} and c.lower_ == "to") for c in verb.children)
                if who == name or (who == A_PIECE and not own):
                    out.append(f"A {name}'s {deed} {words}." if deed else f"A {name} {words}.")
                    read = True
                elif subject is None and not aim and any(c.dep_ in {"dobj", "obj"} and c.lemma_.lower() == name for c in verb.children):
                    out.append(f"A player {words}.")
                    read = True
            before = this or before
            did = doing
            ended_on_one = read
    return list(dict.fromkeys(out))


#: Whether a jump takes away what is jumped over.
REMOVED_SAID = "The piece that is jumped over is removed from the board."


#: The ways each name of ways goes, as the game piece has them (game.DIRS), forward being up.
_WAYS = {"orthogonal": {(0, -1), (0, 1), (-1, 0), (1, 0)}, "diagonal": {(-1, -1), (1, -1), (-1, 1), (1, 1)}, "forward": {(0, -1)},
         "forward diagonal": {(-1, -1), (1, -1)}}
_WAYS["all"] = _WAYS["orthogonal"] | _WAYS["diagonal"]


def _ways(dirs: str) -> set[tuple[int, int]]:
    return set(_WAYS.get(dirs, set()))


def _covered(start: dict[str, Any], columns: int) -> set[int]:
    """How many squares a side's start covers, in the game piece's terms: every count it could be, where the colouring of
    the board leaves that open."""
    if "at" in start:
        return {len(start["at"])}
    many = int(start.get("rows") or 0) * columns
    return {many} if start.get("squares", "all") == "all" else {many // 2, many - many // 2}


def _whole_start(how: str, kind: str, columns: int, rows: int) -> list[dict[str, Any]]:
    """The pieces as the board begins with them all, in the game piece's own terms (rows counted from each side's own back row)."""
    if how == "centre" and columns >= 2 and rows >= 2:
        c, r = columns // 2 - 1, rows // 2 - 1
        return [{"kind": kind, "side": "both", "at": [[c, r], [c + 1, r + 1]]}]
    if how in {"full but a corner", "full but the centre"}:
        empty = (0, rows - 1) if how == "full but a corner" else (columns // 2, rows // 2)
        return [{"kind": kind, "side": 0, "at": [[c, r] for r in range(rows) for c in range(columns) if (c, r) != empty]}]
    if how == "alternating":
        return [{"kind": kind, "side": 0, "rows": rows, "squares": "dark"}, {"kind": kind, "side": 1, "rows": rows, "squares": "light"}]
    return []


def _rows_of(rules: _Rules, names: Sequence[str], columns: int) -> dict[str, tuple[int, frozenset[int], float]]:
    """Where each kind begins in its row: {name: (row counted from its side's own back row, from 0; its squares along the row;
    how likely)}, for each kind whose row and squares are read.

    A row the page lists end to end by the names of its pieces ("in the following order, from left to right: rook, knight,
    bishop, ...") is read by its grammar (``_listed``). For the rest, which row each kind begins on is read, and then where in
    it: filling it, at both its ends, in its middle, on every other square, or next to another kind on the same row, as
    "horses begin the game next to the elephants" says. Those are solved square by square (``_placed``). A middle of a row
    with no one middle square is not read."""
    rows: dict[str, tuple[int, float]] = {}
    for name in names:
        got = rules.likely([ROW_SAID.format(_plural(name), _ORDINALS[r]) for r in _ORDINALS], about=name) or []
        best = max(range(len(got)), key=got.__getitem__) if got else None
        if best is not None and got[best] > 0.5:
            rows[name] = (best, got[best])
    out: dict[str, tuple[int, frozenset[int], float]] = {}
    for row in sorted({r for r, _p in rows.values()}):
        here = [n for n, (r, _p) in rows.items() if r == row]
        anchored: dict[str, frozenset[int]] = {}
        beside: dict[str, set[str]] = {}
        chance: dict[str, float] = {}
        for name in here:
            many, ordinal = _plural(name), _ORDINALS[row + 1]
            asked: dict[Any, str] = {how: said.format(name if how == "middle" else many, ordinal) for how, said in IN_ROW_SAID.items()}
            asked.update({("beside", o): BESIDE_SAID.format(many, _plural(o)) for o in here if o != name})
            got = rules.likely(list(asked.values()), about=name) or []
            p = dict(zip(asked, got, strict=False))
            how = max(IN_ROW_SAID, key=lambda h: p.get(h, 0.0))
            files = {"fill": range(columns), "ends": {0, columns - 1}, "every other": range(0, columns, 2),
                     "middle": {columns // 2} if columns % 2 else set()}[how]
            if p.get(how, 0.0) > 0.5 and files:
                anchored[name], chance[name] = frozenset(files), min(rows[name][1], p[how])
            else:
                beside[name] = {o for o in here if o != name and p.get(("beside", o), 0.0) > 0.5}
                chance[name] = min([rows[name][1], *(p[("beside", o)] for o in beside[name])])
        for name, files in _placed(columns, anchored, beside).items():
            out[name] = (row, files, chance[name])
    for name, (row, files, p) in _listed(rules, names, columns).items():
        out[name] = (row, files, p)
    # A kind the page counts begins on as many squares as it counts: LIVE 11 December 2026 Shogi's "in the second rank, each
    # player places their bishop ..." was read as bishops filling the row, nine of them.
    counted = _counts(rules, list(out))
    return {name: got for name, got in out.items() if counted.get(name, len(got[1])) == len(got[1])}


def _counts(rules: _Rules, names: Sequence[str]) -> dict[str, int]:
    """How many of each kind a side has, where the page says so by its grammar, a number on the kind's name ("eight pawns",
    "one bishop"), and says one number for it wherever it does."""
    from core.language.english_grammar import LARGE, parse

    kinds = set(names)
    words = rules._by_words()
    said: dict[str, set[int]] = {}
    for i, window in enumerate(rules.windows):
        if not any(words.has(i, name) for name in kinds):
            continue
        doc = parse(window, LARGE)
        for token in (doc if doc is not None else []):
            if token.lemma_.lower() not in kinds or token.pos_ not in {"NOUN", "PROPN"}:
                continue
            for number in (c for c in token.children if c.dep_ == "nummod"):
                n = int(number.text) if number.text.isdigit() else _NUMBER_WORDS.get(number.lower_)
                if n:
                    said.setdefault(token.lemma_.lower(), set()).add(n)
    return {name: next(iter(ns)) for name, ns in said.items() if len(ns) == 1}


def _placed(columns: int, anchored: dict[str, frozenset[int]], beside: dict[str, set[str]]) -> dict[str, frozenset[int]]:
    """The squares of one row each kind begins on: those anchored, and then, round by round, each kind said to stand next to
    one already placed on the free squares beside it. A square two kinds would take in the same round, or one already taken
    when anchored, is left to neither, for the page has not said whose it is."""
    claims: dict[int, list[str]] = {}
    for name, files in anchored.items():
        for f in files:
            claims.setdefault(f, []).append(name)
    placed = {n: frozenset(f for f in files if len(claims[f]) == 1) for n, files in anchored.items()}
    placed = {n: f for n, f in placed.items() if f}
    taken = set().union(*placed.values()) if placed else set()
    while True:
        wanted: dict[str, set[int]] = {}
        for name, others in beside.items():
            if name in placed:
                continue
            near = {f + d for o in others if o in placed for f in placed[o] for d in (-1, 1)}
            near = {f for f in near if 0 <= f < columns and f not in taken}
            if near:
                wanted[name] = near
        counts: dict[int, int] = {}
        for near in wanted.values():
            for f in near:
                counts[f] = counts.get(f, 0) + 1
        got = {n: frozenset(f for f in near if counts[f] == 1) for n, near in wanted.items()}
        got = {n: f for n, f in got.items() if f}
        if not got:
            return placed
        placed.update(got)
        taken |= set().union(*got.values())


def _listed(rules: _Rules, names: Sequence[str], columns: int) -> dict[str, tuple[int, frozenset[int], float]]:
    """A row a page lists end to end by the names of its pieces, read by its grammar: a run of as many names of kinds as the
    board has columns, with nothing between them but commas, "and" and "the". Which row it is, is read from that sentence.
    {name: (row, squares, how likely that row is the one)}."""
    from core.language.english_grammar import LARGE, parse

    kinds = set(names)
    words = rules._by_words()
    out: dict[str, tuple[int, frozenset[int], float]] = {}
    for i, window in enumerate(rules.windows):
        if sum(1 for name in kinds if words.has(i, name)) < 2:
            continue
        doc = parse(window, LARGE)
        for sentence in (doc.sents if doc is not None else []):
            runs: list[list[str]] = [[]]
            for token in sentence:
                if token.lemma_.lower() in kinds and token.pos_ in {"NOUN", "PROPN"}:
                    runs[-1].append(token.lemma_.lower())
                elif token.pos_ not in {"PUNCT", "CCONJ", "DET"}:
                    runs.append([])
            for run in runs:
                if len(run) != columns:
                    continue
                got = rules.given(sentence.text, [ROW_SAID.format("pieces", _ORDINALS[r]) for r in _ORDINALS]) or []
                best = max(range(len(got)), key=got.__getitem__) if got else None
                if best is None or got[best] <= 0.5:
                    continue
                for name in dict.fromkeys(run):
                    out[name] = (best, frozenset(f for f, n in enumerate(run) if n == name), got[best])
    return out


#: What a page found must be, to be read for a game's rules.
RULES_SAID = "This explains the rules of a game played with pieces on a board."


def _how_likely_rules(text: str) -> float | None:
    """How likely a page is the rules of a game on a board, read where it is nearest saying so; None where her reader cannot
    be had."""
    got = _Rules("", [text]).likely([RULES_SAID])
    return None if not got else got[0]


async def rules_looked_up(asked: str, *, library: Any = None) -> list[tuple[str, str]]:
    """The rules of what was asked, looked up where it says nothing of how it is played: each thing it names asked about on
    the web, as a person who did not know the game would, then the article her library has on it, each page read whole and
    kept where her reader takes it as rules (core/making/looking_it_up.py). [(where, text)], with what was looked at and why
    as ``.why``; [] where nothing is found."""
    import asyncio

    from core.making.looking_it_up import names_in, pages_on

    names = (await asyncio.to_thread(names_in, asked))[:3]
    return await pages_on([f"What are the rules of {name}?" for name in names], asked=asked, names=names,
                          says=_how_likely_rules, library=library)


async def course_of(asked: str) -> Reading:
    """The game asked for, read from what was asked, and from its rules looked up where what was asked does not say how it is
    played."""
    import asyncio

    reading = await asyncio.to_thread(read, asked)
    if reading.course is not None or "any way to play: nothing is put on the board and no piece is read as moving" not in reading.gaps:
        return reading
    pages = await rules_looked_up(asked)
    if not pages:
        why = "; ".join(getattr(pages, "why", ()) or ())
        reading.gaps.append("its rules, which were not found" + (f" ({why})" if why else ""))
        return reading
    again = await asyncio.to_thread(read, asked, [text for _where, text in pages])
    again.where = [where for where, _text in pages]
    return again
