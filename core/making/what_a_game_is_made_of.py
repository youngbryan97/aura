"""What a game of figures and things is made of, read from what was asked, and held at once until what happens settles it.

Her model filled in each game's course (core/making/kits.py WorldGame): how its player moves, what each thing is, where it
comes from and how it moves. Bryan, 1 December 2026, the standing rule: her model reads words and gives words, and does
not fill in what something is given. And 3 December 2026: "Why explode? Why not have it represent all the states it
symbolically represents simultaneously? ... As reality moves forward, the impossible ones die".

So every way the world engine could make the game is held at once (core/cognition/what_could_still_be.py): how the player
moves, whether it jumps, and for each thing it meets what it is (to be had, harmful, beaten by landing on it, beaten by a
shot) and how it moves by itself. Nothing is written out: one block stands for all of them at the start.

What was asked is read for its parts by its grammar: who is played (what the doings are said of), each doing and what it
is done to, and where it all happens. Each part is then read by meaning, with her encoder, beside examples of what each
way of the engine's is like (core/cognition/what_a_sentence_asks.py weighs steps the same way), and each reading is an
observation: the ways it favours are weighed up and the rest down, along only the unknowns it bears on. The engine's own
rules are exact: a thing beaten by landing on it needs a player who jumps, one beaten by a shot needs a player who
shoots, and a flyer cannot take what lies on the ground, which harms it; the ways they rule out die, each with why.

What is built is the likeliest way left. Trying it is what happens next: where the engine cannot begin it, or a check of
the game fails, that way dies too (``ruled_out``), with why, and the next likeliest is built. Where what was asked does
not read as figures and things at all, nothing is made of it here, and the game is made as before.

Nothing here knows an animal, a game or a word.
"""
from __future__ import annotations

import copy
import logging
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("Making.WhatAGameIsMadeOf")

__all__ = ["BOARD_SAID", "FAMILIES", "MOTIONS", "MOVES", "PLACES", "ROLES", "TRIES", "Reading", "board_course_of", "course_of", "held", "read",
           "ruled_out", "said"]

#: How many of the likeliest ways left are tried before the game is made as before.
TRIES = 3

#: How the player moves, by examples of games where it moves so. The examples are the engine's ways in other words; what
#: decides is what the asked-for doing means beside them, not a word looked for.
MOVES: dict[str, tuple[str, ...]] = {
    "runs onward": ("races along a road", "gallops across the plains", "slides down a snowy slope", "speeds through the streets",
                    "dashes along a path", "rides through the countryside", "tumbles down a long hill"),
    "runs and jumps": ("hops from ledge to ledge", "jumps between platforms", "leaps across the gaps", "climbs up the ledges",
                       "bounds from rock to rock"),
    "left and right": ("moves left and right at the bottom", "slides from side to side", "catches things falling from above",
                       "shifts sideways to dodge what drops", "rolls back and forth along the ground"),
    "follows the pointer": ("follows the mouse", "moves wherever you point", "is dragged around with the cursor"),
    "any way": ("roams around a farm", "wanders through a maze", "walks about a room", "explores a dungeon",
                "tiptoes around a house", "floats about a lagoon"),
    "steers": ("steers a ship across the sea", "turns a truck around the bends", "pilots a hovercraft around the bay",
               "drives a tractor about the field"),
    "flies onward": ("flies forward through the sky", "flaps its wings to stay up", "glides between columns", "soars over the hills"),
}
#: What any game is called, read for nothing of how it is played.
ANY_GAME = "a game"
#: How the player moves, by what a game is called: names of games whose player moves so.
CALLED: dict[str, tuple[str, ...]] = {
    "runs onward": ("an endless runner", "a downhill racer", "a running game"),
    "runs and jumps": ("a platformer", "a platform game", "a jumping game"),
    "left and right": ("a shoot 'em up", "a catching game", "a falling objects game"),
    "follows the pointer": ("a mouse game", "a touch game", "a drag game"),
    "any way": ("a top-down adventure", "an exploration game", "a maze game"),
    "steers": ("a racing game", "a driving game", "a sailing game"),
    "flies onward": ("a flying game", "a flappy game", "a gliding game"),
}
#: How the player moves, by what kind of game it is, each as a sentence that follows from what was asked where it is so;
#: read by entailment. Named as a kind of game, a request was read right 10 times in 16 written apart, against 7 by her
#: encoder on the player's own doing and 8 by sentences of how the player itself moves (4 December 2026).
KINDS_SAID: dict[str, str] = {
    "runs onward": "This is an endless running game.", "runs and jumps": "This is a platform jumping game.",
    "left and right": "This is a game of catching or shooting things that fall from above.",
    "follows the pointer": "This game is played by moving the mouse.", "any way": "This is a top-down game of exploring an area.",
    "steers": "This is a driving or sailing game.", "flies onward": "This is a flying game.",
}
#: How the player itself moves, each as a sentence of who is played that follows from what was asked where it is so; read by
#: entailment within the family a game is played in, where two ways are alike in kind and told apart by how the player goes
#: (moving left and right or following the mouse; walking about or being steered).
MOVES_SAID: dict[str, str] = {
    "runs onward": "The {} keeps going forward along the ground.", "runs and jumps": "The {} jumps from one platform to another.",
    "left and right": "The {} moves left and right along the bottom of the screen.", "follows the pointer": "The {} is moved with the mouse.",
    "any way": "The {} moves around an area in every direction.", "steers": "The {} is a vehicle that is steered and turned.",
    "flies onward": "The {} flies forward through the air.",
}
#: What a thing is to the player, each as a sentence that follows from what was asked where it is so; read by entailment
#: (core/epistemics/what_her_record_refutes.py), with the examples below where entailment cannot be read.
ROLE_SAID: dict[str, str] = {"had": "The {} are good things the player collects.", "harms": "The {} are dangers the player must avoid.",
                             "landing": "The player defeats the {} by jumping on them.", "shot": "The player shoots the {}."}
#: What a thing is to the player, by examples of doings to it, or by it to the player.
ROLES: dict[str, tuple[str, ...]] = {
    "had": ("collecting something", "picking up something", "grabbing something", "catching something", "eating something",
            "gathering something", "scooping up something"),
    "harms": ("avoiding something", "dodging something", "jumping over something", "keeping away from something",
              "running from something", "getting hurt by something", "steering clear of something", "something chases it",
              "something attacks you"),
    "landing": ("stomping on something", "jumping on top of something", "bouncing on something to beat it",
                "squashing something by landing on it"),
    "shot": ("shooting something", "blasting something", "firing at something", "zapping something with a laser"),
}
#: How a thing moves by itself, by examples of things said to move so; "" is as it comes, which the engine settles from
#: where it comes from.
MOTIONS: dict[str, tuple[str, ...]] = {
    "stays": ("the spikes sit on the ground", "a still pond", "a parked car", "coins hanging in the air"),
    "falls": ("falling leaves", "rocks drop from the sky", "rain comes down", "snowflakes fall"),
    "comes at the player": ("cars coming toward you", "arrows flying at the player", "waves rushing in"),
    "wanders": ("cows wander around", "butterflies drift about", "ducks waddle here and there"),
    "chases": ("wolves hunt the player", "zombies follow you", "the police pursue you"),
    "flees": ("rabbits run away from you", "mice scurry away", "fish dart off when you come near"),
    "rolls": ("rolling barrels", "boulders roll down the hill", "tumbling wheels"),
    "walks": ("guards patrol back and forth", "crabs walk sideways along the ledge", "snails crawl along the platform"),
    "flies to and fro": ("bats swoop up and down", "birds flutter back and forth", "fireflies hover"),
}
#: Whether a noun phrase names a place things happen in, or a thing met there.
PLACES: dict[str, tuple[str, ...]] = {
    "a place": ("a desert", "the jungle", "a snowy mountain", "the deep sea", "an old castle", "a busy street", "a swamp",
                "outer space", "a library", "the platforms", "a winding road", "the treetops", "the river bank", "a racetrack"),
    "a thing": ("a banana", "the bombs", "a key", "the ghosts", "a treasure chest", "the cones", "a bottle", "the bees"),
}
#: Whether a doing is a jump, by examples.
JUMPS: dict[str, tuple[str, ...]] = {
    "jumps": ("leaping over a hole", "hopping across stones", "springing up onto a ledge", "bounding over a fence"),
    "does not": ("walking along a path", "picking up an apple", "swimming in a lake", "looking around a room"),
}
#: How the world looks, by examples of places: what stands far off seen from the side, and what it is all on seen from
#: above; and the sky.
SCENERY = {"forest": ("a pine wood", "among tall trees", "a jungle"), "town": ("a busy street", "rooftops of a city", "a market square"),
           "hills": ("open fields", "a grassy valley", "a long road"), "none": ("outer space", "the open sky", "high above the clouds")}
FLOORS = {"grass": ("a meadow", "a lawn", "a farm"), "stone": ("a cave", "a dungeon", "a castle hall"), "water": ("the sea", "a lake", "a pond"),
          "sand": ("a desert", "a beach"), "snow": ("a frozen tundra", "an icy field"), "tiles": ("a kitchen", "a bathroom"),
          "wood": ("a cabin", "a ship's deck"), "dirt": ("a garden bed", "a muddy field"), "space": ("outer space", "among the stars")}
SKIES = {"day": ("a sunny afternoon", "in daylight"), "night": ("at night under the stars", "a dark night"), "dusk": ("at sunset", "an autumn evening"),
         "dawn": ("at sunrise", "early morning"), "snow": ("in winter snow", "a snowy day"), "desert": ("in the desert heat", "a dry wasteland"),
         "storm": ("in a thunderstorm", "a stormy sky"), "sea": ("under the sea", "deep underwater"),
         "cave": ("deep in a cave", "underground in the dark"), "neon": ("a city of neon lights", "glowing signs at night"),
         "toy": ("a child's playroom", "a land made of sweets"), "space": ("in outer space", "among the planets")}

#: Where the player moves seen from above, and where on one screen.
_ABOVE = frozenset({"any way", "steers"})
_ONE_SCREEN = frozenset({"left and right", "follows the pointer"})
#: How the player moves for each way it may jump: a flyer's flap is its jump.
_JUMPERS = frozenset({"runs onward", "runs and jumps", "left and right", "flies onward"})


@dataclass(frozen=True)
class AThing:
    """A noun a doing reaches: its name as written, its picture's name, the doing that reaches it (with it named plainly),
    and what is said of how it moves. Whether it is a thing met or the place it all happens is held, not decided here."""

    name: str
    picture: str
    doing: str
    moving: str = ""
    phrase: str = ""
    #: Whether the player's own going reaches it ("rolls down a hill", "steer around rocks"), so that it may be where the
    #: game happens and not a thing met; what its other doings reach, or what does something itself, is a thing met.
    on_the_way: bool = False


@dataclass
class Reading:
    """What was asked, read for its parts: who is played, how it goes (its own doing), its doings, the nouns they reach,
    and what the game itself is called ("a space shooter", "a platformer"), where it is called anything."""

    asked: str
    player: str
    going: str
    doings: list[str]
    things: list[AThing] = field(default_factory=list)
    called: str = ""


def _chunk_of(token: Any) -> Any:
    for chunk in token.doc.noun_chunks:
        if chunk.root.i == token.i:
            return chunk
    return None


def _said(tokens: Sequence[Any]) -> str:
    return " ".join(t.text for t in sorted(tokens, key=lambda t: t.i))


def _own(verb: Any) -> list[Any]:
    """A doing's own words: its subtree, without the doings joined to it ("collecting acorns and jumping over logs")."""
    joined = {t.i for c in verb.children if c.dep_ in {"conj", "cc"} for t in c.subtree}
    return [t for t in verb.subtree if t.i not in joined]


def _is_verb(t: Any) -> bool:
    """A doing: a verb; or, where the parser took a word for a noun that a compound stands before and a preposition after
    ("a hedgehog rolls down a hill"), that word, which is how a doing said of a named thing reads when misparsed."""
    if t.pos_ == "VERB":
        return True
    return (t.pos_ == "NOUN" and t.tag_ in {"NNS", "VBZ"} and any(c.dep_ == "compound" for c in t.children)
            and any(c.dep_ == "prep" for c in t.children))


def _subject(verb: Any, climb: int = 0) -> Any:
    if verb.pos_ == "NOUN" and _is_verb(verb):  # the misparsed doing: what stands before it is what it is said of
        return next((c for c in verb.children if c.dep_ == "compound"), None)
    # A doing hung on a noun that does nothing itself ("flies through an asteroid field grabbing fuel") is the doing of
    # whoever does what that noun is part of: the subject is looked for above it.
    subject = next((c for c in verb.children if c.dep_ in {"nsubj", "nsubjpass"}), None)
    if subject is not None or climb > 6 or verb.head.i == verb.i:
        return subject
    return _subject(verb.head, climb + 1)


#: What hangs on a doing and says more than the doing itself: a clause of when, why or what next, another doing.
_HANGING = frozenset({"advcl", "xcomp", "ccomp", "conj", "cc", "relcl", "acl", "mark", "punct", "nsubj", "nsubjpass", "aux", "neg", "advmod"})


def _doing_to(verb: Any, noun: Any) -> str:
    """The words of a doing as it reaches one noun, the noun put as "something": the verb, its particle, and the way to the
    noun ("picking up something", "jumping over something"); or, where the noun does it, "something" and the doing
    ("something chase it"). What is met is read by what is done with it: the noun would outweigh the doing."""
    if noun.dep_ in {"nsubj", "nsubjpass"}:
        words = [t for t in verb.subtree if t.i == verb.i or (t.head.i == verb.i and t.dep_ in {"dobj", "prt", "neg"})]
        return "something " + _said(words)
    path = [noun]
    while path[-1].head.i != verb.i and path[-1].head.i != path[-1].i and len(path) < 6:
        path.append(path[-1].head)
    keep = {verb.i, *(c.i for c in verb.children if c.dep_ == "prt"), *(t.i for t in path[1:])}
    return _said([t for t in verb.doc if t.i in keep]) + " something"


def _a_clause(token: Any) -> bool:
    """Whether a word hangs on another as a clause of its own: a doing joined on, or said of what it hangs on. A clause has a
    doing at its head, and what is joined to that head is of its kind; a word that is no doing, or is joined to what is none,
    is a word the parser hung there ("move a net left and right", "left" taken for a clause of "net", or for a doing joined
    to "right")."""
    joined = [c for c in token.children if c.dep_ == "conj"]
    return (token.dep_ in {"advcl", "relcl", "acl", "conj", "xcomp", "ccomp"} and token.pos_ in {"VERB", "AUX"}
            and all(c.pos_ in {"VERB", "AUX"} for c in joined))


def _going(verb: Any) -> str:
    """How the player goes, in its own doing's words: the verb, its particle and where it goes, without what hangs on it
    ("races down a mountain", "steer around rocks", "move a paddle left and right"). Of a doing the parser took for a noun,
    what stands before it is who does it, and no part of how it goes."""
    keep = {verb.i}
    for child in verb.children:
        if verb.pos_ == "NOUN" and child.i < verb.i:
            continue
        if child.dep_ == "advmod" and child.tag_ != "WRB":
            keep |= {t.i for t in child.subtree}  # how it goes, all of it: "left and right"; never the "where" of the clause
        elif child.dep_ not in _HANGING:
            under = {x.i for x in child.subtree}
            clauses = {a.i for a in child.subtree if a.i != child.i and _a_clause(a)}
            keep |= {t.i for t in child.subtree if not any(a.i in clauses and a.i in under for a in [t, *t.ancestors])}
    return _said([t for t in verb.doc if t.i in keep])


def _reached(verb: Any) -> list[Any]:
    """The nouns a doing reaches: its objects, and the objects of its prepositions, and of a preposition after those."""
    out = []
    for child in verb.children:
        if child.dep_ in {"dobj", "attr", "oprd"} and child.pos_ in {"NOUN", "PROPN"}:
            out.append(child)
        elif child.dep_ in {"prep", "prt"}:  # a particle with an object under it is a preposition misread ("jumping over fallen logs")
            for pobj in (c for c in child.children if c.dep_ == "pobj" and c.pos_ in {"NOUN", "PROPN"}):
                out.append(pobj)
                out += [p2 for more in pobj.children if more.dep_ == "prep" for p2 in more.children if p2.dep_ == "pobj" and p2.pos_ in {"NOUN", "PROPN"}]
    return out


def read(asked: str) -> Reading | None:
    """What was asked, read for its parts by its grammar: the doings (every verb but the one a request is made with), who
    they are said of, how it goes, and the nouns they reach. None where it has no doing, or cannot be parsed."""
    from core.language.english_grammar import LARGE, parse
    from core.language.universal_dependencies import as_spacy

    # The large parse reads requests for games better than the one her other readers share (core/language/english_grammar.py),
    # and Stanza's, as spaCy labels it, better again (core/language/universal_dependencies.py, as_spacy); the large one is
    # read where Stanza's is not there.
    doc = parse(asked, LARGE)
    if doc is None:
        return None
    doc = as_spacy(asked, doc.vocab) or doc
    verbs = [t for t in doc if _is_verb(t)]
    # The verb a request is made with ("make", "build", "could you make me") has the game itself as its object and is said
    # by or to whoever asks: it is no doing in the game.
    asked_with = {t.i for t in verbs if t.pos_ == "VERB" and t.dep_ == "ROOT" and any(c.dep_ in {"dobj", "ccomp", "oprd", "dative"} for c in t.children)
                  and (_subject(t) is None or _subject(t).pos_ == "PRON")}
    doings = [v for v in verbs if v.i not in asked_with and v.dep_ not in {"aux", "auxpass"}]
    if not doings:
        return None
    def who(v: Any) -> Any:
        subject = _subject(v)
        return _subject(subject) if subject is not None and _is_verb(subject) else subject

    # What the game is called: the noun the request is made for, with what is said of it before it ("a space shooter").
    named_as = next((c for v in verbs if v.i in asked_with for c in v.children if c.dep_ in {"dobj", "oprd"} and c.pos_ == "NOUN"), None)
    if named_as is None:
        named_as = next((t for t in doc if t.dep_ == "ROOT" and t.pos_ == "NOUN"), None)
    called = [t for t in named_as.subtree if t.i <= named_as.i] if named_as is not None else []
    first = min(doings, key=lambda v: v.i)
    player = _who_is_played(asked, doc, {t.i for t in called})
    if player is None:
        named = Counter(who(v).lemma_.lower() for v in doings if who(v) is not None and who(v).pos_ in {"NOUN", "PROPN"})
        player = named.most_common(1)[0][0] if named else ""
    if not player:
        # Played by whoever asks ("I", "you"): as what they do it with ("in a basket", "with a net"), else what they guide or
        # move ("guide a basket", "move a paddle"), else what the game is called after ("a boat game").
        from core.cognition.what_a_sentence_asks import OBJECTS
        from core.cognition.what_a_sentence_asks import ROLES as WHERE_ROLES

        held_in = [(c, pobj) for v in doings for c in v.children if c.dep_ == "prep" for pobj in c.children if pobj.dep_ == "pobj" and pobj.pos_ == "NOUN"]
        if held_in:
            near = _above_nothing([f"{c.text} {_said(list(_chunk_of(pobj) or [pobj]))}" for c, pobj in held_in], WHERE_ROLES)
            controls = _above_nothing([_said(list(_chunk_of(pobj) or [pobj])) for _c, pobj in held_in], OBJECTS)
            if near is not None and controls is not None:
                for (_c, pobj), (row, _s), (ctl, _t) in zip(held_in, near, controls, strict=True):
                    if _clearly(row, list(WHERE_ROLES), "using") and not _clearly(ctl, list(OBJECTS), "a control"):
                        player = pobj.lemma_.lower()
                        break
        if not player:
            # What the first doing acts on is what is played only where that doing is steering or guiding it.
            from core.cognition.what_a_sentence_asks import WAYS_ASKED

            # Steering only where the doing lies nearer it than a sentence of nothing does, and nearer than any other way:
            # a tie is no reading at all.
            ways = _above_nothing([_going(first)], WAYS_ASKED)
            steering = ways is not None and _clearly(ways[0][0], list(WAYS_ASKED), "steer")
            guided = next((c for c in first.children if c.dep_ == "dobj" and c.pos_ == "NOUN"), None) if steering else None
            game = next((t for t in doc if t.pos_ == "NOUN" and any(c.dep_ == "compound" for c in t.children) and t.i < first.i), None)
            player = guided.lemma_.lower() if guided is not None else next((c.lemma_.lower() for c in game.children if c.dep_ == "compound"), "") if game is not None else ""
    # How it goes: the player's own first doing; and what each doing of the player's reaches, and the things that do
    # something themselves. What a thing's own doing reaches ("meteors hit the ground") is none of the player's.
    def is_played(noun: Any) -> bool:
        # The player, or a name the parser made with the player as its first word ("a tank rolls left": "tank rolls").
        return noun is not None and bool(player) and (noun.lemma_.lower() == player or any(
            c.dep_ == "compound" and c.lemma_.lower() == player for c in noun.children))

    # What a doing is said of is the player's own where it is part of how the player is named ("a kid on a skateboard rolls",
    # the doing said of the skateboard).
    named_played = {x.i for t in doc if player and t.lemma_.lower() == player for x in t.subtree}

    def said_of_played(subject: Any) -> bool:
        return is_played(subject) or (subject is not None and subject.i in named_played)

    mine = next((v for v in doings if said_of_played(who(v))), first)
    players = [v for v in doings if who(v) is None or who(v).pos_ == "PRON" or said_of_played(who(v))]
    found: list[tuple[Any, Any, bool]] = [(noun, verb, verb.i == mine.i) for verb in players for noun in _reached(verb)]
    for verb in doings:
        subject = who(verb)
        if subject is not None and subject.pos_ in {"NOUN", "PROPN"} and not said_of_played(subject) and not _is_verb(subject):
            found.append((subject, verb, False))
    # What is said to be done with a control ("with the mouse") is no thing met.
    if found:
        from core.cognition.what_a_sentence_asks import OBJECTS

        controls = _above_nothing([_said(list(_chunk_of(n) or [n])) for n, _v, _w in found], OBJECTS)
        if controls is not None:
            names = list(OBJECTS)
            found = [f for f, (above, _spread) in zip(found, controls, strict=True) if not f[2] or not _clearly(above, names, "a control")]
    things, seen = [], set()
    for noun, verb, on_the_way in found:
        lemma = noun.lemma_.lower()
        phrase_key = _said(list(_chunk_of(noun) or [noun])).lower()
        if is_played(noun) or phrase_key in seen or noun.dep_ == "compound" or _is_verb(noun):
            continue
        seen.add(phrase_key)
        motion_words = [t for t in noun.children if t.dep_ in {"amod", "acl", "relcl"} and t.tag_ in {"VBG", "VBN", "VBZ", "VBP", "VB"}]
        plain = {t.i for m in motion_words for t in m.subtree}
        doing = _doing_to(verb, noun)
        moving = " ".join(_said(list(m.subtree)) for m in motion_words)
        if noun.dep_ in {"nsubj", "nsubjpass"} and verb.pos_ == "VERB":
            moving = moving or _said(_own(verb))
        # The noun as it is named: itself, with what is joined to it in its name ("icy slope", "storm clouds"), and nothing
        # else the parser hung on its phrase ("a kitchen grabbing cheese" names cheese).
        phrase = _said([noun, *(c for c in noun.children if c.dep_ in {"compound", "amod"} and c.i not in plain and c.pos_ in {"NOUN", "ADJ", "PROPN"})])
        things.append(AThing(name=noun.text[:1].upper() + noun.text[1:], picture=lemma, doing=doing, on_the_way=on_the_way,
                             moving=f"{moving} {noun.text}".strip() if moving and noun.text not in moving else moving, phrase=phrase))
    return Reading(asked, player, _going(mine), [_going(v) for v in doings], things, _said(called))


#: That a thing named is who is played, as a sentence that follows from what was asked where it is so; read by entailment.
#: Of 56 requests for games written apart from her readers (4 December 2026), the thing it follows of most was who is played
#: 55 times, against 49 by who the doings are said of in the large parse and 43 in the medium; it reads "a tank rolls left
#: and right" and "you move a net left and right", where the parse took "rolls" for a noun and found no one named. On 16 more
#: written before it was built in, and read once, 16.
PLAYED_SAID = "The player controls the {}."


def _who_is_played(asked: str, doc: Any, called: set[int]) -> str | None:
    """Who is played, by her entailment reader: of the things what was asked names, apart from the game it asks for and its
    name, the one ``PLAYED_SAID`` follows of most, where it follows at all; "" where it follows of none, and whoever asks
    plays with nothing named to play as. None where the reader cannot be had."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    named: dict[str, str] = {}
    for token in doc:
        if token.pos_ not in {"NOUN", "PROPN"} or token.i in called or _is_verb(token) or token.lemma_.lower() in named:
            continue
        chunk = _chunk_of(token)
        named[token.lemma_.lower()] = _said([t for t in chunk if t.dep_ != "det"]).lower() if chunk is not None else token.text.lower()
    if not named:
        return ""
    follows = how_far_each_follows(asked, [PLAYED_SAID.format(phrase) for phrase in named.values()])
    if follows is None:
        return None
    most = max(range(len(follows)), key=follows.__getitem__)
    return list(named)[most] if follows[most] > 0 else ""


#: A sentence that means nothing of any choice: how near it lies to each is what that choice draws from any sentence alike.
_NOTHING_OF_THEM = "a sentence to tell one encoder from another"
def _clearly(above: Sequence[float], names: Sequence[str], name: str) -> bool:
    """Whether a reading sets ``name`` apart: nearer it than a sentence of nothing is, and nearer it than any other choice.
    A tie is no reading."""
    at = names.index(name)
    return above[at] > 0 and all(above[at] > a for i, a in enumerate(above) if i != at)


def _above_nothing(texts: Sequence[str], choices: Mapping[str, Sequence[str]], nothing: str = _NOTHING_OF_THEM) -> list[tuple[list[float], float]] | None:
    """For each text, how much nearer it lies to each choice than a sentence that means nothing of them does (``nothing``),
    and how far apart the choices lie for that sentence. None where her encoder cannot weigh them."""
    from core.cognition.what_a_sentence_asks import nearness_to

    near = nearness_to([*texts, nothing], choices)
    if near is None:
        return None
    base = near[-1]
    spread = float(base.std()) or 1.0
    return [([float(v) - float(b) for v, b in zip(row, base, strict=True)], spread) for row in near[:-1]]


def _likelihoods(texts: Sequence[str], choices: Mapping[str, Sequence[str]], nothing: str = _NOTHING_OF_THEM) -> list[list[float]] | None:
    """How likely each choice makes what was read: in proportion to exp(nearness / spread), the nearness being how much
    nearer the reading lies to the choice's examples taken together than a sentence that means nothing of them does, and
    the spread how far apart the choices lie for that sentence. So what a choice draws from any sentence alike counts for
    nothing, and a reading that sets one choice apart favours it strongly. None where her encoder cannot weigh them."""
    near = _above_nothing(texts, choices, nothing)
    if near is None:
        return None
    return [[math.exp((v - max(above)) / spread) for v in above] for above, spread in near]


#: How the player may move, for each way a game is played that its design was put on the world engine for
#: (core/making/kits.py): the kit was chosen by it, so the course keeps to it.
FAMILIES: dict[str, tuple[str, ...]] = {
    "onward along land, seen from the side": ("runs onward",),
    "between platforms, seen from the side": ("runs and jumps",),
    "catching or dodging what falls or comes, on one screen": ("left and right", "follows the pointer"),
    "flying onward through gaps": ("flies onward",),
    "about a space, seen from above": ("any way", "steers"),
}


def held(reading: Reading, played: str = "") -> Any:
    """Every way the engine could make the game ``reading`` asks for, held at once, weighed by what was read and with what
    the engine's rules make impossible ruled out; and where ``played`` says how the game is played, every way that does not
    keep to it ruled out. None where what was read cannot be weighed.

    Each thing's unknowns (whether it is a thing or a place, what it is to the player, how it moves) are joined to another
    thing's only by how the player moves and whether it jumps, so each thing is held apart around those two
    (core/cognition/held_apart.py), and every way is weighed exactly however many things are named. LIVE 5 December 2026 a
    request naming seven things (a kite over rooftops, with chimneys, gusts and crows) held as joint blocks took 23 GB before
    it was stopped, and held to 10,000 blocks it was weighed only roughly past them. Measured the same day on her nine
    requests for games, held apart beside held to 10,000 blocks: the same likeliest game for all nine, the same shares where
    the blocks were exact, and faster for each (the kite 10.8 s against 72.6 s). A hedgehog naming six things is still read
    as moving left and right when weighed exactly, so that misreading is what was read, and not what was set aside."""
    from core.cognition.held_apart import HeldApart
    from core.cognition.what_a_sentence_asks import nearness_to

    unknowns: dict[str, tuple] = {"moves": tuple(MOVES), "jumps": ("yes", "no")}
    for i, thing in enumerate(reading.things):
        unknowns[f"is{i}"] = ("a thing", "a place") if thing.on_the_way else ("a thing",)
        unknowns[f"role{i}"] = tuple(ROLES)
        unknowns[f"motion{i}"] = ("", *MOTIONS, "something else")
    ways = HeldApart.of(unknowns, [(f"is{i}", f"role{i}", f"motion{i}") for i in range(len(reading.things))])

    def weigh(reads: list[str], texts: list[str], choices: Mapping[str, Sequence[str]], because: list[str], values: Sequence[str] | None = None,
              nothing: str = _NOTHING_OF_THEM) -> bool:
        likely = _likelihoods(texts, choices, nothing)
        if likely is None:
            return False
        names = list(values or choices)
        for name, odds, why in zip(reads, likely, because, strict=True):
            ways.observe([name], lambda v, odds=odds: odds[names.index(v)] if v in names else min(odds), why)
        return True

    # How the player moves: its own doing, by her encoder; and what kind of game it is, by entailment. Who is played was
    # weighed too, and alone ("fox", "cat") it read as noise, pulling right readings away: 9 of 24 against 14 (4 December
    # 2026). What the game is called ("a space shooter", "a platformer") is weighed where it is called anything.
    if not weigh(["moves"], [reading.going or reading.asked], MOVES, ["how the player moves, read by meaning from its own doing"]):
        return None
    # What kind of game it is, by entailment, tells the families apart and blurs what lies within one (walking from
    # steering); what the game is called, by her encoder, tells apart what lies within a family and pulls the families
    # astray. Each is weighed where it reads best. Measured 4 December 2026, on 24 seen and 16 written apart: with no
    # family given, by kind 16 and 9 right, by name 11 and 6; within the family given, by name 21 and 13, by kind 20 and 11.
    if played in FAMILIES:
        if reading.called:
            # What every game's name draws alike says nothing of how one is played: a name is read for what it says beyond
            # "a game", and "A game where ..." says nothing.
            weigh(["moves"], [reading.called], CALLED, ["how the player moves, read by meaning from what the game is called"], nothing=ANY_GAME)
        _kind_by_entailment(ways, reading, MOVES_SAID, "how who is played moves, read by entailment from what was asked")
    else:
        _kind_by_entailment(ways, reading)

    # Whether it jumps: its doings beside jumping and not.
    if reading.doings:
        near = nearness_to(reading.doings, JUMPS)
        if near is not None:
            yes = max(float(r[0] - r[1]) for r in near)
            ways.observe(["jumps"], lambda j, yes=yes: 1.0 if (j == "yes") == (yes > 0) else math.exp(-abs(yes) * 10),
                         "whether a doing of the player's is a jump, read by meaning")
    if reading.things:
        n = len(reading.things)
        on_the_way = [i for i, t in enumerate(reading.things) if t.on_the_way]
        if on_the_way and not _where_by_entailment(ways, reading, on_the_way) and not weigh([f"is{i}" for i in on_the_way], [reading.things[i].phrase or reading.things[i].name for i in on_the_way], PLACES,
                                    [f"whether {reading.things[i].name} is a thing met or where it happens" for i in on_the_way]):
            return None
        if not _roles_by_entailment(ways, reading) and not weigh([f"role{i}" for i in range(n)], [t.doing for t in reading.things], ROLES,
                                                                   [f"what {t.name} is to the player, read by meaning" for t in reading.things]):
            return None
        said = [(i, t.moving) for i, t in enumerate(reading.things) if t.moving]
        if said:
            near = _above_nothing([m for _i, m in said], MOTIONS)
            if near is None:
                return None
            motion_names = list(MOTIONS)
            for (i, _m), (above, spread) in zip(said, near, strict=True):
                # A motion said that lies no nearer any of the engine's than a sentence that means nothing of them is
                # "something else", in its own words, which her ways are made for (core/making/her_ways.py).
                top = max(0.0, max(above))
                odds = {name: math.exp((a - top) / spread) for name, a in zip(motion_names, above, strict=True)}
                odds["something else"] = math.exp((0.0 - top) / spread)
                ways.observe([f"motion{i}"], lambda m, odds=odds: odds.get(m, min(odds.values())),
                             f"how {reading.things[i].name} moves, read by meaning from what is said of it")
    # The engine's own rules, exact: what they rule out cannot be built.
    rules: list[tuple[Mapping[str, Sequence[Any]], str]] = [
        ({"moves": tuple(sorted(set(MOVES) - _JUMPERS)), "jumps": ("yes",)}, "a player that walks about, steers or follows the pointer does not jump"),
        ({"moves": ("runs and jumps", "flies onward"), "jumps": ("no",)}, "a player that runs and jumps, or flaps, jumps"),
    ]
    for i, thing in enumerate(reading.things):
        rules += [
            ({f"is{i}": ("a thing",), f"role{i}": ("harms",), "moves": ("runs onward",), "jumps": ("no",)},
             f"{thing.name} that harm a runner on the ground can only be got past by a jump"),
            ({f"is{i}": ("a thing",), f"role{i}": ("landing",), "jumps": ("no",)}, f"{thing.name} beaten by landing on them needs a player that jumps"),
            ({f"is{i}": ("a thing",), f"role{i}": ("landing",), "moves": tuple(_ABOVE)}, f"{thing.name} landed on needs a game seen from the side"),
            ({f"is{i}": ("a thing",), f"motion{i}": ("rolls", "walks"), "moves": tuple(_ABOVE)}, f"{thing.name} rolling or walking along needs ground seen from the side"),
        ]
    if played in FAMILIES:
        rules.append(({"moves": tuple(m for m in MOVES if m not in FAMILIES[played])}, f"the game is played {played}"))
    ways.exclude_products(rules)
    return ways


#: Whether a noun the player's going reaches is where the game happens, as a sentence that follows from what was asked
#: where it is so; that it is a thing met there is what any of ``ROLE_SAID`` says of it.
WHERE_SAID = "The game takes place in the {}."


def _where_by_entailment(ways: Any, reading: Reading, which: Sequence[int]) -> bool:
    """For each noun the player's going reaches, whether it is where the game happens or a thing met there, by her entailment
    reader (``WHERE_SAID``). False where the reader cannot be had, and nothing is weighed."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    names = ["a place", "a thing"]
    weighed = []
    for i in which:
        thing = reading.things[i]
        plural = thing.name if thing.name.lower().endswith("s") else thing.name + "s"
        follows = how_far_each_follows(reading.asked, [WHERE_SAID.format((thing.phrase or thing.name).lower()),
                                                       *(said.format(plural.lower()) for said in ROLE_SAID.values())])
        if follows is None:
            return False
        # A thing met is something the player collects, keeps clear of, beats or shoots: as likely as the likeliest of those.
        weighed.append((i, [max((1.0 + follows[0]) / 2.0, 1e-6), max((1.0 + max(follows[1:])) / 2.0, 1e-6)]))
    for i, odds in weighed:
        ways.observe([f"is{i}"], lambda v, odds=odds: odds[names.index(v)], f"whether {reading.things[i].name} is where it happens, read by entailment")
    return True


def _kind_by_entailment(ways: Any, reading: Reading, said: Mapping[str, str] = KINDS_SAID,
                        because: str = "what kind of game it is, read by entailment from what was asked") -> bool:
    """How the player moves, by how far what was asked bears out each sentence of ``said`` (each kind of game it could be,
    or of who is played, how it moves), by her entailment reader. False where the reader cannot be had, and nothing is
    weighed."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    names = list(said)
    follows = how_far_each_follows(reading.asked, [line.format(reading.player or "player") for line in said.values()])
    if follows is None:
        return False
    odds = [max((1.0 + f) / 2.0, 1e-6) for f in follows]
    ways.observe(["moves"], lambda m, odds=odds: odds[names.index(m)], because)
    return True


def _roles_by_entailment(ways: Any, reading: Reading) -> bool:
    """What each thing is to the player, by how far what was asked bears out each sentence of ``ROLE_SAID`` about it, by
    her entailment reader; each sentence's chance of following (from how far it follows, -1 to 1) is how likely it makes
    what was asked. False where the reader cannot be had, and nothing is weighed."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows

    names = list(ROLE_SAID)
    weighed = []
    for i, thing in enumerate(reading.things):
        plural = thing.name if thing.name.lower().endswith("s") else thing.name + "s"
        follows = how_far_each_follows(reading.asked, [said.format(plural.lower()) for said in ROLE_SAID.values()])
        if follows is None:
            return False
        weighed.append((i, [max((1.0 + f) / 2.0, 1e-6) for f in follows]))
    for i, odds in weighed:
        ways.observe([f"role{i}"], lambda r, odds=odds: odds[names.index(r)], f"what {reading.things[i].name} is to the player, read by entailment from what was asked")
    return True


def ruled_out(ways: Any, values: Mapping[str, Any], why: str) -> None:
    """What happened when a way was tried: it could not be, and why."""
    ways.exclude_products([({name: (value,) for name, value in values.items()}, why)])


def _likeliest(ways: Any) -> dict[str, Any] | None:
    """The likeliest way left, unknown by unknown, the most settled first, each held to the ones chosen before."""
    held_now = copy.deepcopy(ways)
    chosen: dict[str, Any] = {}
    left = list(held_now.unknowns)
    while left:
        try:
            spreads = {name: held_now.spread(name) for name in left}
        except (ValueError, ZeroDivisionError):
            return None
        if any(not spread for spread in spreads.values()):
            return None
        name = max(left, key=lambda n: max(spreads[n].values()))
        value = max(spreads[name], key=spreads[name].get)
        chosen[name] = value
        held_now.observe([name], lambda v, value=value: 1.0 if v == value else 0.0, "chosen")
        left.remove(name)
    return chosen


def course_of(reading: Reading, ways: Any) -> tuple[Any, dict[str, Any]] | None:
    """The likeliest game left, as the world engine takes it (core/making/kits.py WorldGame), and the way it is; None where
    no way is left, or nothing in it is met."""
    from core.cognition.what_a_sentence_asks import nearness_to
    from core.making.kits import AboveScenery, WorldGame, WorldLook, WorldPlayer, WorldThing

    way = _likeliest(ways)
    if way is None:
        return None
    moves, jumps = way["moves"], way["jumps"] == "yes"
    above, one_screen = moves in _ABOVE, moves in _ONE_SCREEN
    met = [(i, t) for i, t in enumerate(reading.things) if way[f"is{i}"] == "a thing"]
    places = [t.phrase or t.name for i, t in enumerate(reading.things) if way[f"is{i}"] == "a place"]
    where = places[0] if places else reading.going or reading.asked
    look: dict[str, Any] = {}
    for key, choices in (("scenery", SCENERY), ("floor", FLOORS), ("sky", SKIES)):
        near = nearness_to([where, reading.asked], choices)
        if near is not None:
            look[key] = list(choices)[int(near.sum(axis=0).argmax())]
    shoots = any(way[f"role{i}"] == "shot" for i, _t in met)
    things = []
    for i, thing in met:
        role, motion = way[f"role{i}"], way[f"motion{i}"]
        own = " ".join(thing.moving.split())[:60] if motion == "something else" else ""
        # Where it comes from is the engine's for how the player moves and how the thing moves: what falls comes from above;
        # what comes at the player comes from ahead; on one screen what is met comes in from above, to a flyer from ahead,
        # and anywhere else it is placed in the world.
        comes = ("from above" if motion == "falls" else "from ahead" if motion == "comes at the player" or moves == "flies onward"
                 else "from above" if one_screen else "placed")
        harms = role != "had"
        things.append(WorldThing(name=thing.name[:40], picture=thing.picture[:40], worth=10 if role != "harms" else 0, harms=harms, comes=comes,
                                 count=12 if not harms else 5, every=0.9 if not harms else 1.6, moves=motion if own or motion != "something else" else "",
                                 moves_said=own,
                                 beaten={"landing": "by landing on it", "shot": "by a shot"}.get(role, "never"),
                                 at="air" if not harms and jumps and comes == "placed" and not above else "ground"))
    if not things:
        return None
    game = WorldGame(
        seen="from above" if above else "from the side",
        world=WorldLook(length=0 if one_screen else 6000, ground="flat" if one_screen else "platforms" if moves == "runs and jumps" else "rolling",
                        sky=look.get("sky", "day"), scenery=look.get("scenery", "hills"), floor=look.get("floor", "grass"),
                        stands=AboveScenery(kind="tree" if look.get("floor") in {"grass", "dirt"} else "rock" if look.get("floor") in {"stone", "sand", "snow"} else "", many=0.1)),
        player=WorldPlayer(picture=reading.player or "player", moves=moves, jump=(90 if moves == "flies onward" else 150) if jumps else 0, shoots=shoots),
        things=things, lives=3 if any(t.harms for t in things) else 0, time=60 if one_screen or above else 0)
    return game, way


def said(reading: Reading, game: Any) -> str:
    """What was read of what was asked, as she says it: who is played and how, and what each thing is."""
    what = {"had": "to be had", "harms": "to keep clear of"}
    parts = [f"{t.name} ({'beaten by landing on them' if t.beaten == 'by landing on it' else 'shot' if t.beaten == 'by a shot' else what['harms' if t.harms else 'had']})"
             for t in game.things]
    goes = {"left and right": "moves left and right", "any way": "moves any way", "follows the pointer": "follows the pointer"}
    return (f"Read from what was asked: the {reading.player or 'player'} {goes.get(game.player.moves, game.player.moves)}, seen {game.seen}"
            + (", with " + ", ".join(parts) if parts else "") + ".")


# ── a game on a board ─────────────────────────────────────────────────────────────────────────────────────────────────────────

#: Which game on a board it is, each as a sentence that follows from what was asked where it is that game; read by
#: entailment, as what each thing is above is.
BOARD_SAID: dict[str, str] = {
    "pairs": "The player turns over cards to find the matching pairs.",
    "merge": "The player slides numbered tiles so that equal tiles join.",
    "three": "The player swaps pieces to line up three of the same kind.",
    "line": "The player plays against an opponent.",
}
#: Whether a counter falls to the lowest free square of its column; how many in a row win; and whether a thing named is what
#: the cards or tiles show.
DROPS = "Each counter drops down to the lowest free space in its column."
IN_A_ROW = "Getting {} pieces in a row wins."
SHOWN = "The cards or tiles show {}."


def board_course_of(asked: str) -> tuple[Any, dict[str, float]] | None:
    """A game on a board, read from what was asked, as the board kit takes it (core/making/kits.py BoardCourse), and how
    far what was asked bears out each game it could be; None where her entailment reader cannot be had. Which game it is,
    which of the things its grammar names are on its cards or squares, how many in a row win and whether a counter drops,
    are each read by entailment from what was asked, and nothing by a word looked for."""
    from core.epistemics.what_her_record_refutes import how_far_each_follows
    from core.making.kits import BoardCourse

    follows = how_far_each_follows(asked, list(BOARD_SAID.values()))
    if follows is None:
        return None
    bears = dict(zip(BOARD_SAID, follows, strict=True))
    game = max(bears, key=bears.get)
    from core.language.english_grammar import parse

    # Every thing named is a face it could have, whatever it hangs on ("a game with gems", "pairs of farm animals").
    doc = parse(asked)
    named, seen = [], set()
    for chunk in (doc.noun_chunks if doc is not None else []):
        if chunk.root.pos_ in {"NOUN", "PROPN"} and chunk.root.lemma_.lower() not in seen:
            seen.add(chunk.root.lemma_.lower())
            named.append(chunk)
    shown = how_far_each_follows(asked, [SHOWN.format(" ".join(t.text for t in c if t.dep_ != "det").lower()) for c in named]) if named else []
    # The face is the thing the cards show most clearly, where any follows at all ("pairs of farm animals" shows animals more
    # than it shows pairs); the kit's own figures stand for the rest.
    best = max(range(len(shown or [])), key=lambda i: shown[i]) if shown else None
    # Only a game whose squares show pictures (pairs, three alike) has faces; tiles slid show numbers and counters their side.
    faces = [named[best].root.lemma_.lower()] if best is not None and shown[best] > 0 and game in {"pairs", "three"} else []
    line, drop = 3, False
    if game == "line":
        lengths = how_far_each_follows(asked, [IN_A_ROW.format(n) for n in range(3, 7)]) or []
        line = 3 + max(range(len(lengths)), key=lengths.__getitem__) if lengths and max(lengths) > 0 else 3
        drop_follows = how_far_each_follows(asked, [DROPS])
        drop = bool(drop_follows and drop_follows[0] > 0)
    columns, rows = {"pairs": (4, 4), "merge": (4, 4), "three": (7, 7), "line": (7, 6) if drop else (max(3, line), max(3, line))}[game]
    return BoardCourse(game=game, columns=columns, rows=rows, faces=faces, line=line, drop=drop, moves=25 if game == "three" else 0), bears
