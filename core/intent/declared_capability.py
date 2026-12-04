"""Match a request to a skill from what the skill itself says it does.

LIVE DEFECT, 2026-08-19. Asked "run a tiny bit of python and give me the
actual number it printed", with ``code_repl`` READY in the registry, nothing
was dispatched and the answer was invented. The reason was not the model. The
router asks ``CapabilityEngine.detect_intent``, which matches a hand-written
list of phrases, and ``code_repl``'s list reads::

    run (?:this )?(?:python )?code
    execute (?:this )?(?:python )?(?:code|script)

Four of five ordinary ways to ask missed. "run this code" hits; "run a tiny
bit of python", "can you actually run some python for me", "use your
interpreter and tell me what 2**40 is" and "execute a quick script" all miss.
Two separate faults, both structural:

* the modifier slot is hard-coded as ``(?:this )?``, so any real adjective
  between the verb and its object breaks the match, and
* ``python`` is written as an OPTIONAL modifier of a REQUIRED ``code``, so
  naming the language instead of the word "code" cannot match at all.

Adding more phrases is the same bug again with a longer list, and it leaves
the 37 registered skills that have no patterns whatsoever unreachable by
intent under any phrasing. The skill already declares what it does — its name
and its description — and that declaration is the only thing that must stay
true when a skill changes. Reading the request against the declaration means
a new skill is reachable the moment it is registered, with nothing to
maintain in a second place.

The match needs a verb AND an object, because either alone is noise: "run"
appears in "my code doesn't run" and "python" appears in "pythons are
constrictors". Verbs are compared by CLASS, so "run" reaches a skill that
declared "execute" — a genuine closed lexical class, not a per-skill phrase
list. Objects are compared by distinctiveness measured over the live
catalogue, so "code" selects and "time" does not, without anyone tuning it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from functools import lru_cache

from core.intent.opaque_spans import without_web_addresses
from core.language.concepts import (
    OBJECT_CLASSES as _OBJECT_CLASSES,
)
from core.language.concepts import (
    fold_noun as _fold,
)
from core.language.concepts import (
    object_class_of,
)

__all__ = [
    "declared_vocabulary",
    "distinctive_objects",
    "foundational_capabilities",
    "looks_like_a_request",
    "names_a_concrete_resource",
    "object_class_of",
    "rank_declaration_matches",
    "requested_foundational_domains",
    "request_matches_declaration",
    "verb_class_of",
]

#: Words that carry no intent. Kept small on purpose: an over-eager stop list
#: silently deletes the one distinctive noun a niche skill owns.
_STOP_WORDS = frozenset(
    {
        "a", "an", "and", "any", "are", "as", "at", "be", "been", "by",
        "can", "could", "do", "does", "for", "from", "has", "have", "how",
        "in", "into", "is", "it", "its", "me", "my", "of", "on", "one", "or",
        "our", "out", "over", "own", "per", "so", "some", "such", "than",
        "that", "the", "their", "them", "then", "there", "these", "they",
        "this", "those", "to", "up", "us", "use", "used", "using", "via",
        "was", "were", "what", "when", "where", "which", "while", "who",
        "will", "with", "without", "you", "your",
        # Marketing adjectives that appear in a third of the descriptions and
        # therefore separate nothing.
        "advanced", "full", "general", "new", "real", "simple", "unified",
    }
)

#: Verbs that mean the same act. A closed class in the linguistic sense: each
#: set is one thing a person can ask for, spelled the several ways English
#: spells it. This is the ONLY place a synonym is written down, and it is
#: indexed by act rather than by skill, so it does not grow with the catalogue.
_VERB_CLASSES: tuple[frozenset[str], ...] = (
    # Making again what already exists somewhere: a copy of a program, a
    # clean-room rebuild. Not the act of making something new, which is the
    # producing class below.
    frozenset(
        {
            "rebuild", "rebuilds", "rebuilding", "reconstruct", "reconstructs",
            "reconstructing", "recreate", "recreates", "recreating", "remake",
            "remakes", "remaking", "reimplement", "reimplements",
            "reimplementing", "clone", "clones", "cloning", "replicate",
            "replicates", "replicating",
        }
    ),
    frozenset(
        {
            "run", "runs", "running", "execute", "executes", "executing",
            "eval", "evaluate", "evaluates", "evaluating", "interpret",
            "interprets", "compute", "computes", "computing", "calculate",
            "calculates", "repl", "exec",
        }
    ),
    frozenset(
        {
            "search", "searches", "searching", "find", "finds", "finding",
            "look", "looks", "looking", "google", "browse", "browses",
            "browsing", "lookup", "research", "researches", "researching",
            "fetch", "fetches", "fetching", "retrieve", "retrieves",
        }
    ),
    frozenset(
        {
            "open", "opens", "opening", "launch", "launches", "launching",
            "start", "starts", "starting", "boot", "boots", "booting",
        }
    ),
    frozenset(
        {
            "write", "writes", "writing", "create", "creates", "creating",
            "make", "makes", "making", "generate", "generates", "generating",
            "produce", "produces", "producing", "build", "builds", "building",
            "draft", "drafts", "drafting", "compose", "composes", "render",
            "renders", "rendering", "draw", "draws", "drawing", "paint",
            # Designing something is producing it. Without these, a request
            # to design or engineer a thing ranked no producing capability
            # at all, so it reached whatever happened to match a noun.
            "design", "designs", "designing", "engineer", "engineers",
            "engineering", "sketch", "sketches", "sketching", "model",
            "models", "modelling", "modeling", "spec", "specs",
        }
    ),
    frozenset(
        {
            "read", "reads", "reading", "show", "shows", "showing",
            "display", "displays", "displaying", "print", "prints",
            "printing", "see", "sees", "seeing", "watch",
            "observe", "observes", "observing", "inspect", "inspects",
        }
    ),
    frozenset(
        {
            "remember", "remembers", "remembering", "recall", "recalls",
            "recalling", "store", "stores", "storing", "save", "saves",
            "saving", "memorise", "memorize", "log", "logs", "logging",
        }
    ),
    frozenset(
        {
            "send", "sends", "sending", "email", "emails", "emailing",
            "message", "messages", "messaging", "post", "posts", "posting",
            "reply", "replies", "notify", "notifies", "notifying",
        }
    ),
    frozenset(
        {
            "install", "installs", "installing", "add", "adds", "adding",
            "enable", "enables", "enabling", "register", "registers",
        }
    ),
    frozenset(
        {
            "stop", "stops", "stopping", "close", "closes", "closing",
            "quit", "quits", "quitting", "kill", "kills", "killing",
            "disable", "disables", "disabling", "remove", "removes",
        }
    ),
    frozenset(
        {
            "change", "changes", "changing", "edit", "edits", "editing",
            "modify", "modifies", "modifying", "update", "updates",
            "updating", "fix", "fixes", "fixing", "improve", "improves",
            "improving", "refactor", "refactors", "rewrite", "rewrites",
            # Mending is changing what is wrong: "Can you repair it?" asks
            # for the same act as "fix it" (LIVE 2026-10-05, read as a request
            # to read the file).
            "repair", "repairs", "repairing", "mend", "mends", "mending",
            "correct", "corrects", "correcting", "patch", "patches", "patching",
        }
    ),
    frozenset(
        {
            "plan", "plans", "planning", "schedule", "schedules",
            "scheduling", "organise", "organize", "arrange", "arranges",
        }
    ),
    frozenset(
        {
            "analyse", "analyze", "analyses", "analyzes", "analysing",
            "analyzing", "check", "checks", "checking", "test", "tests",
            "testing", "verify", "verifies", "verifying", "audit", "audits",
            "measure", "measures", "measuring", "diagnose", "diagnoses",
            # What a person says when they hand somebody a fault to account
            # for. The class had only the words an engineer writes in a tool
            # description, so a skill declaring analysis was reachable by
            # "diagnose" and not by any of the ways the same job is asked for.
            #
            # LIVE, 2026-08-28: "something is misbehaving in <path>, work out
            # what" and "there's a bug somewhere in <path> and I can't find
            # it" ranked no skill at all, and the turn was handed the generic
            # readers while the skill that answers both sat unoffered.
            "debug", "debugs", "debugging", "investigate", "investigates",
            "investigating", "troubleshoot", "troubleshoots",
            "troubleshooting", "examine", "examines", "examining",
            "review", "reviews", "reviewing", "trace", "traces", "tracing",
            "assess", "assesses", "assessing", "explain", "explains",
            "explaining",
        }
    ),
)

_FOUNDATIONAL_DOMAIN_OBJECT = {
    "code": "code",
    "file": "file",
    "web": "web",
}

#: The act each domain is reached BY, spelled once per domain and expanded
#: through the verb classes above.
#:
#: A domain noun in a declaration says the skill knows about that domain. It
#: does not say the skill can get at it. ``diagnose_repo`` says "file",
#: "directory" and "repo" while describing what it prints about a failing
#: test, and that made a test runner the primitive for reading a file: "read
#: /etc/hosts and tell me the first line" was offered a way to run a
#: project's tests and no way to read anything.
#:
#: The code domain has carried this requirement since it was written — an
#: exact problem needs a primitive that both owns code-like state and
#: declares that it executes it. File and web were reading the noun alone.
#: A domain absent from this table has no primitive rather than an ungated
#: one, so adding a domain and forgetting its act offers nothing instead of
#: offering anything.
_FOUNDATIONAL_DOMAIN_ACT = {
    "file": "read",
    "web": "search",
}

# Concrete addresses carry their domain even when their noun is outside the
# catalogue. ``README.md`` is a file without saying "file"; URLs do the same
# for the web. These are syntax classes, not filenames maintained by hand.
_WEB_ADDRESS_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
_FILE_ADDRESS_RE = re.compile(
    r"(?:^|\s)(?:~?/|\.{1,2}/|[A-Za-z]:[\\/])\S+"
    r"|\b[A-Za-z0-9_-]+\.[A-Za-z][A-Za-z0-9]{0,11}\b"
)


def names_a_concrete_resource(message: object) -> bool:
    """Whether the turn names an address: a path on a disk, or a URL.

    One definition, because two readers need the same answer for the same
    reason. Naming a place is evidence about the turn that its grammar does
    not carry: the bytes are AT that place, so the sentence is about
    something outside the conversation whatever mood it is written in.
    """
    body = str(message or "")
    return bool(_WEB_ADDRESS_RE.search(body) or _FILE_ADDRESS_RE.search(without_web_addresses(body)))

#: Asking for a thing, rather than mentioning it.
#:
#: "my code doesn't run anymore" contains the verb and the object of a request
#: to execute code, in one clause, and is a complaint. "I use python at work"
#: is a fact about a person. Mood is what separates these from a request, and
#: mood is readable: a request puts its verb at the head of the clause, or
#: addresses the listener before it, or reaches it through an infinitive.
#:
#: Past tense is deliberately absent from every verb class above for the same
#: reason. "I ran the numbers" reports; "run the numbers" asks.
_ADDRESSES_THE_LISTENER = frozenset({"you", "your", "yours", "please", "u"})

#: Words that can sit in front of an imperative without changing it.
#:
#: "Now read the file" is a request; "read the file" is the same request with
#: one word fewer. Requiring the verb to be clause-initial made the first of
#: those conversation and the second a task — live 2026-08-19, "now read
#: /private/tmp/.../accounts.py" was handed no capabilities at all.
_DISCOURSE_LEAD = frozenset(
    {
        "now", "then", "next", "so", "ok", "okay", "right", "well", "also",
        "and", "but", "first", "finally", "quickly", "actually", "just",
        "maybe", "perhaps", "hey", "alright",
    }
)

#: Verbs with no content of their own, which borrow the act from their object:
#: "use the web" asks for whatever the web is for.
_PRO_VERBS = frozenset({"use", "using"})

#: Verbs that carry no act of their own and take it from the noun after them.
_LIGHT_VERBS = frozenset({"do", "perform", "carry"})

#: A person in front of the act makes it something said about them, not asked
#: for: "do you know what a reconstruction is".
_A_PERSON = frozenset({"i", "you", "we", "they", "he", "she", "it", "u"})

_NEGATION = frozenset(
    {
        "not", "no", "never", "cant", "cannot", "wont", "dont", "doesnt",
        "didnt", "isnt", "arent", "wasnt", "werent", "couldnt", "wouldnt",
        "shouldnt", "hasnt", "havent", "aint", "failed", "fails", "failing",
        "broken", "broke", "stopped",
    }
)

# Dots belong inside addresses and identifiers, never at a token boundary.
# The former character class retained sentence punctuation (``tests.``), so a
# domain named at the end of a clause failed to match the same word in a skill
# declaration. Internal dots remain intact for names such as ``README.md``.
_WORD_RE = re.compile(r"[a-z0-9_+#]+(?:\.[a-z0-9_+#]+)*")
#: Sentence and clause boundaries. A verb in one clause does not govern an
#: object in the next: "I ran a marathon, then wrote some code" is not a
#: request to execute anything.
# A colon introduces a clause: "do something for real instead of describing
# it: run a tiny bit of code" puts the request after it, and without the
# colon here the verb is buried mid-sentence and reads as narration. A
# coordinated action does too: in "run Python and tell me the result", result
# is the object of TELL, not RUN. Keeping both in one bag made every skill that
# executes a "result" look like a Python interpreter.
_COORDINATED_REPLY_HEADS = {
    "describe",
    "explain",
    "give",
    "report",
    "show",
    "summarise",
    "summarize",
    "synthesize",
    "tell",
}
_ACTION_WORD_PATTERN = "|".join(
    sorted(
        (
            re.escape(word)
            for word in (
                {member for members in _VERB_CLASSES for member in members}
                | _COORDINATED_REPLY_HEADS
            )
        ),
        key=len,
        reverse=True,
    )
)
_CLAUSE_SPLIT_RE = re.compile(
    rf"[.!?;:\n]+|,\s+(?:then|and then|after|before)\b|\bthen\b|"
    rf"\s+(?:and|but)\s+(?=(?:please\s+)?(?:{_ACTION_WORD_PATTERN})\b)"
)


@lru_cache(maxsize=4096)
def verb_class_of(word: str) -> frozenset[str]:
    """Every spelling of the act this word names, or empty if it names none."""
    lowered = str(word or "").strip().lower()
    if not lowered:
        return frozenset()
    for members in _VERB_CLASSES:
        if lowered in members:
            return members
    return frozenset()


@lru_cache(maxsize=4096)
def _act_named_by(word: str) -> frozenset[str]:
    """The act a word names, reading an agentive noun back to its verb.

    An "interpreter" is the thing that interprets and a "renderer" is the
    thing that renders, so a request that names the instrument has named the
    act. Live, "use your interpreter and tell me what 2**40 is" named the
    instrument and nothing else, and matched nothing.
    """
    lowered = str(word or "").strip().lower()
    direct = verb_class_of(lowered)
    if direct:
        return direct
    # And the act named as a thing done: a "reconstruction" is what
    # reconstructing makes, so "do a reconstruction" has named the act.
    for suffix in ("ions", "ion"):
        if lowered.endswith(suffix) and len(lowered) > len(suffix) + 3:
            stem = lowered[: -len(suffix)]
            found = verb_class_of(stem) or verb_class_of(stem + "e")
            if found:
                return found
    for suffix in ("ers", "ors", "er", "or"):
        if lowered.endswith(suffix) and len(lowered) > len(suffix) + 2:
            stem = lowered[: -len(suffix)]
            found = verb_class_of(stem) or verb_class_of(stem + "e")
            if found:
                return found
    return frozenset()


def _words(text: object) -> list[str]:
    return _WORD_RE.findall(str(text or "").lower().replace("_", " "))


def _asks_rather_than_mentions(clause_words: list[str], verb_positions: set[int]) -> bool:
    """True when one of these verbs sits where a request puts its verb."""
    for index in sorted(verb_positions):
        preceding = clause_words[:index]
        if any(word.replace("'", "") in _NEGATION for word in preceding):
            continue
        if index == 0:
            return True
        if all(word in _DISCOURSE_LEAD for word in preceding):
            return True
        if any(word in _ADDRESSES_THE_LISTENER for word in preceding):
            return True
        if clause_words[index - 1] == "to":
            return True
        # "Do a clean-room reconstruction of it": a verb with no content of its
        # own at the head of the clause, and the act named as a thing done.
        if preceding[0] in _LIGHT_VERBS and len(preceding) <= 5 and not set(preceding) & _A_PERSON:
            return True
    return False


@lru_cache(maxsize=2048)
def declared_vocabulary(name: str, description: str) -> tuple[frozenset[str], frozenset[str]]:
    """Split a skill's own declaration into (the acts it does, what it acts on).

    The name counts as declaration too, and carries more than the prose does:
    ``code_repl`` names its object twice before the description says anything.
    """
    verbs: set[str] = set()
    objects: set[str] = set()
    described = _words(description)
    for word in _words(name) + described:
        if len(word) < 2 or word in _STOP_WORDS:
            continue
        if verb_class_of(word):
            verbs.add(word)
        else:
            objects.add(word)
    # A skill description is a verb phrase — "Execute Python code", "Search
    # the web", "Simulate quantum circuits" — so its first content word is the
    # act even when no class covers that act. Without this, a skill whose verb
    # is simply uncommon declares no verbs at all and stays unreachable, which
    # is the failure this module exists to remove.
    for word in described:
        if len(word) < 2 or word in _STOP_WORDS:
            continue
        if not verb_class_of(word):
            verbs.add(word)
            objects.discard(word)
        break
    return frozenset(verbs), frozenset(objects)


def distinctive_objects(
    catalogue: Mapping[str, tuple[frozenset[str], frozenset[str]]],
    *,
    keep_fraction: float = 0.5,
) -> dict[str, frozenset[str]]:  # noqa: D401 - described below
    """Keep the nouns that actually separate one skill from the rest.

    Measured over the catalogue that is really registered rather than chosen
    by hand, so a word stops selecting as soon as enough skills claim it. Every
    skill keeps at least its most distinctive noun: a skill whose whole
    vocabulary is common words would otherwise be unreachable, which is the
    failure this module exists to remove.
    """
    if not catalogue:
        return {}
    document_count = len(catalogue)
    frequency: Counter[str] = Counter()
    for _verbs, objects in catalogue.values():
        frequency.update(objects)

    def weight(word: str) -> float:
        return math.log(document_count / (1 + frequency[word]))

    cutoff = math.log(document_count / (1 + document_count * keep_fraction))
    kept: dict[str, frozenset[str]] = {}
    for skill, (_verbs, objects) in catalogue.items():
        selective = {word for word in objects if weight(word) > cutoff}
        if not selective and objects:
            # Every skill needs something to be selected by. A skill's own
            # name is unique and therefore always scores highest, which would
            # make the fallback pick "lab" out of `quantum_lab` and ignore
            # "quantum" and "circuits" — and the name is already matched by
            # name elsewhere. Prefer the words a skill said about itself.
            #
            # ALL of them, not one. `max` over a set of equal-weight strings
            # returns whichever comes first in set iteration order, and string
            # hashing is randomised per process, so the same catalogue picked
            # a different noun on each restart: 24 runs of the same two-skill
            # catalogue chose "python" 15 times and "sandboxed" 9 times, and
            # a request to run some Python reached the REPL or nothing
            # depending on which. Keeping them all is deterministic and is
            # what the comment above already argued for: when the cutoff
            # separates nothing, every remaining noun is equally distinctive
            # and discarding all but one throws away the match.
            own_name = set(_words(skill))
            described = objects - own_name
            selective = set(described or objects)
        kept[skill] = frozenset(selective)
    return kept


def request_matches_declaration(
    message: object,
    *,
    verbs: Iterable[str],
    objects: Iterable[str],
) -> bool:
    """True when one clause asks for one of these acts on one of these things.

    Both halves are required. A verb alone matches "my code doesn't run" and
    an object alone matches "pythons are constrictors"; together, inside one
    clause, they are a request.

    Mood decides the rest — except when the turn names an address. "why is
    the test failing in <path>" is a question, so the mood reader is right to
    call it one, and the skill that runs a project's tests and reports which
    assertion failed matched every other way: the acts, the nouns, the whole
    shape of the request. It was reached anyway, because its description says
    "file" and "directory" often enough to hold the slot meant for the file
    READER, and the read request underneath went to a test runner. The domain
    reader below already stopped gating on mood for exactly this case.
    """
    body = str(message or "").strip().lower()
    if not body:
        return False
    addressed = names_a_concrete_resource(body)
    wanted_verbs: set[str] = set()
    for verb in verbs:
        wanted_verbs |= verb_class_of(verb) or {str(verb).strip().lower()}
    wanted_objects: set[str] = set()
    for item in objects:
        word = str(item).strip().lower()
        if word:
            wanted_objects |= {
                _fold(member) for member in (object_class_of(word) or {word})
            }
    if not wanted_verbs or not wanted_objects:
        return False

    for clause in _CLAUSE_SPLIT_RE.split(body):
        present = _words(clause)
        if not present:
            continue
        verb_positions = {
            index
            for index, word in enumerate(present)
            if word in wanted_verbs
            or word in _PRO_VERBS
            or (_act_named_by(word) & wanted_verbs)
        }
        if not verb_positions:
            continue
        # An agentive noun names the instrument as well as the act, so it
        # satisfies both halves on its own; anything else needs a separate
        # object, since a bare verb matches far too much.
        names_the_instrument = any(
            _act_named_by(present[index]) & wanted_verbs
            and not verb_class_of(present[index])
            for index in verb_positions
        )
        if not names_the_instrument and not ({_fold(w) for w in present} & wanted_objects):
            continue
        if addressed or _asks_rather_than_mentions(present, verb_positions):
            return True
    return False

def rank_declaration_matches(
    message: object,
    catalogue: Mapping[str, tuple[frozenset[str], frozenset[str]]],
    selective: Mapping[str, frozenset[str]],
) -> list[tuple[str, float]]:
    """Matching skills, most specific first.

    Several skills can honestly match one request — "run some python" reaches
    the REPL, the sandbox and anything else declaring code. Picking the first
    by dictionary order would make the choice depend on registration order, so
    rank by how much of the request each skill actually accounts for.

    What a request asks to be done is read without its conditions on when it is
    done (core/language/what_counts_as_done.py). LIVE 2026-10-08 "if a game can
    be won, keep playing it until you win; if it only keeps a score, play it
    three times" made a request to play games on a web page read as a program
    to repair, and it was kept from the browser.
    """
    from core.language.what_counts_as_done import without_conditions

    asked = str(message or "").strip()
    body = (without_conditions(asked) or asked).strip().lower()
    if not body:
        return []
    present = {_fold(word) for word in _words(body)}
    scored: list[tuple[str, float]] = []
    for name, (verbs, _declared) in catalogue.items():
        objects = selective.get(name, frozenset())
        if not request_matches_declaration(body, verbs=verbs, objects=objects):
            continue
        covered = len({_fold(word) for word in objects} & present)
        # A skill that declared the very act being asked for accounts for more
        # of the request than one that merely shares a noun with it.
        acts = {member for verb in verbs for member in (verb_class_of(verb) or {verb})}
        said = set(_words(body))
        # Naming the instrument names the act: a request that says
        # "interpreter" has said as much about a REPL as one saying "run".
        spoken = len(acts & said) + sum(
            1 for word in said if not verb_class_of(word) and (_act_named_by(word) & acts)
        )
        named = 1.5 if all(part in present for part in _words(name)) else 0.0
        scored.append((name, float(covered) + named + (0.75 * spoken)))
    scored.sort(key=lambda row: (-row[1], row[0]))
    return scored


#: The domains every computer task passes through, whatever it is about.
#:
#: A request to "read README.md and tell me what it says" names no word any
#: skill declares — README.md is not "file", a repo is not "directory" — so
#: lexical ranking finds nothing and the turn is handed no capability at all.
#: Nouns are an open class and no vocabulary will ever contain every one.
#:
#: What is closed is the set of things a machine can act ON. Reading
#: something, computing something, and looking something up are the primitives
#: every task on a computer is built from, so a request-shaped turn is offered
#: the skills that work in those domains regardless of which words it used.
#: Which ACTIONS of those skills it may use is a separate question, answered
#: by scope at dispatch.
_FOUNDATIONAL_DOMAINS: tuple[str, ...] = ("file", "code", "web")


def producing_capabilities(
    catalogue: Mapping[str, tuple[frozenset[str], frozenset[str]]],
) -> list[str]:
    """The primitives that make something that exists afterwards.

    Chosen the same way the foundational and computation sets are: by what a
    skill declares it does, so one registered tomorrow joins by describing
    itself.

    LIVE, 2026-08-22. "Six slides, no fluff" ranked nothing, because ranking
    reads a verb acting on an object and that request is a noun with a count
    in front of it. The reader that decides whether a thing was asked for had
    already said yes; nothing turned that into an offer, so the model was
    handed code_repl, diagnose_repo and quantum_lab, and invented a tool to
    call.
    """
    making = set(verb_class_of("build")) | {
        "build", "builds", "make", "makes", "create", "creates", "write",
        "writes", "generate", "generates", "render", "renders", "produce",
        "produces", "compile", "compiles",
    }
    scored: list[tuple[int, str]] = []
    for name, (verbs, objects) in catalogue.items():
        if not set(_fold(word) for word in verbs) & {_fold(word) for word in making}:
            continue
        # It has to say where the result goes, or it is making something that
        # never leaves the turn.
        produced = {
            _fold(word)
            for word in (
                "file", "files", "disk", "document", "deck", "slides", "page",
                "report", "app", "artifact", "image", "chart",
                # A drawing is as much a thing that leaves the turn as a deck
                # is. Without these, a capability that writes schematics and
                # mesh files declared nothing this set recognised, so it was
                # not counted as producing anything at all.
                "drawing", "drawings", "schematic", "schematics", "blueprint",
                "model", "mesh", "diagram", "diagrams",
            )
        }
        overlap = len({_fold(word) for word in objects} & produced)
        if not overlap:
            continue
        # Ordered by how much of what it declares is about the thing it makes,
        # so a builder comes before something that writes a file in passing.
        scored.append((overlap, name))
    scored.sort(key=lambda item: (-item[0], item[1]))
    return [name for _overlap, name in scored]


#: Asking why something behaves as it does. A small, general class of
#: interrogatives, not a vocabulary of faults: whatever words a person reaches
#: for to describe the trouble, the question they are asking has this shape.
_ASKS_WHY_IT_BEHAVES = re.compile(
    r"\bwhy\b"
    r"|\bhow\s+come\b"
    r"|\bwhat(?:'s|\s+is)\s+(?:going\s+on|happening|causing)\b"
    r"|\b(?:can'?t|cannot|couldn'?t)\s+(?:see|find|spot|work\s+out|figure\s+out|tell)\b"
    r"|\bdon'?t\s+(?:know|understand)\s+why\b"
    r"|\bwhat\s+(?:is\s+)?(?:it|this|that)\s+(?:is\s+)?doing\b",
    re.IGNORECASE,
)


def asks_why_something_behaves(message: object) -> bool:
    """Whether the turn asks after a cause rather than after a fact.

    LIVE, 2026-08-28: "Have a look through <path> — I keep getting a different
    total on the second run and I can't see why" was offered grounded_search,
    file_operation and code_repl. The skill that runs a project and reports
    what survives a call was not offered, because the request shares no word
    with any declaration: a person describes the trouble in whatever words the
    trouble suggests, and "a different total on the second run" is not
    vocabulary anybody can enumerate.

    What IS enumerable is the shape of the question. Asking why something
    behaves as it does is a small class of interrogatives and it does not vary
    with the domain, so it reaches a skill that can run the thing and look.
    """

    return bool(_ASKS_WHY_IT_BEHAVES.search(str(message or "")))


def behaviour_capabilities(
    catalogue: Mapping[str, tuple[frozenset[str], frozenset[str]]],
) -> list[str]:
    """The primitives that can answer a question about how something behaves.

    Chosen by what each skill declares, like every other set here: a skill
    joins by saying it runs something and reports what happened, so one
    registered tomorrow joins by describing itself.
    """

    running = set(verb_class_of("run")) | {"run", "runs", "running"}
    reporting = {"reports", "report", "prints", "printed", "says", "observed"}
    scored: list[tuple[int, str]] = []
    for name, (verbs, objects) in catalogue.items():
        acts = {_fold(word) for word in verbs}
        said = {_fold(word) for word in objects}
        if not acts & {_fold(word) for word in running}:
            continue
        weight = len(said & {_fold(word) for word in reporting})
        if weight:
            scored.append((-weight, name))
    scored.sort()
    return [name for _weight, name in scored]


def computation_capabilities(
    catalogue: Mapping[str, tuple[frozenset[str], frozenset[str]]],
) -> list[str]:
    """The primitives that can settle a problem by working it out.

    Chosen the same way the foundational set is: by what a skill declares it
    acts on, so an interpreter registered tomorrow joins by describing itself.
    """
    wanted: set[str] = set()
    for members in _OBJECT_CLASSES:
        if "code" in members:
            wanted |= members
    folded = {_fold(word) for word in wanted}
    execution_acts = set(verb_class_of("execute")) | {"test", "testing"}
    scored: list[tuple[int, str]] = []
    for name, (verbs, objects) in catalogue.items():
        overlap = len({_fold(word) for word in objects} & folded)
        # A code-shaped noun is insufficient: web search returns "snippets",
        # package installation mentions Python, and self-repair mentions code.
        # An exact problem needs a primitive that both owns code-like state and
        # declares that it executes or tests it.
        if overlap and set(verbs) & execution_acts:
            named_overlap = len({_fold(word) for word in _words(name)} & folded)
            scored.append((-(10 * named_overlap + overlap), name))
    scored.sort()
    return [name for _rank, name in scored]


def settles_by_computation(message: object) -> bool:
    """True when the turn states a problem that can be worked out exactly.

    LIVE, 2026-08-20. A six-person seating problem with four constraints was
    answered by narration: the opposite-of-Chen half was right, the
    neighbours half was wrong, and her own stated layout contradicted her own
    conclusion. The runtime holds a Python sandbox and offered it nothing,
    because the tool set is gated on the turn asking for a CAPABILITY —
    "read this", "search that" — and a problem to work out asks for none.

    A finite constraint problem is the case where enumeration is not a
    heuristic but the definition of the answer. The predicate is the one the
    reasoning amplifier already computes, so there is one notion of "this is
    a problem with an exact answer" rather than two.
    """
    try:
        from core.brain.reasoning_amplifier_v2 import _looks_like_a_quantitative_puzzle
        from core.intent.asks_for_a_computation import asks_for_a_computation

        # A question about the world can have the shape of a puzzle; her reading by meaning may say so, and nothing
        # else (LIVE 4 December 2026: a mountain's height, asked with the three figures seen for it, was offered her
        # code runners).
        text = str(message or "")
        return bool(_looks_like_a_quantitative_puzzle(text)) and asks_for_a_computation(text) is not False
    # not a failure: the reader could not be asked, so nothing here claims it holds.
    except (ImportError, AttributeError, TypeError, ValueError):
        return False


def requested_foundational_domains(message: object) -> tuple[str, ...]:
    """The machine domains materially named by a request.

    A request's mood does not identify its execution surface. The previous
    selector treated every imperative as evidence for file, code, and web
    access, so a conversational revision such as "add one limitation" opened
    all three domains. That is a category error: grammatical action is not
    machine I/O.

    Domain evidence comes from the object role already shared by declaration
    matching, concrete resource syntax, or an independently computable exact
    problem. This keeps nouns open-ended (``README.md`` needs no catalogue
    entry) while requiring a causal reason before a tool enters the turn.
    """
    body = str(message or "").strip()
    if not body:
        return ()
    # An address is evidence whatever the mood of the sentence.
    #
    # LIVE, 2026-08-22: "why is the test failing in <path>" is a question, not
    # an imperative, so this returned nothing and the turn was offered no way
    # to look at the directory it was asked about. The docstring above already
    # names concrete resource syntax as domain evidence; the mood gate ran
    # first and never reached it.
    if not looks_like_a_request(body) and not names_a_concrete_resource(body):
        return ()

    present = {_fold(word) for word in _words(body)}
    requested: list[str] = []
    for domain, representative in _FOUNDATIONAL_DOMAIN_OBJECT.items():
        members = object_class_of(representative)
        if present & {_fold(member) for member in members}:
            requested.append(domain)

    if _WEB_ADDRESS_RE.search(body) and "web" not in requested:
        requested.append("web")
    if _FILE_ADDRESS_RE.search(without_web_addresses(body)) and "file" not in requested:
        requested.append("file")

    # Exact arithmetic and finite constraint problems identify computation by
    # structure rather than by the word "code". Reuse the readers that own
    # those claims so routing cannot invent a second definition of arithmetic.
    needs_compute = settles_by_computation(body)
    if not needs_compute:
        try:
            from core.conversation.arithmetic_check import requested_arithmetic_result

            needs_compute = requested_arithmetic_result(body) is not None
        # not a failure: the reader could not be asked, so nothing here claims it holds.
        except (ImportError, AttributeError, TypeError, ValueError):
            needs_compute = False
    # Being handed a library and asked to use it is a request to run code.
    #
    # The readers above admit the code domain for arithmetic and for finite
    # constraint problems — things that settle BY computation. Handed a library
    # with "read it, then actually use it", only the file domain was
    # recognised, so the only tool offered could read files; the model tried
    # three times to write a script with it and was vetoed three times.
    if not needs_compute:
        try:
            from core.intent.needs_computation import needs_computation

            needs_compute = needs_computation(body)
        # not a failure: the reader could not be asked, so nothing here claims it holds.
        except (ImportError, AttributeError, TypeError, ValueError):
            needs_compute = False
    if needs_compute and "code" not in requested:
        requested.append("code")
    return tuple(requested)


def foundational_capabilities(
    catalogue: Mapping[str, tuple[frozenset[str], frozenset[str]]],
    domains: Iterable[str] | None = None,
) -> list[str]:
    """Skills that work in the domains every task passes through.

    Chosen by what each skill declares it acts on, so no skill is named here
    and one registered tomorrow joins the set by describing itself.
    """
    candidates = _FOUNDATIONAL_DOMAINS if domains is None else tuple(domains)
    selected_domains = tuple(
        domain for domain in candidates if domain in _FOUNDATIONAL_DOMAINS
    )
    # Exactly one primitive per domain. Returning every declaration that
    # mentions a domain made a file read offer malware analysis and TTS, and a
    # computation offer web search because it returns snippets. Specialized
    # skills still enter through their own declaration match.
    ordered: list[str] = []
    for domain in selected_domains:
        if domain == "code":
            code_candidates = computation_capabilities(catalogue)
            if code_candidates:
                ordered.append(code_candidates[0])
            continue
        act = _FOUNDATIONAL_DOMAIN_ACT.get(domain)
        if not act:
            continue
        wanted: set[str] = set()
        for members in _OBJECT_CLASSES:
            if domain in members:
                wanted |= members
        folded = {_fold(word) for word in wanted}
        acts = {_fold(word) for word in verb_class_of(act)}
        scored: list[tuple[float, float, str]] = []
        for name, (verbs, objects) in catalogue.items():
            declared_objects = {_fold(word) for word in objects}
            declared_acts = {_fold(word) for word in verbs}
            about = declared_objects & folded
            reaching = declared_acts & acts
            # Both halves, for the reason the whole module works this way. The
            # noun says the skill knows the domain; the verb says it can get
            # at the domain. A test runner that mentions files four times is
            # still no way to read one.
            if not about or not reaching:
                continue
            # Shares, not counts. Counting measures how much a description
            # says: `diagnose_repo` names a file, a line, a directory and a
            # repo while describing what it prints about a failing test, and
            # outnumbered "Read, write, append, or list files in the allowed
            # workspace" on its own subject.
            #
            # How much of what a skill declares doing IS this act comes
            # first, because it is the half that decides reachability. A
            # document builder writes to a file and prints it, so it declares
            # the domain and one reading word; a file reader declares reading
            # and little else. Objects break the tie, and a skill's name is
            # already among them.
            scored.append(
                (
                    -len(reaching) / len(declared_acts),
                    -len(about) / len(declared_objects),
                    name,
                )
            )
        scored.sort()
        if scored:
            ordered.append(scored[0][2])
    return ordered


def looks_like_a_request(message: object) -> bool:
    """True when the turn asks for something to be done.

    Mood only, with no object required: "read README.md" is a request whether
    or not any skill has ever heard of that file. Conversation is left alone,
    which is what keeps the tool set off an ordinary turn.
    """
    body = str(message or "").strip().lower()
    if not body:
        return False
    every_verb = {member for members in _VERB_CLASSES for member in members} | _PRO_VERBS
    for clause in _CLAUSE_SPLIT_RE.split(body):
        present = _words(clause)
        if not present:
            continue
        positions = {
            index
            for index, word in enumerate(present)
            if word in every_verb or (_act_named_by(word) & every_verb)
        }
        if positions and _asks_rather_than_mentions(present, positions):
            return True
    return False
