"""Read a request for a reply adjacent to the current transcript turn."""

from core.language.asking_clauses import asking_clauses
from core.language.english_grammar import parse
from core.language.what_a_word_names import noun_senses_of_kind
from core.language.what_she_is_asked_to_do import the_acts_asked_of_her, the_questions_put_to_her


def asks_for_previous_reply(message: str) -> bool:
    questions = the_questions_put_to_her(message)
    if questions is None or len(questions) != 1 or the_acts_asked_of_her(message) != []:
        return False
    if questions[0] != message.strip():
        return False
    clauses = asking_clauses(questions[0])
    if len(clauses) != 1 or (document := parse(clauses[0])) is None:
        return False
    sentences = tuple(document.sents)
    if len(sentences) != 1:
        return False
    verb = sentences[0].root
    if verb.lemma_ != "give":
        return False

    children = tuple(verb.children)
    speaker = [word for word in children if word.dep_ == "nsubj" and word.morph.get("Person") == ["2"]]
    past = [word for word in children if word.dep_ == "aux" and word.morph.get("Tense") == ["Past"]]
    objects = tuple(word for word in children if word.dep_ in {"dobj", "obj", "dative", "iobj"})
    recipient = [word for word in objects if word.pos_ == "PRON" and word.morph.get("Person") == ["1"]]
    gaps = [(word, gap) for word in objects for gap in word.children if gap.tag_ in {"WP", "WDT"}]
    if len(speaker) != 1 or len(past) != 1 or len(recipient) != 1 or len(gaps) != 1:
        return False
    reply, gap = gaps[0]
    if not (reply_kind := noun_senses_of_kind(reply.lemma_, "reply")) or reply_kind[0] == 0:
        return False

    # Adjacency selects one entry. A bare earlier-time comparison can refer
    # to any number of replies and needs another observation to bind it.
    before = [word for word in children if word.dep_ == "prep" and word.lemma_ == "before"]
    near = [word for word in document if word.dep_ == "advmod" and word.lemma_ == "immediately"
            and (word.head == verb or word.head in before)]
    if len(before) != 1 or len(near) != 1:
        return False
    anchors = [word for word in before[0].children if word.dep_ in {"pobj", "obj"}]
    if len(anchors) != 1:
        return False
    anchor, = anchors
    demonstrative = [word for word in anchor.children if word.dep_ == "det" and word.lemma_ == "this"]
    if len(demonstrative) != 1 or not (anchor_kind := noun_senses_of_kind(anchor.lemma_, "message")) or anchor_kind[0] == 0:
        return False
    covered = {verb, reply, gap, anchor, *speaker, *past, *recipient, *before, *near, *demonstrative}
    return all(word in covered or word.is_punct or word.is_space for word in document)
