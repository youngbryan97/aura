"""Bind a fronted object question through its corresponding clause structure."""

from dataclasses import dataclass

from core.language.english_grammar import parse


@dataclass(frozen=True, slots=True)
class FrontedObjectQuestion:
    subject: str
    object_lemmas: tuple[str, ...]
    verb: str
    modal: str
    aspect: tuple[str, ...]


def fronted_object_question(text: str) -> FrontedObjectQuestion | None:
    """Try grammatical gap placements and require one complete role assignment.

    Moving the questioned nominal back behind the verb helps when inversion
    made the original parse mistake a noun for a verb or lose the subject.
    The re-parse must keep the entire subject, modal, predicate and object.
    """
    if not text.rstrip().endswith("?") or text.casefold().split(maxsplit=1)[0] not in {"what", "which"}:
        return None
    parsed = parse(text)
    if parsed is None or len(tuple(parsed.sents)) != 1:
        return None
    tokens = [word for word in parsed if not word.is_space]
    if not 6 <= len(tokens) <= 28 or tokens[0].lower_ not in {"what", "which"} or tokens[-1].text != "?":
        return None
    if any(word.is_punct for word in tokens[:-1]):
        return None
    modals = [index for index, word in enumerate(tokens[:-1]) if word.tag_ == "MD"]
    if len(modals) != 1:
        return None
    modal, = modals
    if modal < 2 or modal >= len(tokens) - 3:
        return None
    nominal = " ".join(word.text for word in tokens[1:modal])
    tail = [word.text for word in tokens[modal + 1:-1]]
    readings = set()
    for cut in range(1, len(tail)):
        subject = " ".join(tail[:cut])
        action = " ".join(tail[cut:])
        clause = f"{subject} {tokens[modal].text} {action} the {nominal}."
        document = parse(clause)
        if document is None or len(sentences := tuple(document.sents)) != 1:
            continue
        root = sentences[0].root
        subjects = [word for word in root.children if word.dep_ == "nsubj"]
        objects = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.pos_ == "NOUN"]
        auxiliaries = [word for word in root.children if word.dep_ == "aux" and word.tag_ == "MD"]
        if root.pos_ != "VERB" or len(subjects) != 1 or len(objects) != 1 or len(auxiliaries) != 1:
            continue
        modal_word, = auxiliaries
        verb_words = sorted((root, *(word for word in root.children
                                     if word != modal_word and word.dep_ in {"aux", "prt"})), key=lambda word: word.i)
        if " ".join(word.text for word in verb_words) != action or modal_word.text != tokens[modal].text:
            continue
        subject_words, object_words = tuple(subjects[0].subtree), tuple(objects[0].subtree)
        if " ".join(word.text for word in subject_words) != subject:
            continue
        if " ".join(word.text for word in object_words) != f"the {nominal}":
            continue
        if any(word.dep_ not in {"det", "compound", "amod"} and word != objects[0] for word in object_words):
            continue
        covered = {modal_word.i, *(word.i for word in (*verb_words, *subject_words, *object_words))}
        if any(word.i not in covered and not word.is_punct and not word.is_space for word in document):
            continue
        predicate = " ".join((root.lemma_, *(word.lower_ for word in verb_words if word.dep_ == "prt")))
        readings.add(FrontedObjectQuestion(
            subject, tuple(word.lemma_ for word in object_words[1:]), predicate, modal_word.lower_,
            tuple(word.lemma_ for word in verb_words if word.dep_ == "aux"),
        ))
    return readings.pop() if len(readings) == 1 else None
