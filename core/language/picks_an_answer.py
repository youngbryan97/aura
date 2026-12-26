"""Whether a reply made of the request's own words names an answer to it: "Vienna" to "Was it signed in Paris or Vienna?".

The words of such an answer are all in the request, so counting new ones cannot tell it from a question handed back. How they stand there
can. An answer is one of several things the request sets beside each other, something it tells of outside its question, or a piece of a
text it gave her to change or to look through: "The dog barked" to "The dog barked at the cat. Shorten the sentence." Or it is that text made
over, its words in another order or one put for another: "Ben phoned Anna" to "Swap the names: Anna phoned Ben."
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from core.language import what_a_word_names as wordnet

__all__ = ["is_the_copy_asked_for", "names_a_part_of", "picks_an_answer"]

#: These ask for an account of something, and a name is none.
_FOR_AN_ACCOUNT = frozenset({"how", "why"})
#: What joins what is offered to an order to choose or to say: "choose between", "answer with". "Tell me about" and "answer in" offer nothing.
_OFFERS = frozenset({"between", "from", "of", "with", "as"})
#: The marks an order may end at before what it offers.
_LEADS_UP_TO = frozenset({":", ",", ";", "-", "\u2013", "\u2014"})
#: What is done to a text that leaves a piece of it for an answer, each as a verb and which of its senses, the most often met first: it is
#: changed, put right, cut, taken from, written again, said again, or something in it is chosen or found.
_DONE_TO_A_TEXT = (("change", 0), ("change", 1), ("cut", 0), ("remove", 0), ("write", 1), ("repeat", 0), ("choose", 0), ("find", 0))
#: The same for giving words again as they stand.
_GIVEN_AGAIN = (("copy", 0), ("repeat", 0))
_POINT_BACK = frozenset({"it", "this", "that", "these", "those", "them"})


def _said(document: Any) -> list[Any]:
    """The words, without the article they may open on and the marks around them."""
    words = [one for one in document if not (one.is_punct or one.is_space)]
    return words[1:] if len(words) > 1 and words[0].lower_ in ("a", "an", "the") else words


def _where_it_stands(request: Any, reply: list[Any]) -> Iterator[Any]:
    for start in range(len(request) - len(reply) + 1):
        if all(request[start + at].lower_ == one.lower_ for at, one in enumerate(reply)):
            yield request[start:start + len(reply)]


def _is_to_choose_or_say(verb: Any) -> bool:
    word = str(verb.lemma_).lower()
    return wordnet.an_act_of(word, usually=True, choose=0) is True or wordnet.an_act_of(word, most=0, answer=0, state=0) is True


def _is_offered(span: Any, orders: frozenset[int]) -> bool:
    """Whether ``span`` is there to be chosen or said: an order to do that governs it, or stands before the mark it follows."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import requested_predicates

    one, sentence = span.root, span.root.sent
    for verb in (span.doc[at] for at in orders):
        if verb.is_ancestor(one) and _is_to_choose_or_say(verb):
            return all(step.lower_ in _OFFERS for step in one.ancestors if step.dep_ in ("prep", "agent") and verb.is_ancestor(step))
    for mark in (word for word in sentence if word.i < span.start and word.text in _LEADS_UP_TO):
        # "Answer with one of these: I agree or I do not agree." The parser hangs the order on the clause that follows it, so it is read alone.
        before = parse(span.doc[sentence.start:mark.i].text)
        if before is not None and any(_is_to_choose_or_say(before[at]) for at in requested_predicates(before)):
            return True
    return False


def _is_given_to_her(word: Any) -> bool:
    """Whether ``word`` points at a text that is already there: "the sentence", "this paragraph", "it". "The story of my dog" is still to be told."""
    if word.pos_ == "PRON":
        return word.dep_ == "dobj" and word.morph.get("Person") != ["1"] and word.lower_ in _POINT_BACK
    return (word.pos_ == "NOUN" and wordnet.can_name_a_text(word.lemma_.lower()) is True
            and any(one.dep_ == "poss" or one.morph.get("Definite") == ["Def"] or one.morph.get("PronType") == ["Dem"] for one in word.children)
            and not any(one.dep_ == "prep" and one.lower_ in ("of", "about") for one in word.children))


def _is_done_to_a_text(verb: Any) -> bool:
    """Whether an order is one to change a text, to say it again, or to find something in it. To explain one is none of these."""
    word = str(verb.lemma_).lower()
    return any(wordnet.an_act_of(word, usually=True, most=3, **{act: sense}) is True for act, sense in _DONE_TO_A_TEXT)


def _is_out_of(text: list[Any], reply: list[Any]) -> bool:
    """Whether ``reply`` is ``text`` with something left out: every word of it in its order, and not all of them."""
    rest = iter(one.lower_ for one in text)
    return len(reply) < len(text) and all(any(one.lower_ == other for other in rest) for one in reply)


def _is_made_over(text: list[Any], reply: list[Any], order: set[str]) -> bool:
    """Whether ``reply`` is ``text`` with its words moved, or with words of the order put for some of them. It keeps most of the words of the
    text, and what is not from there is from the order. A text given back as it was, or only cut, is not made over."""
    was, now = [one.lower_ for one in text], [one.lower_ for one in reply]
    own = set(was)
    return (now != was and not _is_out_of(text, reply) and 2 * len(own.intersection(now)) > len(own)
            and all(one.lower_ in own or one.lower_ in order or one.is_stop for one in reply))


def _is_the_text_made_over(document: Any, reply: list[Any], orders: frozenset[int], asking: list[Any]) -> bool:
    """Whether ``reply`` is a text the request gives as words, in quotation marks, after a colon or pointed at, made over as an order there says.

    LIVE 24 December 2026, 10:39: "Change every 'cat' to 'dog' in this sentence" was answered rightly twice, and refused twice, for every
    word of the new sentence was in the request."""
    from core.language.english_grammar import parse
    from core.language.told_and_asked import quotations
    from core.language.what_she_is_asked_to_do import requested_predicates

    told = [one for one in document.sents if one not in asking and not any(one.start <= at < one.end for at in orders)]
    order = {word.lower_ for at in orders for word in document[at].sent}
    given = [_said(document.char_span(*ends, alignment_mode="contract") or ()) for ends in quotations(document.text)] if orders else []
    if any(_is_given_to_her(word) for at in orders for word in document[at].subtree):
        given.append([word for one in told for word in _said(one)])
    for mark in (word for word in document if word.text == ":" and word.i + 1 < len(document)):
        before = parse(document[mark.sent.start:mark.i].text)
        if before is not None and requested_predicates(before):
            order |= {word.lower_ for word in before}
            rest = _said(document[mark.i + 1:mark.sent.end])
            given.append(rest + [word for one in told if one.start >= mark.sent.end for word in _said(one)])
    return any(_is_made_over(text, reply, order) for text in given if text)


def _is_out_of_the_text(document: Any, reply: list[Any], orders: frozenset[int], asking: list[Any]) -> bool:
    """Whether ``reply`` is a piece, and not the whole, of a text the request gives and has an order for."""
    from core.language.english_grammar import parse
    from core.language.told_and_asked import quotations
    from core.language.what_she_is_asked_to_do import requested_predicates

    acts = [document[at] for at in orders if _is_done_to_a_text(document[at])]
    if any(_is_out_of(_said(document.char_span(*ends, alignment_mode="contract") or ()), reply) for ends in quotations(document.text) if acts):
        return True
    if any(_is_given_to_her(one) for verb in acts for one in verb.subtree):
        told = [_said(one) for one in document.sents if one not in asking and not any(one.start <= at < one.end for at in orders)]
        if len(reply) < sum(map(len, told)) and any(_is_out_of(one, reply) or [word.lower_ for word in one] == [word.lower_ for word in reply]
                                                    for one in told):
            return True
    for mark in (word for word in document if word.text == ":" and word.i + 1 < len(document)):
        # "Shorten this: The dog barked at the cat." What comes after the mark may be read as one sentence with the order.
        before = parse(document[mark.sent.start:mark.i].text)
        if (before is not None and _is_out_of(_said(document[mark.i + 1:mark.sent.end]), reply)
                and any(_is_done_to_a_text(before[at]) for at in requested_predicates(before))):
            return True
    return False


def names_a_part_of(request: str, reply: str) -> bool:
    """Whether ``reply`` is some of the words of ``request`` as they stand there, and an account of something is not asked for."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import asks_openly

    if not reply.strip() or reply.rstrip().endswith("?"):
        return False
    document, answer = parse(request), parse(reply)
    if document is None or answer is None or not (named := _said(answer)):
        return False
    if any(word.lower_ in _FOR_AN_ACCOUNT and asks_openly(word) for word in document):
        return False
    return len(named) < len(_said(document)) and any(True for _ in _where_it_stands(document, named))


def is_the_copy_asked_for(request: str, reply: str) -> bool:
    """Whether ``request`` orders words copied or said again, and ``reply`` is words of it as they stand there, one after the other: "The dog
    barked at" to "The dog barked at the cat. Copy the first four words." Not one of them is new, and a copy ends where it was told to end.

    LIVE 24 and 25 December 2026: told to copy a stretch of the request, her copy was refused as nothing new and then taken for a reply cut off."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import requested_predicates

    document, answer = parse(request), parse(reply)
    if document is None or answer is None or not (copied := [word.lower_ for word in _said(answer)]):
        return False
    own: set[int] = set()  # the order itself, which is not what it is to be done to
    for order in (document[at] for at in requested_predicates(document)):
        if any(wordnet.an_act_of(str(order.lemma_).lower(), usually=True, most=3, **{act: sense}) is True for act, sense in _GIVEN_AGAIN) and any(
                word.pos_ == "NOUN" and wordnet.can_name_a_text(word.lemma_.lower()) is True for word in order.subtree):
            ends = next((word.i for word in document[order.i:order.sent.end] if word.text == ":" or word.is_quote), order.sent.end)
            own.update(range(order.sent.start, ends))
    words = [word for word in document if not (word.is_punct or word.is_space)]
    return bool(own) and any(words[at].i not in own and [one.lower_ for one in words[at:at + len(copied)]] == copied
                             for at in range(len(words) - len(copied) + 1))


def picks_an_answer(request: str, reply: str) -> bool:
    """Whether ``reply`` names one of the things ``request`` offers or tells of, in answer to it. False while the grammar is loading."""
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import asks_openly, requested_predicates

    if not reply.strip() or reply.rstrip().endswith("?"):
        return False
    document, answer = parse(request), parse(reply)
    if document is None or answer is None or not (named := _said(answer)):
        return False
    asking = [sentence for sentence in document.sents
              if sentence.text.rstrip().endswith("?") or any(asks_openly(word) for word in sentence)]
    openly = any(asks_openly(word) and word.lower_ not in _FOR_AN_ACCOUNT for sentence in asking for word in sentence)
    in_question = {word.lemma_.lower() for sentence in asking for word in sentence}
    orders = requested_predicates(document)
    for span in _where_it_stands(document, named):
        beside = span.root.conjuncts
        joins = [mark for one in (span.root, *beside) for mark in one.children if mark.dep_ == "cc"]
        if not any(span.start <= one.i < span.end for one in (*beside, *joins)):
            either = any(mark.lower_ == "or" for mark in joins)
            if (beside and openly) or (either and (asking or _is_offered(span, orders))):
                return True
        # "At noon" is told of by its noon.
        thing = next((one for one in span.root.children if one.dep_ == "pobj"), span.root)
        if openly and thing.pos_ in ("NOUN", "PROPN", "NUM") and thing.lemma_.lower() not in in_question:
            return True
    return (_is_out_of_the_text(document, named, orders, asking) or _is_the_text_made_over(document, named, orders, asking)
            or is_the_copy_asked_for(request, reply))
