"""Compose one artifact request with independently addressed settings."""
from __future__ import annotations

from collections.abc import Callable, Collection, Sequence
from dataclasses import replace
from typing import Any

from core.cognition.what_each_input_is import (
    _COMPONENT_LITERAL,
    _COMPONENT_PRODUCT,
    Held,
    _argument_metadata,
    _back,
    _could_be,
    _in_plain_words,
    _read_as_asked,
    _role_label,
    _role_words,
    _semantic_type,
    _written_in,
    _written_measure,
    requested_predicates,
)
from core.engineering.units import QuantityInput
from core.runtime.argument_types import (
    ArgumentRole,
    ClauseContent,
    LiteralAction,
    OperationDeadline,
    PrepositionalOperand,
    QuotedProperty,
    SequenceComponent,
)
from core.runtime.pending_arguments import PendingArguments


def declared_product(form: type, words: str, begin: int, *, group: str | None = None) -> dict[str, int]:
    """Check a product at an already proved option address against its tuple schema."""
    if _COMPONENT_PRODUCT.fullmatch(words) is None:
        return {}
    parts = tuple(_COMPONENT_LITERAL.finditer(words))
    groups: dict[str, dict[int, str]] = {}
    for field, info in form.model_fields.items():
        for member in _argument_metadata(info):
            if not isinstance(member, SequenceComponent) or member.written_as != "product":
                continue
            indices = groups.setdefault(member.group, {})
            if member.index in indices:
                return {}
            indices[member.index] = field
    matches = [indices for name, indices in groups.items() if indices.keys() == set(range(len(parts)))
               and (group is None or group == name)]
    if len(matches) != 1:
        return {}
    indices, = matches
    result = {}
    for index, part in enumerate(parts):
        name = indices[index]
        observed = Held(part[0], "number", "product option", "what was said",
                        (begin + part.start(), begin + part.end()))
        valid, value = _could_be(observed, form.model_fields[name])
        if not valid or type(value) is not int:
            return {}
        result[name] = value
    return result


def _measured_result_properties(
    form: type, root: Any, ahead: int, written: Sequence[tuple[str, str, int, int]],
    allowed: Collection[str],
) -> dict[str, Held] | None:
    """Bind measurements of the artifact addressed by a resultative clause."""
    if requested_predicates(root.doc) != {root.i} or not getattr(form, "literal_product_units", ()):
        return None
    # The explicit object or the subject of the resultative complement must
    # be the artifact introduced in the preceding clause.
    terms = [word for word in root.sent if word.i > root.i and not (word.is_punct or word.is_space)]
    if not terms:
        return None
    reference, *rest = terms
    if (reference.pos_ != "PRON" or reference.dep_ not in {"obj", "dobj", "nsubj"}
            or "3" not in reference.morph.get("Person") or "Sing" not in reference.morph.get("Number")
            or "Neut" not in reference.morph.get("Gender") or tuple(reference.children)):
        return None
    if any(word.i < root.i and word.idx >= ahead and not (word.is_punct or word.is_space)
           and not (word.head == root and word.dep_ in {"nsubj", "aux", "intj"}) for word in root.sent):
        return None
    groups = {}
    for field in allowed:
        for component in _argument_metadata(form.model_fields[field]):
            if isinstance(component, SequenceComponent):
                group = groups.setdefault(component.group, {})
                for adjective in component.adjectives:
                    if adjective in group:
                        return None
                    group[adjective] = field
    members = set(terms)
    if (not rest or len(rest) % 4 != 3
            or any(word.dep_ != "cc" or word.lemma_ != "and" for word in rest[3::4])
            or any(word.head != root and word.head not in members for word in terms)):
        return None
    triples = tuple(zip(rest[::4], rest[1::4], rest[2::4], strict=True))
    if not any(axis.head == root and axis.dep_ in {"ccomp", "oprd", "acomp"} for _, _, axis in triples):
        return None
    readings = []
    for group, unit, _ in form.literal_product_units:
        axes = groups.get(group, {})
        supplied = {}
        for count, noun, axis in triples:
            field = axes.get(axis.lemma_)
            if (field is None or field in supplied or noun.lemma_ != unit or axis.pos_ != "ADJ"
                    or noun.pos_ != "NOUN" or count.head != noun or count.dep_ != "nummod"
                    or noun.head != axis):
                break
            start = _back(written, count.idx - ahead)
            end = _back(written, count.idx + len(count.text) - ahead)
            observed = Held(count.text, "number", "measured property", "what was said", (start, end))
            valid, value = _could_be(observed, form.model_fields[field])
            if not valid or type(value) is not int:
                break
            supplied[field] = replace(observed, value=value)
        else:
            readings.append(supplied)
    return readings[0] if len(readings) == 1 else None


def trailing_named_sequence(
    form: type, root: Any, artifact: Any, offset: Callable[[Any], tuple[int, int]],
) -> tuple[dict[str, int], set[int]] | None:
    """Bind a delimited coordinate group whose modifiers belong to the artifact."""
    groups: dict[str, dict[str, str]] = {}
    for name, info in form.model_fields.items():
        for component in _argument_metadata(info):
            if isinstance(component, SequenceComponent):
                names = groups.setdefault(component.group, {})
                for adjective in component.adjectives:
                    if adjective in names:
                        raise ValueError("duplicate names for a sequence component")
                    names[adjective] = name
    axes = set().union(*groups.values())
    if not axes:
        return None
    units = {group: unit for group, unit, _ in getattr(form, "literal_product_units", ())}
    for delimiter in root.sent:
        if delimiter.text not in {",", ";", "—", "–"} or delimiter.i <= artifact.i:
            continue
        words = list(root.doc[delimiter.i + 1:root.sent.end])
        if words and words[-1].is_sent_end and words[-1].is_punct:
            words.pop()
        if len(words) < 2 or not words[0].like_num:
            continue
        # Determine whether this is an addressed property before trying
        # to bind its full value. An incomplete or ill-typed coordinate
        # cannot become part of an unquoted scene and leave defaults active.
        measured = len(words) >= 3 and (words[2].lemma_ in axes or words[1].lemma_ in units.values())
        stride = 4 if measured else 3
        if not measured and words[1].lemma_ not in axes and words[1].lemma_ not in units.values():
            continue
        terms = {word.i for word in words}
        components = list(zip(words[::stride], words[stride - 2::stride], strict=False))
        labels = {axis.lemma_ for _, axis in components}
        matches = [(group, names) for group, names in groups.items() if labels <= names.keys()
                   and len({names[label] for label in labels}) == len(labels) == len(set(names.values()))]
        if (len(words) != stride * len(components) - 1 or len(labels) != len(components) or len(matches) != 1
                or any(word.lemma_ != "and" or word.pos_ != "CCONJ" for word in words[stride - 1::stride])
                or any(word.head.i not in terms and word.head not in (root, artifact) for word in words)):
            return {}, terms
        (group, names), = matches
        if measured and any(unit.lemma_ != units.get(group) or unit.pos_ != "NOUN" or amount.pos_ != "NUM"
                            for (amount, _), unit in zip(components, words[1::stride], strict=True)):
            return {}, terms
        result = {}
        for amount, axis in components:
            if not amount.like_num or axis.pos_ not in {"ADJ", "ADV"}:
                return {}, terms
            field = names[axis.lemma_]
            valid, value = _could_be(Held(amount.text, "number", axis.lemma_, "what was said", offset(amount)),
                                     form.model_fields[field])
            if not valid or type(value) is not int:
                return {}, terms
            result[field] = value
        return result, terms
    return None


def product_governed_by_artifact(
    form: type, said: str, root: Any, offset: Callable[[Any], tuple[int, int]],
) -> tuple[Any, dict[str, int], set[int]] | None:
    """Recover a product where parsing put the numeral in the object slot."""
    starts = [word for word in root.children if word.dep_ in {"dobj", "obj"} and word.like_num]
    if len(starts) != 1:
        return None
    start, = starts
    candidates = []
    for relation in root.children:
        if relation.dep_ != "prep" or relation.i != start.i + 1:
            continue
        for noun in relation.children:
            if noun.dep_ != "pobj" or noun.pos_ not in {"NOUN", "PROPN"}:
                continue
            terms = tuple(root.doc[start.i:noun.i])
            if len(terms) < 3 or terms[-1].head != noun:
                continue
            begin, end = offset(start)[0], offset(terms[-1])[1]
            if _COMPONENT_PRODUCT.fullmatch(said[begin:end]) is None:
                continue
            covered = {word.i for word in terms}
            covered.update(word.i for word in start.children if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
            candidates.append((noun, declared_product(form, said[begin:end], begin), covered))
    return candidates[0] if len(candidates) == 1 else None


def _counted_units(noun: Any, unit: str, per_unit: str) -> tuple[Any, set[int]] | None:
    if noun.lemma_ != unit:
        return None
    counts = [word for word in noun.children if word.dep_ == "nummod" and word.like_num]
    divisors = [word for word in noun.children if word.dep_ == "prep" and word.lemma_ == "per"]
    if len(counts) != 1 or len(divisors) != 1:
        return None
    count, = counts
    divisor, = divisors
    units = [word for word in divisor.children if word.dep_ == "pobj" and word.lemma_ == per_unit]
    if len(units) != 1:
        return None
    terms = {noun.i, count.i, divisor.i, units[0].i}
    return (count, terms) if terms == {word.i for word in noun.subtree if not word.is_punct} else None


def declared_count_rates(
    form: type, document: Any, root: Any, source: Held,
    written: Sequence[tuple[str, str, int, int]], ahead: int,
) -> dict[str, tuple[Held, set[int]]]:
    """Bind an exact rate in the counted unit that the field declares."""
    observed: dict[str, tuple[Held, set[int]]] = {}
    assert source.at is not None
    start, end = source.at
    for name, (numerator, denominator) in getattr(form, "literal_count_rates", {}).items():
        info = form.model_fields[name]
        metadata = _argument_metadata(info)
        locators = {rule.preposition for rule in metadata if isinstance(rule, PrepositionalOperand)}
        labels = {rule.label for rule in metadata if isinstance(rule, ArgumentRole)}
        candidates = []
        for relation in document:
            anchor = _back(written, relation.head.idx - ahead)
            if relation.dep_ != "prep" or relation.lemma_ not in locators or (
                relation.head != root and not start <= anchor < end
            ):
                continue
            complements = [word for word in relation.children if word.dep_ == "pobj"]
            if len(complements) != 1:
                continue
            noun, = complements
            terms = {relation.i}
            if noun.lemma_ != numerator and _role_label(noun) in labels:
                named = noun
                genitives = [(edge, value) for edge in named.children if edge.dep_ == "prep" and edge.lemma_ == "of"
                             for value in edge.children if value.dep_ == "pobj"]
                if len(genitives) != 1:
                    continue
                (genitive, noun), = genitives
                terms.update((named.i, genitive.i))
                terms.update(word.i for word in named.children
                             if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
            reading = _counted_units(noun, numerator, denominator)
            if reading is None:
                continue
            count, counted_terms = reading
            terms.update(counted_terms)
            if terms != {word.i for word in relation.subtree if not word.is_punct}:
                continue
            at = _back(written, count.idx - ahead)
            held = Held(count.text, "number", "count per declared unit", "what was said", (at, at + len(count.text)))
            valid, value = _could_be(held, info)
            if valid and type(value) in {int, float}:
                candidates.append((replace(held, value=value), terms))
        if len(candidates) == 1:
            observed[name] = candidates[0]
    return observed


def property_clause_spans(
    said: str,
    document: Any,
    ahead: int,
    written: Sequence[tuple[str, str, int, int]],
    *,
    reparse_setting: bool = False,
) -> tuple[tuple[int, int], ...]:
    """Locate an initial request followed by separately addressed clauses."""
    sentences = tuple(document.sents)
    if not sentences:
        return ()
    root = sentences[0].root
    if len(sentences) > 1:
        boundaries = [0, *(_back(written, sentence.start_char - ahead) for sentence in sentences[1:]), len(said)]
        return tuple(zip(boundaries[:-1], boundaries[1:], strict=True))
    conjunctions = [token for token in root.children if token.dep_ == "cc" and token.lemma_ == "and"]
    requested = requested_predicates(document)
    joined = [token for token in root.children if token.dep_ == "conj" and (token.i in requested or reparse_setting)]
    if len(conjunctions) != 1 or len(joined) != 1 or conjunctions[0].i + 1 != joined[0].i:
        return ()
    start = _back(written, conjunctions[0].idx - ahead)
    end = _back(written, joined[0].idx - ahead)
    return ((0, len(said[:start].rstrip(" ,"))), (end, len(said)))


def read_property_reply(
    form: type, said: str, *, allowed_fields: Collection[str],
) -> dict[str, Held]:
    """Read a reply whose clauses name settings on the same pending operation."""
    if not 0 < len(said) <= 4096:
        return {}
    if one := read_property_clause(form, said, allowed_fields=allowed_fields, same_artifact=True):
        return one

    written = _written_in(said)
    plain, _ = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None:
        return {}
    spans = property_clause_spans(said, document, ahead, written)
    if len(spans) < 2:
        return {}
    supplied: dict[str, Held] = {}
    for first, last in spans:
        clause = read_property_clause(
            form, said[first:last], allowed_fields=allowed_fields, same_artifact=True,
        )
        if not clause or supplied.keys() & clause.keys():
            return {}
        supplied.update({
            name: replace(source, at=(first + source.at[0], first + source.at[1]))
            if source.at is not None else source
            for name, source in clause.items()
        })
    return supplied


def attached_property_spans(
    document: Any, ahead: int, written: Sequence[tuple[str, str, int, int]], end: int,
) -> tuple[tuple[int, int], ...]:
    """Separate a governing act from one attached nominal property group."""
    sentences = tuple(document.sents)
    if len(sentences) != 1:
        return ()
    sentence, = sentences
    root = sentence.root
    candidates = []
    for locator in sentence:
        if locator.dep_ != "prep" or locator.lemma_ != "with" or locator.i <= root.i:
            continue
        # The adjunct may attach to the act or its operand. Each resulting
        # phrase must independently prove a declared property before use.
        if root not in locator.ancestors:
            continue
        words = tuple(word for word in sentence if word.i > locator.i and not word.is_punct)
        if not words:
            continue
        boundaries = []
        begin = words[0].idx
        for word in words:
            if word.dep_ == "cc" and word.lemma_ == "and":
                boundaries.append((begin, word.idx))
                begin = word.idx + len(word.text)
        boundaries.append((begin, sentence.end_char))
        candidates.append(((0, _back(written, locator.idx - ahead)),
                           *((_back(written, start - ahead), min(end, _back(written, stop - ahead)))
                             for start, stop in boundaries)))
    return candidates[0] if len(candidates) == 1 else ()


def read_attached_property(form: type, clause: str) -> dict[str, Held] | None:
    """Read a declared nominal role with an explicitly bounded value."""
    written = _written_in(clause)
    if len(written) == 1 and written[0][2] == 0 and written[0][3] < len(clause.rstrip(" .!?")):
        # An explicit role after the literal uses the same as-complement
        # contract as an independently stated property.
        prefix = "Use "
        readings = read_property_clause(form, prefix + clause)
        if readings:
            return {name: replace(held, at=(held.at[0] - len(prefix), held.at[1] - len(prefix)))
                    for name, held in readings.items() if held.at is not None}
        return None
    if len(written) != 1:
        return None
    sort, value, start, end = written[0]
    if clause[end:].strip(" .!?"):
        return None
    from core.language.english_grammar import parse

    locator = parse("with " + clause[:start].strip())
    if locator is None:
        return None
    nouns = [word for word in locator[0].children if word.dep_ == "pobj" and word.pos_ in {"NOUN", "PROPN"}]
    if len(nouns) != 1 or any(
        word.dep_ not in {"det", "amod", "compound"} for word in locator[1:] if word != nouns[0]
    ):
        return None
    noun, = nouns
    if len(tuple(noun.subtree)) != len(locator) - 1:
        return None
    role_words = _role_words(noun)
    roles = {_role_label(noun), " ".join(word.text.casefold() for word in role_words)}
    candidates = [
        (name, info) for name, info in form.model_fields.items()
        if any(isinstance(rule, ArgumentRole) and roles.intersection({rule.label, rule.designation})
               for rule in _argument_metadata(info))
    ]
    if len(candidates) != 1:
        return None
    name, info = candidates[0]
    observed = Held(value, sort, "attached property", "what was said", (start, end))
    valid, typed = _could_be(observed, info, _semantic_type(info))
    return {name: replace(observed, value=typed)} if valid else None


def literal_instrument(
    form: type, said: str, root: Any, ahead: int,
    written: Sequence[tuple[str, str, int, int]],
) -> tuple[str, dict[str, Any]] | None:
    """Bind the chosen option of a requested act with an explicit purpose clause."""
    if root.lemma_ != "use":
        return None
    actions = [word for word in root.children if word.dep_ == "xcomp" and word.pos_ == "VERB"]
    if len(actions) != 1:
        return None
    action, = actions
    markers = [word for word in action.children if word.tag_ == "TO" and word.i + 1 == action.i]
    if len(markers) != 1 or any(word.i >= action.i and word != action and action not in word.ancestors
                               and not (word.is_space or word.is_punct) for word in root.sent):
        return None
    anchored = {name for name, info in form.model_fields.items() for spec in _argument_metadata(info)
                if isinstance(spec, LiteralAction) and spec.predicate == action.lemma_}
    options = {name for name, info in form.model_fields.items() for spec in _argument_metadata(info)
               if isinstance(spec, PrepositionalOperand) and spec.anchor in anchored}
    if not options:
        return None
    boundary = _back(written, markers[0].idx - ahead)
    start = _back(written, action.idx - ahead)
    observed = read_property_clause(form, said[:boundary].rstrip(), allowed_fields=options)
    if not observed:
        return None
    # The purpose clause becomes a standalone sentence. Preserve the
    # spelling of every operand when normalizing its first letter.
    clause = said[start:start + 1].upper() + said[start + 1:]
    return clause, {name: held.value for name, held in observed.items()}


def fronted_literal_instrument(
    form: type, said: str, root: Any, ahead: int,
    written: Sequence[tuple[str, str, int, int]],
) -> tuple[str, dict[str, Any]] | None:
    """Bind an instrument under a fronted adjunct of one literal action."""
    instruments = [word for word in root.children if word.dep_ == "advcl" and word.tag_ == "VBG"
                   and word.lemma_ == "use" and word.left_edge.i == root.sent.start]
    if root.pos_ != "VERB" or len(instruments) != 1:
        return None
    instrument, = instruments
    boundary = instrument.right_edge.i + 1
    if boundary + 1 != root.i or root.doc[boundary].text != ",":
        return None
    # Quoted content sometimes becomes the apparent subject of the clause
    # in the opaque-operand parse. The literal action reader must recover
    # its actual role from the main clause.
    starts = {begin for _, _, begin, _ in written}
    if any(_back(written, word.idx - ahead) not in starts for word in root.children
           if word.dep_ in {"nsubj", "nsubjpass"}):
        return None
    if any(word.dep_ in {"nsubj", "nsubjpass", "mark", "neg", "aux"} for word in instrument.children):
        return None
    anchored = {name for name, info in form.model_fields.items() for spec in _argument_metadata(info)
                if isinstance(spec, LiteralAction) and spec.predicate == root.lemma_}
    options = {name for name, info in form.model_fields.items() for spec in _argument_metadata(info)
               if isinstance(spec, PrepositionalOperand) and spec.anchor in anchored}
    if not options:
        return None
    start = _back(written, root.idx - ahead)
    operand = _back(written, instrument.idx + len(instrument.text) - ahead)
    end = _back(written, root.doc[boundary].idx - ahead)
    observed = read_property_clause(form, "Use" + said[operand:end], allowed_fields=options)
    if not observed:
        return None
    clause = said[start:start + 1].upper() + said[start + 1:]
    return clause, {name: held.value for name, held in observed.items()}


def attached_instruments(
    form: type, said: str, root: Any, artifact: Any, content: str,
    offset: Callable[[Any], tuple[int, int]], *, after: int,
) -> tuple[dict[str, Any], set[int], list[tuple[int, int]]] | None:
    """Resolve addressed adjuncts whose literal setting is distinct from the subject."""
    addresses: dict[tuple[str, str], set[str]] = {}
    inventory = getattr(form, "literal_option_inventory", {})
    option_relations: dict[str, set[str]] = {}
    for name, info in form.model_fields.items():
        metadata = _argument_metadata(info)
        for label in (rule.label for rule in metadata if isinstance(rule, ArgumentRole) and rule.adjunct):
            for rule in metadata:
                if isinstance(rule, PrepositionalOperand) and rule.anchor in (None, content):
                    addresses.setdefault((rule.preposition, label), set()).add(name)
        if name in inventory:
            for rule in metadata:
                if isinstance(rule, PrepositionalOperand) and rule.anchor in (None, content):
                    option_relations.setdefault(rule.preposition, set()).add(name)
    allowed_heads = {root.i, *(word.i for word in artifact.subtree)}
    supplied: dict[str, Any] = {}
    covered: set[int] = set()
    spans: list[tuple[int, int]] = []
    if not addresses and not option_relations:
        return supplied, covered, spans
    for marker in root.sent:
        if marker.i <= after or marker.head.i not in allowed_heads or marker.i in covered:
            continue
        if marker.dep_ == "prep":
            relation = marker.lemma_
            targets = [word for word in marker.children if word.dep_ == "pobj"]
        elif marker.dep_ in {"advcl", "acl"} and marker.tag_ == "VBG" and marker.lemma_ == "use":
            # A participial instrument and an adpositional instrument express the same relation.
            relation = "with"
            targets = [word for word in marker.children if word.dep_ in {"dobj", "obj"}]
        else:
            continue
        possible = [(word, addresses.get((relation, _role_label(word)), set())
                     | addresses.get((relation, word.lemma_.casefold()), set())) for word in targets]
        addressed = [(word, fields) for word, fields in possible if fields]
        if not addressed:
            if len(targets) != 1 or relation not in option_relations:
                continue
            target, = targets
            terms = tuple(word for word in target.subtree if not word.is_punct)
            if (not terms or terms[0].i != marker.i + 1
                    or terms != tuple(root.doc[terms[0].i:terms[-1].i + 1])
                    or any(word.pos_ not in {"NOUN", "PROPN", "ADJ"} for word in terms)
                    or {word.i for word in marker.subtree if not word.is_punct} != {marker.i, *(word.i for word in terms)}):
                continue
            begin, end = offset(terms[0])[0], offset(terms[-1])[1]
            value = "_".join(said[begin:end].casefold().split())
            matches = [name for name in option_relations[relation] if value in inventory[name]]
            if not matches:
                continue
            if len(matches) != 1 or matches[0] in supplied:
                return None
            name, = matches
            observed = Held(value, "words", "registered option", "what was said", (begin, end))
            valid, typed = _could_be(observed, form.model_fields[name], _semantic_type(form.model_fields[name]))
            if not valid:
                return None
            supplied[name] = typed
            covered.update((marker.i, *(word.i for word in terms)))
            spans.append((offset(marker)[0], end))
            continue
        if len(addressed) != 1 or len(targets) != 1:
            return None
        (noun, fields), = addressed
        operand = tuple(word for word in noun.subtree if not word.is_punct)
        if (not operand or operand[0].i != marker.i + 1
                or tuple(root.doc[operand[0].i:operand[-1].i + 1]) != operand
                or any(word != marker and word not in operand and not word.is_punct for word in marker.subtree)):
            return None
        begin, end = offset(operand[0])[0], offset(operand[-1])[1]
        reading = read_property_clause(form, "Use " + said[begin:end], allowed_fields=fields)
        if not reading or reading.keys() & supplied.keys():
            return None
        supplied.update({name: held.value for name, held in reading.items()})
        covered.update((marker.i, *(word.i for word in operand)))
        spans.append((offset(marker)[0], end))
    return supplied, covered, spans


def prenominal_options(
    form: type, said: str, artifact: Any, offset: Callable[[Any], tuple[int, int]],
) -> tuple[dict[str, Any], set[int], list[tuple[int, int]]] | None:
    """Bind a catalog setting that names its role before the artifact's head."""
    inventory = getattr(form, "literal_option_inventory", {})
    roles: dict[str, set[str]] = {}
    for name in inventory:
        for role in _argument_metadata(form.model_fields[name]):
            if isinstance(role, ArgumentRole):
                for label in {role.label, role.designation} - {None}:
                    roles.setdefault(label, set()).add(name)
    supplied: dict[str, Any] = {}
    covered: set[int] = set()
    spans: list[tuple[int, int]] = []
    for noun in artifact.lefts:
        if noun.dep_ not in {"compound", "amod"} or noun.lemma_ not in roles:
            continue
        # The inventory owns the value's spelling and span. A parser can
        # attach part of a compound value to the artifact instead of its
        # role noun. Both are inside the same nominal modifier.
        names = roles[noun.lemma_]
        widths = {1, *(len(value.split("_")) for name in names for value in inventory[name])}
        matches = []
        for width in widths:
            if noun.i - width < artifact.sent.start:
                continue
            terms = tuple(artifact.doc[noun.i - width:noun.i])
            first, last = offset(terms[0])[0], offset(terms[-1])[1]
            value = "_".join(said[first:last].casefold().split())
            fields = [name for name in names if value in inventory[name]]
            if not fields:
                continue
            phrase = {noun, artifact, *terms}
            if any(word.dep_ not in {"compound", "amod", "nummod"} or word.head not in phrase
                   for word in terms) or any(word not in phrase for word in noun.subtree):
                continue
            matches.extend((name, value, terms, first, last) for name in fields)
        if not matches:
            continue
        if len(matches) != 1:
            return None
        (name, spelled, terms, first, last), = matches
        if name in supplied or any(word.i in covered for word in terms):
            return None
        info = form.model_fields[name]
        held = Held(spelled, "words", "registered option", "what was said", (first, last))
        valid, value = _could_be(held, info, _semantic_type(info))
        if not valid:
            return None
        supplied[name] = value
        covered.update((noun.i, *(word.i for word in terms)))
        spans.append((first, offset(noun)[1]))
    return supplied, covered, spans


def compose_artifact_request(
    form: type,
    said: str,
    document: Any,
    ahead: int,
    written: Sequence[tuple[str, str, int, int]],
    read_anchor: Callable[[str, Callable[[PendingArguments], None]], tuple[dict[str, Any] | None, str, str]],
    on_pending: Callable[[PendingArguments], None] | None,
    *,
    read_with_settings: Callable[[str, dict[str, Any]], tuple[dict[str, Any] | None, str, str]],
) -> tuple[dict[str, Any] | None, str, str] | None:
    """Join property clauses to the unique artifact already introduced."""
    spans = attached_property_spans(document, ahead, written, len(said))
    settings = [read_attached_property(form, said[start:end].strip()) for start, end in spans[1:]]
    uses_attached_properties = bool(spans) and all(settings)
    if not uses_attached_properties:
        spans = property_clause_spans(said, document, ahead, written)
        settings = [read_property_clause(form, said[start:end].strip(), same_artifact=True) for start, end in spans[1:]]
    if not spans or any(setting is None for setting in settings):
        return None

    start, end = spans[0]
    anchor = said[start:end].strip()
    pending: list[PendingArguments] = []
    fixed, operation, _ = read_anchor(anchor, pending.append)
    if fixed is None and not pending and uses_attached_properties:
        from core.cognition.located_arguments import read_located_action

        located, located_operation, _ = read_located_action(form, anchor)
        fields = {name for values in settings if values is not None for name in values}
        # A named property may accompany a located act when the schema
        # anchors that property to the operand the act supplied.
        if located is not None and all(
            any(isinstance(rule, PrepositionalOperand) and rule.anchor in located
                for rule in _argument_metadata(form.model_fields[name]))
            for name in fields
        ):
            fixed, operation = located, located_operation
    if fixed is None and not uses_attached_properties and getattr(form, "literal_composition_requires_located_pending", False):
        from core.cognition.located_arguments import read_located_action

        _, operation, located = read_located_action(form, anchor)
        pending = [located] if located is not None else []
    if fixed is None and not pending:
        supplied = {}
        for values in settings:
            if values is None or supplied.keys() & values.keys():
                return None
            supplied.update({name: observation.value for name, observation in values.items()})
        # Some predicates only identify the capability once a delivery
        # option is established. Read the anchor with those proved options.
        qualified = read_with_settings(anchor, supplied)
        return qualified if qualified[0] is not None else None
    if not operation or (fixed is None and len(pending) != 1):
        return None
    selectors = {
        action.fixed_input for info in form.model_fields.values() for action in _argument_metadata(info)
        if isinstance(action, LiteralAction) and " ".join(filter(None, (action.predicate, action.particle))) == operation
    }
    if len(selectors) != 1:
        return None
    selector, = selectors
    supplied = dict(fixed if fixed is not None else pending[0].observed)
    for values in settings:
        if values is None or values.keys() & supplied.keys():
            return None
        supplied.update({name: observation.value for name, observation in values.items()})
    if selector is not None and selector[0] in supplied and supplied[selector[0]] != selector[1]:
        return None
    missing = pending[0].missing - supplied.keys() if pending else frozenset()
    if not missing:
        if selector is not None:
            supplied[selector[0]] = selector[1]
        return supplied, operation, ""
    question = pending[0].question if missing == pending[0].missing else (
        "The request still needs " + ", ".join(name.replace("_", " ") for name in sorted(missing)) + "."
    )
    if on_pending is not None:
        on_pending(PendingArguments(operation, supplied, missing, question))
    return None, operation, question


def _coordinated_properties(
    form: type, said: str, root: Any, ahead: int, written: Sequence[tuple[str, str, int, int]],
    permitted: Collection[str], *, same_artifact: bool,
) -> dict[str, Held] | None:
    """Resolve conjuncts sharing the same property-setting predicate."""
    sentence = root.sent
    conjunctions = [word for word in sentence if word.dep_ == "cc" and word.lemma_ == "and"]
    if not conjunctions:
        return None
    # Only consider punctuation that separates members of a coordinated list.
    # The setting reader must account for all the words in every member.
    separators = [
        word for word in sentence
        if word.i > root.i and (word in conjunctions or (word.text == "," and word.i < conjunctions[-1].i))
    ]
    boundaries = []
    for word in separators:
        begin = _back(written, word.idx - ahead)
        end = _back(written, word.idx + len(word.text) - ahead)
        if boundaries and not said[boundaries[-1][1]:begin].strip():
            boundaries[-1] = boundaries[-1][0], end, word.i + 1
        else:
            boundaries.append((begin, end, word.i + 1))
    if not boundaries or len(boundaries) + 1 > len(permitted):
        return None

    starts = [0, *(end for _, end, _ in boundaries)]
    ends = [*(begin for begin, _, _ in boundaries), len(said)]
    heads = [root, *(root.doc[index] for _, _, index in boundaries if index < sentence.end)]
    if len(heads) != len(starts):
        return None
    result = {}
    for start, end, head in zip(starts, ends, heads, strict=True):
        fragment = said[start:end]
        offset = start + len(fragment) - len(fragment.lstrip())
        fragment = fragment.strip()
        if not fragment:
            return None
        prefix = "" if head == root or (head.lemma_ == root.lemma_ and head.pos_ == root.pos_) else root.text + " "
        readings = read_property_clause(form, prefix + fragment, allowed_fields=permitted, same_artifact=same_artifact)
        if not readings or result.keys() & readings.keys():
            return None
        for name, observation in readings.items():
            if observation.at is None or observation.at[0] < len(prefix):
                return None
            left, right = observation.at
            result[name] = replace(observation, at=(offset + left - len(prefix), offset + right - len(prefix)))
    return result


def _property_addresses(form: type, allowed: Collection[str]) -> dict[str, set[str]]:
    addresses: dict[str, set[str]] = {}
    for field in allowed:
        for role in _argument_metadata(form.model_fields[field]):
            if isinstance(role, ArgumentRole):
                for label in {role.label, role.designation} - {None}:
                    addresses.setdefault(label, set()).add(field)
    return addresses


def _quoted_property_record(
    form: type, said: str, written: Sequence[tuple[str, str, int, int]], allowed: Collection[str],
) -> dict[str, Held] | None:
    """Read a delimited record of individually named literal settings."""
    if not written or any(sort != "quoted words" for sort, *_ in written):
        return None
    addresses = _property_addresses(form, allowed)
    supplied = {}
    previous = 0
    for sort, value, start, end in written:
        label = said[previous:start].strip()
        if previous:
            if not label.startswith((",", ";")):
                return None
            label = label[1:].lstrip()
        label = " ".join(label.removesuffix(":").casefold().split())
        targets = addresses.get(label, set())
        if len(targets) != 1 or targets & supplied.keys():
            return None
        field, = targets
        info = form.model_fields[field]
        held = Held(value, sort, "named property", "what was said", (start, end))
        valid, typed = _could_be(held, info, _semantic_type(info))
        if not valid:
            return None
        supplied[field] = replace(held, value=typed)
        previous = end
    return supplied if said[previous:].strip() in ("", ".") else None


def read_artifact_property_assignment(
    form: type, root: Any, fields: Collection[str], kind: str, ahead: int,
    written: Sequence[tuple[str, str, int, int]], positions: dict[int, int],
) -> dict[str, Any] | None:
    """Resolve one artifact's assigned contents by each destination role."""
    if not written or any(sort != "quoted words" for sort, *_ in written):
        return None
    covered = {root.i, *(word.i for word in root.children if word.dep_ in {"nsubj", "aux", "intj"})}
    addresses = _property_addresses(form, form.model_fields.keys())
    operands = {index: word for word in root.sent if (index := positions.get(word.idx - ahead)) is not None}
    if operands.keys() != set(range(len(written))):
        return None
    supplied = {}
    for index, (sort, value, start, end) in enumerate(written):
        operand = operands[index]
        if index == 0 and (operand.dep_ not in {"obj", "dobj"} or operand.head != root):
            return None
        if index:
            conjunctions = [word for word in root.doc[operands[index - 1].i + 1:operand.i]
                            if word.dep_ == "cc" and word.lemma_ == "and" and word.head.i in covered]
            if operand.dep_ != "conj" or operand.head.i not in covered or len(conjunctions) != 1:
                return None
            covered.add(conjunctions[0].i)
        owners = (root, operand) if index == 0 else (operand,)
        roles = [(edge, role) for owner in owners for edge in owner.children
                 if edge.dep_ == "prep" and operand.i < edge.i
                 and edge.lemma_ in {"as", "in", "into"}
                 for role in edge.children if role.dep_ == "pobj"]
        if len(roles) != 1:
            return None
        edge, role = roles[0]
        targets = addresses.get(_role_label(role), set())
        if len(targets) != 1 or targets & supplied.keys():
            return None
        field, = targets
        if index == 0:
            custody = [(scope, item) for scope in role.children if scope.dep_ == "prep" and scope.lemma_ == "of"
                       for item in scope.children if item.dep_ == "pobj" and item.lemma_ == kind]
            if len(custody) != 1:
                return None
            scope, item = custody[0]
            articles = [word for word in item.children if word.dep_ == "det" and "Ind" in word.morph.get("Definite")]
            if len(articles) != 1:
                return None
            covered.update((scope.i, item.i, articles[0].i))
            medium = getattr(form, "literal_artifact_medium", None)
            covered.update(word.i for word in item.children if word.dep_ in {"amod", "compound"}
                           and word.lemma_ == medium and not tuple(word.children))
        else:
            references = [
                word for word in role.children if not tuple(word.children) and (
                    word.dep_ == "poss" and word.pos_ == "PRON" and "3" in word.morph.get("Person")
                    and "Sing" in word.morph.get("Number") and "Neut" in word.morph.get("Gender")
                    or word.dep_ == "det" and "Art" in word.morph.get("PronType") and "Def" in word.morph.get("Definite")
                )
            ]
            if len(references) != 1:
                return None
            covered.add(references[0].i)
        info = form.model_fields[field]
        valid, typed = _could_be(Held(value, sort, "artifact property", "what was said", (start, end)),
                                 info, _semantic_type(info))
        if not valid:
            return None
        supplied[field] = typed
        covered.update((operand.i, edge.i, *(word.i for word in _role_words(role))))
        covered.update(word.i for noun in (operand, role) for word in noun.children
                       if word.dep_ == "det" and "Art" in word.morph.get("PronType"))
    if not set(fields) <= supplied.keys() or any(
        word.i not in covered and not (word.is_punct or word.is_space) for word in root.sent if word.idx >= ahead
    ):
        return None
    return supplied


def read_property_clause(
    form: type, said: str, *, allowed_fields: Collection[str] | None = None, same_artifact: bool = False,
) -> dict[str, Held] | None:
    """Read an independently addressed setting and preserve its literal source."""
    written = _written_in(said)
    fields = form.model_fields
    permitted = fields.keys() if allowed_fields is None else frozenset(allowed_fields)
    if same_artifact and (record := _quoted_property_record(form, said, written, permitted)):
        return record
    plain, positions = _in_plain_words(said, written)
    document, ahead = _read_as_asked(plain)
    if document is None or len(tuple(document.sents)) != 1:
        return None
    root = next(document.sents).root
    if any(token.dep_ == "neg" for token in root.children):
        return None
    roles: dict[str, list[str]] = {}
    for name, info in fields.items():
        for role in _argument_metadata(info):
            if isinstance(role, ArgumentRole):
                for label in {role.label, role.designation} - {None}:
                    roles.setdefault(label, []).append(name)

    supplied: dict[str, Held] = {}
    covered = {root.i}
    covered.update(word.i for word in root.children if word.dep_ in {"aux", "intj"})
    count_rates = getattr(form, "literal_count_rates", {})

    def source_span(words: Sequence[Any]) -> tuple[int, int]:
        return (_back(written, words[0].idx - ahead),
                _back(written, words[-1].idx + len(words[-1].text) - ahead))

    def add_value(name: str, words: Sequence[Any], *, exclusion: bool = False) -> bool:
        if name not in permitted or name in supplied or not words:
            return False
        ordered = sorted(words, key=lambda word: word.i)
        if len(ordered) != ordered[-1].i - ordered[0].i + 1:
            return False
        measure = None
        if len(ordered) == 1 and ordered[0].idx - ahead in positions:
            sort, value, start, end = written[positions[ordered[0].idx - ahead]]
        elif (ordered[0].pos_ == "NUM" and any(isinstance(rule, QuantityInput) for rule in fields[name].metadata)):
            first, last = ordered[0], ordered[-1]
            index = positions.get(first.idx - ahead)
            if index is None:
                from core.conversation.request_coverage import _count_value

                count = _count_value(first.text)
                if count is None:
                    return False
                sort, value, start = "number", str(count), _back(written, first.idx - ahead)
            else:
                sort, value, start, _ = written[index]
                if sort != "number":
                    return False
            measure, end_at = _written_measure(value, first)
            if measure is None or end_at != last.idx + len(last.text):
                return False
            end = _back(written, end_at - ahead)
        else:
            if any(word.pos_ not in {"ADJ", "NOUN", "NUM", "PROPN"}
                   and not (exclusion and (word.dep_ == "det" or word.dep_ == "cc" and word.lemma_ == "and"))
                   for word in ordered):
                return False
            start, end = source_span(ordered)
            value = said[start:end]
            sort = "number" if len(ordered) == 1 and ordered[0].like_num else "words"
        held = Held(value, sort, "addressed property", "what was said", (start, end), measure=measure)
        valid, typed = _could_be(held, fields[name], _semantic_type(fields[name]))
        if valid:
            supplied[name] = replace(held, value=typed)
            covered.update(word.i for word in ordered)
        return valid

    def fields_for(nominal: Any) -> tuple[str, ...]:
        return tuple(dict.fromkeys(roles.get(_role_label(nominal), ())))

    def cover_article(nominal: Any) -> None:
        covered.update(word.i for word in nominal.children if word.dep_ == "det"
                       and "Art" in word.morph.get("PronType"))
        if same_artifact:
            covered.update(word.i for word in nominal.children if refers_to_artifact(word))

    def refers_to_artifact(word: Any) -> bool:
        return (word.dep_ == "poss" and "3" in word.morph.get("Person")
                and "Neut" in word.morph.get("Gender") and "Sing" in word.morph.get("Number")
                and not tuple(word.children))

    def has_quantity(name: str) -> bool:
        return any(isinstance(rule, QuantityInput) for rule in fields[name].metadata)

    def value_terms(name: str, nominal: Any, *, outside: Collection[int] = ()) -> list[Any]:
        if not has_quantity(name):
            return [nominal]
        return [word for word in nominal.subtree if word.i not in outside
                and not (word.head == nominal and word.dep_ == "det" and "Art" in word.morph.get("PronType"))]

    def add_nominal(nominal: Any) -> bool:
        names = fields_for(nominal)
        if len(names) != 1:
            # A premodifier can be the value of a declared nominal, such as
            # a named voice, its literal multiplicity or its visual style.
            names = tuple(dict.fromkeys(roles.get(nominal.lemma_, ())))
        if len(names) != 1:
            return False
        field, = names
        options = [word for word in nominal.children if word.dep_ in {"compound", "amod", "nummod", "appos"}]
        carriers = [word for word in nominal.children if word.dep_ == "prep" and word.lemma_ == "of"]
        if len(carriers) == 1 and not options:
            carrier, = carriers
            options = [word for word in carrier.children if word.dep_ in {"pobj", "pcomp"}]
            if len(options) != 1:
                return False
            covered.add(carrier.i)
        if not options and not carriers and nominal.head == root and root.lemma_ == "use":
            # Some bare quantities attach to the governing verb. A quantity
            # immediately after its role noun is still a typed nominal setting.
            options = [word for word in root.children if word.dep_ == "npadvmod" and word.like_num
                       and word.i == nominal.right_edge.i + 1]
        words = [part for word in options for part in word.subtree
                 if not (part.dep_ == "det" and "Art" in part.morph.get("PronType"))]
        if has_quantity(field) and len(options) == 1 and options[0].dep_ == "appos":
            # An of-complement can attach as an appositive with its marker
            # on the number. Include the relation without changing the unit.
            units = options[0]
            markers = [word for word in words if word.dep_ == "quantmod" and word.lemma_ == "of"
                       and word.head.dep_ == "nummod" and word.head.head == units
                       and word.i + 1 == word.head.i and nominal.i + 1 == word.i]
            if len(markers) == 1:
                marker, = markers
                covered.add(marker.i)
                words.remove(marker)
        if not add_value(field, words):
            return False
        covered.add(nominal.i)
        cover_article(nominal)
        for word in options:
            cover_article(word)
        return True

    def add_product(nominal: Any) -> bool:
        groups = {member.group for info in fields.values() for member in _argument_metadata(info)
                  if isinstance(member, SequenceComponent) and member.written_as == "product"
                  and member.group in {nominal.text.casefold(), nominal.lemma_.casefold()}}
        if len(groups) != 1:
            return False
        group, = groups
        after = nominal.i + 1
        relation = document[after] if after < len(document) and document[after].lemma_ == "of" else None
        items = tuple(word for word in document[after + int(relation is not None):root.sent.end]
                      if not word.is_punct)
        if not items:
            return False
        begin, end = source_span(items)
        product = declared_product(form, said[begin:end], begin, group=group)
        if not product or not product.keys() <= permitted or product.keys() & supplied.keys():
            return False
        supplied.update({name: Held(value, "number", "product property", "what was said", (begin, end))
                         for name, value in product.items()})
        covered.update((nominal.i, *(word.i for word in items)))
        if relation is not None:
            covered.add(relation.i)
        cover_article(nominal)
        return True

    deadlines = [(name, rule) for name in permitted for rule in _argument_metadata(fields[name])
                 if isinstance(rule, OperationDeadline) and rule.predicate == root.lemma_]
    if deadlines:
        particles = tuple(word for word in root.children if word.dep_ == "prt")
        observed_particle = " ".join(word.lemma_ for word in particles)
        named = [name for name, rule in deadlines if rule.particle == observed_particle]
        limits = [(edge, unit) for edge in root.children if edge.dep_ == "prep" and edge.lemma_ == "after"
                  for unit in edge.children if unit.dep_ == "pobj"]
        if len(named) != 1 or len(limits) != 1 or requested_predicates(document) != {root.i}:
            return None
        (edge, unit), = limits
        if not has_quantity(named[0]) or not add_value(named[0], tuple(unit.subtree)):
            return None
        covered.update((edge.i, *(particle.i for particle in particles)))
    elif root.lemma_ == "be":
        conjunctions = [word for word in root.children if word.dep_ == "cc" and word.lemma_ == "and"]
        joined = [word for word in root.children if word.dep_ == "conj" and word.lemma_ == "be"]
        if len(conjunctions) == len(joined) == 1 and conjunctions[0].i < joined[0].left_edge.i:
            conjunction, = conjunctions
            before = _back(written, conjunction.idx - ahead)
            after = _back(written, conjunction.idx + len(conjunction.text) - ahead)
            first = read_property_clause(form, said[:before].strip(), allowed_fields=permitted, same_artifact=same_artifact)
            second = read_property_clause(form, said[after:].strip(), allowed_fields=permitted, same_artifact=same_artifact)
            if first and second and not first.keys() & second.keys():
                return first | second
            return None
        subjects = [word for word in root.children if word.dep_ == "nsubj"]
        complements = [word for word in root.children if word.dep_ in {"attr", "acomp", "oprd"}]
        modal = tuple(word.lemma_ for word in root.children if word.tag_ == "MD")
        if len(subjects) != 1 or len(complements) != 1:
            return None
        subject, = subjects
        complement, = complements
        possessors = [word for word in subject.children if refers_to_artifact(word)]
        definite = any(word.dep_ == "det" and "Def" in word.morph.get("Definite") for word in subject.children)
        if modal != ("should",) and (modal or "Pres" not in root.morph.get("Tense")
                                     or not (len(possessors) == 1 or same_artifact and definite)):
            return None
        covered.update(word.i for word in possessors)
        names = fields_for(subject)
        if len(names) != 1:
            return None
        (name,) = names
        rate = _counted_units(complement, *count_rates[name]) if name in count_rates else None
        if rate is not None:
            count, terms = rate
            if not add_value(name, (count,)):
                return None
            covered.update(terms)
        elif not add_value(name, value_terms(name, complement)):
            return None
        covered.update(word.i for word in _role_words(subject))
        cover_article(subject)
        cover_article(complement)
    elif same_artifact and root.lemma_ == "make" and (
        result := _measured_result_properties(form, root, ahead, written, permitted)
    ):
        return result
    elif root.lemma_ == getattr(form, "literal_measure_predicate", None):
        subjects = [word for word in root.children if word.dep_ == "nsubj" and word.lemma_ == "it"
                    and word.pos_ == "PRON" and not tuple(word.children)]
        modal = [word for word in root.children if word.dep_ == "aux" and word.lemma_ == "should"]
        if len(subjects) != 1 or len(modal) != 1:
            return None
        units = [(group, word) for group, unit, _ in getattr(form, "literal_product_units", ())
                 for word in root.subtree if word.i > root.i and word.pos_ == "NOUN" and word.lemma_ == unit]
        if len(units) != 1:
            return None
        (group, unit), = units
        notation = tuple(document[root.i + 1:unit.i])
        if not notation:
            return None
        begin, end = source_span(notation)
        product = declared_product(form, said[begin:end], begin, group=group)
        if not product or not product.keys() <= permitted:
            return None
        supplied.update({name: Held(value, "number", "measured property", "what was said", (begin, end))
                         for name, value in product.items()})
        covered.update((subjects[0].i, unit.i, *(word.i for word in notation)))
    elif (root.lemma_ == "use" and root.i in requested_predicates(document)
          and (coordinated := _coordinated_properties(form, said, root, ahead, written, permitted, same_artifact=same_artifact))):
        return coordinated
    elif requested_predicates(document) != {root.i}:
        return None
    elif root.lemma_ == "use":
        assignments = [word for word in root.children if word.dep_ in {"dobj", "obj"}]
        if len(assignments) == 2 and same_artifact:
            role, value = assignments
            names = fields_for(role)
            index = positions.get(value.idx - ahead)
            if len(names) != 1 or index is None or written[index][0] != "quoted words":
                return None
            if not add_value(names[0], (value,)):
                return None
            covered.update(word.i for word in _role_words(role))
            cover_article(role)
            cover_article(value)
            return supplied if all(word.i in covered or word.is_punct or word.is_space
                                   for word in document if word.idx >= ahead) else None
        if len(assignments) != 1:
            return None
        value, = assignments
        literal = positions.get(value.idx - ahead)
        quoted_value = literal is not None and written[literal][0] == "quoted words"
        relations = [word for word in (*root.children, *value.children)
                     if word.dep_ == "prep" and (word.lemma_ == "as"
                         or word.lemma_ == "for" and same_artifact and quoted_value)]
        if len(relations) == 1:
            relation, = relations
            targets = [word for word in relation.children if word.dep_ == "pobj"]
            if len(targets) != 1:
                return None
            target, = targets
            names = fields_for(target)
            excluded = {word.i for word in relation.subtree}
            if len(names) != 1 or not add_value(names[0], value_terms(names[0], value, outside=excluded)):
                return None
            covered.update((relation.i, *(word.i for word in _role_words(target))))
            cover_article(target)
            cover_article(value)
        elif not relations:
            if not add_product(value) and not add_nominal(value):
                return None
            joined = [word for word in value.children if word.dep_ == "conj" and word.pos_ == "NOUN"]
            conjunction = [word for word in value.children if word.dep_ == "cc" and word.lemma_ == "and"]
            if joined:
                if len(joined) != 1 or len(conjunction) != 1 or not (
                    add_product(joined[0]) or add_nominal(joined[0])
                ):
                    return None
                covered.add(conjunction[0].i)
        else:
            return None
        for relation in root.children:
            if relation.dep_ != "prep" or relation.i in covered:
                continue
            objects = [word for word in relation.children if word.dep_ == "pobj"]
            if len(objects) != 1:
                return None
            target, = objects
            names = fields_for(target)
            if len(names) != 1 or not any(
                isinstance(rule, PrepositionalOperand) and rule.preposition == relation.lemma_
                for rule in _argument_metadata(fields[names[0]])
            ) or not add_nominal(target):
                return None
            covered.add(relation.i)
    elif root.lemma_ == "exclude" or (same_artifact and root.lemma_ == "keep"):
        fields_with_exclusion = [name for name, info in fields.items()
                                 if ClauseContent.EXCLUSION in _argument_metadata(info)]
        objects = [word for word in root.children if word.dep_ in {"dobj", "obj"}]
        if len(fields_with_exclusion) != 1 or len(objects) != 1:
            return None
        value, = objects
        if root.lemma_ == "keep":
            from core.language.concepts import object_class_of

            targets = [(out, of, target) for out in root.children if out.dep_ == "prep" and out.lemma_ == "out"
                       for of in out.children if of.dep_ == "prep" and of.lemma_ == "of"
                       for target in of.children if target.dep_ == "pobj"]
            if len(targets) != 1:
                return None
            out, of, target = targets[0]
            artifact_kinds = {rule.object_kind for info in fields.values() for rule in _argument_metadata(info)
                              if isinstance(rule, LiteralAction) and rule.object_kind is not None}
            articles = tuple(target.children)
            pronoun = (target.pos_ == "PRON" and target.lemma_ == "it" and not articles)
            named = (len(artifact_kinds) == 1 and any(
                target.lemma_ in (object_class_of(kind) or {kind}) for kind in artifact_kinds
            ) and len(articles) == 1 and articles[0].dep_ == "det" and
                "Art" in articles[0].morph.get("PronType") and "Def" in articles[0].morph.get("Definite"))
            if not (pronoun or named):
                return None
            covered.update((out.i, of.i, target.i, *(word.i for word in articles)))
        terms = tuple(value.subtree)
        literal = positions.get(value.idx - ahead)
        if (literal is not None and written[literal][0] == "quoted words"
                and all(word == value or word.dep_ == "det" and word.head == value for word in terms)):
            cover_article(value)
            terms = (value,)
        if not add_value(fields_with_exclusion[0], terms, exclusion=True):
            return None
    else:
        names = [name for name, info in fields.items() if any(
            isinstance(rule, QuotedProperty) and rule.predicate == root.lemma_
            for rule in _argument_metadata(info)
        )]
        objects = [word for word in root.children if word.dep_ in {"dobj", "obj", "oprd"}]
        references = [word for word in objects if word.pos_ == "PRON" and word.lemma_ == "it"]
        values = [word for word in objects if word not in references]
        if same_artifact and not references and len(values) == 1 and set(fields_for(values[0])) & set(names):
            recipients = [word for word in root.children if word.dep_ in {"dative", "iobj"} and word.pos_ == "PRON"
                          and "3" in word.morph.get("Person") and "Neut" in word.morph.get("Gender")
                          and not tuple(word.children)]
            if len(recipients) != 1 or not add_nominal(values[0]):
                return None
            references = recipients
        elif len(names) != 1 or len(references) != 1 or len(values) != 1 or not add_value(names[0], values):
            return None
        covered.add(references[0].i)
        cover_article(values[0])
    allowed_subjects = [word for word in root.children if word.dep_ == "nsubj" and "2" in word.morph.get("Person")]
    covered.update(word.i for word in allowed_subjects)
    if not supplied or any(word.i not in covered and not word.is_punct and not word.is_space
                           for word in document if word.idx >= ahead):
        return None
    return supplied
