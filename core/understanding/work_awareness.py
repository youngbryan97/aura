"""Read the Work catalogue as evidence, without opening or resuming anything."""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from enum import Enum, auto
from typing import Any

from core.runtime.named_referents import name_by_role, named_referents
from core.understanding.project_lifecycle import SavedProject, saved_project
from core.understanding.requests_of_her import HERSELF, WORKING, Request, RequestsOfHer, line_of
from core.understanding.workbench import SavedProgramChecks, Work, Workbench


def work_design(work: Work | None) -> dict[str, Any]:
    if work is not None:
        for event in reversed(work._happened.copy()):
            detail = event.get("design")
            if event.get("what") == "design" and isinstance(detail, dict):
                return detail
    return {}


def _recorded_design(request: Request | None, work: Work | None) -> tuple[str, str]:
    work_record = work_design(work)
    name = work_record.get("name") or (request.project_name if request else "")
    about = work_record.get("about") or (request.project_about if request else "")
    return " ".join(str(name or "").split())[:120], _excerpt(about, 300)


def work_design_identity(request: Request | None, work: Work | None) -> tuple[str, str]:
    name, about = _recorded_design(request, work)
    if (not name or not about) and request is not None and request.effect in {"program", "program_changed"}:
        saved = saved_project(request)
        name = name or " ".join(saved.name.split())[:120]
        about = about or _excerpt(saved.about, 300)
    return name, about


def is_catalogued_program(request: Request) -> bool:
    """Whether a program has a retained entry in the desktop Work catalogue."""
    return request.effect in {"program", "program_changed"} and bool(request.experiment or request.made.get("page"))


def _excerpt(value: object, length: int) -> str:
    text = " ".join(str(value or "").split())
    if len(text) <= length:
        return text
    prefix = text[:length - 1]
    if not text[length - 1].isspace():
        prefix = prefix.rpartition(" ")[0] or prefix
    return prefix.rstrip() + "…"


@dataclass(frozen=True, slots=True)
class WorkObservation:
    request: Request
    name: str
    description: str
    phase: str
    current_step: str
    saved_checks: SavedProgramChecks | None = None

    def runtime_summary(self) -> str:
        """Describe the recorded project when the runtime has to report its read."""
        evidence = self.evidence(details=True)
        lines = [evidence["name"]]
        if evidence["recorded_design_description"]:
            lines.append(f"Recorded design — {evidence['recorded_design_description']}")
        if evidence["recorded_purpose"]:
            lines.append(f"Recorded purpose — {evidence['recorded_purpose']}")
        if self.request.experiment:
            if self.request.retained_at:
                lines.append("This project began as an experiment and was kept.")
            else:
                lines.append("This project is a temporary experiment.")
        if evidence["recorded_objective"]:
            lines.append(f"Recorded objective — {evidence['recorded_objective']}")
        if self.phase == "held":
            lines.append("Work is paused.")
        elif evidence["awaiting_runtime_admission"]:
            lines.append("A remaining step is waiting for runtime admission.")
        checks = self.saved_checks
        if checks is None:
            if self.request.effect in {"program", "program_changed"}:
                lines.append("I found no saved program checks for this project.")
        elif checks.total:
            remaining = f", {checks.unchecked} unchecked" if checks.unchecked else ""
            lines.append(f"Saved program checks — {checks.passed} of {checks.total} passing{remaining}.")
        else:
            lines.append("The saved program record lists zero checks.")
        met, unmet, unknown = (
            evidence["requirements_met"], evidence["requirements_unmet"], evidence["requirements_unresolved"],
        )
        if met + unmet + unknown:
            lines.append(f"Recorded requirements — {met} met, {unmet} unmet, {unknown} unresolved.")
        if evidence["latest_recorded_outcome"]:
            lines.append(f"Latest recorded result — {evidence['latest_recorded_outcome']}")
        if self.current_step:
            lines.append(f"Current step — {self.current_step}")
        return "\n".join(lines)

    def evidence(self, *, details: bool) -> dict[str, Any]:
        request = self.request
        evidence = {
            "id": request.id,
            "name": self.name or _excerpt(request.said, 140),
            "initiated_by_aura": request.conversation == HERSELF,
            "progress": request.stands,
            "activity": self.phase,
            "current_step": self.current_step,
            "awaiting_runtime_admission": request.waiting_for_admission,
        }
        if details:
            evidence.update(
                recorded_objective=_excerpt(request.said, 360),
                recorded_purpose=_excerpt(request.purpose, 360),
                recorded_design_description=self.description,
                saved_program_checks=self.saved_checks.evidence() if self.saved_checks is not None else None,
                requirements_met=sum(part.stands == "met" for part in request.parts),
                requirements_unmet=sum(part.stands == "unmet" for part in request.parts),
                requirements_unresolved=sum(part.stands == "unknown" for part in request.parts),
                unmet_requirements=[_excerpt(part.what, 170) for part in request.parts if part.stands == "unmet"][:4],
                latest_recorded_outcome=_excerpt(request.tries[-1].came_to, 420) if request.tries else "",
                artifact_recorded=bool(request.made.get("page")),
                sandboxed=request.experiment,
            )
        return evidence


@dataclass(frozen=True, slots=True)
class WorkAwareness:
    named: tuple[WorkObservation, ...]
    active: tuple[WorkObservation, ...]
    previous_exchange: bool = False

    def prompt_block(self, *, include_active: bool = False) -> str:
        if self.named:
            evidence = {"named_work": [item.evidence(details=True) for item in self.named[:4]],
                        "matched_records": len(self.named),
                        "named_in_previous_exchange": self.previous_exchange}
        elif include_active and self.active:
            evidence = {"active_work": [item.evidence(details=False) for item in self.active[:4]],
                        "active_count": len(self.active)}
        else:
            return ""
        return "[WORK RECORD EVIDENCE]\n" + json.dumps(evidence, ensure_ascii=True) + "\n[END WORK RECORD EVIDENCE]"


class WorkRecordMatch(Enum):
    UNCOVERED = auto()
    SUPPORTING = auto()
    DESIGN = auto()
    PROGRESS = auto()
    CHECK_COUNT = auto()

    @property
    def exact(self) -> bool:
        return self not in {WorkRecordMatch.UNCOVERED, WorkRecordMatch.SUPPORTING}


_RECORDED_WORK_QUESTIONS = {
    "What was this project built to do?": WorkRecordMatch.DESIGN,
    "What does this project do?": WorkRecordMatch.DESIGN,
    "What is the project's recorded progress?": WorkRecordMatch.PROGRESS,
    "How many of this project's saved checks pass?": WorkRecordMatch.CHECK_COUNT,
}


def asks_for_the_work_record(message: str, *, observed_name: str = "") -> bool:
    """Recognize questions the saved design and check record can answer on their own."""
    coverage = recorded_work_question_coverage(message, observed_name=observed_name, allow_support=False)
    return bool(coverage) and all(match.exact for match in coverage)


def _record_question_signature(question: str) -> tuple[str, ...]:
    """Normalize a bound project reference while retaining the other operands."""
    from core.language.english_grammar import parse

    document = parse(question)
    if document is None:
        return ()
    terms = []
    for token in document:
        if token.is_punct or token.is_space:
            continue
        project = token.lemma_ == "project"
        if token.head.lemma_ == "project":
            definite = "Def" in token.morph.get("Definite") or "Dem" in token.morph.get("PronType")
            if (token.dep_ == "det" and definite) or (token.dep_ == "case" and token.head.dep_ == "poss"):
                continue
        neuter_reference = token.pos_ == "PRON" and "Neut" in token.morph.get("Gender")
        if project or (neuter_reference and token.dep_ in {"poss", "nsubj"}):
            terms.append("project:poss" if token.dep_ == "poss" else "project")
        else:
            terms.append(token.lemma_.casefold())
    return tuple(terms)


def recorded_work_question_coverage(
    message: str, *, observed_name: str, allow_support: bool = True,
) -> tuple[WorkRecordMatch, ...]:
    """Bind recorded questions exactly and identify evidence that may support other questions."""
    from core.language.what_she_is_asked_to_do import (
        question_operator,
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )

    if the_acts_asked_of_her(message) != []:
        return ()
    questions = the_questions_put_to_her(message, separate_clauses=True)
    if not questions:
        return ()
    operators = [question_operator(question) for question in questions]
    record_operators = [question_operator(question) for question in _RECORDED_WORK_QUESTIONS]
    if not any(operator is not None and operator in record_operators for operator in operators):
        return ()
    scoped = [name_by_role(question, name=observed_name, role="project") for question in questions]
    signatures = {signature: match for question, match in _RECORDED_WORK_QUESTIONS.items()
                  if (signature := _record_question_signature(question))}
    matched = [signatures.get(_record_question_signature(question), WorkRecordMatch.UNCOVERED) for question in scoped]
    remaining = [index for index, match in enumerate(matched) if match is WorkRecordMatch.UNCOVERED]
    if not allow_support or not remaining:
        return tuple(matched)

    from core.cognition.evidence_relevance import EVIDENCE_MATCHED_FLOOR, assess_evidence_cohort

    measurements = assess_evidence_cohort([scoped[index] for index in remaining], tuple(_RECORDED_WORK_QUESTIONS))
    if (len(measurements) != len(remaining)
            or any(len(row) != len(record_operators) for row in measurements)):
        return tuple(matched)
    for index, row in zip(remaining, measurements, strict=True):
        asked = operators[index]
        if asked is not None and any(
            asked == recorded and verdict.measured and verdict.relevant
            and verdict.score is not None and verdict.score >= EVIDENCE_MATCHED_FLOOR
            for recorded, verdict in zip(record_operators, row, strict=True)
        ):
            matched[index] = WorkRecordMatch.SUPPORTING
    return tuple(matched)


def previous_work_subject(message: str, exchanges: list[dict[str, Any]]) -> str:
    """Continue from a recorded subject where intervening talk gives no stronger referent."""
    from core.cognition.what_a_sentence_asks import nearness_to
    from core.utils.injected_blocks import is_stamped_runtime_payload

    intervened: list[str] = []
    for exchange in reversed(exchanges):
        if not is_stamped_runtime_payload(exchange):
            break
        subject = str(exchange.get("work_subject_id") or "")
        said = [_excerpt(exchange.get(role), 400) for role in ("user", "aura") if exchange.get(role)]
        if subject:
            if not intervened:
                return subject
            if not said:
                return ""
            near = nearness_to([message], {"work": said, "intervening": intervened})
            return subject if near is not None and near[0][0] > near[0][1] else ""
        intervened.extend(said)
    return ""


def asks_about_a_singular_referent(message: str) -> bool:
    from core.language.english_grammar import parse
    from core.language.what_she_is_asked_to_do import requested_predicates

    document = parse(message)
    if document is None:
        return False
    predicates = requested_predicates(document)
    nominal_roles = {"nsubj", "nsubjpass", "obj", "dobj", "pobj", "poss", "attr"}
    arguments = [
        token for token in document
        if token.dep_ in nominal_roles and any(head.i in predicates for head in token.ancestors)
    ]
    if any(
        any(part.pos_ == "PROPN" for part in argument.subtree)
        for argument in arguments if argument.pos_ in {"NOUN", "PROPN"}
    ):
        return False
    return any(
        token.pos_ == "PRON" and "Sing" in token.morph.get("Number")
        and ("Neut" in token.morph.get("Gender") or "Dem" in token.morph.get("PronType"))
        for token in arguments
    )


def observe_work(
    message: str, *, conversation: str, ledger: RequestsOfHer, bench: Workbench, project_id: str = "",
    include_desktop_catalogue: bool = False,
) -> WorkAwareness:
    """Read the admitted conversation's work and Aura's own projects by their recorded names."""
    scope = line_of(conversation)
    works = {work.id: work for work in bench.all()}
    active: list[WorkObservation] = []
    eligible: dict[str, WorkObservation] = {}
    restored: dict[str, SavedProject] = {}
    for request in ledger.all():
        if request.removed_at or request.legacy_model_offer:
            continue
        in_conversation = request.conversation in {scope, HERSELF}
        if not in_conversation and not (include_desktop_catalogue and is_catalogued_program(request)):
            continue
        if project_id and request.id != project_id and not in_conversation:
            continue
        work = works.get(request.id)
        name, description = _recorded_design(request, work)
        phase = work.state if work is not None else ""
        if request.user_held:
            phase = "held"
        current = phase in {"going", "held"} or request.stands == WORKING
        if request.waiting_for_admission and not current:
            phase = "deferred"
        visible_by_id = not project_id or project_id == request.id or (current and in_conversation)
        if not name and visible_by_id and request.effect in {"program", "program_changed"}:
            saved = restored[request.id] = saved_project(request)
            name = " ".join(saved.name.split())[:120]
            description = description or _excerpt(saved.about, 300)
        step = _excerpt(work.now.get("what") if work is not None else request.now, 180) if current else ""
        observation = WorkObservation(
            request, name, description, phase, step,
        )
        if current and in_conversation:
            active.append(observation)
        eligible[request.id] = observation

    if project_id:
        named = {project_id: eligible[project_id]} if project_id in eligible else {}
    else:
        matches = named_referents(message, {key: (item.name,) for key, item in eligible.items()})
        named = {key: eligible[key] for key in matches}
    for project_id, observation in named.items():
        work = works.get(project_id)
        checks = work.saved_checks() if work is not None else None
        description = observation.description
        if (not description or checks is None) and observation.request.effect in {"program", "program_changed"}:
            saved = restored.get(project_id)
            if saved is None:
                saved = saved_project(observation.request)
            description = description or _excerpt(saved.about, 300)
            if checks is None:
                checks = saved.checks
        named[project_id] = replace(observation, description=description, saved_checks=checks)
    active.sort(key=lambda item: (item.request.changed_at, item.request.opened_at), reverse=True)
    return WorkAwareness(tuple(named.values()), tuple(named.get(item.request.id, item) for item in active))
