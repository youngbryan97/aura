"""Read the Work catalogue as evidence, without opening or resuming anything."""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace
from typing import Any

from core.understanding.project_lifecycle import saved_project
from core.understanding.requests_of_her import HERSELF, WORKING, Request, RequestsOfHer, line_of
from core.understanding.workbench import SavedProgramChecks, Work, Workbench


def work_design(work: Work | None) -> dict[str, Any]:
    if work is not None:
        for event in reversed(work._happened.copy()):
            detail = event.get("design")
            if event.get("what") == "design" and isinstance(detail, dict):
                return detail
    return {}


def _design_identity(request: Request | None, work: Work | None) -> tuple[str, str]:
    work_record = work_design(work)
    name = work_record.get("name") or (request.project_name if request else "")
    about = work_record.get("about") or (request.project_about if request else "")
    if not name and request is not None and request.effect in {"program", "program_changed"}:
        saved = saved_project(request)
        name, about = saved.name, saved.about
    return " ".join(str(name or "").split())[:120], _excerpt(about, 300)


def work_name(request: Request | None, work: Work | None) -> str:
    return _design_identity(request, work)[0]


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


def _name_key(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).casefold().split())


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
            lines.append("This project is a temporary experiment.")
        if evidence["recorded_objective"]:
            lines.append(f"Recorded objective — {evidence['recorded_objective']}")
        if self.saved_checks is not None and self.saved_checks.total:
            lines.append(f"Saved program checks — {self.saved_checks.passed} of {self.saved_checks.total} passing.")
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
        }
        if details:
            evidence.update(
                recorded_objective=_excerpt(request.said, 360),
                recorded_purpose=_excerpt(request.purpose, 360),
                recorded_design_description=self.description,
                saved_program_checks={"passing": self.saved_checks.passed, "total": self.saved_checks.total}
                if self.saved_checks is not None else None,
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


_RECORDED_WORK_QUESTIONS = (
    "What was this project built to do, what is it for, and what is its recorded design?",
    "How many saved checks pass for this project, which requirements were met, and what is its recorded progress?",
)


def asks_for_the_work_record(message: str, *, is_status: bool = False) -> bool:
    """Recognize questions the saved design and check record can answer on their own."""
    from core.cognition.evidence_relevance import assess_evidence_alignments
    from core.language.what_she_is_asked_to_do import (
        the_acts_asked_of_her,
        the_questions_put_to_her,
    )

    if the_acts_asked_of_her(message) != []:
        return False
    questions = the_questions_put_to_her(message)
    if is_status and questions and len(questions) == 1:
        # The executive already read this as asking about the state of Work.
        return True
    return bool(questions) and all(
        any(verdict.measured and verdict.relevant for verdict in assess_evidence_alignments(question, list(_RECORDED_WORK_QUESTIONS)))
        for question in questions
    )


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
    text = _name_key(message)
    works = {work.id: work for work in bench.all()}
    observations: list[WorkObservation] = []
    matches: list[tuple[tuple[int, int], WorkObservation]] = []
    for request in ledger.all():
        if request.removed_at or request.legacy_model_offer:
            continue
        in_conversation = request.conversation in {scope, HERSELF}
        if not in_conversation and not (include_desktop_catalogue and is_catalogued_program(request)):
            continue
        work = works.get(request.id)
        name, description = _design_identity(request, work)
        phase = work.state if work is not None else ""
        step = _excerpt(work.now.get("what") if work is not None else request.now, 180) if (
            phase in {"going", "held"} or request.stands == WORKING
        ) else ""
        observation = WorkObservation(
            request, name, description, phase, step,
        )
        if in_conversation:
            observations.append(observation)
        if project_id:
            if request.id == project_id:
                matches.append(((0, 0), observation))
            continue
        if name:
            pattern = rf"(?<!\w){re.escape(_name_key(name))}(?!\w)"
            matches.extend((hit.span(), observation) for hit in re.finditer(pattern, text))

    # A shorter name entirely inside a fully named project is part of that
    # reference. Two records with the same name remain independently visible.
    named = {}
    for (start, end), observation in matches:
        if any(left <= start and end <= right and (left, right) != (start, end) for (left, right), _ in matches):
            continue
        named[observation.request.id] = observation
    for project_id, observation in named.items():
        work = works.get(project_id)
        checks = work.saved_checks() if work is not None else None
        if checks is None and observation.request.effect in {"program", "program_changed"}:
            checks = saved_project(observation.request).checks
        named[project_id] = replace(observation, saved_checks=checks)
    observations.sort(key=lambda item: (item.request.changed_at, item.request.opened_at), reverse=True)
    active = tuple(item for item in observations if item.phase in {"going", "held"} or item.request.stands == WORKING)
    return WorkAwareness(tuple(named.values()), active)
