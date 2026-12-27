"""A plan built from the words of the goal, for when the planner cannot answer.

These are not a lesser planner. They are what the engine does when the model
is unavailable or its plan will not ground: read the goal for what it plainly
asks — a search, a file, a page to act on, a bundle of resources to work
through — and build the steps for that. A fallback that guesses is worse than
none, so each builder refuses unless the goal actually says what it needs.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:  # annotation only; that module imports this one
    from .autonomous_task_engine import TaskPlan

import inspect
import re
from collections.abc import Collection
from typing import Any

from core.agency.task_result_bindings import ResultBinding, ResultPort, ResultTransform, unique_result_binding


def _what_it_has_to_come_to(scope: Any) -> str:
    """The test of a step by what it does: an act is shown by evidence of its effect, and a reading by its answer."""
    from core.skills.action_scope import within_scope

    from .autonomous_task_engine import IT_ANSWERED

    return IT_ANSWERED if within_scope(scope, "read_only") else "The registered operation returned verified evidence."


class _BuildsAPlanWithoutTheModel:
    """Lifted whole from AutonomousTaskEngine; see autonomous_task_engine.py."""

    @classmethod
    def _looks_like_learning_bundle_header(cls, line: str) -> bool:
        stripped = str(line or "").strip()
        if not stripped or "http://" in stripped or "https://" in stripped:
            return False
        if not stripped.endswith(":") or len(stripped) > 120:
            return False
        lowered = stripped[:-1].strip().lower()
        return any(marker in lowered for marker in cls.LEARNING_BUNDLE_SECTION_MARKERS)

    @classmethod
    def _parse_learning_resource_line(cls, line: str, category: str = "") -> dict[str, str] | None:
        cleaned = re.sub(r"^\s*(?:[-*]|\d+\.)\s*", "", str(line or "").strip())
        if not cleaned or cls._looks_like_learning_bundle_header(cleaned):
            return None

        head, sep, tail = cleaned.rpartition(":")
        if not sep:
            return None

        description = tail.strip().lstrip(":").strip()
        if len(description) < 8:
            return None

        title = head.strip()
        url = ""
        creator = ""
        url_match = re.match(r"^(?P<title>.+?)\s+\((?P<url>https?://[^)]+)\)\s*$", title)
        if url_match:
            title = url_match.group("title").strip()
            url = url_match.group("url").strip()
        elif " - " in title:
            title, creator = title.rsplit(" - ", 1)
            title = title.strip()
            creator = creator.strip()

        if not title:
            return None

        return {
            "category": str(category or "").strip(),
            "title": title,
            "url": url,
            "creator": creator,
            "description": description,
        }

    @classmethod
    def _looks_like_learning_resource_bundle(cls, goal: str) -> bool:
        text = str(goal or "")
        if len(text) < 280:
            return False

        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) < 6:
            return False

        lowered = text.lower()
        url_count = len(re.findall(r"https?://[^\s<>\"')\]]+", text))
        header_count = sum(1 for line in lines if cls._looks_like_learning_bundle_header(line))

        category = ""
        resource_count = 0
        for line in lines:
            if cls._looks_like_learning_bundle_header(line):
                category = line.rstrip(":").strip()
                continue
            if cls._parse_learning_resource_line(line, category):
                resource_count += 1

        intro_hit = any(marker in lowered for marker in cls.LEARNING_BUNDLE_INTRO_MARKERS)
        return (
            (url_count >= 4 and resource_count >= 5)
            or (header_count >= 2 and resource_count >= 5)
            or (intro_hit and resource_count >= 4)
        )

    @staticmethod
    def _chunk_learning_resource_entries(
        entries: list[dict[str, str]], max_chunks: int
    ) -> list[list[dict[str, str]]]:
        if not entries:
            return []
        max_chunks = max(1, int(max_chunks or 1))
        chunk_count = min(len(entries), max_chunks)
        chunk_size = max(1, (len(entries) + chunk_count - 1) // chunk_count)
        return [entries[idx : idx + chunk_size] for idx in range(0, len(entries), chunk_size)]

    def _build_learning_resource_plan(
        self,
        goal: str,
        plan_id: str,
        context: dict[str, Any] | None,
    ) -> TaskPlan | None:
        # Imported here rather than at module level: the module these
        # came from imports this one to build the class. A call-time
        # import also still sees a test's patch of the original.
        from .autonomous_task_engine import (
            TaskPlan,
            TaskStep,
        )

        lines = [line.strip() for line in str(goal or "").splitlines() if line.strip()]
        category = ""
        entries: list[dict[str, str]] = []
        guidance_lines: list[str] = []
        seen: set[tuple[str, str]] = set()
        saw_section_header = False

        for line in lines:
            if self._looks_like_learning_bundle_header(line):
                category = line.rstrip(":").strip()
                saw_section_header = True
                continue
            parsed = self._parse_learning_resource_line(line, category)
            if not parsed:
                if not saw_section_header:
                    guidance = " ".join(str(line or "").strip().strip('"').split())
                    if guidance and guidance not in guidance_lines:
                        guidance_lines.append(guidance[:240])
                continue
            dedupe_key = (
                parsed.get("category", "").lower(),
                parsed.get("title", "").lower(),
            )
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            entries.append(parsed)

        if not entries:
            return None

        category_counts: dict[str, int] = {}
        for entry in entries:
            label = entry.get("category") or "Uncategorized"
            category_counts[label] = category_counts.get(label, 0) + 1

        steps: list[TaskStep] = []
        category_summary = "; ".join(f"{name} ({count})" for name, count in category_counts.items())
        guidance_summary = ""
        if guidance_lines:
            guidance_summary = (
                " Bryan also supplied bundle-level consumption guidance: "
                + " | ".join(guidance_lines[:8])
                + "."
            )
        steps.append(
            TaskStep(
                step_id=f"{plan_id}_s0",
                description="Store the index of the structured learning-resource bundle.",
                tool="remember",
                args={
                    "content": (
                        "Bryan shared a structured learning-resource bundle for Aura. "
                        f"Categories: {category_summary}. "
                        f"{guidance_summary}"
                        "Preserve each recommendation as its own future research lead instead of flattening the list."
                    ),
                    "verified": False,
                    "type": "learning_resource_index",
                    "metadata": {
                        "entry_count": len(entries),
                        "categories": list(category_counts.keys()),
                        "guidance": guidance_lines[:8],
                    },
                },
                success_criterion="result contains 'Remembered:'",
            )
        )

        # Keep remember-only bundle ingestion inline and below approval gating.
        chunks = self._chunk_learning_resource_entries(
            entries,
            max_chunks=min(max(1, self.MAX_STEPS - 1), 3),
        )
        for index, chunk in enumerate(chunks, start=1):
            chunk_lines = [
                f"Learning resource bundle from Bryan - chunk {index}/{len(chunks)}.",
                "Treat each bullet below as a separate recommendation and future research thread.",
            ]
            entry_titles: list[str] = []
            categories = sorted({entry.get("category") or "Uncategorized" for entry in chunk})
            for entry in chunk:
                title = entry.get("title", "").strip()
                entry_titles.append(title)
                location = entry.get("url") or entry.get("creator") or "reference pending"
                label = entry.get("category") or "Uncategorized"
                chunk_lines.append(
                    f"- [{label}] {title} - {location} - {entry.get('description', '').strip()}"
                )

            steps.append(
                TaskStep(
                    step_id=f"{plan_id}_s{len(steps)}",
                    description=f"Remember learning-resource chunk {index} of {len(chunks)}.",
                    tool="remember",
                    args={
                        "content": "\n".join(chunk_lines),
                        "verified": False,
                        "type": "learning_resource_chunk",
                        "metadata": {
                            "chunk_index": index,
                            "chunk_total": len(chunks),
                            "entry_titles": entry_titles,
                            "categories": categories,
                        },
                    },
                    success_criterion="result contains 'Remembered:'",
                    depends_on=[f"{plan_id}_s0"],
                )
            )

        return TaskPlan(
            plan_id=plan_id,
            goal=goal,
            steps=steps[: self.MAX_STEPS],
            trace_id="",
            context=dict(context or {}),
        )

    def _build_desktop_fallback_plan(
        self,
        goal: str,
        plan_id: str,
        context: dict[str, Any] | None,
    ) -> TaskPlan | None:
        from .autonomous_task_engine import (
            TaskPlan,
            TaskStep,
            _matched_skills_from_context,
        )

        matched_skills = _matched_skills_from_context(context)
        if "computer_use" not in matched_skills:
            return None
        desktop_tool = "computer_use"

        app_name = self._extract_app_name(goal)
        if not app_name:
            return None

        typed_text = self._extract_quoted_text(goal)
        if app_name.lower() == "terminal":
            typed_text = self._extract_terminal_command(goal) or typed_text

        steps: list[TaskStep] = [
            TaskStep(
                step_id=f"{plan_id}_s0",
                description=f"Open {app_name}.",
                tool=desktop_tool,
                args={"action": "open_app", "target": app_name},
                success_criterion=f"result contains '{app_name}'",
            )
        ]

        next_dep = f"{plan_id}_s0"
        if app_name.lower() == "notes":
            steps.append(
                TaskStep(
                    step_id=f"{plan_id}_s1",
                    description="Create a new note.",
                    tool=desktop_tool,
                    args={"action": "hotkey", "target": "command+n"},
                    success_criterion="result contains 'command+n'",
                    depends_on=[next_dep],
                )
            )
            next_dep = f"{plan_id}_s1"

        if typed_text:
            steps.append(
                TaskStep(
                    step_id=f"{plan_id}_s{len(steps)}",
                    description=f"Type the requested text in {app_name}.",
                    tool=desktop_tool,
                    args={"action": "type", "target": typed_text},
                    success_criterion=f"result contains '{typed_text[:80]}'",
                    depends_on=[next_dep],
                )
            )
            next_dep = steps[-1].step_id

        if app_name.lower() == "terminal" and typed_text:
            steps.append(
                TaskStep(
                    step_id=f"{plan_id}_s{len(steps)}",
                    description="Submit the command in Terminal.",
                    tool=desktop_tool,
                    args={"action": "hotkey", "target": "enter"},
                    success_criterion="result contains 'enter'",
                    depends_on=[next_dep],
                )
            )
            next_dep = steps[-1].step_id

        return TaskPlan(
            plan_id=plan_id,
            goal=goal,
            steps=steps,
            trace_id="",
            context=dict(context or {}),
        )

    @classmethod
    def _page_interaction_target(cls, goal: str) -> str:
        """The page this goal wants ACTED ON, or "" if it only wants reading.

        Retrieval phrasings — read it, summarise it, what does it say — keep
        going to search, which is the right tool for them. What this recovers
        is the case search cannot serve at all: a page whose next screen
        depends on what you do to the current one.
        """
        # One reading of this, the one the conversation routes by. Two copies
        # had already drifted: a site named without its link was a page to act
        # on in neither, and only one of them kept retrieval out.
        from core.conversation.page_interaction import page_interaction_target

        return page_interaction_target(goal)

    @staticmethod
    def _extract_search_query(goal: str) -> str:
        from core.language.concepts import mentions_object_class
        from core.language.english_grammar import parse
        from core.language.search_request import read_search_request
        from core.language.what_she_is_asked_to_do import denied_predicates, directed_predicates

        reading = read_search_request(goal, grammar_only=True)
        if reading.asked:
            return reading.query if reading.explicit_web_source and reading.about_the_world else ""
        document = parse(goal)
        if document is None or len(sentences := tuple(document.sents)) != 1 or denied_predicates(document):
            return ""
        root = sentences[0].root
        if root.lemma_ != "use" or directed_predicates(document) != {root.i}:
            return ""
        instruments = [word for word in root.children if word.dep_ in {"obj", "dobj"}]
        purposes = [word for word in root.children if word.dep_ in {"xcomp", "advcl"} and word.pos_ == "VERB"
                    and any(child.lemma_ == "to" and child.dep_ in {"aux", "mark"} for child in word.children)]
        if len(instruments) != 1 or len(purposes) != 1:
            return ""
        instrument, = instruments
        if not mentions_object_class(instrument.text, "web"):
            return ""
        purpose, = purposes
        start, stop = purpose.idx, purpose.right_edge.idx + len(purpose.right_edge.text)
        reading = read_search_request(goal[start:stop], grammar_only=True)
        return reading.query if reading.about_the_world else ""

    def _observed_chain_producer(self, clause: str) -> tuple[dict[str, dict[str, Any]], str, str]:
        """Bind the producer from registered readers that expose attributable text."""
        from core.cognition.floor_execution import FLOOR_TASK_TOOL
        from core.cognition.floor_source import floor_problem_from_message
        from core.cognition.invoking_herself import discoverable_skills, observe_read_arguments
        from core.cognition.native_problem import native_directive_input
        from core.language.search_request import read_search_request
        from core.cognition.registered_inquiries import read_registered_inquiries

        candidates = {
            name for name, tool in self._tool_registry.items()
            if self._tool_is_read_only(name) and any(
                isinstance(port, ResultPort)
                for port in getattr(tool, "result_ports", {}).values()
            )
        }
        if FLOOR_TASK_TOOL in candidates and (native_directive_input(clause) is not None
                                              or floor_problem_from_message(clause) is not None):
            return {FLOOR_TASK_TOOL: {"problem": clause}}, "", ""
        catalog = discoverable_skills()
        inquiries = read_registered_inquiries(clause, catalog, include_default_source=False)
        if inquiries:
            if len(inquiries) != 1:
                return {}, "The request matches more than one registered source.", ""
            name, _, source, arguments, gap = inquiries[0]
            if arguments is None:
                return {}, (gap if isinstance(gap, str) else gap.question), source
            if name not in candidates:
                return {}, "", source
            return {name: arguments}, "", source
        reads, gaps = {}, set()
        for name, registration in catalog.items():
            tool = "read_file" if name == "file_operation" else name
            if tool not in candidates:
                continue
            supplied, gap = observe_read_arguments(registration, clause, allow_default_source=False)
            if supplied is not None:
                if tool == "read_file":
                    if supplied.get("action") != "read" or any(supplied.get(key) is not None for key in ("start_line", "end_line")):
                        gaps.add("This chain requires a complete text file reading.")
                        continue
                    supplied = {"path": supplied["path"]}
                reads[tool] = supplied
            elif gap:
                gaps.add(str(gap if isinstance(gap, str) else gap.question))
        if "web_search" in candidates and "web_search" not in reads and not gaps:
            inquiry = read_search_request(clause, grammar_only=True)
            if inquiry.about_the_world and inquiry.explicit_web_source and inquiry.query:
                reads["web_search"] = {"query": inquiry.query}
        return reads, " ".join(sorted(gaps)), ""

    def _build_tool_chain_fallback_plan(
        self,
        goal: str,
        plan_id: str,
        context: dict[str, Any] | None,
    ) -> TaskPlan | None:
        from core.cognition.native_problem import native_directive_input
        from core.agency.result_planning import CalculationContract, plan_result_pair
        from core.cognition.operation_requests import OperationClauses, operation_clauses, registered_operation_contract, result_consumer
        from core.cognition.invoking_herself import discoverable_skills
        from core.runtime.structured_input import literal_sentence_segments

        from .autonomous_task_engine import (
            TaskPlan,
            TaskStep,
        )

        clauses = operation_clauses(goal)
        if clauses is None:
            parts = literal_sentence_segments(goal)
            if len(parts) < 2 or not all(native_directive_input(part) is not None for part in parts):
                return None
            clauses = OperationClauses(parts)
        if clauses.denied:
            return None
        first, *later = clauses.parts
        reads, source_gap, source = self._observed_chain_producer(first)
        if not (reads or source_gap):
            return None

        admitted = dict(context or {})

        def open_plan(reason: str) -> TaskPlan:
            return TaskPlan(plan_id, goal, [], "", context={**admitted, "unbound_result": reason})

        if len(reads) != 1 or source_gap:
            return open_plan(source_gap or "The requested source matches more than one producer.")
        if len(clauses.parts) > self.MAX_STEPS:
            return open_plan("This request exceeds the plan's operation limit.")

        registry = self._tool_registry
        transforms = {
            name: declaration for name, adapter in registry.items()
            if getattr(adapter, "effect_scope", None) == "pure_compute"
            and isinstance((declaration := getattr(adapter, "result_transform", None)), ResultTransform)
            and set(parameter.name for parameter in self._required_callable_parameters(adapter)) == set(declaration.input_fields)
            and set(declaration.input_fields) <= getattr(adapter, "result_input_types", {}).keys()
        }
        def source_step(index: int, reader: str, arguments: dict[str, Any], depends_on: list[str],
                        source: str, asked: str) -> TaskStep:
            digest = ""
            if source:
                registration = discoverable_skills().get(reader)
                digest = registered_operation_contract(reader, registration, arguments, goal, inquiry_source=source).digest
            return TaskStep(f"{plan_id}_s{index}", "Obtain the result from the requested source or computation.",
                            reader, arguments, "response is non-empty", parallel_safe=True, depends_on=depends_on,
                            bound_operation_digest=digest, inquiry_source=source, asked=asked)

        (producer, supplied), = reads.items()
        try:
            steps = [source_step(0, producer, supplied, [], source, first)]
        except (TypeError, ValueError):
            return open_plan("The source contract could not be retained.")
        active = steps.copy()
        produced = steps.copy()
        # Internal calculations do not renumber results or ordering clauses.
        requested_steps = steps.copy()
        for index, clause in enumerate(later, start=1):
            ordering = [requested_steps[prior].step_id for prior in clauses.dependencies(index)]
            save = result_consumer(clause, predicate="save", destination_relation="to", allow_numbered_results=True)
            if save is None:
                save = result_consumer(clause, predicate="write", destination_relation="to", allow_numbered_results=True)
            destination = None
            request = save or result_consumer(clause, allow_numbered_results=True, allow_result_pair=True)
            if save is not None:
                if not save.destination:
                    return open_plan("A file destination is required for these results.")
                candidates = {"write_file": "content"}
                destination = save.destination
            elif request is not None and request.predicate == "remember":
                candidates = {"remember": "content"}
            else:
                candidates = {
                    name: operation.input_field for name, operation in transforms.items()
                    if request is not None and request.predicate == operation.predicate
                }
                if not candidates:
                    reads, gap, source = self._observed_chain_producer(clause)
                    if len(reads) != 1 or gap:
                        return None
                    (reader, arguments), = reads.items()
                    try:
                        step = source_step(index, reader, arguments, ordering, source, clause)
                    except (TypeError, ValueError):
                        return open_plan("The source contract could not be retained.")
                    active.append(step)
                    produced.append(step)
                    requested_steps.append(step)
                    steps.append(step)
                    continue
            selected = active
            if request is not None and request.result_number is not None:
                if request.result_number > len(produced):
                    return open_plan(f"The plan has no earlier result {request.result_number}.")
                selected = [produced[request.result_number - 1]]
            peer = None
            if request is not None and request.peer_result_number is not None:
                if request.peer_result_number > len(produced):
                    return open_plan(f"The plan has no earlier result {request.peer_result_number}.")
                peer = produced[request.peer_result_number - 1]
                if peer in selected:
                    return open_plan("Choose two distinct earlier results for this operation.")
            if len(selected) != 1 and ("write_file" in candidates or "remember" in candidates):
                return open_plan("Which earlier result should be used for this action?")
            ports = tuple(
                (prior.step_id, getattr(registry.get(prior.tool), "result_ports", {}))
                for prior in selected
            )
            bound = []
            if peer is not None:
                calculations = {
                    name: CalculationContract(declared, registry[name].result_input_types, getattr(registry[name], "result_ports", {}))
                    for name, declared in transforms.items()
                }
                route = plan_result_pair(
                    request.predicate, request.projection, ports[0][1], getattr(registry.get(peer.tool), "result_ports", {}),
                    calculations, max_steps=self.MAX_STEPS - len(steps) - (len(clauses.parts) - index - 1),
                    peer_projection=request.peer_projection,
                )
                current = [selected[0], peer]
                for number, calculation in enumerate(route):
                    tool = calculation.tool
                    transform = transforms[tool]
                    prior = current[calculation.source_index]
                    operands = {transform.input_field: ResultBinding(prior.step_id, calculation.source_port)}
                    if transform.peer_field:
                        operands[transform.peer_field] = ResultBinding(current[1].step_id, calculation.peer_port)
                        bound.append((tool, operands))
                    else:
                        derived = TaskStep(
                            f"{plan_id}_s{index}_derive{number}", transform.description, tool, {},
                            "The calculation returned verified evidence",
                            depends_on=list(dict.fromkeys([prior.step_id, *ordering])), result_bindings=operands,
                            bound_transform_digest=transform.identity(registry[tool]),
                        )
                        current[calculation.source_index] = derived
                        steps.append(derived)
            else:
                for tool, field in candidates.items():
                    expected = getattr(registry.get(tool), "result_input_types", {}).get(field)
                    transform = transforms.get(tool)
                    if transform is not None and transform.peer_field is not None:
                        continue
                    if expected is not None and (binding := unique_result_binding(expected, ports)) is not None:
                        bound.append((tool, {field: binding}))
            if len(bound) != 1:
                if len(bound) > 1:
                    gap = "More than one calculation accepts this result. Which calculation should run?"
                else:
                    gap = "The requested operation has no unique compatible output from its dependencies."
                return open_plan(gap)
            (tool, operands), = bound
            sources = tuple(binding.source_step for binding in operands.values())
            required = list(dict.fromkeys([*sources, *ordering]))
            if tool == "write_file":
                description = "Write the checked result to the requested file."
                args = {"path": destination}
                criterion = "step completes without error"
            elif tool == "remember":
                source, = (prior for prior in selected if prior.step_id == sources[0])
                description = "Remember the attributed result for future recall."
                args = {
                    "verified": True,
                    "type": "research_note",
                    "metadata": {
                        "source": "tool_chain",
                        "evidence_basis": "attributed_result",
                        "query": str(source.args.get("query") or "")[:240],
                        "goal": str(goal or "")[:240],
                    },
                }
                criterion = "result contains 'Remembered:'"
            else:
                description = transforms[tool].description
                args = {}
                criterion = "The calculation returned verified evidence"
            step = TaskStep(f"{plan_id}_s{index}", description, tool, args, criterion, depends_on=required,
                            result_bindings=operands,
                            bound_transform_digest=transforms[tool].identity(registry[tool]) if tool in transforms else "")
            steps.append(step)
            requested_steps.append(step)
            # A performed calculation supersedes its input as the active result.
            if getattr(registry.get(tool), "result_ports", None) and self._tool_is_read_only(tool):
                consumed = set(sources)
                if peer is not None:
                    consumed.add(selected[0].step_id)
                active = [prior for prior in active if prior.step_id not in consumed]
                active.append(step)
                produced.append(step)

        return TaskPlan(plan_id, goal, steps, "", context=admitted) if len(steps) > 1 else None

    def _build_single_skill_fallback_plan(
        self,
        goal: str,
        plan_id: str,
        context: dict[str, Any] | None,
    ) -> TaskPlan | None:
        from .autonomous_task_engine import (
            TaskPlan,
            TaskStep,
            _extract_url,
            _matched_skills_from_context,
        )

        matched_skills = _matched_skills_from_context(context)

        # 1. Sovereign Browser Browse mode (if a URL is requested)
        if "sovereign_browser" in matched_skills:
            url = _extract_url(goal)
            if url:
                return TaskPlan(
                    plan_id=plan_id,
                    goal=goal,
                    steps=[
                        TaskStep(
                            step_id=f"{plan_id}_s0",
                            description=f"Browse to '{url}' using sovereign browser.",
                            tool="sovereign_browser",
                            args={"mode": "browse", "url": url},
                            success_criterion="response is non-empty",
                        )
                    ],
                    trace_id="",
                    context=dict(context or {}),
                )

        # 2. Sovereign Terminal
        if "sovereign_terminal" in matched_skills:
            command = self._extract_terminal_command(goal)
            if command:
                needle = command.replace("echo ", "", 1).strip().strip("'\"")
                criterion = "step completes without error"
                if needle:
                    criterion = f"result contains '{needle[:80]}'"
                return TaskPlan(
                    plan_id=plan_id,
                    goal=goal,
                    steps=[
                        TaskStep(
                            step_id=f"{plan_id}_s0",
                            description="Execute the requested terminal command.",
                            tool="sovereign_terminal",
                            args={"action": "execute", "command": command},
                            success_criterion=criterion,
                        )
                    ],
                    trace_id="",
                    context=dict(context or {}),
                )

        # 3. Computer Use (URLs and Apps)
        if "computer_use" in matched_skills:
            url = _extract_url(goal)
            if url:
                return TaskPlan(
                    plan_id=plan_id,
                    goal=goal,
                    steps=[
                        TaskStep(
                            step_id=f"{plan_id}_s0",
                            description="Open the requested URL.",
                            tool="computer_use",
                            args={"action": "open_url", "target": url},
                            success_criterion=f"result contains '{url[:80]}'",
                        )
                    ],
                    trace_id="",
                    context=dict(context or {}),
                )
            app_name = self._extract_app_name(goal)
            if app_name:
                return TaskPlan(
                    plan_id=plan_id,
                    goal=goal,
                    steps=[
                        TaskStep(
                            step_id=f"{plan_id}_s0",
                            description=f"Open {app_name}.",
                            tool="computer_use",
                            args={"action": "open_app", "target": app_name},
                            success_criterion=f"result contains '{app_name}'",
                        )
                    ],
                    trace_id="",
                    context=dict(context or {}),
                )

        # 3b. A page that must be ACTED ON, not read.
        #
        # Placed before both search branches on purpose: once a goal has been
        # turned into a query, the fact that it named a page to work through is
        # gone, and every phrasing of "do this on that page" collapses into
        # "find that page".
        interaction_url = self._page_interaction_target(goal)
        if interaction_url and "sovereign_browser" in matched_skills:
            return TaskPlan(
                plan_id=plan_id,
                goal=goal,
                steps=[
                    TaskStep(
                        step_id=f"{plan_id}_s0",
                        description=f"Work through {interaction_url} until the goal is met.",
                        tool="sovereign_browser",
                        args={
                            "mode": "pursue",
                            "url": interaction_url,
                            "goal": goal,
                        },
                        success_criterion="response is non-empty",
                    )
                ],
                trace_id="",
                context=dict(context or {}),
            )

        # 4. Web Search / Search Web
        if "web_search" in matched_skills or "search_web" in matched_skills:
            query = self._extract_search_query(goal)
            if query:
                tool_name = "web_search" if "web_search" in matched_skills else "search_web"
                return TaskPlan(
                    plan_id=plan_id,
                    goal=goal,
                    steps=[
                        TaskStep(
                            step_id=f"{plan_id}_s0",
                            description=f"Search the web for '{query}'.",
                            tool=tool_name,
                            args={"query": query},
                            success_criterion="response is non-empty",
                        )
                    ],
                    trace_id="",
                    context=dict(context or {}),
                )

        # 5. Sovereign Browser Search mode (if no direct web_search was matched, but browser is available)
        if "sovereign_browser" in matched_skills:
            query = self._extract_search_query(goal)
            if query:
                return TaskPlan(
                    plan_id=plan_id,
                    goal=goal,
                    steps=[
                        TaskStep(
                            step_id=f"{plan_id}_s0",
                            description=f"Search using sovereign browser for '{query}'.",
                            tool="sovereign_browser",
                            args={"mode": "search", "query": query},
                            success_criterion="response is non-empty",
                        )
                    ],
                    trace_id="",
                    context=dict(context or {}),
                )

        return None

    def _build_grounded_fallback_plan(
        self,
        goal: str,
        plan_id: str,
        context: dict[str, Any] | None,
    ) -> TaskPlan | None:
        from core.cognition.operation_requests import admits_direct_operation_fallback

        chain = self._build_tool_chain_fallback_plan(goal, plan_id, context)
        if chain is not None:
            return chain
        if not admits_direct_operation_fallback(goal):
            return None
        if self._looks_like_desktop_goal(goal):
            desktop = self._build_desktop_fallback_plan(goal, plan_id, context)
            if desktop is not None:
                return desktop
        return self._build_single_skill_fallback_plan(goal, plan_id, context)

    def _build_worked_out_plan(self, goal: str, plan_id: str, context: dict[str, Any] | None,
                               without: Collection[tuple[str, str]] = (), *, source_only: bool = False) -> TaskPlan | None:
        """The steps of an objective in any words (core/agency/steps_worked_out.py), or what is still open in them. With what
        came to nothing given as ``without``, they are the steps of doing it another way, and all of them only read."""
        from core.cognition.floor_execution import FLOOR_TASK_TOOL
        from core.cognition.invoking_herself import skills_ready_to_be_asked_for
        from core.cognition.operation_requests import registered_operation_contract
        from core.skills.action_scope import within_scope

        from .autonomous_task_engine import TaskPlan, TaskStep
        from .steps_worked_out import steps_worked_out

        registry = self._tool_registry
        catalog = skills_ready_to_be_asked_for()
        found = steps_worked_out(goal, catalog, solver=FLOOR_TASK_TOOL if FLOOR_TASK_TOOL in registry else "", local=registry.keys(),
                                 without=without, source_only=source_only)
        if found is None:
            return None
        admitted = dict(context or {})

        def open_plan(reason: str) -> TaskPlan:
            return TaskPlan(plan_id, goal, [], "", context={**admitted, "unbound_result": reason})

        if found.still_open:
            return open_plan(found.still_open)
        if len(found.steps) > self.MAX_STEPS:
            return open_plan("This request exceeds the plan's operation limit.")
        steps = []
        for index, step in enumerate(found.steps):
            digest, arguments = "", step.arguments
            if step.tool in registry and not step.inquiry_source:
                # The engine's own executor of that name runs it, and takes what it names.
                adapter = registry[step.tool]
                arguments = {name: value for name, value in arguments.items() if name in inspect.signature(adapter).parameters}
                scope = getattr(adapter, "effect_scope", None)
            else:
                try:
                    contract = registered_operation_contract(step.tool, catalog[step.tool], arguments, goal, inquiry_source=step.inquiry_source)
                except (TypeError, ValueError):
                    return open_plan("The operation inputs could not be retained for execution.")
                digest, scope = contract.digest, contract.effect_scope
            # As her scopes are ranked, what only reports ("status", her clock) does no more than reading does.
            if (len(found.steps) > 1 or without) and not within_scope(scope, "read_only"):
                return open_plan("This set includes an effect that needs its own operation.")
            steps.append(TaskStep(
                f"{plan_id}_s{index}", step.said, step.tool, arguments, _what_it_has_to_come_to(scope),
                depends_on=[f"{plan_id}_s{before}" for before in step.after], bound_operation_digest=digest,
                result_bindings={name: ResultBinding(f"{plan_id}_s{giver}", given, step.put_in.get(name, ""))
                                 for name, (giver, given) in step.takes.items()},
                asked=step.said, inquiry_source=step.inquiry_source,
            ))
        return TaskPlan(plan_id, goal, steps, "", context=admitted)

    def _build_bound_operation_plan(self, goal: str, plan_id: str, context: dict[str, Any] | None) -> TaskPlan | None:
        """Compile complete registered clauses against current declared operation contracts."""
        from core.agency.task_documented_computation import calculation_contract
        from core.cognition.documented_composition import LinkedReading, linked_computation_plan, references_result
        from core.cognition.inquiry_sources import share_inquiry_sources
        from core.cognition.invoking_herself import discoverable_skills, share_registered_argument_schemas
        from core.cognition.operation_requests import (
            OperationReading,
            has_operation_prerequisite,
            operation_clauses,
            read_operations,
            registered_operation_contract,
        )
        from core.cognition.registered_inquiries import read_registered_inquiries
        from core.cognition.what_each_input_is import share_held_observations
        from core.runtime.pending_arguments import PendingArguments

        from .autonomous_task_engine import StepStatus, TaskPlan, TaskStep

        admitted = dict(context or {})

        def open_plan(reason: str) -> TaskPlan:
            return TaskPlan(plan_id, goal, [], "", context={**admitted, "unbound_result": reason})

        def read_part(part: str) -> list[OperationReading]:
            exact = read_operations(part, catalog)
            if exact:
                return exact
            inquiries = read_registered_inquiries(part, catalog, include_default_source=False)
            return [OperationReading(
                name, registration, "source read", "read_only", args,
                gap if isinstance(gap, str) else gap.question,
                pending=gap if isinstance(gap, PendingArguments) else None, inquiry_source=source,
            ) for name, registration, source, args, gap in inquiries]

        with share_registered_argument_schemas(), share_held_observations(), share_inquiry_sources():
            catalog = dict(discoverable_skills())
            clauses = operation_clauses(goal)
            if clauses is not None and clauses.denied:
                return None
            if clauses is None and has_operation_prerequisite(goal):
                return open_plan("The requested operation needs a verified prerequisite.")
            parts = clauses.parts if clauses is not None else (goal,)
            if len(parts) > self.MAX_STEPS:
                groups = ()
            elif clauses is not None and references_result(goal) and (linked := linked_computation_plan(clauses, catalog)):
                parts = tuple(part for part, _ in linked)
                groups = tuple([item] for _, item in linked)
                clauses = None  # Linked computations already carry execution indices.
            else:
                groups = tuple(read_part(part) for part in parts)
                if references_result(goal) and any(item.effect_scope == "pure_compute" for item in groups[0]):
                    return open_plan("A requested result could not be matched to its declared input.")
        if groups and not any(groups):
            return None

        if not groups:
            return open_plan("This request exceeds the plan's operation limit.")
        steps = []
        open_steps = set()
        current = discoverable_skills()
        for index, group in enumerate(groups):
            step_id = f"{plan_id}_s{index}"
            dependencies = [steps[prior].step_id for prior in clauses.dependencies(index)] if clauses is not None else []
            if not group:
                steps.append(TaskStep(
                    step_id, "Identify the requested operation", "", {}, "", depends_on=dependencies,
                    asked=parts[index], status=StepStatus.SKIPPED,
                    error="No registered operation could be bound to this request.",
                ))
                open_steps.add(step_id)
                continue
            if len(group) != 1:
                return open_plan("Which operation should run?")
            reading, = group
            if reading.arguments is None or reading.effect_scope is None or reading.pending is not None:
                detail = reading.pending.question if reading.pending is not None else reading.gap
                detail = detail or "The registered operation still needs an observed input."
                if len(groups) == 1 or (reading.pending is None and not reading.inquiry_source):
                    return open_plan(detail)
                steps.append(TaskStep(
                    step_id, f"Clarify the {reading.operation} operation", "", {}, "",
                    depends_on=dependencies, asked=parts[index], status=StepStatus.SKIPPED, error=detail,
                ))
                open_steps.add(step_id)
                continue
            if (current.get(reading.name) is not reading.registration
                    or (reading.name in self._tool_registry and not reading.inquiry_source)):
                return open_plan("The operation's registered implementation could not be established.")
            try:
                contract = registered_operation_contract(
                    reading.name, reading.registration, reading.arguments, goal, inquiry_source=reading.inquiry_source,
                )
            except (TypeError, ValueError):
                return open_plan("The operation inputs could not be retained for execution.")
            if len(groups) > 1 and contract.effect_scope not in {"read_only", "pure_compute"}:
                return open_plan("This set includes an effect that needs its own operation.")
            step = TaskStep(
                step_id, f"Perform the observed {reading.operation} operation", reading.name,
                reading.arguments, _what_it_has_to_come_to(contract.effect_scope),
                depends_on=dependencies, bound_operation_digest=contract.digest,
                inquiry_source=reading.inquiry_source, asked=parts[index],
            )
            if isinstance(reading, LinkedReading):
                step.depends_on = [steps[prior].step_id for prior in reading.prerequisites]
                step.result_bindings = {key: ResultBinding(steps[prior].step_id, output)
                                        for key, prior, output in reading.inputs}
                step.calculation_output = reading.output
                try:
                    step.bound_operation_digest = calculation_contract(plan_id, goal, step, reading.registration)
                except (TypeError, ValueError):
                    return open_plan("The calculation's input or output declaration changed.")
            steps.append(step)
            if open_steps.intersection(dependencies):
                open_steps.add(step_id)
        if len(open_steps) == len(steps):
            return open_plan(next(step.error for step in steps if step.error))
        return TaskPlan(plan_id, goal, steps, "", context=admitted)
