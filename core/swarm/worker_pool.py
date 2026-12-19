"""core/swarm/worker_pool.py — Swarm Worker Pool & Sandboxing.

Routes requests to supported worker implementations:
  Research, Code, Verifier, Browser, Embedding, Simulation, Document, Test-runner, Critic.
Workers return findings with the scope of the check that produced them.
"""
from __future__ import annotations

import ast
import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from core.governance_context import GovernanceViolation
from core.runtime.errors import record_degradation

logger = logging.getLogger("Aura.WorkerPool")


class WorkerType(StrEnum):
    RESEARCH = "research"
    CODE = "code"
    VERIFIER = "verifier"
    BROWSER = "browser"
    EMBEDDING = "embedding"
    SIMULATION = "simulation"
    DOCUMENT = "document"
    TEST_RUNNER = "test_runner"
    CRITIC = "critic"


@dataclass
class WorkerProposal:
    worker_id: str
    worker_type: WorkerType
    proposal_content: str
    evidence: dict[str, Any]
    requires_authorization: bool = True


class SandboxedWorker:
    """Run a worker implementation and return its observed disposition."""

    def __init__(self, worker_id: str, worker_type: WorkerType) -> None:
        self.worker_id = worker_id
        self.worker_type = worker_type

    async def execute_task(self, task_payload: dict[str, Any]) -> WorkerProposal:
        """Use the registered subsystem for the requested worker type."""
        logger.info("Worker [%s:%s] running sandbox job...", self.worker_type, self.worker_id)

        from core.container import ServiceContainer

        # 1. request allocation from CloudBody
        cloud_body = ServiceContainer.get("cloud_body", default=None)
        if cloud_body and self.worker_type in {WorkerType.TEST_RUNNER, WorkerType.RESEARCH, WorkerType.CODE}:
            try:
                # Provision a virtual core
                cloud_body.request_compute_node(
                    resource_type="worker_node",
                    cores=1,
                    max_duration_hours=0.01,
                )
            except (AttributeError, RuntimeError, TypeError, ValueError) as e:
                record_degradation("worker_pool", e, action="continued worker execution after cloud allocation was unavailable")
                logger.debug("CloudBody allocation skipped: %s", e)

        # 2. execute task using real subsystems
        proposal_text = f"The {self.worker_type} worker has no check for this task."
        evidence_data: dict[str, Any] = {"status": "unavailable"}

        if self.worker_type == WorkerType.TEST_RUNNER:
            from core.factory.test_runner import TestRunner
            tester = TestRunner()
            repo_path = task_payload.get("repo_path", ".")
            test_command = task_payload.get("test_command", "python -m pytest --tb=short -q")
            test_res = await tester.run_tests(repo_path, test_command=test_command)
            if "return_code" in test_res:
                proposal_text = f"Test execution completed. Passed: {test_res.get('passed', 0)}, Failed: {test_res.get('failed', 0)}."
            else:
                proposal_text = "The test run did not return a result."
            evidence_data = test_res

        elif self.worker_type == WorkerType.CRITIC:
            from core.factory.regression_guard import RegressionGuard

            proposal = task_payload.get("proposal")
            if isinstance(proposal, str) and proposal.strip() and len(proposal) <= 100_000:
                syntax_valid = True
                try:
                    ast.parse(proposal)
                except (SyntaxError, ValueError, RecursionError):
                    syntax_valid = False
                report = await RegressionGuard().run_checks(".", [{"patch": proposal, "syntax_valid": syntax_valid}])
                proposal_text = f"Static Python checks found {report['regressions_found']} issues."
                evidence_data = {"status": "checked", "scope": "python_syntax_and_configured_static_checks", **report}

        elif self.worker_type == WorkerType.RESEARCH:
            from core.world.connectors.web_connector import WebConnector
            connector = WebConnector()
            try:
                news = await connector.fetch_news(task_payload.get("query", "Aura"))
                proposal_text = f"Research completed for query: {task_payload.get('query', 'Aura')}"
                evidence_data = {"status": "observed", "news": news}
            except GovernanceViolation:
                raise
            except (AttributeError, LookupError, RuntimeError, TypeError, ValueError) as e:
                record_degradation("worker_pool", e, action="used research fallback after web connector failed")
                logger.warning("Research worker failed to fetch news: %s", e)

        elif self.worker_type == WorkerType.CODE:
            from core.factory.code_writer import CodeWriter
            writer = CodeWriter()
            try:
                patch_res = await writer.write_patch(task_payload.get("change", {}), task_payload.get("repo_path", "."))
                if patch_res.get("patch"):
                    proposal_text = f"Drafted code patch for module {patch_res['module']}."
                evidence_data = patch_res
            except (AttributeError, RuntimeError, TypeError, ValueError, OSError) as e:
                record_degradation("worker_pool", e, action="used code fallback after code writer failed")
                logger.warning("Code worker failed to write patch: %s", e)

        return WorkerProposal(
            worker_id=self.worker_id,
            worker_type=self.worker_type,
            proposal_content=proposal_text,
            evidence=evidence_data,
            requires_authorization=True,
        )


class LocalWorkerPool:
    """Orchestrates parallel execution pools locally on the host machine."""

    def __init__(self, pool_size: int = 8) -> None:
        self.pool_size = pool_size
        self.active_workers: dict[str, SandboxedWorker] = {}

    async def run_worker_job(
        self,
        worker_type: WorkerType,
        task_payload: dict[str, Any],
    ) -> WorkerProposal:
        """Create, execute, and destroy a sandboxed worker job."""
        worker_id = f"worker_{worker_type}_{id(task_payload) % 1000}"
        worker = SandboxedWorker(worker_id, worker_type)
        self.active_workers[worker_id] = worker

        try:
            proposal = await worker.execute_task(task_payload)
            return proposal
        finally:
            self.active_workers.pop(worker_id, None)

    async def execute_all(self, tasks: list[Callable[[], Any]]) -> list[Any]:
        """Runs arbitrary thread-safe callables concurrently."""
        loop = asyncio.get_running_loop()
        futures = [loop.run_in_executor(None, t) for t in tasks]
        return await asyncio.gather(*futures)
