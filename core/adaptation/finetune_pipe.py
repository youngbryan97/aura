"""Collect reasoning samples under their actual admission status."""

from __future__ import annotations

from core.runtime.atomic_writer import interprocess_file_lock
from core.runtime.numeric_guards import is_finite_number, unit_float

from core.runtime.errors import record_degradation
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.state_ownership import state_root
from collections import deque
import hashlib
import json
import logging
import asyncio
from typing import Callable, Dict, Any, List
from pathlib import Path

logger = logging.getLogger("Aura.FinetunePipe")
DATASET_CAPACITY = 1000
_VERIFIED_SAMPLE_SCHEMA = "aura.verified_reasoning_sample.v1"


def verified_reasoning_path() -> Path:
    return state_root() / "data" / "synthetic_training" / "verified_reasoning.jsonl"


def _sample_id(task: str, text: str) -> str:
    return hashlib.sha256(json.dumps([task, text], ensure_ascii=False).encode()).hexdigest()


def _verified_id(row: Any) -> str:
    if not isinstance(row, dict) or row.get("_schema") != _VERIFIED_SAMPLE_SCHEMA:
        return ""
    meta, text = row.get("_meta"), row.get("text")
    task = meta.get("task_type") if isinstance(meta, dict) else None
    if not isinstance(task, str) or not task.strip() or not isinstance(text, str) or not text.strip():
        return ""
    key = _sample_id(task, text)
    return key if key == meta.get("verified_reasoning_sample_id") else ""


def _verified_rows(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    try:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if key := _verified_id(row):
                    rows[key] = row
    except FileNotFoundError:
        pass
    return rows


def verifier_domain_admitted(task_type: str) -> bool:
    """The current reliability admission of the verifier that produced an example."""
    from core.runtime.service_access import optional_service

    try:
        foundry = optional_service("verifier_foundry", default=None)
        if foundry is None:
            raise LookupError("verifier_foundry_unavailable")
        return foundry.domain_admitted(task_type).admitted is True
    except (LookupError, ImportError, AttributeError, RuntimeError, TypeError, ValueError) as exc:
        record_degradation("finetune_pipe", exc, severity="warning", action="held data without current verifier admission")
        return False


def verified_reasoning_examples(path: Path, *, admitted: Callable[[str], bool] | None = None) -> list[dict[str, str]]:
    """Return content-bound training rows from verifier domains still admitted to the run."""
    rows = _verified_rows(path).values()
    allowed = {task: admitted(task) for task in {row["_meta"]["task_type"] for row in rows}} if admitted is not None else None
    texts = dict.fromkeys(row["text"] for row in rows if allowed is None or allowed[row["_meta"]["task_type"]])
    return [{"text": text} for text in texts]


class FinetunePipe:
    """Retains proposals and publishes separately admitted reasoning examples."""

    def __init__(self, data_dir: str = "data/synthetic_training"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_path = self.data_dir / verified_reasoning_path().name
        self.candidates_path = self.data_dir / "reasoning_candidates.jsonl"
        self._batch: List[Dict[str, Any]] = []
        self._flush_lock = asyncio.Lock()

    def _format_text_prompt(self, instruction: str, input_context: str, output: str) -> Dict[str, str]:
        """Formats the trace into the standard 'text' field format for MLX-LM."""
        prompt = f"User: {instruction}\n"
        if input_context:
            prompt += f"Context: {input_context}\n"
        prompt += f"Aura: {output}"
        return {"text": prompt}

    async def register_success(
        self,
        task_description: str,
        context: str,
        reasoning: str,
        final_action: str,
        quality_score: float = -1.0,
        metadata: Dict[str, Any] | None = None,
    ):
        """Retain a candidate with its provenance for review."""
        try:
            full_response = f"<thought>\n{reasoning}\n</thought>\n<action>\n{final_action}\n</action>"
            formatted_entry = self._format_text_prompt(
                instruction=task_description,
                input_context=context,
                output=full_response
            )
            if is_finite_number(quality_score) and quality_score >= 0:
                formatted_entry["_reported_quality"] = unit_float(quality_score, default=0.0)
            if metadata:
                formatted_entry["_meta"] = metadata

            self._batch.append(formatted_entry)
            logger.info("FinetunePipe: Retained a candidate trace for review.")
            
            # Flush to disk if batch size > 5
            if len(self._batch) >= 5:
                await self.flush()
                
        except (RuntimeError, AttributeError, TypeError, ValueError) as e:
            record_degradation('finetune_pipe', e)
            logger.error("Failed to register success trace: %s", e)

    async def record_verified_reasoning(self, examples: list[dict[str, str]]) -> int:
        """Publish the admitted cohort and report its durable count."""
        if not examples:
            return 0
        entries = []
        for example in examples:
            task, prompt, answer = (example[key] for key in ("task_type", "prompt", "completion"))
            if not all(isinstance(part, str) and part.strip() for part in (task, prompt, answer)):
                raise ValueError("verified reasoning requires a task, prompt and answer")
            entry = self._format_text_prompt(prompt, "", answer)
            key = _sample_id(task, entry["text"])
            entry.update(_schema=_VERIFIED_SAMPLE_SCHEMA, _meta={"verified_reasoning_sample_id": key, "task_type": task})
            entries.append(entry)
        return await asyncio.to_thread(self._commit_entries, entries)

    def _commit_entries(self, added: list[dict[str, Any]]) -> int:
        """Publish a bounded dataset revision containing the entire admitted cohort."""
        from core.governance_context import local_internal_governed_scope

        path = self.dataset_path
        wanted = {_verified_id(row): row for row in added}
        if "" in wanted or len(wanted) > DATASET_CAPACITY:
            raise ValueError("verified reasoning cohort does not fit the durable dataset")
        with interprocess_file_lock(path.with_name(f".{path.name}.lock")):
            rows = _verified_rows(path)
            for key in wanted:
                rows.pop(key, None)
            rows.update(wanted)
            kept = list(rows.values())[-DATASET_CAPACITY:]
            with local_internal_governed_scope("adaptation.finetune_pipe.dataset"):
                get_file_write_gateway().write_text(
                    path, "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept),
                    source="adaptation.finetune_pipe.dataset",
                )
        return len(added)

    def _keep_candidates(self, added: list[dict[str, Any]]) -> None:
        from core.governance_context import local_internal_governed_scope

        path = self.candidates_path
        with interprocess_file_lock(path.with_name(f".{path.name}.lock")):
            try:
                with path.open(encoding="utf-8") as stream:
                    kept = deque(stream, maxlen=DATASET_CAPACITY)
            except FileNotFoundError:
                kept = deque(maxlen=DATASET_CAPACITY)
            kept.extend(json.dumps(row, ensure_ascii=False) + "\n" for row in added)
            with local_internal_governed_scope("adaptation.finetune_pipe.candidates"):
                get_file_write_gateway().write_text(path, "".join(kept), source="adaptation.finetune_pipe.candidates")

    async def flush(self) -> None:
        async with self._flush_lock:
            batch = self._batch.copy()
            if not batch:
                return
            cancelled = False
            write = asyncio.create_task(asyncio.to_thread(self._keep_candidates, batch))
            try:
                while not write.done():
                    try:
                        await asyncio.shield(write)
                    except asyncio.CancelledError:
                        cancelled = True
                write.result()
            except (OSError, RuntimeError, TypeError, ValueError) as exc:
                record_degradation("finetune_pipe", exc)
                logger.error("Failed to flush traces to disk: %s", exc)
            else:
                # A capture appended during the write belongs to the next batch.
                del self._batch[:len(batch)]
            if cancelled:
                raise asyncio.CancelledError


# Singleton instance
_pipe_instance = None

def get_finetune_pipe() -> FinetunePipe:
    global _pipe_instance
    if _pipe_instance is None:
        _pipe_instance = FinetunePipe(data_dir=str(verified_reasoning_path().parent))
    return _pipe_instance
