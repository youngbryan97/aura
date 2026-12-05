"""core/adaptation/finetune_pipe.py - LoRA Synthetic Data Pipe

This module hooks into the event bus to listen for successful task executions,
extracts the reasoning trajectory, and writes it to a JSONL dataset in Alpaca/ShareGPT format.
This allows Aura to generate her own active-learning data for future fine-tuning.
"""
from core.runtime.atomic_writer import interprocess_file_lock
from core.runtime.numeric_guards import is_finite_number, unit_float

from core.runtime.errors import record_degradation
from core.runtime.file_write_gateway import get_file_write_gateway
import hashlib
import json
import logging
import asyncio
from typing import Dict, Any, List
from pathlib import Path

logger = logging.getLogger("Aura.FinetunePipe")
DATASET_CAPACITY = 1000

class FinetunePipe:
    """Listens for successful events and writes them to a JSONL dataset."""

    def __init__(self, data_dir: str = "data/synthetic_training"):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.dataset_path = self.data_dir / "lora_dataset.jsonl"
        self._batch: List[Dict[str, Any]] = []
        self._flush_lock = asyncio.Lock()
        # AUDIT-FIX: each entry carries a quality_score for priority rotation
        
    def _format_text_prompt(self, instruction: str, input_context: str, output: str) -> Dict[str, str]:
        """Formats the trace into the standard 'text' field format for MLX-LM."""
        prompt = f"User: {instruction}\n"
        if input_context:
            prompt += f"Context: {input_context}\n"
        prompt += f"Aura: {output}"
        return {"text": prompt}

    @staticmethod
    def _compute_quality_score(reasoning: str, final_action: str) -> float:
        """Heuristic quality score [0, 1] for a training sample.

        AUDIT-FIX: Rotation uses quality scores, not chronological order.
        Higher = better sample to retain.
        """
        score = 0.5
        # Length heuristic: longer reasoning = richer supervision signal
        reasoning_len = len(reasoning.split())
        score += min(0.2, reasoning_len / 500.0)
        # Action specificity: JSON/code responses are more learnable
        if any(tok in final_action for tok in ["{", "```", "def ", "class ", "import "]):
            score += 0.15
        # Penalize very short outputs
        if len(final_action.strip()) < 20:
            score -= 0.2
        return max(0.0, min(1.0, score))

    async def register_success(
        self,
        task_description: str,
        context: str,
        reasoning: str,
        final_action: str,
        quality_score: float = -1.0,
        metadata: Dict[str, Any] | None = None,
    ):
        """Records a successful trace for future fine-tuning."""
        try:
            full_response = f"<thought>\n{reasoning}\n</thought>\n<action>\n{final_action}\n</action>"
            formatted_entry = self._format_text_prompt(
                instruction=task_description,
                input_context=context,
                output=full_response
            )
            # Attach quality score for priority rotation
            # CP126 (high): "Caller quality accepts non-finite and
            # out-of-range values." `quality_score < 0` is False for NaN, so
            # a NaN skipped the heuristic fallback AND became the stored
            # score — and rotation sorts on it, where NaN compares False
            # against everything and pins a sample at one end of the
            # priority order permanently.
            if not is_finite_number(quality_score) or quality_score < 0:
                quality_score = self._compute_quality_score(reasoning, final_action)
            quality_score = unit_float(quality_score, default=0.0)
            formatted_entry["_quality"] = round(quality_score, 4)
            if metadata:
                formatted_entry["_meta"] = metadata

            self._batch.append(formatted_entry)
            logger.info("FinetunePipe: Captured trace for '%s' (quality=%.2f).", task_description[:30], quality_score)
            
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
            key = hashlib.sha256(json.dumps([task, prompt, answer], ensure_ascii=False).encode()).hexdigest()
            entry = self._format_text_prompt(prompt, "", answer)
            entry.update(_quality=1.0, _meta={"verified_reasoning_sample_id": key, "task_type": task})
            entries.append(entry)
        return await asyncio.to_thread(self._commit_entries, entries)

    def _commit_entries(self, added: list[dict[str, Any]]) -> int:
        """Publish a complete dataset revision with stable verified identities."""
        from core.governance_context import local_internal_governed_scope

        def sample_id(row: dict[str, Any]) -> str:
            meta = row.get("_meta")
            return str(meta.get("verified_reasoning_sample_id") or "") if isinstance(meta, dict) else ""

        path = self.dataset_path
        wanted = {key for row in added if (key := sample_id(row))}
        with interprocess_file_lock(path.with_name(f".{path.name}.lock")):
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except FileNotFoundError:
                lines = []
            entries: list[tuple[str, float, str]] = []
            seen = set()
            for line in [*lines, *(json.dumps(row, ensure_ascii=False) for row in added)]:
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    parsed = None
                row = parsed if isinstance(parsed, dict) else {}
                key = sample_id(row)
                if key in seen:
                    continue
                if key:
                    seen.add(key)
                quality = row.get("_quality")
                score = unit_float(quality, default=0.5) if is_finite_number(quality) else 0.5
                entries.append((key, score, line))
            if len(entries) > DATASET_CAPACITY:
                entries.sort(key=lambda entry: (entry[0] in wanted, entry[1]), reverse=True)
                entries = entries[:DATASET_CAPACITY]
            if not wanted <= {key for key, _, _ in entries}:
                raise ValueError("verified reasoning cohort exceeds the durable dataset capacity")
            with local_internal_governed_scope("adaptation.finetune_pipe.dataset"):
                get_file_write_gateway().write_text(
                    path, "".join(line + "\n" for _, _, line in entries),
                    source="adaptation.finetune_pipe.dataset",
                )
        return len(added)

    async def flush(self) -> None:
        async with self._flush_lock:
            batch = self._batch.copy()
            if not batch:
                return
            cancelled = False
            write = asyncio.create_task(asyncio.to_thread(self._commit_entries, batch))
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
        # Base directory resolution
        base = Path(__file__).resolve().parent.parent.parent
        _pipe_instance = FinetunePipe(data_dir=str(base / "data" / "synthetic_training"))
    return _pipe_instance
