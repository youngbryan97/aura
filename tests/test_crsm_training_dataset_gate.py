"""Tests for CRSM capture ingestion into the LoRA training corpus."""
from __future__ import annotations

import hashlib
import json

from training.build_dataset_v3 import build_crsm_experience_examples, parse_crsm_capture_text


def test_parse_crsm_capture_accepts_chat_template_pair():
    pair = parse_crsm_capture_text(
        "<|im_start|>user\nWhat did you notice?<|im_end|>\n"
        "<|im_start|>assistant\nI noticed a mismatch and corrected it.<|im_end|>"
    )

    assert pair == ("What did you notice?", "I noticed a mismatch and corrected it.")


def test_crsm_experience_gate_rejects_internal_control_captures(tmp_path):
    dataset = tmp_path / "lora_dataset.jsonl"
    rows = [
        {
            "text": (
                "User: Will-approved self-reflection\n"
                "Aura: <thought>\nSelf-reflection accepted as a plasticity signal.\n</thought>"
            )
        },
        {
            "text": (
                "<|im_start|>user\nWhat did you learn from the failed desktop task?<|im_end|>\n"
                "<|im_start|>assistant\nI learned to verify the focused field before typing, then confirm the artifact landed in the requested app.<|im_end|>"
            )
        },
        {
            "text": (
                "<|im_start|>user\nWhat did you learn from the failed desktop task?<|im_end|>\n"
                "<|im_start|>assistant\nI learned to verify the focused field before typing, then confirm the artifact landed in the requested app.<|im_end|>"
            )
        },
    ]
    dataset.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")

    examples, manifest = build_crsm_experience_examples(
        dataset,
        max_examples=10,
        system_variants=["system"],
    )

    assert len(examples) == 1
    assert manifest["source_lines"] == 3
    assert manifest["source_sha256"] == hashlib.sha256(dataset.read_bytes()).hexdigest()
    assert manifest["accepted"] == 1
    assert manifest["deduplicated"] == 1
    assert manifest["rejected_by_reason"]["internal_control_capture"] == 1
    assert examples[0]["messages"][1]["content"] == "What did you learn from the failed desktop task?"
    assert "verify the focused field" in examples[0]["messages"][2]["content"]


def test_replacing_the_capture_file_during_ingestion_discards_partial_examples(tmp_path, monkeypatch):
    from training import build_dataset_v3

    dataset = tmp_path / "lora_dataset.jsonl"
    dataset.write_text(json.dumps({
        "text": "User: Can you check the calibration?\nAura: I verified the calibrated value from the trace.",
    }) + "\n")
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_text('{"text": "a different source"}\n')
    parse = build_dataset_v3.parse_crsm_capture_text

    def replace_after_observation(text):
        pair = parse(text)
        replacement.replace(dataset)
        return pair

    monkeypatch.setattr(build_dataset_v3, "parse_crsm_capture_text", replace_after_observation)
    examples, manifest = build_crsm_experience_examples(dataset)
    assert examples == [] and manifest["accepted"] == 0
    assert manifest["rejected_by_reason"] == {"read_error": 1}
    assert "source_sha256" not in manifest


def test_train_and_fuse_marks_crsm_consumed_only_from_current_manifest(tmp_path, monkeypatch):
    import core.consciousness.crsm_loop_monitor as crsm_module
    from training import train_and_fuse

    dataset = tmp_path / "lora_dataset.jsonl"
    dataset.write_text("{}\n{}\n{}\n", encoding="utf-8")
    dataset_bytes = dataset.read_bytes()
    manifest = tmp_path / "crsm_integration_manifest.json"
    # The gate verifies manifest CURRENCY cryptographically: sha256 + size +
    # line count must match the live dataset, not merely its mtime — a stale
    # manifest must never mark fresh captures consumed.
    manifest.write_text(
        json.dumps(
            {
                "source_lines": 3,
                "source_size": len(dataset_bytes),
                "source_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
                "source_mtime": dataset.stat().st_mtime,
                "accepted": 2,
            }
        ),
        encoding="utf-8",
    )
    fused = tmp_path / "Aura-32B-test"
    fused.mkdir()
    calls = []

    class FakeMonitor:
        def mark_dataset_consumed(self, **kwargs):
            calls.append(kwargs)
            return True

    monkeypatch.setattr(train_and_fuse, "CRSM_DATASET", dataset)
    monkeypatch.setattr(train_and_fuse, "CRSM_INTEGRATION_MANIFEST", manifest)
    monkeypatch.setattr(crsm_module, "get_crsm_loop_monitor", lambda: FakeMonitor())

    train_and_fuse.mark_crsm_loop_consumed_after_training(fused)

    assert calls == [
        {
            "model_path": str(fused),
            "lines_consumed": 3,
            "accepted_lines": 2,
            "rejected_lines": 1,
            "manifest_path": str(manifest),
            "source": "training.train_and_fuse",
            "expected_dataset_sha256": hashlib.sha256(dataset_bytes).hexdigest(),
        }
    ]
