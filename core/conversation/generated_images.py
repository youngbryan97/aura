"""Carry saved pictures as receipt data, independently of any prose in a reply."""
from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_ADDRESS = re.compile(r"/data/generated_images/gen_[A-Za-z0-9_-]{1,180}\.png")


def generated_image(way: str, found: object) -> str:
    """Admit only the local address of a verified image generation."""
    from core.runtime.skill_contract import SkillExecutionResult
    from core.runtime.tool_result_contracts import tool_execution_outcome

    if way != "image_gen":
        return ""
    if isinstance(found, SkillExecutionResult):
        if (found.skill != way or not found.receipt_id or not found.verification_evidence
                or tool_execution_outcome(found) != "ok"):
            return ""
        found = found.output
    if (not isinstance(found, Mapping) or found.get("ok") is not True or found.get("type") != "image"
            or found.get("skill", way) != way or tool_execution_outcome(found) != "ok"
            or found.get("effect_verified") is not True or found.get("input_dispatched") is False
            or found.get("retry_safe") is True):
        return ""
    url = found.get("url")
    return url if isinstance(url, str) and _ADDRESS.fullmatch(url) else ""


def image_metadata(urls: object) -> dict[str, list[str]]:
    """Project only typed local image addresses, including after a restart."""
    if not isinstance(urls, (list, tuple)):
        return {}
    images = list(dict.fromkeys(url for url in urls if isinstance(url, str) and _ADDRESS.fullmatch(url)))
    return {"generated_images": images} if images else {}


def work_images(remarks: list[dict[str, Any]], work_id: object) -> dict[str, dict[str, list[str]]]:
    """Index by occurrence so unrelated or reordered messages cannot inherit a picture."""
    if not work_id:
        return {}
    by_id = {item["id"]: data["generated_images"] for item in remarks
             if item.get("from_work") and item.get("id") and item.get("work_subject_id") == work_id
             and (data := image_metadata(item.get("generated_images")))}
    return {"said_after_images": by_id} if by_id else {}
