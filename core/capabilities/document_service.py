"""core/capabilities/document_service.py — Programmatic Document Creation
==========================================================================
Creates text, Markdown, PDF, and simple DOCX files directly WITHOUT
depending on any UI application.

This is the fallback layer: if app-based export fails (e.g., Notes can't
export PDF), Aura can still create the artifact programmatically and
explain the fallback honestly.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional

from core.container import ServiceContainer
from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.file_observation import observe_regular_file
from core.runtime.file_write_gateway import get_file_write_gateway
from core.runtime.subprocess_gateway import get_subprocess_gateway

logger = logging.getLogger("Aura.DocumentService")


def _escape_xml(text: str) -> str:
    """Escape for reportlab's mini-markup, which parses paragraphs as XML."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _pdf_envelope(prefix: bytes, suffix: bytes) -> bool:
    return prefix.startswith(b"%PDF-") and suffix.rstrip().endswith(b"%%EOF")


class DocumentService:
    """Programmatic document creation — does NOT depend on UI apps.

    Usage:
        svc = get_document_service()
        success = await svc.create_pdf("/path/to/doc.pdf", "Title", "Body text")
    """

    def __init__(self) -> None:
        self._started = False
        self._created_count = 0
        self._health = ComponentHealth(None, "no document write has been verified yet")

    async def start(self) -> None:
        if self._started:
            return
        ServiceContainer.register_instance("document_service", self, required=False)
        self._started = True
        logger.info("DocumentService ONLINE")

    async def create_text(self, path: str, content: str) -> bool:
        """Create a plain text file atomically."""
        return await self._publish(Path(path), content.encode("utf-8"), source="create_text")

    async def _publish(self, path: Path, payload: bytes, *, source: str) -> bool:
        def verify_payload() -> int:
            observed = observe_regular_file(path, max_bytes=len(payload))
            if observed.size != len(payload) or observed.sha256 != hashlib.sha256(payload).hexdigest():
                raise OSError("published document differs from the bytes produced for it")
            return observed.size

        try:
            path = path.expanduser()
            await get_file_write_gateway().write_bytes_async(path, payload, source=f"document_service.{source}")
            size = await asyncio.to_thread(verify_payload)
        except (OSError, RuntimeError, ValueError) as exc:
            self._health = ComponentHealth(None, "the latest document publication could not be verified").at_sample()
            record_degradation(f"document_service.{source}", exc)
            return False

        self._created_count += 1
        self._health = ComponentHealth(1.0, "published document bytes were verified").at_sample()
        logger.info("Published %s (%d verified bytes)", path.name, size)
        return True

    async def create_markdown(self, path: str, content: str, title: str = "",
                               metadata: Optional[Dict[str, str]] = None) -> bool:
        """Create a Markdown file with optional YAML frontmatter."""
        try:
            parts = []
            if title or metadata:
                parts.append("---")
                if title:
                    parts.append(f"title: \"{title}\"")
                parts.append(f"date: {time.strftime('%Y-%m-%d %H:%M')}")
                if metadata:
                    for k, v in metadata.items():
                        parts.append(f"{k}: \"{v}\"")
                parts.append("---\n")

            if title and not content.startswith("#"):
                parts.append(f"# {title}\n")

            parts.append(content)
            full_content = "\n".join(parts)
            return await self.create_text(path, full_content)
        except (OSError, RuntimeError) as e:
            record_degradation("document_service.markdown", e)
            return False

    async def create_pdf(self, path: str, title: str, body: str,
                         sources: Optional[List[Dict[str, str]]] = None) -> bool:
        """Verify a PDF renderer's output before publishing to the requested path."""
        for render in (self._render_fpdf, self._render_reportlab):
            try:
                payload = await asyncio.to_thread(render, title, body, sources)
                if not _pdf_envelope(payload[:16], payload[-1024:]):
                    raise ValueError("renderer produced no complete PDF envelope")
            except ImportError:
                continue
            except (AttributeError, OSError, RuntimeError, TypeError, ValueError) as exc:
                record_degradation("document_service.pdf_render", exc)
                continue
            return await self._publish(Path(path), payload, source="create_pdf")

        self._health = ComponentHealth(None, "no PDF renderer produced a verified envelope").at_sample()
        return False

    @staticmethod
    def _render_fpdf(title: str, body: str, sources: Optional[List[Dict[str, str]]]) -> bytes:
        from fpdf import FPDF

        pdf = FPDF()
        pdf.set_auto_page_break(auto=True, margin=15)
        pdf.add_page()

        # Title
        pdf.set_font("Helvetica", "B", 16)
        pdf.cell(0, 10, title, ln=True, align="C")
        pdf.ln(5)

        # Date
        pdf.set_font("Helvetica", "I", 10)
        pdf.cell(0, 6, f"Generated: {time.strftime('%Y-%m-%d %H:%M')}", ln=True, align="C")
        pdf.ln(10)

        # Body
        pdf.set_font("Helvetica", "", 11)
        # Handle unicode by encoding to latin-1 with replacement
        safe_body = body.encode("latin-1", errors="replace").decode("latin-1")
        for paragraph in safe_body.split("\n\n"):
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            # Check if it's a heading
            if paragraph.startswith("#"):
                level = min(len(paragraph) - len(paragraph.lstrip("#")), 4)
                heading_text = paragraph.lstrip("# ").strip()
                pdf.set_font("Helvetica", "B", max(11, 16 - level * 2))
                pdf.cell(0, 8, heading_text, ln=True)
                pdf.set_font("Helvetica", "", 11)
            else:
                pdf.multi_cell(0, 6, paragraph)
            pdf.ln(3)

        # Sources
        if sources:
            pdf.ln(5)
            pdf.set_font("Helvetica", "B", 12)
            pdf.cell(0, 8, "Sources", ln=True)
            pdf.set_font("Helvetica", "", 10)
            for i, src in enumerate(sources, 1):
                source_title = src.get("title", "Untitled")
                source_url = src.get("url", "")
                safe_title = source_title.encode("latin-1", errors="replace").decode("latin-1")
                safe_url = source_url.encode("latin-1", errors="replace").decode("latin-1")
                pdf.cell(0, 5, f"[{i}] {safe_title}", ln=True)
                if source_url:
                    pdf.set_text_color(0, 0, 200)
                    pdf.cell(0, 5, f"    {safe_url}", ln=True)
                    pdf.set_text_color(0, 0, 0)

        # File hash in metadata
        pdf.set_font("Helvetica", "I", 8)
        pdf.ln(5)
        content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
        pdf.cell(0, 4, f"Content hash: {content_hash}", ln=True)

        payload = pdf.output(dest="S")
        if isinstance(payload, str):
            pdf_bytes = payload.encode("latin-1", errors="replace")
        else:
            pdf_bytes = bytes(payload)
        return pdf_bytes

    @staticmethod
    def _render_reportlab(title: str, body: str, sources: Optional[List[Dict[str, str]]]) -> bytes:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

        buffer = BytesIO()
        doc = SimpleDocTemplate(buffer, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []

        story.append(Paragraph(_escape_xml(title), styles["Title"]))
        story.append(Spacer(1, 12))
        story.append(Paragraph(
            f"Generated: {time.strftime('%Y-%m-%d %H:%M')}",
            styles["Italic"],
        ))
        story.append(Spacer(1, 20))

        for para in body.split("\n\n"):
            para = para.strip()
            if para:
                # Basic markdown heading detection
                if para.startswith("#"):
                    heading = para.lstrip("# ").strip()
                    story.append(Paragraph(_escape_xml(heading), styles["Heading2"]))
                else:
                    # Escape XML special chars
                    safe = _escape_xml(para)
                    story.append(Paragraph(safe, styles["Normal"]))
                story.append(Spacer(1, 6))

        # Sources. The fpdf2 branch above has always rendered these; this
        # one silently dropped them, so on any host without fpdf2 a cited
        # synthesis produced a PDF with no citations — and create_pdf still
        # returned True, so nothing upstream could tell. A synthesis that
        # cannot show its sources is a different document than the one that
        # was asked for.
        if sources:
            story.append(Spacer(1, 12))
            story.append(Paragraph("Sources", styles["Heading2"]))
            for i, src in enumerate(sources, 1):
                source_title = _escape_xml(str(src.get("title", "") or "Untitled"))
                source_url = _escape_xml(str(src.get("url", "") or ""))
                entry = f"[{i}] {source_title}"
                if source_url:
                    entry += f'<br/><font color="blue">{source_url}</font>'
                story.append(Paragraph(entry, styles["Normal"]))
                story.append(Spacer(1, 4))

        story.append(Spacer(1, 12))
        content_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
        story.append(Paragraph(f"Content hash: {content_hash}", styles["Italic"]))

        doc.build(story)
        return buffer.getvalue()

    async def verify(self, path: str) -> Dict[str, Any]:
        """Observe the current stable artifact off the event loop."""
        try:
            p = Path(path).expanduser()
            current = await asyncio.to_thread(observe_regular_file, p)
        except FileNotFoundError:
            return {"valid": False, "error": "File not found"}
        except (OSError, RuntimeError, ValueError) as exc:
            return {"valid": False, "error": str(exc)}
        if not current.size:
            return {"valid": False, "error": "File is empty"}

        is_pdf = p.suffix.lower() == ".pdf" and _pdf_envelope(current.prefix, current.suffix)
        if p.suffix.lower() == ".pdf" and not is_pdf:
            return {"valid": False, "error": "No complete PDF envelope", "is_pdf": False}
        return {
            "valid": True,
            "path": str(p),
            "size_bytes": current.size,
            "hash": current.sha256[:16],
            "is_pdf": is_pdf,
            "suffix": p.suffix,
        }

    async def open_preview(self, path: str) -> bool:
        """Open a document for preview using macOS 'open' command."""
        try:
            proc = await get_subprocess_gateway().spawn_async(
                ["open", path],
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
                source="document_service.open_preview",
                accelerator_capability="none",
            )
            await asyncio.wait_for(proc.wait(), timeout=5.0)
            return proc.returncode == 0
        # not a failure: an open that will not run, or will not finish inside five
        # seconds, did not open the preview.
        except (OSError, asyncio.TimeoutError):
            return False

    def get_status(self) -> Dict[str, Any]:
        return {"created_count": self._created_count}

    def observe_health(self) -> ComponentHealth:
        return self._health


_instance: Optional[DocumentService] = None


def get_document_service() -> DocumentService:
    global _instance
    if _instance is None:
        _instance = DocumentService()
    return _instance


__all__ = ["DocumentService", "get_document_service"]
