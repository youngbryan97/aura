"""core/self/mind_state_export.py — Mind State Export/Import
==================================================================
Export/import a mind state to a .aura-mind archive (ZIP of JSON).

**Read this before trusting a restore.** This module used to open by claiming
it exported "a complete mind state" and listing eight subsystems. It did not,
and could not. Every component was fetched behind ``hasattr(service, "...")``,
and for most of them the named method exists nowhere in the codebase:
``export_snapshot``, ``get_value_weights``, ``export_goals``,
``get_drive_state``, ``load_from_dict``, ``behavioral_scars`` and
``attachment_history`` were all fiction. A guard that is permanently False is
not a graceful degradation; it is a silent permanent no-op, and it reported
success.

Of nine advertised components, three could ever be written and one could ever
be read back. A restore-from-backup would have returned ``{"success": True}``
having reinstated a state vector and nothing else — no memory, no beliefs, no
values, no goals.

So capability is now **declared and probed**, never assumed:

* Each component names the service and the exact attributes it needs to export
  and to restore. If they are missing the component is reported ``unavailable``
  with the reason — in the manifest, in the return value, and in
  ``capability_report()`` — rather than vanishing.
* ``import_mind`` returns ``skipped`` for anything in the archive it cannot put
  back, so "restored" never silently means "partially restored".
* **Every** component is integrity-hashed. Three of nine used to be, and
  ``verify_integrity`` iterated only the hashes that existed and returned
  ``valid: True`` — so a tampered beliefs.json passed the tamper check. A
  component present in the archive with no hash is now *unverified*, which is
  not the same as valid.

``capability_report()`` is the machine-checkable version of the claim this
docstring used to make; ``tests/test_mind_state_export.py`` pins it, so the
list above cannot drift back into fiction.

Security: no private keys, API tokens, or stealth modules in export.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import stat
import time
import zipfile
import zlib
from dataclasses import dataclass, field
from io import BytesIO
from lzma import LZMAError
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from core.container import ServiceContainer
from core.runtime.component_health import ComponentHealth
from core.runtime.errors import record_degradation
from core.runtime.file_observation import observe_regular_file
from core.runtime.file_write_gateway import get_file_write_gateway

logger = logging.getLogger("Aura.MindStateExport")


_MAX_ARCHIVE_CONTENT = 256 * 1024 * 1024
_MAX_ARCHIVE_ENTRIES = 128
_MANIFEST_MEMBER = "manifest.json"


@dataclass(frozen=True)
class _ArchiveInspection:
    data: dict[str, dict[str, Any]] = field(default_factory=dict)
    checks: dict[str, dict[str, Any]] = field(default_factory=dict)
    unavailable: dict[str, str] = field(default_factory=dict)
    unverified: tuple[str, ...] = ()
    error: str = ""

    @property
    def valid(self) -> bool:
        return not self.error


def _file_stamp(info: os.stat_result) -> tuple[int, int, int]:
    return info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _inspect_archive(path: Path, *, for_import: bool) -> _ArchiveInspection:
    """Verify the manifest and each member from the same open archive."""
    try:
        canonical = path.resolve(strict=True)
        descriptor = os.open(canonical, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        with os.fdopen(descriptor, "rb") as file:
            initial = os.fstat(descriptor)
            if not stat.S_ISREG(initial.st_mode) or initial.st_size > _MAX_ARCHIVE_CONTENT:
                return _ArchiveInspection(error="The archive is outside the supported file size or type")
            with zipfile.ZipFile(file) as archive:
                result = _inspect_members(archive, for_import=for_import)
            if _file_stamp(os.fstat(descriptor)) != _file_stamp(initial):
                return _ArchiveInspection(error="The archive changed while it was being verified")
            return result
    except (OSError, ValueError, RuntimeError, EOFError, zipfile.BadZipFile, zlib.error, LZMAError) as exc:
        return _ArchiveInspection(error=f"Archive could not be read: {exc}")


def _inspect_members(archive: zipfile.ZipFile, *, for_import: bool) -> _ArchiveInspection:
    entries = archive.infolist()
    names = {entry.filename for entry in entries}
    if len(entries) != len(names):
        return _ArchiveInspection(error="The archive names a member more than once")
    if len(entries) > _MAX_ARCHIVE_ENTRIES or sum(e.file_size for e in entries) > _MAX_ARCHIVE_CONTENT:
        return _ArchiveInspection(error="The archive exceeds its entry or decoded size budget")
    if _MANIFEST_MEMBER not in names:
        return _ArchiveInspection(error="The archive has no manifest")

    manifest = json.loads(archive.read(_MANIFEST_MEMBER))
    if not isinstance(manifest, dict) or manifest.get("format") != "aura-mind":
        return _ArchiveInspection(error="The archive has an invalid mind-state manifest")
    components, integrity = manifest.get("components"), manifest.get("integrity")
    unavailable = manifest.get("unavailable", {})
    if (
        not isinstance(components, list)
        or any(not isinstance(name, str) or not name or Path(name).name != name for name in components)
        or len(components) != len(set(components)) or not isinstance(integrity, dict)
        or not isinstance(unavailable, dict)
        or any(not isinstance(reason, str) for reason in unavailable.values())
        or not set(components).isdisjoint(unavailable)
    ):
        return _ArchiveInspection(error="The archive manifest does not declare an unambiguous component set")

    by_member = {f"{name}.json": name for name in components}
    missing = by_member.keys() - names
    if missing:
        return _ArchiveInspection(error=f"Missing declared archive members: {', '.join(sorted(missing))}")
    unexpected = names - by_member.keys() - {_MANIFEST_MEMBER}
    if unexpected or integrity.keys() - set(components):
        return _ArchiveInspection(error="The archive members and integrity manifest disagree")

    checks, data, unverified = {}, {}, []
    failure = ""
    for member, name in by_member.items():
        expected = integrity.get(name)
        if not isinstance(expected, str) or len(expected) not in (16, 64):
            unverified.append(name)
            checks[name] = {"expected": expected, "actual": None, "ok": False}
            continue
        content = archive.read(member)
        actual = hashlib.sha256(content).hexdigest()[:len(expected)]
        verified = actual == expected
        checks[name] = {"expected": expected, "actual": actual, "ok": verified}
        if not verified:
            failure = f"Integrity check failed for {name}"
            continue
        document = json.loads(content)
        if not isinstance(document, dict):
            failure = f"The archive contains an invalid component object for {name}"
        elif for_import:
            data[name] = document
    if unverified:
        failure = f"Archive contains unverifiable component(s): {', '.join(sorted(unverified))}"
    return _ArchiveInspection(data, checks, unavailable, tuple(sorted(unverified)), failure)


@dataclass(frozen=True)
class Component:
    """One exportable slice of the mind, and what it actually needs to work.

    ``export_requires`` / ``restore_requires`` are the attribute names that must
    exist on the service. They are declared rather than discovered so that a
    missing one is a *reported* fact instead of a branch that never runs.
    """

    name: str
    service: str
    export: Callable[[Any], Optional[Dict]]
    export_requires: tuple[str, ...] = ()
    restore: Optional[Callable[[Any, Dict], None]] = None
    restore_requires: tuple[str, ...] = ()

    @property
    def filename(self) -> str:
        return f"{self.name}.json"

    def _missing(self, service: Any, required: tuple[str, ...]) -> tuple[str, ...]:
        return tuple(attr for attr in required if not hasattr(service, attr))

    def export_readiness(self, service: Any) -> tuple[bool, str]:
        if service is None:
            return False, f"service {self.service!r} is not registered"
        missing = self._missing(service, self.export_requires)
        if missing:
            return False, (
                f"{self.service} is missing {', '.join(missing)} — nothing to export"
            )
        return True, ""

    def restore_readiness(self, service: Any) -> tuple[bool, str]:
        if self.restore is None:
            return False, "no restore path is implemented for this component"
        if service is None:
            return False, f"service {self.service!r} is not registered"
        missing = self._missing(service, self.restore_requires)
        if missing:
            return False, f"{self.service} is missing {', '.join(missing)} — cannot restore"
        return True, ""


class MindStateExporter:
    """Export/import a mind state for portability.

    Usage:
        exporter = get_mind_state_exporter()
        await exporter.export_mind("/path/to/aura.aura-mind")
        await exporter.import_mind("/path/to/aura.aura-mind")

    Call ``capability_report()`` first if the answer matters: it says which
    components this instance can genuinely round-trip, and why the rest cannot.
    """

    # Files to NEVER include in exports (security)
    EXCLUDED_PATTERNS = [
        "api_key", "token", "secret", "password", "credential",
        "stealth", "propagation", "sec_ops", "malware",
        "network_recon", ".env", "private_key",
    ]

    def __init__(self) -> None:
        self._started = False
        self._health = ComponentHealth(None, "no mind-state archive has been observed")
        self._components = self._build_components()

    async def start(self) -> None:
        if self._started:
            return
        ServiceContainer.register_instance("mind_state_exporter", self, required=False)
        self._started = True
        logger.info("MindStateExporter ONLINE")

    # ------------------------------------------------------------------
    # The component table — the single place a component is declared
    # ------------------------------------------------------------------

    def _build_components(self) -> tuple[Component, ...]:
        return (
            Component(
                name="canonical_self",
                service="canonical_self",
                export=self._export_canonical_self,
                export_requires=("to_dict",),
                # load_from_dict does not exist on CanonicalSelf. Declared so
                # the gap is reported rather than silently skipped.
                restore=self._restore_canonical_self,
                restore_requires=("load_from_dict",),
            ),
            Component(
                name="substrate_state",
                service="conscious_substrate",
                export=self._export_substrate,
                export_requires=("get_state_summary", "get_state_vector", "get_state_dim"),
                restore=self._restore_substrate,
                restore_requires=("_state",),
            ),
            Component(
                name="memories",
                service="memory_system",
                export=self._export_memory,
                export_requires=("export_snapshot",),
                restore=self._restore_memory,
                restore_requires=("import_snapshot",),
            ),
            Component(
                name="beliefs",
                service="world_state",
                export=self._export_beliefs,
                export_requires=("_beliefs",),
                restore=self._restore_beliefs,
                restore_requires=("set_belief",),
            ),
            Component(
                name="values",
                service="heartstone",
                export=self._export_values,
                export_requires=("get_value_weights",),
                restore=self._restore_values,
                restore_requires=("set_value_weights",),
            ),
            Component(
                name="goals",
                service="goal_manager",
                export=self._export_goals,
                export_requires=("export_goals",),
                restore=self._restore_goals,
                restore_requires=("import_goals",),
            ),
            Component(
                name="drive_baselines",
                service="drive_engine",
                export=self._export_drives,
                export_requires=("get_drive_state",),
                restore=self._restore_drives,
                restore_requires=("set_drive_state",),
            ),
            Component(
                name="scars",
                service="canonical_self",
                export=self._export_scars,
                export_requires=("behavioral_scars",),
                restore=self._restore_scars,
                restore_requires=("behavioral_scars",),
            ),
            Component(
                name="attachments",
                service="canonical_self",
                export=self._export_attachments,
                export_requires=("attachment_history",),
                restore=self._restore_attachments,
                restore_requires=("attachment_history",),
            ),
        )

    @staticmethod
    def _service(name: str) -> Any:
        try:
            return ServiceContainer.get(name, default=None)
        # not a failure: no service here, so the caller falls back to its own default.
        except (ImportError, AttributeError, RuntimeError, KeyError):
            return None

    def capability_report(self) -> Dict[str, Any]:
        """What this instance can actually round-trip, and why the rest cannot.

        The machine-checkable replacement for a docstring that listed eight
        subsystems it could not move.
        """
        exportable: Dict[str, str] = {}
        restorable: Dict[str, str] = {}
        for component in self._components:
            service = self._service(component.service)
            ok, reason = component.export_readiness(service)
            if not ok:
                exportable[component.name] = reason
            ok, reason = component.restore_readiness(service)
            if not ok:
                restorable[component.name] = reason
        names = [c.name for c in self._components]
        return {
            "components": names,
            "can_export": [n for n in names if n not in exportable],
            "cannot_export": exportable,
            "can_restore": [n for n in names if n not in restorable],
            "cannot_restore": restorable,
            "round_trips": [
                n for n in names if n not in exportable and n not in restorable
            ],
        }

    async def export_mind(self, output_path: str) -> Dict[str, Any]:
        """Export a mind state to a .aura-mind archive.

        Unavailable components are named in the result and the manifest. They
        used to be omitted silently, which made a three-component archive
        indistinguishable from a nine-component one.
        """
        path = Path(output_path)

        manifest: Dict[str, Any] = {
            "version": "2.0",
            "format": "aura-mind",
            "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "exported_at_unix": time.time(),
            "components": [],
            "integrity": {},
            "unavailable": {},
        }

        buffer = BytesIO()
        decoded_size = 0
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
            for component in self._components:
                service = self._service(component.service)
                ready, reason = component.export_readiness(service)
                if not ready:
                    manifest["unavailable"][component.name] = reason
                    continue

                data = component.export(service)
                if data is None:
                    manifest["unavailable"][component.name] = (
                        "the service returned nothing to export"
                    )
                    continue

                content = json.dumps(data, indent=2, default=str).encode("utf-8")
                decoded_size += len(content)
                if decoded_size > _MAX_ARCHIVE_CONTENT:
                    return self._export_over_budget(path)
                zf.writestr(component.filename, content)
                manifest["components"].append(component.name)
                # Unconditional: a component written without a hash is one the
                # tamper check cannot see.
                manifest["integrity"][component.name] = hashlib.sha256(content).hexdigest()

            manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
            if decoded_size + len(manifest_bytes) > _MAX_ARCHIVE_CONTENT:
                return self._export_over_budget(path)
            zf.writestr(_MANIFEST_MEMBER, manifest_bytes)

        payload = buffer.getvalue()
        if len(payload) > _MAX_ARCHIVE_CONTENT:
            return self._export_over_budget(path)
        try:
            await get_file_write_gateway().write_bytes_async(path, payload, source="mind_state_export.export_mind")
            observed = await asyncio.to_thread(observe_regular_file, path, max_bytes=len(payload))
            if observed.sha256 != hashlib.sha256(payload).hexdigest() or observed.size != len(payload):
                raise OSError("Published mind-state bytes differ from the prepared archive")
        except (OSError, RuntimeError, ValueError) as exc:
            self._health = ComponentHealth(0.0, "mind-state export did not reach verified publication").at_sample()
            record_degradation("mind_state_export.export_mind", exc)
            return {"success": False, "path": str(path), "error": str(exc), "complete": False}
        self._observe_archive(len(manifest["components"]), "mind_state_export.export_mind")
        size = observed.size

        logger.info(
            "Mind state exported: %s (%d of %d components, %d bytes)",
            path.name, len(manifest["components"]), len(self._components), size,
        )
        if manifest["unavailable"]:
            logger.warning(
                "Mind state export omitted %d component(s): %s",
                len(manifest["unavailable"]),
                "; ".join(f"{k}: {v}" for k, v in manifest["unavailable"].items()),
            )
        return {
            "success": True,
            "path": str(path),
            "size_bytes": size,
            "components": manifest["components"],
            "unavailable": manifest["unavailable"],
            "complete": not manifest["unavailable"],
        }

    def _export_over_budget(self, path: Path) -> dict[str, Any]:
        error = "The prepared archive exceeds the supported archive size"
        self._health = ComponentHealth(None, error).at_sample()
        return {"success": False, "path": str(path), "error": error, "complete": False}

    async def import_mind(self, archive_path: str) -> Dict[str, Any]:
        """Import a mind state from a .aura-mind archive.

        Returns ``imported`` *and* ``skipped``. The previous version returned
        only the former, so a restore that reinstated one component out of
        five reported success and said nothing about the other four.
        """
        path = Path(archive_path)
        inspection = await asyncio.to_thread(_inspect_archive, path, for_import=True)
        if not inspection.valid:
            return {"success": False, "error": inspection.error}
        self._observe_archive(len(inspection.checks), "mind_state_export.import_mind")

        imported: list[str] = []
        skipped = dict(inspection.unavailable)
        supported = {component.name for component in self._components}
        for name in inspection.data.keys() - supported:
            skipped[name] = "this runtime has no restorer for the component"
        for component in self._components:
            name = component.name
            if name not in inspection.data:
                continue
            data = inspection.data[name]
            service = self._service(component.service)
            ready, reason = component.restore_readiness(service)
            if not ready:
                skipped[name] = reason
                continue
            try:
                component.restore(service, data)
            except (ImportError, AttributeError, RuntimeError, TypeError, ValueError, KeyError) as exc:
                record_degradation(f"mind_import.{name}", exc)
                skipped[name] = f"restore raised {type(exc).__name__}"
                continue
            imported.append(name)

        logger.info(
            "Mind state import applied %d component(s) from %s (%d skipped)",
            len(imported), path.name, len(skipped),
        )
        return {"success": True, "imported": imported, "skipped": skipped, "complete": not skipped}

    async def verify_integrity(self, archive_path: str) -> Dict[str, Any]:
        """Verify the archive's exact inventory and each declared component."""
        inspection = await asyncio.to_thread(_inspect_archive, Path(archive_path), for_import=False)
        if inspection.valid:
            self._observe_archive(len(inspection.checks), "mind_state_export.verify_integrity")
        result = {
            "valid": inspection.valid, "components": inspection.checks,
            "unverified": list(inspection.unverified),
        }
        if inspection.error:
            result["error"] = inspection.error
        return result

    def _observe_archive(self, members: int, source: str) -> None:
        self._health = ComponentHealth(
            1.0 if members else None, f"observed an archive with {members} verified mind-state components",
            measurement_source=source,
        ).at_sample()

    def observe_health(self) -> ComponentHealth:
        return self._health

    # ------------------------------------------------------------------
    # Component exporters
    #
    # Each takes the already-probed service. They no longer re-fetch it or
    # re-guard with hasattr: readiness was decided by the component table, so a
    # guard here would silently swallow the very gap the table exists to report.
    # ------------------------------------------------------------------

    def _export_canonical_self(self, cs: Any) -> Optional[Dict]:
        try:
            data = cs.to_dict()
            for key in list(data.keys()):
                if any(p in key.lower() for p in self.EXCLUDED_PATTERNS):
                    del data[key]
            return data
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.canonical_self", exc)
        return None

    def _export_substrate(self, sub: Any) -> Optional[Dict]:
        try:
            state_vec = sub.get_state_vector()
            return {
                "summary": sub.get_state_summary(),
                "state_vector": state_vec.tolist() if hasattr(state_vec, "tolist") else [],
                "dimension": sub.get_state_dim(),
                "step_count": getattr(sub, "_step_count", 0),
            }
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.substrate", exc)
        return None

    def _export_memory(self, mem: Any) -> Optional[Dict]:
        try:
            return mem.export_snapshot()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.memory", exc)
        return None

    def _export_beliefs(self, ws: Any) -> Optional[Dict]:
        try:
            return {
                k: {"value": str(b.value), "confidence": b.confidence, "source": b.source}
                for k, b in ws._beliefs.items() if not b.expired
            }
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.beliefs", exc)
        return None

    def _export_values(self, hs: Any) -> Optional[Dict]:
        try:
            return hs.get_value_weights()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.values", exc)
        return None

    def _export_goals(self, goal_mgr: Any) -> Optional[Dict]:
        try:
            return goal_mgr.export_goals()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.goals", exc)
        return None

    def _export_drives(self, de: Any) -> Optional[Dict]:
        try:
            return de.get_drive_state()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.drives", exc)
        return None

    def _export_scars(self, cs: Any) -> Optional[Dict]:
        try:
            return {"scars": [str(s) for s in cs.behavioral_scars]}
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.scars", exc)
        return None

    def _export_attachments(self, cs: Any) -> Optional[Dict]:
        try:
            return {"attachments": cs.attachment_history}
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            record_degradation("mind_export.attachments", exc)
        return None

    # ------------------------------------------------------------------
    # Component restorers
    #
    # These raise on failure rather than swallowing. import_mind catches and
    # records the component as skipped — a restore that quietly does nothing is
    # the defect this module was rebuilt to remove.
    # ------------------------------------------------------------------

    @staticmethod
    def _restore_canonical_self(cs: Any, data: Dict) -> None:
        cs.load_from_dict(data)

    @staticmethod
    def _restore_substrate(sub: Any, data: Dict) -> None:
        import numpy as np

        vec = data.get("state_vector", [])
        if not vec:
            return
        state = np.array(vec, dtype=np.float32)
        if state.shape != sub._state.shape:
            raise ValueError(
                f"substrate shape mismatch: archive {state.shape} vs live "
                f"{sub._state.shape}; refusing to reshape a mind state"
            )
        sub._state = state

    @staticmethod
    def _restore_memory(mem: Any, data: Dict) -> None:
        mem.import_snapshot(data)

    @staticmethod
    def _restore_beliefs(ws: Any, data: Dict) -> None:
        for key, belief in data.items():
            if not isinstance(belief, dict):
                continue
            ws.set_belief(
                key,
                belief.get("value"),
                confidence=float(belief.get("confidence", 0.7)),
                source=str(belief.get("source", "imported")),
            )

    @staticmethod
    def _restore_values(hs: Any, data: Dict) -> None:
        hs.set_value_weights(data)

    @staticmethod
    def _restore_goals(gm: Any, data: Dict) -> None:
        gm.import_goals(data)

    @staticmethod
    def _restore_drives(de: Any, data: Dict) -> None:
        de.set_drive_state(data)

    @staticmethod
    def _restore_scars(cs: Any, data: Dict) -> None:
        cs.behavioral_scars = list(data.get("scars", []))

    @staticmethod
    def _restore_attachments(cs: Any, data: Dict) -> None:
        cs.attachment_history = data.get("attachments", [])

    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        return {"started": self._started}


_instance: Optional[MindStateExporter] = None


def get_mind_state_exporter() -> MindStateExporter:
    global _instance
    if _instance is None:
        _instance = MindStateExporter()
    return _instance


__all__ = ["MindStateExporter", "get_mind_state_exporter"]
