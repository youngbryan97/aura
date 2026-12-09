"""
Aura's model of Bryan.

A peer doesn't just respond to you — they have a theory of you.
"""

from core.runtime.errors import record_degradation
import json
import logging
import threading
import time
from dataclasses import asdict, dataclass, field
from typing import Any
from core.runtime.state_ownership import state_root

logger = logging.getLogger(__name__)
_USER_MODEL_PATH = state_root() / "data" / "user_model.json"
_SAVE_DEBOUNCE_SECONDS = 1.5


@dataclass
class DomainReliability:
    domain: str
    correct_count: int = 0
    challenged_count: int = 0
    last_updated: float = field(default_factory=lambda: time.time())

    @property
    def reliability(self) -> float:
        total = self.correct_count + self.challenged_count
        if total == 0:
            return 0.7  # Prior: moderately reliable
        return self.correct_count / total


@dataclass
class UserPattern:
    description: str
    first_observed: float = field(default_factory=lambda: time.time())
    observation_count: int = 1
    last_observed: float = field(default_factory=lambda: time.time())


@dataclass
class UserModel:
    known_domains: dict[str, DomainReliability] = field(default_factory=dict)
    observed_patterns: list[UserPattern] = field(default_factory=list)
    stated_values: list[str] = field(default_factory=list)
    conversation_count: int = 0
    total_messages: int = 0
    last_updated: float = field(default_factory=lambda: time.time())


class BryanModelEngine:
    """
    Aura's dynamic model of Bryan.
    """

    def __init__(self) -> None:
        self._model = self._load()
        self._last_saved = 0.0
        self._save_lock = threading.Lock()
        self._save_timer: threading.Timer | None = None
        logger.info("Bryan model loaded: %d domain records, %d patterns",
                    len(self._model.known_domains), len(self._model.observed_patterns))

    def _load(self) -> UserModel:
        try:
            data = json.loads(_USER_MODEL_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return UserModel()
        except (OSError, ValueError) as exc:
            record_degradation("user_model", exc)
            logger.warning("User model load failed: %s", exc)
            return UserModel()

        try:
            if not isinstance(data, dict):
                raise ValueError("User model payload must be a JSON object")
            if "schema_version" in data:
                if data.get("schema") != "user_model" or data["schema_version"] != 1:
                    raise ValueError("Unsupported user model schema")
                data = data.get("payload")
                if not isinstance(data, dict):
                    raise ValueError("User model envelope has no profile payload")
            return UserModel(
                known_domains={
                    key: DomainReliability(**value)
                    for key, value in data.get("known_domains", {}).items()
                },
                observed_patterns=[UserPattern(**item) for item in data.get("observed_patterns", [])],
                stated_values=data.get("stated_values", []),
                conversation_count=data.get("conversation_count", 0),
                total_messages=data.get("total_messages", 0),
                last_updated=data.get("last_updated", time.time()),
            )
        except (TypeError, ValueError, AttributeError) as exc:
            record_degradation("user_model", exc)
            logger.warning("User model payload could not be restored: %s", exc)
        return UserModel()

    def _serialize(self) -> dict[str, Any]:
        return {
            "known_domains": {k: asdict(v) for k, v in self._model.known_domains.items()},
            "observed_patterns": [asdict(p) for p in self._model.observed_patterns],
            "stated_values": self._model.stated_values,
            "conversation_count": self._model.conversation_count,
            "total_messages": self._model.total_messages,
            "last_updated": time.time(),
        }

    def _write_now(self) -> None:
        # A+ contract: every durable user-model write goes through the canonical
        # AtomicWriter so it has temp+fsync+rename, parent-dir fsync, and a
        # schema-versioned envelope. The previous direct os.replace path was
        # missing fsync, schema version, and receipt linkage.
        try:
            payload = self._serialize()
            from core.runtime.atomic_writer import atomic_write_json

            atomic_write_json(
                _USER_MODEL_PATH,
                payload,
                schema_version=1,
                schema_name="user_model",
            )
            # Optional: emit a MemoryWriteReceipt so receipt coverage tracks
            # this durable write. Failures here are non-fatal — the file is
            # already durable.
            try:
                from core.runtime.receipts import MemoryWriteReceipt, get_receipt_store
                import uuid as _uuid

                get_receipt_store().emit(
                    MemoryWriteReceipt(
                        receipt_id=f"memwr-{_uuid.uuid4()}",
                        cause="user_model.persist",
                        family="user_model",
                        record_id="user_model_singleton",
                        bytes_written=_USER_MODEL_PATH.stat().st_size,
                        schema_version=1,
                        metadata={"path": str(_USER_MODEL_PATH)},
                    )
                )
            except (ImportError, AttributeError, RuntimeError) as _rcpt_exc:
                record_degradation('user_model', _rcpt_exc)
                logger.debug("Receipt emit skipped: %s", _rcpt_exc)
            self._last_saved = time.time()
        except (ImportError, AttributeError, RuntimeError) as e:
            record_degradation('user_model', e)
            logger.error("User model save failed: %s", e)

    def _flush_pending_save(self) -> None:
        with self._save_lock:
            self._save_timer = None
        self._write_now()

    def save(self, force: bool = False) -> None:
        should_write_now = False
        with self._save_lock:
            now = time.time()
            if force or (now - self._last_saved) >= _SAVE_DEBOUNCE_SECONDS:
                timer = self._save_timer
                self._save_timer = None
                if timer and timer.is_alive():
                    timer.cancel()
                should_write_now = True
            elif self._save_timer is None or not self._save_timer.is_alive():
                delay = max(0.1, _SAVE_DEBOUNCE_SECONDS - (now - self._last_saved))
                self._save_timer = threading.Timer(delay, self._flush_pending_save)
                self._save_timer.daemon = True
                self._save_timer.start()
        if should_write_now:
            self._write_now()

    def get_domain_reliability(self, domain: str) -> float:
        """How reliable is Bryan's input in this domain? (0-1)"""
        dr = self._model.known_domains.get(domain)
        return dr.reliability if dr else 0.7

    def record_correct_claim(self, domain: str) -> None:
        self._get_or_create_domain(domain).correct_count += 1
        self.save()

    def record_challenged_claim(self, domain: str) -> None:
        self._get_or_create_domain(domain).challenged_count += 1
        self.save()

    def record_stated_value(self, value: str) -> None:
        if value not in self._model.stated_values:
            self._model.stated_values.append(value)
            # Cap to prevent unbounded growth over months
            if len(self._model.stated_values) > 200:
                self._model.stated_values = self._model.stated_values[-150:]
            self.save()

    def observe_pattern(self, description: str) -> None:
        """Note a recurring behavioral pattern."""
        for p in self._model.observed_patterns:
            if description.lower() in p.description.lower():
                p.observation_count += 1
                p.last_observed = time.time()
                self.save()
                return
        self._model.observed_patterns.append(UserPattern(description=description))
        # Cap patterns: keep most-observed and most-recent, prune old low-count ones
        if len(self._model.observed_patterns) > 200:
            self._model.observed_patterns.sort(
                key=lambda p: (p.observation_count, p.last_observed), reverse=True
            )
            self._model.observed_patterns = self._model.observed_patterns[:150]
        self.save()

    def _get_or_create_domain(self, domain: str) -> DomainReliability:
        if domain not in self._model.known_domains:
            self._model.known_domains[domain] = DomainReliability(domain=domain)
        return self._model.known_domains[domain]

    def get_context_for_prompt(self) -> str:
        """Inject Bryan-model context into Aura's system prompt."""
        lines = ["Your model of Bryan:"]
        
        if self._model.stated_values:
            lines.append(f"  Stated values: {'; '.join(self._model.stated_values[-5:])}")
        
        reliable_domains = [
            (d, dr.reliability) for d, dr in self._model.known_domains.items()
            if dr.reliability > 0.8 and (dr.correct_count + dr.challenged_count) > 3
        ]
        if reliable_domains:
            domains_str = ", ".join(f"{d} ({r:.0%})" for d, r in reliable_domains[:5])
            lines.append(f"  High-reliability domains: {domains_str}")

        if self._model.observed_patterns:
            recent = sorted(self._model.observed_patterns,
                           key=lambda p: -p.observation_count)[:3]
            patterns_str = "; ".join(p.description for p in recent)
            lines.append(f"  Observed patterns: {patterns_str}")

        lines.append(f"  Conversations logged: {self._model.conversation_count}")
        return "\n".join(lines)
