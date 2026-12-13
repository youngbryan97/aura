"""NetHack terminal-grid parser that emits generic ParsedState."""
from __future__ import annotations

from typing import Any

from core.environment.observation import Observation
from core.environment.ontology import SemanticEvent
from core.environment.parsed_state import GridBounds, ParsedState
from core.environment.run_manager import RunManager
from core.environment.state_compiler import StateCompiler
from core.perception.nethack_parser import NetHackParser
from .state_compiler import TerminalGridStateCompiler


class NetHackStateCompiler(StateCompiler):
    def __init__(self) -> None:
        super().__init__()
        self._legacy_parser = NetHackParser()
        self._generic_grid = TerminalGridStateCompiler()

    def compile(self, observation: Observation) -> ParsedState:
        text = observation.text or (observation.raw if isinstance(observation.raw, str) else "")
        text = text.rstrip("\n")
        try:
            legacy = self._legacy_parser.parse(text)
            parsed = self.from_legacy_state(legacy, environment_id="terminal_grid:nethack")
            parsed.raw_observation_ref = observation.stable_hash()
            parsed.sequence_id = observation.sequence_id
            if "local_coordinates" in parsed.self_state:
                # The terminal protocol uses the 21 rows below the message
                # line and 80 columns for this map. Frame coordinates are x/y.
                parsed.grid_bounds = GridBounds(left=0, top=1, right=80, bottom=22)
        except (RuntimeError, AttributeError, TypeError, ValueError):
            parsed = self._generic_grid.compile(observation)
            parsed.environment_id = "terminal_grid:nethack"
            parsed.uncertainty["parser_error"] = 1.0

        message_line = text.partition("\n")[0]
        if RunManager.detect_death(message_line):
            parsed.semantic_events.append(SemanticEvent(
                event_id=f"terminal:{parsed.raw_observation_ref}", kind="death",
                label=message_line, context_id=parsed.context_id or "", evidence_ref=parsed.raw_observation_ref,
                last_seen_seq=observation.sequence_id,
            ))
        return parsed


    def parse_text(self, text: str) -> ParsedState:
        observation = Observation(
            environment_id="terminal_grid:nethack",
            run_id="fixture",
            sequence_id=1,
            raw=text,
            text=text,
        )
        return self.compile(observation)


__all__ = ["NetHackStateCompiler"]
