"""Programs rebuilt from what they do: clean-room reconstruction from evidence a person authorised her to read.

Her own source is mended by her repair loop (core/agency/mending_a_fault_of_hers.py). Until 18 December 2026 a lab here
asked her model to write whole modules of hers again from a specification; her logs from 6 to 18 December hold 266
starts of it and nothing promoted, and what it wrote most was the code that governs her.
"""
from __future__ import annotations

_PROGRAM_DNA_EXPORTS = {
    "ProgramDNABlueprint",
    "ProgramDNAEvidence",
    "ProgramDNAFeature",
    "ProgramDNAGenome",
    "ProgramDNAReconstructionEngine",
    "ProgramDNAResult",
    "ProgramDNAVerificationPlan",
    "get_program_dna_reconstruction_engine",
    "register_program_dna_reconstruction_engine",
}

__all__ = [
    "ProgramDNABlueprint",
    "ProgramDNAEvidence",
    "ProgramDNAFeature",
    "ProgramDNAGenome",
    "ProgramDNAReconstructionEngine",
    "ProgramDNAResult",
    "ProgramDNAVerificationPlan",
    "get_program_dna_reconstruction_engine",
    "register_program_dna_reconstruction_engine",
]


def __getattr__(name: str):
    if name in _PROGRAM_DNA_EXPORTS:
        import importlib

        program_dna = importlib.import_module("core.self_improvement.program_dna")
        value = getattr(program_dna, name)
        globals()[name] = value
        return value
    raise AttributeError(name)
