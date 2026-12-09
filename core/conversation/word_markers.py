"""Markers are words, not substrings: moved to core/utils/word_markers.py so every package can use it, foundation
ones too; this name stays for the code that imports it from here."""
from core.utils.word_markers import (
    names_any,
    names_any_in_identifier,
    names_marker,
    stem_fold,
    which_markers,
)

__all__ = ["names_any", "names_any_in_identifier", "names_marker", "stem_fold", "which_markers"]
