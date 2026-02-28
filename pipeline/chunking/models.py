"""
Data models for the source-aware chunking system.

Each source (e.g., Williams Obstetrics, Harrison's) declares its own
structural markers via a YAML config.  The models here are the Python
representation of that config plus the output chunks.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional


# ---------------------------------------------------------------------------
# Source configuration models (loaded from YAML)
# ---------------------------------------------------------------------------

@dataclass
class SectionMarker:
    """A regex pattern that identifies a heading at a given hierarchy level."""

    level: int                  # 1 = highest (major section), 2 = sub, …
    name: str                   # human-readable label, e.g. "major_section"
    pattern: str                # regex applied per-line
    split: bool = True          # whether this level is a map-reduce break point

    def __post_init__(self):
        self._compiled: re.Pattern = re.compile(self.pattern)

    @property
    def regex(self) -> re.Pattern:
        return self._compiled


@dataclass
class StructuralMarkers:
    """Non-heading patterns that carry structural meaning."""

    page_break: Optional[str] = None      # e.g. "^<!-- Page \\d+ -->"
    frontmatter: Optional[str] = None     # e.g. "^---"

    def __post_init__(self):
        self._page_break_re: Optional[re.Pattern] = (
            re.compile(self.page_break) if self.page_break else None
        )
        self._frontmatter_re: Optional[re.Pattern] = (
            re.compile(self.frontmatter) if self.frontmatter else None
        )

    @property
    def page_break_regex(self) -> Optional[re.Pattern]:
        return self._page_break_re

    @property
    def frontmatter_regex(self) -> Optional[re.Pattern]:
        return self._frontmatter_re


@dataclass
class ChunkConstraints:
    """Size guardrails for produced chunks."""

    max_chars: int = 30000
    min_chars: int = 500
    overflow_strategy: str = "split_on_next_level"  # or "split_on_page_break", "hard_split"


@dataclass
class SourceConfig:
    """Complete chunking configuration for a single document source."""

    source_id: str
    name: str
    section_markers: list[SectionMarker] = field(default_factory=list)
    structural_markers: StructuralMarkers = field(default_factory=StructuralMarkers)
    constraints: ChunkConstraints = field(default_factory=ChunkConstraints)

    def __post_init__(self):
        # Keep markers sorted by level (lowest number = highest hierarchy)
        self.section_markers.sort(key=lambda m: m.level)

    @property
    def split_markers(self) -> list[SectionMarker]:
        """Return only markers that are map-reduce break points."""
        return [m for m in self.section_markers if m.split]

    @property
    def primary_split_marker(self) -> Optional[SectionMarker]:
        """The highest-level marker with split=True."""
        for m in self.section_markers:
            if m.split:
                return m
        return None

    def get_markers_at_level(self, level: int) -> list[SectionMarker]:
        return [m for m in self.section_markers if m.level == level]

    def get_next_level(self, current_level: int) -> Optional[int]:
        """Return the next hierarchy level after *current_level*, or None."""
        levels = sorted({m.level for m in self.section_markers})
        for lvl in levels:
            if lvl > current_level:
                return lvl
        return None


# ---------------------------------------------------------------------------
# Chunk output model
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """A single chunk produced by the chunker."""

    title: str                  # heading text that started this chunk
    content: str                # body text (excluding the title line)
    level: int                  # hierarchy level of the heading
    index: int                  # sequential position in the document
    char_count: int = 0         # length of content

    def __post_init__(self):
        self.char_count = len(self.content)
