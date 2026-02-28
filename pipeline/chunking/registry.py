"""
Source config registry.

Loads YAML configs from source_configs/ and provides lookup by source_id.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import yaml

from .models import (
    ChunkConstraints,
    SectionMarker,
    SourceConfig,
    StructuralMarkers,
)

# Default search path for config files
_DEFAULT_CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "source_configs"


def _parse_config(data: dict) -> SourceConfig:
    """Parse a raw YAML dict into a SourceConfig."""
    chunking = data.get("chunking", {})

    # Section markers
    markers = []
    for m in chunking.get("section_markers", []):
        markers.append(
            SectionMarker(
                level=m["level"],
                name=m["name"],
                pattern=m["pattern"],
                split=m.get("split", True),
            )
        )

    # Structural markers
    sm_raw = chunking.get("structural_markers", {})
    structural = StructuralMarkers(
        page_break=sm_raw.get("page_break"),
        frontmatter=sm_raw.get("frontmatter"),
    )

    # Constraints
    c_raw = chunking.get("constraints", {})
    constraints = ChunkConstraints(
        max_chars=c_raw.get("max_chars", 30000),
        min_chars=c_raw.get("min_chars", 500),
        overflow_strategy=c_raw.get("overflow_strategy", "split_on_next_level"),
    )

    return SourceConfig(
        source_id=data["source_id"],
        name=data.get("name", data["source_id"]),
        section_markers=markers,
        structural_markers=structural,
        constraints=constraints,
    )


def load_config(source_id: str, config_dir: Optional[Path] = None) -> SourceConfig:
    """
    Load a source config by its source_id.

    Looks for ``<config_dir>/<source_id>.yaml``.
    """
    config_dir = Path(config_dir) if config_dir else _DEFAULT_CONFIG_DIR
    config_path = config_dir / f"{source_id}.yaml"

    if not config_path.exists():
        raise FileNotFoundError(
            f"Source config not found: {config_path}\n"
            f"Available configs: {list_sources(config_dir)}"
        )

    with open(config_path) as f:
        data = yaml.safe_load(f)

    return _parse_config(data)


def generic_config() -> SourceConfig:
    """
    Return a built-in generic config for unknown sources.

    Uses universal markdown/OCR patterns that work on most documents:
      Level 1 (split): markdown ## headings
      Level 2: markdown ### headings
      Level 3: ALL-CAPS lines (common in OCR-extracted PDFs)
      Page breaks: <!-- Page N --> comments

    This is the fallback when no --source is specified and the document
    exceeds max_chars.
    """
    return SourceConfig(
        source_id="_generic",
        name="Generic (auto-detected)",
        section_markers=[
            SectionMarker(level=1, name="md_heading_2", pattern=r"^## ", split=True),
            SectionMarker(level=2, name="md_heading_3", pattern=r"^### ", split=False),
            SectionMarker(level=3, name="all_caps", pattern=r"^[A-Z][A-Z][A-Z ,.:\-]{5,}$", split=False),
        ],
        structural_markers=StructuralMarkers(
            page_break=r"^<!-- Page \d+ -->",
            frontmatter=r"^---",
        ),
        constraints=ChunkConstraints(
            max_chars=30000,
            min_chars=500,
            overflow_strategy="split_on_next_level",
        ),
    )


def list_sources(config_dir: Optional[Path] = None) -> list[str]:
    """List available source_ids from the config directory."""
    config_dir = Path(config_dir) if config_dir else _DEFAULT_CONFIG_DIR
    if not config_dir.exists():
        return []
    return sorted(p.stem for p in config_dir.glob("*.yaml"))
