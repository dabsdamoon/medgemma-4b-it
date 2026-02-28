"""
Source-agnostic document chunker.

Splits a document into chunks based on the section markers defined in
a SourceConfig.  Handles overflow via a cascading strategy:

  1. Split on primary split markers (level with split=True)
  2. If a chunk exceeds max_chars → split on next hierarchy level
  3. If still too large → split on page_break markers
  4. Last resort → hard split by character count
"""

from __future__ import annotations

import re
from typing import Optional

from .models import Chunk, ChunkConstraints, SectionMarker, SourceConfig


def _strip_frontmatter(text: str, pattern: Optional[re.Pattern]) -> str:
    """Remove YAML frontmatter block (--- ... ---) from the start."""
    if pattern is None:
        return text

    lines = text.split("\n")
    if not lines or not pattern.match(lines[0]):
        return text

    # Find the closing ---
    for i in range(1, len(lines)):
        if pattern.match(lines[i]):
            return "\n".join(lines[i + 1:]).lstrip("\n")

    # No closing delimiter found; return as-is
    return text


def _strip_toc(text: str, primary_marker: Optional[SectionMarker]) -> str:
    """
    Strip the table-of-contents block that appears before the first
    real section heading.

    The TOC in OCR-extracted textbooks typically looks like:

        DEFINITION OF PRETERM BIRTH.     ← heading with trailing dots/periods
        783                               ← page number
        CAUSES OF PRETERM BIRTH.
        787

    While the body headings look like:

        DEFINITION OF PRETERM BIRTH      ← no trailing punctuation
        Preterm birth is delivery ...     ← followed by prose paragraph

    Heuristic: find the first ALL-CAPS heading that is followed by a
    substantial block of prose *before* the next ALL-CAPS heading.
    In a TOC, headings are packed close together with only page numbers
    between them.  In the body, headings are followed by long paragraphs.

    Special case: if the detected heading is the last one in the TOC
    cluster (e.g., "REFERENCES.") and the prose after it is actually the
    chapter introduction, we skip past that heading and return only the
    prose + subsequent body headings.
    """
    if primary_marker is None:
        return text

    lines = text.split("\n")

    for i, line in enumerate(lines):
        stripped = line.strip()
        if not primary_marker.regex.match(stripped):
            continue

        # Count total prose characters between this heading and the next
        # heading (or end of lookahead window, whichever comes first).
        prose_chars = 0
        next_heading_idx = None
        window_end = min(i + 30, len(lines))
        for j in range(i + 1, window_end):
            candidate = lines[j].strip()
            if primary_marker.regex.match(candidate):
                next_heading_idx = j
                break
            if len(candidate) > 40:
                prose_chars += len(candidate)

        # Require a meaningful paragraph (~200 chars) before the next heading
        if prose_chars >= 200:
            # Check: does the *next* heading also have substantial prose?
            # If so, this heading is likely the last TOC entry and the prose
            # after it is the chapter introduction — skip the heading line
            # and return from the first non-blank line after it.
            if next_heading_idx is not None:
                next_prose = 0
                for k in range(next_heading_idx + 1, min(next_heading_idx + 30, len(lines))):
                    c = lines[k].strip()
                    if primary_marker.regex.match(c):
                        break
                    if len(c) > 40:
                        next_prose += len(c)
                if next_prose >= 200:
                    # Both this and the next heading have prose → this is
                    # the last TOC entry.  Return from the line after this
                    # heading (the intro paragraph).
                    return "\n".join(lines[i + 1:])

            # Otherwise this heading IS the first body heading
            return "\n".join(lines[i:])

    return text


def _split_on_marker(
    text: str,
    marker: SectionMarker,
) -> list[tuple[str, str]]:
    """
    Split *text* into (title, body) pairs at lines matching *marker*.

    Handles multi-line headings: consecutive lines that both match the
    marker pattern are merged into a single title (e.g.,
    ``MANAGEMENT OF PRETERM PRELABOR\\nRUPTURE OF MEMBRANES``).

    Lines that precede the first match are grouped under a
    "(preamble)" title.
    """
    lines = text.split("\n")
    sections: list[tuple[str, str]] = []
    current_title = "(preamble)"
    current_lines: list[str] = []
    in_heading = False  # True while reading consecutive marker-matching lines

    for line in lines:
        if marker.regex.match(line.strip()):
            if in_heading:
                # Continuation of a multi-line heading
                current_title += " " + line.strip()
            else:
                # New heading — save the previous section
                body = "\n".join(current_lines).strip()
                if body or current_title != "(preamble)":
                    sections.append((current_title, body))
                current_title = line.strip()
                current_lines = []
                in_heading = True
        else:
            in_heading = False
            current_lines.append(line)

    # Final section
    body = "\n".join(current_lines).strip()
    if body or current_title != "(preamble)":
        sections.append((current_title, body))

    return sections


def _split_on_page_breaks(
    text: str,
    page_break_re: re.Pattern,
) -> list[tuple[str, str]]:
    """Split text at page break markers."""
    lines = text.split("\n")
    sections: list[tuple[str, str]] = []
    current_title = "(page-chunk)"
    current_lines: list[str] = []

    for line in lines:
        if page_break_re.match(line.strip()):
            body = "\n".join(current_lines).strip()
            if body:
                sections.append((current_title, body))
            current_title = line.strip()
            current_lines = []
        else:
            current_lines.append(line)

    body = "\n".join(current_lines).strip()
    if body:
        sections.append((current_title, body))

    return sections


def _hard_split(text: str, max_chars: int) -> list[tuple[str, str]]:
    """
    Last-resort split: break text into fixed-size character chunks,
    preferring to split at paragraph boundaries.
    """
    paragraphs = re.split(r"\n\n+", text)
    sections: list[tuple[str, str]] = []
    current_lines: list[str] = []
    current_len = 0
    chunk_idx = 0

    for para in paragraphs:
        para_len = len(para) + 2  # +2 for the \n\n separator
        if current_len + para_len > max_chars and current_lines:
            chunk_idx += 1
            sections.append(
                (f"(part-{chunk_idx})", "\n\n".join(current_lines))
            )
            current_lines = []
            current_len = 0
        current_lines.append(para)
        current_len += para_len

    if current_lines:
        chunk_idx += 1
        sections.append(
            (f"(part-{chunk_idx})", "\n\n".join(current_lines))
        )

    return sections


def _handle_overflow(
    title: str,
    body: str,
    current_level: int,
    config: SourceConfig,
) -> list[tuple[str, str, int]]:
    """
    Recursively break an oversized chunk using the overflow cascade.

    Returns list of (title, body, level) tuples.
    """
    max_chars = config.constraints.max_chars

    # Strategy 1: split on next hierarchy level
    if config.constraints.overflow_strategy == "split_on_next_level":
        next_level = config.get_next_level(current_level)
        if next_level is not None:
            markers = config.get_markers_at_level(next_level)
            for marker in markers:
                sub_sections = _split_on_marker(body, marker)
                if len(sub_sections) > 1:
                    result = []
                    for sub_title, sub_body in sub_sections:
                        if len(sub_body) > max_chars:
                            # Recurse deeper
                            result.extend(
                                _handle_overflow(sub_title, sub_body, next_level, config)
                            )
                        else:
                            result.append((sub_title, sub_body, next_level))
                    return result

    # Strategy 2: split on page breaks
    pb_re = config.structural_markers.page_break_regex
    if pb_re:
        page_sections = _split_on_page_breaks(body, pb_re)
        if len(page_sections) > 1:
            result = []
            for pg_title, pg_body in page_sections:
                if len(pg_body) > max_chars:
                    result.extend(
                        [(t, b, current_level + 100) for t, b in _hard_split(pg_body, max_chars)]
                    )
                else:
                    result.append((pg_title, pg_body, current_level + 10))
            return result

    # Strategy 3: hard split by character count
    return [
        (t, b, current_level + 100)
        for t, b in _hard_split(body, max_chars)
    ]


def chunk_document(text: str, config: SourceConfig) -> list[Chunk]:
    """
    Chunk a document according to the given SourceConfig.

    Returns an ordered list of Chunk objects ready for map-reduce
    summarization.
    """
    # 1. Strip frontmatter
    text = _strip_frontmatter(text, config.structural_markers.frontmatter_regex)

    # 2. Strip table of contents
    text = _strip_toc(text, config.primary_split_marker)

    # 3. Primary split
    primary = config.primary_split_marker
    if primary is None:
        # No split markers defined — return the whole document as one chunk
        return [Chunk(title="(full-document)", content=text, level=0, index=0)]

    raw_sections = _split_on_marker(text, primary)

    # 4. Build chunks, handling overflow
    chunks: list[Chunk] = []
    max_chars = config.constraints.max_chars
    min_chars = config.constraints.min_chars
    idx = 0

    for title, body in raw_sections:
        if not body.strip():
            continue

        if len(body) > max_chars:
            # Overflow cascade
            overflow_parts = _handle_overflow(title, body, primary.level, config)
            for sub_title, sub_body, sub_level in overflow_parts:
                if not sub_body.strip():
                    continue
                # Prefix sub-chunk titles with parent title for context
                full_title = (
                    f"{title} > {sub_title}" if sub_title != "(preamble)" else title
                )
                chunks.append(Chunk(
                    title=full_title,
                    content=sub_body,
                    level=sub_level,
                    index=idx,
                ))
                idx += 1
        elif len(body) < min_chars and chunks:
            # Merge tiny chunks into the previous one
            prev = chunks[-1]
            chunks[-1] = Chunk(
                title=prev.title,
                content=prev.content + f"\n\n{title}\n{body}",
                level=prev.level,
                index=prev.index,
            )
        else:
            chunks.append(Chunk(
                title=title,
                content=body,
                level=primary.level,
                index=idx,
            ))
            idx += 1

    return chunks
