"""
Source-aware document chunking for map-reduce summarization.

Usage:
    from pipeline.chunking import chunk_document, load_config, list_sources

    config = load_config("williams")
    chunks = chunk_document(text, config)
"""

from .chunker import chunk_document
from .models import Chunk, SourceConfig
from .registry import generic_config, list_sources, load_config

__all__ = [
    "chunk_document",
    "generic_config",
    "load_config",
    "list_sources",
    "Chunk",
    "SourceConfig",
]
