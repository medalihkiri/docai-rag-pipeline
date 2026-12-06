"""
RAG module for retrieval-augmented generation preparation.

Handles semantic chunking of documents while preserving
code blocks, tables, formulas, and diagrams.
"""

from .chunker import DocumentChunker

__all__ = ["DocumentChunker"]
