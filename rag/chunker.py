"""
RAG chunking module for semantic document splitting.

Chunks Markdown output while preserving code blocks, tables,
formulas, and diagrams using LangChain text splitters.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class DocumentChunker:
    """
    Chunks documents for RAG with structure preservation.

    Uses LangChain RecursiveCharacterTextSplitter with custom
    separators to keep code blocks, tables, and formulas intact.
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: Optional[List[str]] = None,
    ) -> None:
        """
        Initialize chunker.

        Args:
            chunk_size: Target chunk size in characters.
            chunk_overlap: Overlap between chunks.
            separators: Custom split separators (default preserves structure).
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or [
            "\n\n## ",
            "\n\n# ",
            "\n\n",
            "\n",
            " ",
            "",
        ]
        self._splitter = None

    def _get_splitter(self):
        """Lazy init of LangChain splitter."""
        if self._splitter is None:
            try:
                from langchain_text_splitters import RecursiveCharacterTextSplitter
                self._splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    separators=self.separators,
                    length_function=len,
                )
            except ImportError:
                from langchain.text_splitter import RecursiveCharacterTextSplitter
                self._splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    separators=self.separators,
                    length_function=len,
                )
        return self._splitter

    def chunk(
        self,
        text: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Split text into chunks with metadata.

        Args:
            text: Markdown or plain text to chunk.
            metadata: Base metadata to attach to each chunk (e.g., source, page).

        Returns:
            List of dicts with 'content' and 'metadata' keys.
        """
        splitter = self._get_splitter()
        base_metadata = metadata or {}

        # Split while preserving code blocks
        chunks = self._split_preserving_blocks(text)

        result = []
        for i, chunk_text in enumerate(chunks):
            if len(chunk_text) <= self.chunk_size:
                result.append({
                    "content": chunk_text.strip(),
                    "metadata": {
                        **base_metadata,
                        "chunk_index": i,
                    },
                })
            else:
                # Further split large chunks
                sub_chunks = splitter.split_text(chunk_text)
                for j, sub in enumerate(sub_chunks):
                    result.append({
                        "content": sub.strip(),
                        "metadata": {
                            **base_metadata,
                            "chunk_index": i,
                            "sub_index": j,
                        },
                    })
        return result

    def _split_preserving_blocks(self, text: str) -> List[str]:
        """
        Split text while keeping code blocks, tables, and formulas together.

        Returns:
            List of text segments.
        """
        import re
        segments = []
        current = []
        in_code_block = False
        in_table = False
        code_delim = ""
        lines = text.split("\n")

        i = 0
        while i < len(lines):
            line = lines[i]

            # Code block start
            if line.strip().startswith("```"):
                if not in_code_block:
                    if current:
                        segments.append("\n".join(current))
                        current = []
                    in_code_block = True
                    code_delim = line.strip()[:3]
                    current.append(line)
                else:
                    current.append(line)
                    segments.append("\n".join(current))
                    current = []
                    in_code_block = False
                i += 1
                continue

            if in_code_block:
                current.append(line)
                i += 1
                continue

            # Table detection (lines with |)
            if "|" in line and line.strip().startswith("|"):
                if not in_table and current:
                    segments.append("\n".join(current))
                    current = []
                in_table = True
                current.append(line)
                i += 1
                continue
            else:
                if in_table:
                    segments.append("\n".join(current))
                    current = []
                    in_table = False

            # Math block
            if line.strip().startswith("$$"):
                if current:
                    segments.append("\n".join(current))
                    current = []
                math_lines = [line]
                i += 1
                while i < len(lines) and "$$" not in lines[i]:
                    math_lines.append(lines[i])
                    i += 1
                if i < len(lines):
                    math_lines.append(lines[i])
                    i += 1
                segments.append("\n".join(math_lines))
                continue

            current.append(line)
            i += 1

        if current:
            segments.append("\n".join(current))
        return [s for s in segments if s.strip()]

    def chunk_document(
        self,
        markdown: str,
        source_doc: str = "",
        page: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Chunk a full document with source metadata.

        Args:
            markdown: Document Markdown content.
            source_doc: Source document path/name.
            page: Page number if single page.

        Returns:
            List of chunks with metadata.
        """
        metadata = {"source": source_doc}
        if page is not None:
            metadata["page"] = page
        return self.chunk(markdown, metadata)
