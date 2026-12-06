"""
Markdown formatter for document output.

Converts parsed document structure into clean Markdown
preserving structure, code blocks, tables, and formulas.
"""

from typing import Any, Dict, List, Optional

from parsers.layout_parser import BlockType, LayoutBlock
from parsers.code_parser import CodeBlockDetector
from parsers.diagram_parser import DiagramParser
from utils.logger import get_logger

logger = get_logger(__name__)


class MarkdownFormatter:
    """
    Formats parsed document content as Markdown.

    Preserves document structure with proper heading levels,
    code blocks, tables, and diagram placeholders.
    """

    def __init__(
        self,
        include_ascii_diagrams: bool = True,
        code_detector: Optional[CodeBlockDetector] = None,
    ) -> None:
        """
        Initialize Markdown formatter.

        Args:
            include_ascii_diagrams: Whether to include ASCII diagram representations.
            code_detector: Code block detector for wrapping code.
        """
        self.include_ascii_diagrams = include_ascii_diagrams
        self.code_detector = code_detector or CodeBlockDetector()
        self.diagram_parser = DiagramParser()

    def format(
        self,
        blocks: List[LayoutBlock],
        tables: List[Dict[str, Any]],
        figures: List[Dict[str, Any]],
        source_doc: str = "",
    ) -> str:
        """
        Format document blocks as Markdown.

        Args:
            blocks: Layout blocks from layout detector.
            tables: Extracted tables.
            figures: Processed figures with ASCII.
            source_doc: Source document name for metadata.

        Returns:
            Formatted Markdown string.
        """
        blocks = self.code_detector.detect_and_wrap(blocks)
        sections: List[str] = []
        heading_level = 0

        for block in blocks:
            if block.block_type == BlockType.TITLE:
                sections.append(f"\n# {block.text}\n")
                heading_level = 1
            elif block.block_type == BlockType.HEADING:
                level = min(heading_level + 1, 6)
                sections.append(f"\n{'#' * level} {block.text}\n")
            elif block.block_type == BlockType.CODE:
                lang = block.metadata.get("language", "text")
                code_md = self.code_detector.wrap_as_markdown_code(block.text, lang)
                sections.append(f"\n{code_md}\n")
            elif block.block_type == BlockType.TABLE:
                # Tables are handled separately; skip if in blocks
                sections.append(f"\n{block.text}\n")
            elif block.block_type == BlockType.FIGURE:
                ascii_repr = self._get_figure_ascii(block, figures)
                sections.append(f"\n## Diagram\n\n{ascii_repr}\n")
            elif block.block_type == BlockType.FORMULA:
                sections.append(f"\n{block.text}\n")
            elif block.block_type in (BlockType.PARAGRAPH, BlockType.LIST_ITEM):
                sections.append(f"\n{block.text}\n")
            else:
                if block.text.strip():
                    sections.append(f"\n{block.text}\n")

        # Insert tables at appropriate positions (by page)
        # For simplicity, append tables at end of their page content
        if tables:
            sections.append("\n## Table\n")
            for t in tables:
                sections.append(t.get("markdown", "") + "\n")

        md = "".join(sections)
        # Clean up excessive newlines
        md = self._normalize_whitespace(md)
        return md.strip()

    def _get_figure_ascii(self, block: LayoutBlock, figures: List[Dict]) -> str:
        """Get ASCII representation for a figure block."""
        if not self.include_ascii_diagrams:
            return "[Figure]"
        for fig in figures:
            if fig.get("page") == block.page and self._bbox_match(block.bbox, fig.get("bbox", ())):
                return fig.get("ascii", "[Figure]")
        return "[Figure]"

    def _bbox_match(self, b1: tuple, b2: tuple) -> bool:
        """Check if two bboxes are approximately the same."""
        if not b2:
            return False
        return (
            abs(b1[0] - b2[0]) < 50
            and abs(b1[1] - b2[1]) < 50
        )

    def _normalize_whitespace(self, text: str) -> str:
        """Normalize excessive newlines."""
        import re
        text = re.sub(r"\n{4,}", "\n\n\n", text)
        return text
