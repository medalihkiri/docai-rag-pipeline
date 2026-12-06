"""
JSON formatter for structured document output.

Produces JSON documents with metadata, structure, and content
suitable for RAG indexing.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from parsers.layout_parser import BlockType, LayoutBlock
from utils.logger import get_logger

logger = get_logger(__name__)


class JSONFormatter:
    """
    Formats parsed document as structured JSON.

    Output includes metadata, sections with type and page,
    and preserves structure for RAG consumption.
    """

    def format(
        self,
        blocks: List[LayoutBlock],
        tables: List[Dict[str, Any]],
        figures: List[Dict[str, Any]],
        source_doc: str = "",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Format document as JSON-serializable dict.

        Args:
            blocks: Layout blocks.
            tables: Extracted tables.
            figures: Processed figures.
            source_doc: Source document path/name.
            metadata: Additional metadata.

        Returns:
            Dict suitable for json.dumps().
        """
        sections: List[Dict[str, Any]] = []

        for block in blocks:
            sections.append({
                "type": block.block_type.value,
                "content": block.text,
                "page": block.page,
                "metadata": {
                    "confidence": block.confidence,
                    **block.metadata,
                },
            })

        for t in tables:
            sections.append({
                "type": "table",
                "content": t.get("markdown", ""),
                "page": t.get("page", 1),
                "metadata": {"cells": t.get("cells", [])},
            })

        for f in figures:
            sections.append({
                "type": "figure",
                "content": f.get("ascii", ""),
                "page": f.get("page", 1),
                "metadata": {"shapes": f.get("shapes", [])},
            })

        doc = {
            "source": source_doc,
            "metadata": metadata or {},
            "sections": sections,
        }
        return doc

    def to_json_string(
        self,
        doc: Dict[str, Any],
        indent: int = 2,
    ) -> str:
        """
        Serialize document dict to JSON string.

        Args:
            doc: Document dict from format().
            indent: JSON indent level.

        Returns:
            JSON string.
        """
        return json.dumps(doc, indent=indent, ensure_ascii=False)

    def save(
        self,
        doc: Dict[str, Any],
        output_path: Path,
        indent: int = 2,
    ) -> None:
        """
        Save document to JSON file.

        Args:
            doc: Document dict.
            output_path: Output file path.
            indent: JSON indent.
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=indent, ensure_ascii=False)
        logger.info(f"Saved JSON to {output_path}")
