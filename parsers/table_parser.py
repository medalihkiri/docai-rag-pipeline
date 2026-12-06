"""
Table extraction and reconstruction module.

Detects tables in documents and converts them to Markdown format.
"""

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from parsers.layout_parser import BlockType, LayoutBlock
from utils.logger import get_logger

logger = get_logger(__name__)


class TableExtractor:
    """
    Extracts and reconstructs tables from document images and OCR results.

    Uses line detection and cell clustering to build Markdown tables.
    """

    def __init__(self) -> None:
        """Initialize table extractor."""
        pass

    def extract_tables(
        self,
        image: Image.Image,
        ocr_results: List[Dict[str, Any]],
        layout_blocks: List[LayoutBlock],
        page_num: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Extract tables from page.

        Args:
            image: Page image.
            ocr_results: OCR results with bboxes.
            layout_blocks: Layout blocks (table regions identified).
            page_num: Page number.

        Returns:
            List of table dicts with 'markdown' and 'cells' keys.
        """
        tables = []

        # Get table blocks from layout
        table_blocks = [b for b in layout_blocks if b.block_type == BlockType.TABLE]

        if table_blocks:
            for block in table_blocks:
                cells = self._get_cells_in_region(block.bbox, ocr_results)
                if cells:
                    md = self._cells_to_markdown(cells)
                    tables.append({
                        "markdown": md,
                        "cells": cells,
                        "page": page_num,
                        "bbox": block.bbox,
                    })
        else:
            # Heuristic: look for grid-like OCR patterns
            table_candidates = self._detect_table_heuristic(ocr_results, page_num)
            for candidate in table_candidates:
                md = self._cells_to_markdown(candidate)
                tables.append({
                    "markdown": md,
                    "cells": candidate,
                    "page": page_num,
                })

        return tables

    def _get_cells_in_region(
        self,
        bbox: tuple,
        ocr_results: List[Dict],
    ) -> List[List[str]]:
        """Get OCR text items in region and arrange as table cells."""
        x1, y1, x2, y2 = bbox
        items = []
        for r in ocr_results:
            bx1, by1, bx2, by2 = r["bbox"]
            if bx1 >= x1 and bx2 <= x2 and by1 >= y1 and by2 <= y2:
                items.append({
                    "text": r["text"],
                    "x": (bx1 + bx2) / 2,
                    "y": (by1 + by2) / 2,
                })

        if not items:
            return []

        # Cluster by row (y) then column (x)
        items.sort(key=lambda i: (i["y"] // 20, i["x"]))
        rows = {}
        for item in items:
            row_key = int(item["y"] // 30)
            if row_key not in rows:
                rows[row_key] = []
            rows[row_key].append(item)

        # Build grid
        sorted_rows = sorted(rows.keys())
        grid = []
        for rk in sorted_rows:
            row_items = sorted(rows[rk], key=lambda i: i["x"])
            grid.append([it["text"] for it in row_items])
        return grid

    def _detect_table_heuristic(
        self,
        ocr_results: List[Dict],
        page_num: int,
    ) -> List[List[List[str]]]:
        """Heuristic table detection: aligned columns, repeated structure."""
        if len(ocr_results) < 4:
            return []

        # Group by approximate y
        by_row = {}
        for r in ocr_results:
            y = r["bbox"][1]
            row_key = y // 25
            if row_key not in by_row:
                by_row[row_key] = []
            by_row[row_key].append(r)

        rows = [sorted(by_row[k], key=lambda r: r["bbox"][0]) for k in sorted(by_row.keys())]
        if len(rows) >= 2:
            # Check if we have consistent column count
            col_counts = [len(r) for r in rows]
            if max(col_counts) - min(col_counts) <= 1 and min(col_counts) >= 2:
                cells = [[item["text"] for item in row] for row in rows]
                return [cells]
        return []

    def _cells_to_markdown(self, cells: List[List[str]]) -> str:
        """
        Convert cell grid to Markdown table.

        Args:
            cells: 2D list of cell contents.

        Returns:
            Markdown table string.
        """
        if not cells:
            return ""

        # Clean cell text for Markdown
        def clean(s: str) -> str:
            s = str(s).strip()
            s = s.replace("|", "\\|").replace("\n", " ")
            return s

        rows = [[clean(c) for c in row] for row in cells]
        col_count = max(len(r) for r in rows)

        # Pad rows to same column count
        for row in rows:
            while len(row) < col_count:
                row.append("")

        lines = []
        for i, row in enumerate(rows):
            lines.append("| " + " | ".join(row) + " |")
            if i == 0:
                lines.append("| " + " | ".join(["---"] * col_count) + " |")
        return "\n".join(lines)
