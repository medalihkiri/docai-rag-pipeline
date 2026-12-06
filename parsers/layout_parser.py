"""
Layout detection module for document structure.

Detects titles, headings, paragraphs, code blocks, tables, and figures
using LayoutParser when available, with heuristic fallbacks.
"""

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image

from utils.logger import get_logger

logger = get_logger(__name__)


class BlockType(str, Enum):
    """Types of layout blocks in a document."""

    TITLE = "title"
    HEADING = "heading"
    PARAGRAPH = "paragraph"
    CODE = "code"
    TABLE = "table"
    FIGURE = "figure"
    FORMULA = "formula"
    LIST_ITEM = "list_item"
    UNKNOWN = "unknown"


@dataclass
class LayoutBlock:
    """A detected block in the document layout."""

    block_type: BlockType
    text: str
    bbox: tuple
    page: int
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)


class LayoutDetector:
    """
    Detects document layout structure from OCR results and images.

    Uses LayoutParser when available; otherwise applies heuristics
    based on font size, position, and content patterns.
    """

    def __init__(self, use_layoutparser: bool = True) -> None:
        """
        Initialize layout detector.

        Args:
            use_layoutparser: Whether to use LayoutParser model if available.
        """
        self.use_layoutparser = use_layoutparser
        self._model = None

    def _init_layoutparser(self) -> bool:
        """Initialize LayoutParser model. Returns True if successful."""
        if self._model is not None:
            return True
        try:
            import layoutparser as lp

            # Use PubLayNet model - may require detectron2
            self._model = lp.Detectron2LayoutModel(
                config_path="lp://PubLayNet/faster_rcnn_R_50_FPN_3x/config",
                extra_config=["MODEL.ROI_HEADS.SCORE_THRESH_TEST", 0.8],
                label_map={0: "Text", 1: "Title", 2: "List", 3: "Table", 4: "Figure"},
            )
            logger.info("LayoutParser model loaded successfully")
            return True
        except Exception as e:
            logger.warning(
                f"LayoutParser not available (install detectron2), using heuristics: {e}"
            )
            self._model = None
            return False

    def detect(
        self,
        image: Image.Image,
        ocr_results: List[Dict[str, Any]],
        page_num: int = 1,
    ) -> List[LayoutBlock]:
        """
        Detect layout blocks from image and OCR results.

        Args:
            image: Page image.
            ocr_results: OCR extraction results with bbox and text.
            page_num: Page number.

        Returns:
            List of LayoutBlock objects in reading order.
        """
        blocks: List[LayoutBlock] = []

        if self.use_layoutparser and self._init_layoutparser():
            blocks = self._detect_with_layoutparser(image, ocr_results, page_num)
        else:
            blocks = self._detect_heuristic(ocr_results, page_num)

        return self._sort_blocks(blocks)

    def _detect_with_layoutparser(
        self,
        image: Image.Image,
        ocr_results: List[Dict[str, Any]],
        page_num: int,
    ) -> List[LayoutBlock]:
        """Use LayoutParser for layout detection."""
        import layoutparser as lp

        img_array = np.array(image)
        if img_array.ndim == 2:
            img_array = np.stack([img_array] * 3, axis=-1)

        layout = self._model.detect(img_array)

        type_map = {
            "Title": BlockType.TITLE,
            "Text": BlockType.PARAGRAPH,
            "List": BlockType.LIST_ITEM,
            "Table": BlockType.TABLE,
            "Figure": BlockType.FIGURE,
        }

        blocks = []
        for block in layout:
            block_type = type_map.get(str(block.type), BlockType.UNKNOWN)
            # Find OCR text within this block's bbox
            text = self._get_text_in_bbox(block.block, ocr_results)
            bbox = (
                block.block.x_1,
                block.block.y_1,
                block.block.x_2,
                block.block.y_2,
            )
            blocks.append(
                LayoutBlock(
                    block_type=block_type,
                    text=text,
                    bbox=bbox,
                    page=page_num,
                    confidence=block.score,
                )
            )

        # Add any OCR text not covered by layout blocks
        covered = set()
        for block in blocks:
            for i, ocr_item in enumerate(ocr_results):
                if self._bbox_overlap(block.bbox, ocr_item["bbox"]):
                    covered.add(i)
        for i, ocr_item in enumerate(ocr_results):
            if i not in covered and ocr_item["text"]:
                blocks.append(
                    LayoutBlock(
                        block_type=BlockType.PARAGRAPH,
                        text=ocr_item["text"],
                        bbox=ocr_item["bbox"],
                        page=page_num,
                        confidence=ocr_item.get("confidence", 1.0),
                    )
                )

        return blocks

    def _detect_heuristic(
        self,
        ocr_results: List[Dict[str, Any]],
        page_num: int,
    ) -> List[LayoutBlock]:
        """Heuristic layout detection based on text patterns and position."""
        blocks = []
        for item in ocr_results:
            text = item.get("text", "").strip()
            if not text:
                continue

            bbox = item.get("bbox", (0, 0, 0, 0))
            conf = item.get("confidence", 1.0)

            block_type = self._classify_text_heuristic(text, bbox)
            blocks.append(
                LayoutBlock(
                    block_type=block_type,
                    text=text,
                    bbox=bbox,
                    page=page_num,
                    confidence=conf,
                )
            )
        return blocks

    def _classify_text_heuristic(self, text: str, bbox: tuple) -> BlockType:
        """Classify text block using heuristics."""
        # Title: short, often all caps or ends with colon
        if len(text) < 80 and (
            text.isupper()
            or text.endswith(":")
            or (len(text.split()) <= 5 and text[0].isupper() and not text.endswith("."))
        ):
            return BlockType.TITLE

        # Heading: short lines, number prefix (1.2.3) or ## style
        words = text.split()
        if len(words) <= 8:
            if any(text.startswith(f"{i}.") for i in range(1, 20)):
                return BlockType.HEADING
            if text.startswith("#") or text.startswith("##"):
                return BlockType.HEADING

        # Code: contains programming symbols
        code_indicators = ["def ", "class ", "import ", "return ", "{}", "();", "=>", "->"]
        if any(ind in text for ind in code_indicators):
            return BlockType.CODE

        # Formula: math symbols
        math_symbols = ["∑", "∫", "√", "∂", "α", "β", "=", "≤", "≥", "≠"]
        if any(s in text for s in math_symbols) or "\\frac" in text or "^{" in text:
            return BlockType.FORMULA

        return BlockType.PARAGRAPH

    def _get_text_in_bbox(
        self,
        block_bbox,
        ocr_results: List[Dict],
    ) -> str:
        """Extract OCR text that falls within a layout block bbox."""
        x1 = getattr(block_bbox, "x_1", block_bbox[0])
        y1 = getattr(block_bbox, "y_1", block_bbox[1])
        x2 = getattr(block_bbox, "x_2", block_bbox[2])
        y2 = getattr(block_bbox, "y_2", block_bbox[3])
        bbox = (x1, y1, x2, y2)

        texts = []
        for item in ocr_results:
            if self._bbox_overlap(bbox, item["bbox"]):
                texts.append(item["text"])
        return "\n".join(texts)

    def _bbox_overlap(self, bbox1: tuple, bbox2: tuple) -> bool:
        """Check if two bboxes overlap."""
        x1_1, y1_1, x2_1, y2_1 = bbox1
        x1_2, y1_2, x2_2, y2_2 = bbox2
        return not (x2_1 < x1_2 or x2_2 < x1_1 or y2_1 < y1_2 or y2_2 < y1_1)

    def _sort_blocks(self, blocks: List[LayoutBlock]) -> List[LayoutBlock]:
        """Sort blocks in reading order (top-to-bottom, left-to-right)."""
        return sorted(
            blocks,
            key=lambda b: (b.bbox[1] // 50, b.bbox[0]),  # Group by approximate row
        )
