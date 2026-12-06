"""
Math formula extraction module.

Integrates Nougat OCR when available for LaTeX math output.
Falls back to standard OCR for formula regions.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from parsers.layout_parser import BlockType, LayoutBlock
from utils.logger import get_logger

logger = get_logger(__name__)


class MathParser:
    """
    Extracts math formulas from document images.

    Uses Nougat when available for better LaTeX output;
    otherwise preserves OCR text for formula regions.
    """

    def __init__(self, use_nougat: bool = False) -> None:
        """
        Initialize math parser.

        Args:
            use_nougat: Whether to use Nougat for formula extraction.
        """
        self.use_nougat = use_nougat
        self._nougat_available = False
        if use_nougat:
            self._check_nougat()

    def _check_nougat(self) -> bool:
        """Check if Nougat is available."""
        try:
            import nougat
            self._nougat_available = True
            logger.info("Nougat OCR available for math extraction")
            return True
        except ImportError:
            logger.warning("Nougat not installed. Math will use standard OCR.")
            self._nougat_available = False
            return False

    def process_page_with_nougat(
        self,
        pdf_path: Path,
        page_num: int,
    ) -> Optional[str]:
        """
        Process a single PDF page with Nougat for full math-aware extraction.

        Args:
            pdf_path: Path to PDF.
            page_num: Page number (1-indexed).

        Returns:
            Nougat output as Markdown/LaTeX, or None if failed.
        """
        if not self._nougat_available:
            return None
        try:
            from nougat import Nougat
            model = Nougat.from_pretrained("facebook/nougat-base")
            result = model.predict(str(pdf_path), page_num)
            return result
        except Exception as e:
            logger.warning(f"Nougat processing failed: {e}")
            return None

    def enhance_formula_blocks(
        self,
        blocks: List[LayoutBlock],
        image: Optional[Image.Image] = None,
        page_num: int = 1,
    ) -> List[LayoutBlock]:
        """
        Enhance formula blocks with better representation.

        For now, wraps formula text in LaTeX-style delimiters for RAG.
        When Nougat is used, could replace with LaTeX output.

        Args:
            blocks: Layout blocks.
            image: Page image (for future Nougat crop).
            page_num: Page number.

        Returns:
            Blocks with formula blocks enhanced.
        """
        result = []
        for block in blocks:
            if block.block_type == BlockType.FORMULA:
                # Wrap in display math for Markdown
                enhanced_text = f"$${block.text}$$"
                result.append(
                    LayoutBlock(
                        block_type=BlockType.FORMULA,
                        text=enhanced_text,
                        bbox=block.bbox,
                        page=block.page,
                        confidence=block.confidence,
                        metadata=block.metadata,
                    )
                )
            else:
                result.append(block)
        return result
