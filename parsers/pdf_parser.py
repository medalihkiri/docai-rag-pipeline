"""
PDF to image conversion module.

Converts PDF pages to images suitable for OCR processing using pdf2image.
"""

from pathlib import Path
from typing import List, Optional

from PIL import Image

from utils.logger import get_logger

logger = get_logger(__name__)


class PDFParser:
    """
    Converts PDF documents to images for downstream OCR processing.

    Uses pdf2image (poppler) for high-quality conversion.
    """

    def __init__(self, dpi: int = 300, poppler_path: Optional[Path] = None) -> None:
        """
        Initialize the PDF parser.

        Args:
            dpi: Resolution for image conversion. Higher values improve
                 OCR accuracy but increase memory usage.
            poppler_path: Path to Poppler bin directory (e.g. poppler-25.12.0/Library/bin).
                         If None, uses system PATH.
        """
        self.dpi = dpi
        self.poppler_path = str(poppler_path) if poppler_path else None

    def convert_to_images(
        self,
        pdf_path: Path,
        first_page: Optional[int] = None,
        last_page: Optional[int] = None,
    ) -> List[Image.Image]:
        """
        Convert PDF pages to PIL images.

        Args:
            pdf_path: Path to the PDF file.
            first_page: First page to convert (1-indexed).
            last_page: Last page to convert (1-indexed).

        Returns:
            List of PIL Image objects, one per page.

        Raises:
            FileNotFoundError: If PDF does not exist.
            RuntimeError: If conversion fails.
        """
        try:
            from pdf2image import convert_from_path
        except ImportError:
            raise ImportError(
                "pdf2image is required. Install with: pip install pdf2image. "
                "On Windows, also install poppler: https://github.com/oschwartz10612/poppler-windows/releases"
            )

        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Converting PDF to images: {pdf_path.name} (DPI={self.dpi})")

        try:
            kwargs = dict(
                dpi=self.dpi,
                first_page=first_page,
                last_page=last_page,
                fmt="png",
            )
            if self.poppler_path:
                kwargs["poppler_path"] = self.poppler_path
            images = convert_from_path(str(pdf_path), **kwargs)
            logger.info(f"Converted {len(images)} pages from {pdf_path.name}")
            return images
        except Exception as e:
            logger.error(f"PDF conversion failed for {pdf_path}: {e}")
            raise RuntimeError(f"Failed to convert PDF: {e}") from e

    def get_page_count(self, pdf_path: Path) -> int:
        """
        Get the number of pages in a PDF.

        Args:
            pdf_path: Path to the PDF file.

        Returns:
            Number of pages.
        """
        try:
            import fitz  # PyMuPDF
        except ImportError:
            # Fallback: get count via pdf2image
            from pdf2image import pdfinfo_from_path
            kwargs = {}
            if self.poppler_path:
                kwargs["poppler_path"] = self.poppler_path
            info = pdfinfo_from_path(str(pdf_path), **kwargs)
            return info.get("Pages", 0)

        doc = fitz.open(str(pdf_path))
        count = len(doc)
        doc.close()
        return count
