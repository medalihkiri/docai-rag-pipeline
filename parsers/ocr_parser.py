"""
OCR extraction module using PaddleOCR.

Extracts text from images with bounding box information for layout analysis.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from utils.logger import get_logger

logger = get_logger(__name__)


class OCRParser:
    """
    OCR extraction using PaddleOCR.

    Supports GPU acceleration and provides text with bounding boxes
    for layout-aware processing.
    """

    def __init__(
        self,
        use_gpu: bool = True,
        lang: str = "en",
        show_log: bool = False,
    ) -> None:
        """
        Initialize PaddleOCR.

        Args:
            use_gpu: Whether to use GPU acceleration.
            lang: Language code (e.g., 'en', 'ch', 'fr').
            show_log: Whether PaddleOCR should output its own logs.
        """
        self.use_gpu = use_gpu
        self.lang = lang
        self.show_log = show_log
        self._ocr = None

    def _get_ocr(self):
        """Lazy initialization of PaddleOCR to avoid import overhead."""
        if self._ocr is None:
            try:
                from paddleocr import PaddleOCR

                self._ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=self.lang,
                    use_gpu=self.use_gpu,
                    show_log=self.show_log,
                )
                logger.info(
                    f"PaddleOCR initialized (GPU={self.use_gpu}, lang={self.lang})"
                )
            except Exception as e:
                logger.warning(f"PaddleOCR GPU init failed, falling back to CPU: {e}")
                from paddleocr import PaddleOCR

                self._ocr = PaddleOCR(
                    use_angle_cls=True,
                    lang=self.lang,
                    use_gpu=False,
                    show_log=self.show_log,
                )
        return self._ocr

    def extract(
        self,
        image: Image.Image,
        page_num: int = 1,
    ) -> List[Dict[str, Any]]:
        """
        Extract text and bounding boxes from an image.

        Args:
            image: PIL Image or numpy array.
            page_num: Page number for metadata.

        Returns:
            List of dicts with keys: text, bbox, confidence, page.
        """
        ocr = self._get_ocr()

        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image

        if img_array.ndim == 2:
            img_array = np.stack([img_array] * 3, axis=-1)

        try:
            result = ocr.ocr(img_array, cls=True)
        except Exception as e:
            logger.error(f"OCR failed for page {page_num}: {e}")
            return []

        if not result or result[0] is None:
            return []

        extracted = []
        for line in result[0]:
            if not line:
                continue
            bbox, (text, confidence) = line
            extracted.append({
                "text": text.strip(),
                "bbox": self._bbox_to_xyxy(bbox),
                "confidence": float(confidence),
                "page": page_num,
            })

        return extracted

    def _bbox_to_xyxy(self, bbox: List) -> Tuple[int, int, int, int]:
        """Convert PaddleOCR bbox format to (x1, y1, x2, y2)."""
        pts = np.array(bbox)
        x1 = int(pts[:, 0].min())
        y1 = int(pts[:, 1].min())
        x2 = int(pts[:, 0].max())
        y2 = int(pts[:, 1].max())
        return (x1, y1, x2, y2)

    def extract_full_text(self, image: Image.Image, page_num: int = 1) -> str:
        """
        Extract plain text from image (no bbox info).

        Args:
            image: PIL Image.
            page_num: Page number.

        Returns:
            Concatenated text from all detected regions.
        """
        items = self.extract(image, page_num)
        return "\n".join(item["text"] for item in items if item["text"])
