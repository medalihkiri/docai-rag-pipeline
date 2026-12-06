"""
Diagram and figure processing module.

Detects figures/diagrams and generates simplified ASCII representations
using OpenCV shape detection.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from utils.logger import get_logger

logger = get_logger(__name__)


class DiagramParser:
    """
    Detects figures and generates ASCII diagram representations.

    Uses OpenCV for contour/shape detection to infer structure.
    """

    def __init__(self) -> None:
        """Initialize diagram parser."""
        pass

    def process_figure(
        self,
        image: Image.Image,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        page_num: int = 1,
    ) -> Dict[str, Any]:
        """
        Process a figure region and generate ASCII representation.

        Args:
            image: Full page or cropped figure image.
            bbox: Bounding box (x1, y1, x2, y2) to crop. If None, use full image.
            page_num: Page number for metadata.

        Returns:
            Dict with 'ascii', 'shapes', 'page' keys.
        """
        try:
            import cv2
        except ImportError:
            logger.warning("OpenCV not available for diagram parsing")
            return {
                "ascii": "[Figure - ASCII not available]",
                "shapes": [],
                "page": page_num,
            }

        img_array = np.array(image)
        if img_array.ndim == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        if bbox:
            x1, y1, x2, y2 = bbox
            gray = gray[y1:y2, x1:x2]

        # Resize for processing
        h, w = gray.shape
        scale = min(200 / max(h, w), 1.0)
        if scale < 1:
            gray = cv2.resize(gray, None, fx=scale, fy=scale)

        # Edge detection and contours
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(
            edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        shapes = self._classify_shapes(contours)
        ascii_repr = self._shapes_to_ascii(shapes)

        return {
            "ascii": ascii_repr,
            "shapes": shapes,
            "page": page_num,
        }

    def _classify_shapes(
        self,
        contours: List,
    ) -> List[Dict[str, Any]]:
        """Classify contours as circles, rectangles, etc."""
        shapes = []
        try:
            import cv2
        except ImportError:
            return shapes

        for cnt in contours:
            if cv2.contourArea(cnt) < 100:
                continue
            approx = cv2.approxPolyDP(
                cnt, 0.04 * cv2.arcLength(cnt, True), True
            )
            n_vertices = len(approx)
            if n_vertices == 3:
                shape_type = "triangle"
            elif n_vertices == 4:
                shape_type = "rectangle"
            elif n_vertices > 6:
                shape_type = "circle"
            else:
                shape_type = "polygon"
            M = cv2.moments(cnt)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                shapes.append({
                    "type": shape_type,
                    "center": (cx, cy),
                    "area": cv2.contourArea(cnt),
                })
        return shapes

    def _shapes_to_ascii(self, shapes: List[Dict]) -> str:
        """
        Convert detected shapes to simple ASCII diagram.

        Creates a flow-like representation: [A] --> [B] --> [C]
        """
        if not shapes:
            return "[Diagram - structure detected]"

        # Sort by position (top to bottom, left to right)
        sorted_shapes = sorted(
            shapes,
            key=lambda s: (s["center"][1] // 20, s["center"][0]),
        )

        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        parts = []
        for i, s in enumerate(sorted_shapes[:10]):  # Limit to 10 nodes
            label = labels[i] if i < len(labels) else str(i)
            parts.append(f"[{label}]")
        return " ---> ".join(parts)
