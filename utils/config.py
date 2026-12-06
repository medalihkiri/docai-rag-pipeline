"""
Configuration for the document AI pipeline.

Centralizes pipeline settings and parameters.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


def _default_poppler_path() -> Optional[Path]:
    """Auto-detect project-local Poppler bin directory."""
    project_root = Path(__file__).resolve().parent.parent
    candidates = [
        project_root / "poppler-25.12.0" / "Library" / "bin",
        project_root / "poppler" / "Library" / "bin",
        project_root / "poppler-25.12.0" / "bin",
        project_root / "poppler" / "bin",
    ]
    for p in candidates:
        if p.exists() and ((p / "pdftoppm.exe").exists() or (p / "pdftoppm").exists()):
            return p
    return None


@dataclass
class PipelineConfig:
    """
    Configuration for the PDF parsing pipeline.

    Attributes:
        input_dir: Directory containing input PDFs.
        output_dir: Directory for output files.
        use_gpu: Whether to use GPU acceleration for OCR.
        batch_size: Number of documents to process in parallel.
        dpi: DPI for PDF to image conversion.
        ocr_lang: Language code for PaddleOCR.
        preserve_code_blocks: Whether to preserve code block structure.
        generate_ascii_diagrams: Whether to generate ASCII diagram representations.
        chunk_size: Target size for RAG chunks.
        chunk_overlap: Overlap between consecutive chunks.
    """

    input_dir: Path = Path("./pdfs")
    output_dir: Path = Path("./output")
    poppler_path: Optional[Path] = None  # Auto-detected if None
    use_gpu: bool = True
    batch_size: int = 4
    dpi: int = 300
    ocr_lang: str = "en"
    preserve_code_blocks: bool = True
    generate_ascii_diagrams: bool = True
    chunk_size: int = 1000
    chunk_overlap: int = 200
    use_nougat: bool = False  # Optional: Nougat for math, can be slow

    def __post_init__(self) -> None:
        """Ensure paths are Path objects and auto-detect Poppler if needed."""
        if isinstance(self.input_dir, str):
            self.input_dir = Path(self.input_dir)
        if isinstance(self.output_dir, str):
            self.output_dir = Path(self.output_dir)
        if self.poppler_path is None:
            self.poppler_path = _default_poppler_path()
        elif isinstance(self.poppler_path, str):
            self.poppler_path = Path(self.poppler_path)
