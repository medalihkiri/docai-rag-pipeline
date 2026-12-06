"""
Document AI pipeline for scanned PDF processing.

Orchestrates PDF → image → OCR → layout → tables → diagrams → output
with batch processing and multiprocessing support.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional

from parsers.pdf_parser import PDFParser
from parsers.ocr_parser import OCRParser
from parsers.layout_parser import LayoutDetector, LayoutBlock
from parsers.table_parser import TableExtractor
from parsers.diagram_parser import DiagramParser
from parsers.code_parser import CodeBlockDetector
from parsers.math_parser import MathParser
from formatters.markdown_formatter import MarkdownFormatter
from formatters.json_formatter import JSONFormatter
from rag.chunker import DocumentChunker
from utils.config import PipelineConfig
from utils.logger import get_logger

logger = get_logger(__name__)


def process_single_document(
    pdf_path: Path,
    config: PipelineConfig,
) -> Dict[str, Any]:
    """
    Process a single PDF document through the full pipeline.

    Args:
        pdf_path: Path to PDF file.
        config: Pipeline configuration.

    Returns:
        Dict with markdown, json, chunks, metadata.
    """
    pdf_parser = PDFParser(dpi=config.dpi, poppler_path=config.poppler_path)
    ocr_parser = OCRParser(use_gpu=config.use_gpu, lang=config.ocr_lang)
    layout_detector = LayoutDetector(use_layoutparser=True)
    table_extractor = TableExtractor()
    diagram_parser = DiagramParser()
    math_parser = MathParser(use_nougat=config.use_nougat)
    md_formatter = MarkdownFormatter(include_ascii_diagrams=config.generate_ascii_diagrams)
    json_formatter = JSONFormatter()
    chunker = DocumentChunker(
        chunk_size=config.chunk_size,
        chunk_overlap=config.chunk_overlap,
    )

    all_blocks: List[LayoutBlock] = []
    all_tables: List[Dict] = []
    all_figures: List[Dict] = []

    try:
        images = pdf_parser.convert_to_images(pdf_path)
    except Exception as e:
        logger.error(f"Failed to convert PDF {pdf_path}: {e}")
        return {
            "source": str(pdf_path),
            "markdown": "",
            "json": {},
            "chunks": [],
            "error": str(e),
        }

    for page_num, image in enumerate(images, start=1):
        # OCR
        ocr_results = ocr_parser.extract(image, page_num)

        # Layout
        blocks = layout_detector.detect(image, ocr_results, page_num)

        # Math enhancement
        blocks = math_parser.enhance_formula_blocks(blocks, image, page_num)

        # Tables
        tables = table_extractor.extract_tables(
            image, ocr_results, blocks, page_num
        )
        all_tables.extend(tables)

        # Figures -> ASCII
        figure_blocks = [b for b in blocks if b.block_type.value == "figure"]
        for block in figure_blocks:
            fig_result = diagram_parser.process_figure(
                image, block.bbox, page_num
            )
            all_figures.append(fig_result)

        all_blocks.extend(blocks)

    # Format outputs
    markdown = md_formatter.format(
        all_blocks, all_tables, all_figures, str(pdf_path)
    )
    json_doc = json_formatter.format(
        all_blocks, all_tables, all_figures, str(pdf_path),
        metadata={"pages": len(images)},
    )

    # Chunk for RAG
    chunks = chunker.chunk_document(markdown, str(pdf_path))

    return {
        "source": str(pdf_path),
        "markdown": markdown,
        "json": json_doc,
        "chunks": chunks,
        "metadata": {"pages": len(images)},
    }


class DocumentPipeline:
    """
    Main pipeline for batch PDF processing.

    Supports multiprocessing for parallel document handling.
    """

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        """
        Initialize pipeline.

        Args:
            config: Pipeline configuration. Uses defaults if None.
        """
        self.config = config or PipelineConfig()

    def process(
        self,
        input_dir: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        output_markdown: bool = True,
        output_json: bool = True,
        output_chunks: bool = False,
        output_ascii_diagrams: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Process all PDFs in input directory.

        Args:
            input_dir: Input directory. Uses config if None.
            output_dir: Output directory. Uses config if None.
            output_markdown: Whether to write Markdown files.
            output_json: Whether to write JSON files.
            output_chunks: Whether to write chunk JSON files.
            output_ascii_diagrams: Whether to include ASCII in output.

        Returns:
            List of result dicts per document.
        """
        input_path = Path(input_dir or self.config.input_dir)
        output_path = Path(output_dir or self.config.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        if not input_path.exists():
            logger.warning(f"Input directory does not exist: {input_path}")
            return []

        pdf_files = list(input_path.glob("**/*.pdf"))
        if not pdf_files:
            logger.warning(f"No PDF files found in {input_path}")
            return []

        logger.info(f"Processing {len(pdf_files)} PDF(s)")

        results = []
        if self.config.batch_size <= 1:
            for pdf_path in pdf_files:
                result = process_single_document(pdf_path, self.config)
                results.append(result)
                self._save_outputs(result, output_path, output_markdown, output_json, output_chunks)
        else:
            with ProcessPoolExecutor(max_workers=self.config.batch_size) as executor:
                futures = {
                    executor.submit(process_single_document, p, self.config): p
                    for p in pdf_files
                }
                for future in as_completed(futures):
                    pdf_path = futures[future]
                    try:
                        result = future.result()
                        results.append(result)
                        self._save_outputs(result, output_path, output_markdown, output_json, output_chunks)
                    except Exception as e:
                        logger.error(f"Failed {pdf_path}: {e}")
                        results.append({
                            "source": str(pdf_path),
                            "error": str(e),
                            "markdown": "",
                            "json": {},
                            "chunks": [],
                        })

        return results

    def _save_outputs(
        self,
        result: Dict[str, Any],
        output_path: Path,
        output_markdown: bool,
        output_json: bool,
        output_chunks: bool,
    ) -> None:
        """Save pipeline outputs to files."""
        source = Path(result.get("source", "document"))
        stem = source.stem

        if result.get("error"):
            return

        if output_markdown and result.get("markdown"):
            md_path = output_path / f"{stem}.md"
            md_path.write_text(result["markdown"], encoding="utf-8")
            logger.info(f"Saved Markdown: {md_path}")

        if output_json and result.get("json"):
            import json
            json_path = output_path / f"{stem}.json"
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(result["json"], f, indent=2, ensure_ascii=False)
            logger.info(f"Saved JSON: {json_path}")

        if output_chunks and result.get("chunks"):
            import json
            chunks_path = output_path / f"{stem}_chunks.json"
            with open(chunks_path, "w", encoding="utf-8") as f:
                json.dump(result["chunks"], f, indent=2, ensure_ascii=False)
            logger.info(f"Saved chunks: {chunks_path}")
