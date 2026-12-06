"""
CLI entry point for the document AI pipeline.

Processes scanned PDFs into structured Markdown and JSON for RAG systems.
"""

import argparse
from pathlib import Path

from pipeline import DocumentPipeline
from utils.config import PipelineConfig
from utils.logger import setup_logger, get_logger

logger = get_logger(__name__)


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Parse scanned PDFs into structured Markdown and JSON for RAG systems.",
        epilog="Example: python main.py --input ./pdfs --output ./output --chunk",
    )
    parser.add_argument(
        "--input", "-i",
        type=Path,
        default=Path("./pdfs"),
        help="Input directory containing PDF files.",
    )
    parser.add_argument(
        "--output", "-o",
        type=Path,
        default=Path("./output"),
        help="Output directory for generated files.",
    )
    parser.add_argument(
        "--chunk",
        action="store_true",
        help="Generate RAG chunk JSON files.",
    )
    parser.add_argument(
        "--no-markdown",
        action="store_true",
        help="Disable Markdown output.",
    )
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="Disable JSON output.",
    )
    parser.add_argument(
        "--no-ascii-diagrams",
        action="store_true",
        help="Disable ASCII diagrams in output.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Number of documents to process in parallel (default: 4).",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="DPI for PDF to image conversion (default: 300).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=1000,
        help="Target chunk size for RAG (default: 1000).",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=200,
        help="Chunk overlap for RAG (default: 200).",
    )
    parser.add_argument(
        "--poppler-path",
        type=Path,
        default=None,
        help="Path to Poppler bin directory. Auto-detects project-local poppler if not set.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable GPU acceleration for OCR.",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable verbose logging.",
    )
    return parser.parse_args()


def main() -> None:
    """Run the document pipeline."""
    args = parse_args()

    setup_logger(level="DEBUG" if args.verbose else "INFO")

    output_markdown = not args.no_markdown
    output_json = not args.no_json
    output_ascii_diagrams = not args.no_ascii_diagrams

    config = PipelineConfig(
        input_dir=args.input,
        output_dir=args.output,
        poppler_path=args.poppler_path,
        use_gpu=not args.no_gpu,
        batch_size=args.batch_size,
        dpi=args.dpi,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        generate_ascii_diagrams=output_ascii_diagrams,
    )

    if config.poppler_path:
        logger.info(f"Using Poppler from: {config.poppler_path}")
    else:
        logger.warning("Poppler path not found. Ensure poppler is in project folder (e.g. poppler-25.12.0/Library/bin) or in PATH.")

    pipeline = DocumentPipeline(config)
    results = pipeline.process(
        input_dir=args.input,
        output_dir=args.output,
        output_markdown=output_markdown,
        output_json=output_json,
        output_chunks=args.chunk,
        output_ascii_diagrams=output_ascii_diagrams,
    )

    success = sum(1 for r in results if not r.get("error"))
    logger.info(f"Completed: {success}/{len(results)} documents processed")


if __name__ == "__main__":
    main()
