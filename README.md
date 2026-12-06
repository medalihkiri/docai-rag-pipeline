# Document AI Pipeline for RAG Ingestion

> **Created:** March 12, 2026 · **Last Updated:** June 1, 2026  
> **Category:** AI & Data Engineering · **Status:** Local Document AI & RAG Ingestion Pipeline

A production-ready Python pipeline that converts scanned PDFs into structured Markdown and JSON suitable for Retrieval Augmented Generation (RAG) systems. The system runs fully locally and supports batch processing of large document collections.

## Features

- **PDF → Image**: High-quality conversion using pdf2image (Poppler)
- **OCR**: PaddleOCR with GPU acceleration support
- **Layout Detection**: LayoutParser for titles, headings, paragraphs, code, tables, figures (with heuristic fallback)
- **Table Extraction**: Reconstructs tables as Markdown
- **Diagram Handling**: OpenCV-based shape detection with ASCII representations
- **Code Block Detection**: Heuristic identification of programming code
- **Math Formulas**: Optional Nougat OCR; fallback to standard OCR with LaTeX wrapping
- **RAG Chunking**: LangChain text splitters preserving code, tables, and formulas

## Project Structure

```
docai-rag-pipeline/
├── parsers/           # Document parsing modules
│   ├── pdf_parser.py      # PDF → image conversion
│   ├── ocr_parser.py      # PaddleOCR extraction
│   ├── layout_parser.py   # Layout detection
│   ├── table_parser.py   # Table extraction
│   ├── diagram_parser.py  # Figure/diagram processing
│   ├── code_parser.py    # Code block detection
│   └── math_parser.py    # Math formula handling
├── formatters/        # Output formatters
│   ├── markdown_formatter.py
│   └── json_formatter.py
├── rag/               # RAG preparation
│   └── chunker.py         # Semantic chunking
├── utils/              # Utilities
│   ├── logger.py
│   └── config.py
├── pipeline.py         # Main pipeline orchestration
├── main.py             # CLI entry point
├── requirements.txt
└── README.md
```

## Installation

### 1. Create virtual environment (recommended)

```bash
python -m venv venv
venv\Scripts\activate   # Windows
# or: source venv/bin/activate  # Linux/Mac
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. System dependencies

- **Poppler** (for pdf2image): Required for PDF conversion.
  - **Project-local (recommended)**: Place the `poppler-25.12.0` folder (or `poppler`) in the project root. The pipeline auto-detects `poppler-25.12.0/Library/bin` or `poppler/Library/bin`.
  - **Windows (system)**: Download from [poppler-windows](https://github.com/oschwartz10612/poppler-windows/releases) and add the `bin` folder to PATH.
  - **Linux**: `sudo apt install poppler-utils`
  - **Mac**: `brew install poppler`

- **LayoutParser** (optional): For layout detection, install detectron2:
  ```bash
  pip install detectron2
  ```
  If unavailable, the pipeline falls back to heuristic layout detection.

### 4. GPU support (optional)

For faster OCR with PaddleOCR:
- Install CUDA-enabled PyTorch: `pip install torch --index-url https://download.pytorch.org/whl/cu118`
- Or use `paddlepaddle-gpu` instead of `paddlepaddle` in requirements.txt

## Verify setup

Run the verification script to confirm Poppler and dependencies are correctly configured:

```bash
python verify_setup.py
```

## Usage

### Basic usage

```bash
python main.py --input ./pdfs --output ./output
```

### With RAG chunks

```bash
python main.py --input ./pdfs --output ./output --chunk
```

### Full options

```bash
python main.py --input ./pdfs --output ./output \
  --chunk \
  --no-ascii-diagrams \
  --batch-size 2 \
  --dpi 300 \
  --chunk-size 1000 \
  --chunk-overlap 200 \
  --no-gpu \
  --verbose
```

### CLI options

| Option | Default | Description |
|--------|---------|-------------|
| `--input`, `-i` | `./pdfs` | Input directory with PDFs |
| `--output`, `-o` | `./output` | Output directory |
| `--chunk` | False | Generate RAG chunk JSON files |
| `--no-markdown` | - | Disable Markdown output |
| `--no-json` | - | Disable JSON output |
| `--no-ascii-diagrams` | - | Disable ASCII diagram generation |
| `--batch-size` | 4 | Parallel documents (multiprocessing) |
| `--dpi` | 300 | PDF to image DPI |
| `--chunk-size` | 1000 | RAG chunk size (chars) |
| `--chunk-overlap` | 200 | Chunk overlap |
| `--no-gpu` | - | Disable GPU for OCR |
| `--verbose`, `-v` | - | Debug logging |

## Output Example

### Markdown

```markdown
# Section Title

Paragraph text extracted from OCR.

## Code Example

```python
def train():
    pass
```

## Diagram

[A] ---> [B] ---> [C]

## Table

| Epoch | Loss |
| ----- | ---- |
| 1     | 0.25 |
```

### Chunk metadata

Each RAG chunk includes:
- `content`: Text content
- `metadata`: `source`, `page`, `chunk_index`

## Performance

- **Batch processing**: Use `--batch-size N` for parallel document processing
- **GPU**: Enable GPU for PaddleOCR when available
- **Large documents**: Processed page-by-page to manage memory
- **LayoutParser**: Optional; use heuristics for faster startup when detectron2 is not installed

## Error handling

The pipeline logs errors and continues processing. Failed documents are reported in the final summary. Check logs for details.

## License

MIT
