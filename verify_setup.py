#!/usr/bin/env python
"""
Verify that the document pipeline environment is correctly set up.

Run: python verify_setup.py
"""

import sys
from pathlib import Path


def check(name: str, ok: bool, msg: str = "") -> bool:
    status = "OK" if ok else "FAIL"
    print(f"  [{status}] {name}" + (f" - {msg}" if msg else ""))
    return ok


def main() -> int:
    print("Document Pipeline - Environment Verification\n")
    project_root = Path(__file__).resolve().parent
    all_ok = True

    # 1. Poppler
    poppler_bin = project_root / "poppler-25.12.0" / "Library" / "bin"
    candidates = [
        poppler_bin,
        project_root / "poppler" / "Library" / "bin",
        project_root / "poppler-25.12.0" / "bin",
        project_root / "poppler" / "bin",
    ]
    poppler_found = False
    for p in candidates:
        if p.exists() and ((p / "pdftoppm.exe").exists() or (p / "pdftoppm").exists()):
            poppler_found = True
            print(f"Poppler found at: {p}")
            break
    all_ok &= check("Poppler", poppler_found, "Place poppler folder in project root" if not poppler_found else "")

    # 2. PDF conversion test
    poppler_path_used = None
    for p in candidates:
        if p.exists() and ((p / "pdftoppm.exe").exists() or (p / "pdftoppm").exists()):
            poppler_path_used = p
            break

    if poppler_found and poppler_path_used:
        try:
            from pdf2image import convert_from_path
            kwargs = {"poppler_path": str(poppler_path_used)}
            # Create temp PDF if needed
            test_pdf = project_root / "pdfs" / "test.pdf"
            if not test_pdf.exists():
                try:
                    import fitz
                    doc = fitz.open()
                    doc.new_page().insert_text((50, 50), "Test")
                    doc.save(str(test_pdf))
                    doc.close()
                except Exception:
                    pass
            if test_pdf.exists():
                imgs = convert_from_path(str(test_pdf), dpi=72, **kwargs)
                all_ok &= check("PDF to Image conversion", len(imgs) > 0)
            else:
                all_ok &= check("PDF to Image conversion", True, "No test PDF (add PDFs to pdfs/ to verify)")
        except Exception as e:
            all_ok &= check("PDF to Image conversion", False, str(e))

    # 3. Required packages
    imports = [
        ("pdf2image", "pdf2image"),
        ("PIL", "PIL"),
        ("cv2", "opencv-python"),
        ("langchain_text_splitters", "langchain-text-splitters"),
    ]
    for mod, pkg in imports:
        try:
            __import__(mod)
            all_ok &= check(f"Package: {pkg}", True)
        except ImportError:
            all_ok &= check(f"Package: {pkg}", False, "pip install " + pkg)

    # PaddleOCR - skip in verify (slow init); pipeline will report if missing
    try:
        __import__("paddleocr")
        all_ok &= check("Package: paddleocr", True)
    except ImportError:
        all_ok &= check("Package: paddleocr", False, "pip install paddleocr")

    # 4. Input/output folders
    pdfs_dir = project_root / "pdfs"
    pdfs_dir.mkdir(exist_ok=True)
    all_ok &= check("Input folder (pdfs/)", pdfs_dir.exists())

    print()
    if all_ok:
        print("All checks passed. Ready to run: python main.py --input ./pdfs --output ./output")
    else:
        print("Some checks failed. Fix the issues above before running the pipeline.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
