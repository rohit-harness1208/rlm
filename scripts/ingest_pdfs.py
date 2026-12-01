"""
PDF Ingestion Script
====================
Extracts text from all PDFs in a source directory and writes a single
concatenated context file to data/vvpm_context.txt.

Usage:
    python scripts/ingest_pdfs.py [--pdf-dir <path>] [--out <path>]

Defaults:
    --pdf-dir   /path/to/pdf_docs
    --out       data/vvpm_context.txt
"""

import argparse
import os
import sys
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    print("pypdf not found — run:  pip install pypdf")
    sys.exit(1)


DEFAULT_PDF_DIR = "/path/to/pdf_docs"
DEFAULT_OUT = Path(__file__).parent.parent / "data" / "vvpm_context.txt"


def extract_pdf_text(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text()
        if text:
            pages.append(text.strip())
    return "\n\n".join(pages)


def ingest(pdf_dir: str, out_path: str) -> None:
    pdf_dir_path = Path(pdf_dir)
    pdfs = sorted(pdf_dir_path.glob("*.pdf"))

    if not pdfs:
        print(f"No PDFs found in {pdf_dir}")
        sys.exit(1)

    sections = []
    for pdf in pdfs:
        print(f"  Extracting: {pdf.name} ...", end=" ", flush=True)
        try:
            text = extract_pdf_text(pdf)
            char_count = len(text)
            sections.append(
                f"{'=' * 80}\n"
                f"SOURCE: {pdf.name}\n"
                f"{'=' * 80}\n\n"
                f"{text}"
            )
            print(f"{char_count:,} chars")
        except Exception as e:
            print(f"FAILED ({e})")

    combined = "\n\n\n".join(sections)

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(combined, encoding="utf-8")

    print(f"\nDone. {len(pdfs)} PDFs → {out} ({len(combined):,} chars total)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest VVPM PDFs into a single context file.")
    parser.add_argument("--pdf-dir", default=DEFAULT_PDF_DIR, help="Directory containing PDFs")
    parser.add_argument("--out", default=str(DEFAULT_OUT), help="Output text file path")
    args = parser.parse_args()

    print(f"Ingesting PDFs from: {args.pdf_dir}")
    ingest(args.pdf_dir, args.out)
