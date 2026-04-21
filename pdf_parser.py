"""
PDF Resume Parser
Extracts clean text from uploaded PDF resumes.
Requires: pip install pdfplumber
"""

import os
import re
from pathlib import Path


def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Extract raw text from a PDF resume using pdfplumber.
    Falls back gracefully if the file is scanned/image-based.
    
    Args:
        pdf_path: path to the PDF file
    
    Returns:
        Cleaned text string
    """
    try:
        import pdfplumber
    except ImportError:
        raise ImportError("Install pdfplumber: pip install pdfplumber")

    text_parts = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

    if not text_parts:
        return ""

    raw_text = "\n".join(text_parts)
    return clean_extracted_text(raw_text)


def clean_extracted_text(text: str) -> str:
    """
    Post-process extracted PDF text:
    - Remove excessive whitespace
    - Fix common PDF extraction artifacts
    - Normalize line breaks
    """
    # Remove non-printable characters
    text = re.sub(r'[^\x20-\x7E\n]', ' ', text)
    # Collapse multiple spaces
    text = re.sub(r' {2,}', ' ', text)
    # Collapse 3+ newlines into 2
    text = re.sub(r'\n{3,}', '\n\n', text)
    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.split('\n')]
    return '\n'.join(lines).strip()


def batch_extract_pdfs(folder_path: str) -> list[dict]:
    """
    Extract text from all PDF files in a folder.
    Returns list of {"name": filename, "resume": text} dicts
    ready to pass into rank_candidates().
    
    Args:
        folder_path: directory containing PDF resumes
    
    Returns:
        list of candidate dicts
    """
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    candidates = []
    pdf_files = list(folder.glob("*.pdf"))

    if not pdf_files:
        print(f"No PDF files found in {folder_path}")
        return []

    for pdf_file in pdf_files:
        print(f"  Extracting: {pdf_file.name}")
        try:
            text = extract_text_from_pdf(str(pdf_file))
            if text.strip():
                # Use filename (without extension) as candidate name
                name = pdf_file.stem.replace("_", " ").replace("-", " ").title()
                candidates.append({"name": name, "resume": text})
            else:
                print(f"  Warning: No text extracted from {pdf_file.name} (may be scanned)")
        except Exception as e:
            print(f"  Error processing {pdf_file.name}: {e}")

    print(f"\nSuccessfully parsed {len(candidates)} of {len(pdf_files)} PDFs.")
    return candidates


# ─────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from ats_pipeline import rank_candidates, screen_resume

    JD = """
    Senior Data Scientist — 5+ years experience. Python, TensorFlow or PyTorch,
    NLP, AWS or GCP, SQL, data pipelines, MLOps.
    """

    if len(sys.argv) > 1:
        # Single PDF: python pdf_parser.py resume.pdf
        pdf_path = sys.argv[1]
        print(f"Extracting text from: {pdf_path}")
        text = extract_text_from_pdf(pdf_path)
        print("\n--- Extracted Text Preview ---")
        print(text[:500], "...")
        result = screen_resume(text, JD, candidate_name=Path(pdf_path).stem)
        print(f"\nScore: {result.score}/100 — {result.verdict}")
        print(f"Why: {result.explanation}")

    elif len(sys.argv) > 1 and os.path.isdir(sys.argv[1]):
        # Folder of PDFs: python pdf_parser.py ./resumes/
        candidates = batch_extract_pdfs(sys.argv[1])
        ranked = rank_candidates(candidates, JD)
        for i, r in enumerate(ranked, 1):
            print(f"#{i} {r.candidate_name}: {r.score}/100 — {r.verdict}")

    else:
        print("Usage:")
        print("  python pdf_parser.py resume.pdf          # single resume")
        print("  python pdf_parser.py ./resumes_folder/   # batch ranking")
