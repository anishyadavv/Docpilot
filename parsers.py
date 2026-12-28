"""Parse .md, .txt, .docx, and .pdf bytes into normalized text."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ParsedDocument:
    filename: str
    file_type: str
    text: str


def parse_document(filename: str, content: bytes) -> ParsedDocument:
    """Extract clean text from supported file formats."""
    ext = Path(filename).suffix.lower()

    if ext in (".md", ".markdown", ".txt"):
        text = content.decode("utf-8", errors="replace").strip()
        return ParsedDocument(filename=filename, file_type=ext.lstrip("."), text=text)

    if ext == ".docx":
        import docx

        doc = docx.Document(io.BytesIO(content))
        text = "\n\n".join(p.text.strip() for p in doc.paragraphs if p.text.strip())
        return ParsedDocument(filename=filename, file_type="docx", text=text)

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(content))
        pages = [(page.extract_text() or "").strip() for page in reader.pages]
        text = "\n\n".join(p for p in pages if p)
        return ParsedDocument(filename=filename, file_type="pdf", text=text)

    raise ValueError(f"Unsupported format '{ext}'. Use .md, .txt, .docx, or .pdf.")
