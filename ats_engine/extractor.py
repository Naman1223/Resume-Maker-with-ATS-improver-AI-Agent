import os
from pathlib import Path


def resolve_file_path(path_str: str, default_candidates: list[str] = None) -> str:
    """Resolve a file path by checking given path and common candidate locations."""
    if path_str and os.path.exists(path_str):
        return str(Path(path_str).resolve())
    
    candidates = default_candidates or []
    for cand in candidates:
        if os.path.exists(cand):
            return str(Path(cand).resolve())
            
    raise FileNotFoundError(
        f"Could not locate file: '{path_str}'. Checked candidates: {candidates}"
    )


def extract_text_from_file(file_path: str) -> str:
    """Extract clean text/markdown from a PDF or text file."""
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
        
    ext = path.suffix.lower()
    
    if ext == ".pdf":
        try:
            from langchain_pymupdf4llm import PyMuPDF4LLMLoader
            loader = PyMuPDF4LLMLoader(str(path))
            docs = loader.load()
            content = "\n\n".join([doc.page_content for doc in docs]).strip()
            if content:
                return content
        except Exception:
            pass
            
        # Fallback to PyMuPDF direct fitz extraction
        try:
            import fitz
            doc = fitz.open(str(path))
            pages = [page.get_text("text") for page in doc]
            content = "\n\n".join(pages).strip()
            if content:
                return content
        except Exception:
            pass

        # Second fallback: pypdf
        try:
            from pypdf import PdfReader
            reader = PdfReader(str(path))
            pages = [p.extract_text() or "" for p in reader.pages]
            return "\n\n".join(pages).strip()
        except Exception as e:
            raise RuntimeError(f"Failed to extract text from PDF '{file_path}': {e}")
            
    elif ext in [".md", ".txt"]:
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
            
    else:
        raise ValueError(f"Unsupported file format: {ext}. Expected .pdf, .md, or .txt")
