"""Utility functions for resume document conversions."""
from ats_engine.extractor import extract_text_from_file


def extract_text(pdf_path: str) -> str:
    """Extract markdown text from a resume PDF or text file."""
    return extract_text_from_file(pdf_path)
