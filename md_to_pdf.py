"""
Standalone script to convert ats_corrected.md to an ATS-compliant PDF resume.
"""
import sys
import os
from pathlib import Path
from ats_engine.pdf_generator import markdown_to_ats_pdf


def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else "ats_corrected.md"
    output_file = sys.argv[2] if len(sys.argv) > 2 else "ats_corrected_resume.pdf"
    
    # Check fallback in Documents/ if not in root
    if not os.path.exists(input_file) and os.path.exists(os.path.join("Documents", input_file)):
        input_file = os.path.join("Documents", input_file)
        
    if not os.path.exists(input_file):
        print(f"Error: Input file '{input_file}' not found.")
        sys.exit(1)
        
    with open(input_file, "r", encoding="utf-8") as f:
        md_text = f.read()
        
    out_path = markdown_to_ats_pdf(md_text, output_file)
    try:
        from rich.console import Console
        Console().print(f"[bold green]✓ ATS-compliant PDF generated successfully: {out_path}[/bold green]")
    except Exception:
        print(f"[OK] ATS-compliant PDF generated successfully: {out_path}")



if __name__ == "__main__":
    main()
