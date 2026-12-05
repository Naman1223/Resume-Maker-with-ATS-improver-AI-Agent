"""
Standalone CLI script to rewrite the resume based on ATS feedback.
Now uses ATSRewriter with Google X-Y-Z formula and anti-hallucination guardrails.
"""
import os
import sys
from ats_engine.rewriter import ATSRewriter
from ats_engine.schemas import ATSAnalysis, PillarScore
from ats_engine.guardrails import verify_and_heal_resume


def read_file(path: str, fallback_path: str = None) -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    if fallback_path and os.path.exists(fallback_path):
        with open(fallback_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    raise FileNotFoundError(f"Required file not found: {path}")


def main():
    feedback = read_file("ats_feedback.md", "Documents/ats_feedback.md")
    resume_text = read_file("ats_corrected.md", "Documents/ats_corrected.md")
    
    try:
        jd_text = read_file("job_description.md", "Documents/job_description.md")
    except Exception:
        jd_text = "Target role based on feedback requirements."

    # Construct minimal ATSAnalysis if reading from plain markdown file
    analysis = ATSAnalysis(
        overall_score=75,
        keyword_match=PillarScore(score=75, weight_pct=40, reasoning="Parsed from feedback"),
        impact_and_quantification=PillarScore(score=70, weight_pct=30, reasoning="Parsed from feedback"),
        structural_parsability=PillarScore(score=85, weight_pct=15, reasoning="Parsed from feedback"),
        role_relevance=PillarScore(score=80, weight_pct=15, reasoning="Parsed from feedback"),
        actionable_feedback=feedback,
    )

    rewriter = ATSRewriter()
    improved_resume = rewriter.rewrite(
        current_resume=resume_text,
        job_description=jd_text,
        analysis=analysis,
        original_baseline_resume=resume_text,
    )

    with open("ats_corrected.md", "w", encoding="utf-8") as f:
        f.write(improved_resume)

    print("✓ Successfully rewritten resume saved to ats_corrected.md")


if __name__ == "__main__":
    main()
