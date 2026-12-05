"""
Standalone CLI script to score the resume against the job description.
Now uses ATSScorer with structured output and 4-pillar evaluation.
"""
import os
import sys
from ats_engine.scorer import ATSScorer


def read_file(path: str, fallback_path: str = None) -> str:
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return f.read().strip()
    if fallback_path and os.path.exists(fallback_path):
        with open(fallback_path, "r", encoding="utf-8") as f:
            return f.read().strip()
    raise FileNotFoundError(f"Required file not found: {path}")


def main():
    job_description = read_file("job_description.md", "Documents/job_description.md")
    resume_text = read_file("ats_corrected.md", "Documents/ats_corrected.md")

    scorer = ATSScorer()
    analysis = scorer.evaluate(resume_text, job_description)

    # Persist score and feedback artifacts
    with open("ats_score.txt", "w", encoding="utf-8") as f:
        f.write(str(analysis.overall_score))

    with open("ats_feedback.md", "w", encoding="utf-8") as f:
        f.write(analysis.actionable_feedback)

    print(f"Overall ATS Score: {analysis.overall_score}/100")
    print(f"Keyword Match: {analysis.keyword_match.score}/100 (Weight: 40%)")
    print(f"Impact & Metrics: {analysis.impact_and_quantification.score}/100 (Weight: 30%)")
    print(f"Structure: {analysis.structural_parsability.score}/100 (Weight: 15%)")
    print(f"Role Relevance: {analysis.role_relevance.score}/100 (Weight: 15%)")


if __name__ == "__main__":
    main()