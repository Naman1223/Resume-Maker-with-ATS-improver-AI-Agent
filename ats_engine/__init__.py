"""ATS Engine package for Resume Maker with ATS Improver AI Agent."""
from .schemas import (
    ATSAnalysis,
    GuardCheckResult,
    IterationSnapshot,
    PillarScore,
    RuleScoreBreakdown,
    TFIDFScoreBreakdown,
)
from .extractor import extract_text_from_file
from .rule_scorer import RuleBasedScorer, compute_keyword_coverage, extract_informative_keywords
from .tfidf_scorer import TFIDFScorer, DEFAULT_JD_CORPUS
from .scorer import ATSScorer, parse_llm_score_json
from .rewriter import ATSRewriter
from .guardrails import (
    verify_and_heal_resume,
    compute_resume_diff_stats,
    check_truthfulness_guard,
    extract_entities,
)
from .pdf_generator import markdown_to_ats_pdf
from .orchestrator import ATSOptimizationPipeline, OptimizationResult
from .evaluation import (
    IndependentScorer,
    SystemRunOutput,
    compute_score_agreement,
    evaluate_pairs,
    pearson_correlation,
    run_ablations,
    run_system,
    spearman_correlation,
    split_job_descriptions,
    wilcoxon_signed_rank,
)

__all__ = [
    "ATSAnalysis",
    "GuardCheckResult",
    "IterationSnapshot",
    "PillarScore",
    "RuleScoreBreakdown",
    "TFIDFScoreBreakdown",
    "extract_text_from_file",
    "RuleBasedScorer",
    "compute_keyword_coverage",
    "extract_informative_keywords",
    "TFIDFScorer",
    "DEFAULT_JD_CORPUS",
    "ATSScorer",
    "parse_llm_score_json",
    "ATSRewriter",
    "verify_and_heal_resume",
    "compute_resume_diff_stats",
    "check_truthfulness_guard",
    "extract_entities",
    "markdown_to_ats_pdf",
    "ATSOptimizationPipeline",
    "OptimizationResult",
    "IndependentScorer",
    "SystemRunOutput",
    "compute_score_agreement",
    "evaluate_pairs",
    "pearson_correlation",
    "run_ablations",
    "run_system",
    "spearman_correlation",
    "split_job_descriptions",
    "wilcoxon_signed_rank",
]
