from typing import List, Optional
from pydantic import BaseModel, Field


class PillarScore(BaseModel):
    """Evaluation of an individual ATS scoring pillar."""
    score: int = Field(
        ge=0, le=100,
        description="Numeric score between 0 and 100 for this specific pillar"
    )
    weight_pct: int = Field(
        description="Weight percentage of this pillar in overall evaluation (e.g., 40, 30, 15)"
    )
    reasoning: str = Field(
        description="Concise rationale explaining why this score was given, citing specific evidence from the resume"
    )


class RuleScoreBreakdown(BaseModel):
    """Deterministic rule-based ATS breakdown (Eq. 5 and Eq. 6)."""
    score: float = Field(ge=0.0, le=100.0)
    keyword_coverage: float = Field(ge=0.0, le=1.0)
    section_completeness: float = Field(ge=0.0, le=1.0)
    format_score: float = Field(ge=0.0, le=1.0)
    jd_keywords: List[str] = Field(default_factory=list)
    resume_keywords: List[str] = Field(default_factory=list)
    matched_keywords: List[str] = Field(default_factory=list)
    missing_keywords: List[str] = Field(default_factory=list)
    present_sections: List[str] = Field(default_factory=list)
    missing_sections: List[str] = Field(default_factory=list)
    passed_format_checks: List[str] = Field(default_factory=list)
    failed_format_checks: List[str] = Field(default_factory=list)
    notes: List[str] = Field(default_factory=list)


class TFIDFScoreBreakdown(BaseModel):
    """TF-IDF cosine similarity breakdown against a reference JD corpus (Eq. 7)."""
    score: float = Field(ge=0.0, le=100.0)
    high_weight_missing_terms: List[str] = Field(default_factory=list)
    top_jd_terms: List[str] = Field(default_factory=list)


class GuardCheckResult(BaseModel):
    """Entity-level truthfulness guard output (Eq. 8)."""
    unsupported_count: int = Field(ge=0, default=0)
    unsupported_claims: List[str] = Field(default_factory=list)
    original_entities: List[str] = Field(default_factory=list)
    rewritten_entities: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    retries_used: int = 0
    rejected: bool = False


class ATSAnalysis(BaseModel):
    """Complete ATS scoring evaluation and gap analysis."""
    overall_score: int = Field(
        ge=0, le=100,
        description="Overall weighted ATS score between 0 and 100"
    )

    keyword_match: PillarScore = Field(
        description="Pillar 1 (40% weight): Presence and depth of hard skills, technologies, frameworks, and certifications from the JD"
    )
    impact_and_quantification: PillarScore = Field(
        description="Pillar 2 (30% weight): Use of quantified metrics (%, $, numbers) and alignment with Google's X-Y-Z formula (Accomplished X, measured by Y, by doing Z)"
    )
    structural_parsability: PillarScore = Field(
        description="Pillar 3 (15% weight): ATS standard headings, single-column readability, clean bullet structure, absence of parsing hazards"
    )
    role_relevance: PillarScore = Field(
        description="Pillar 4 (15% weight): Job title alignment, depth of relevant experience, and seniority fit"
    )

    extracted_jd_keywords: List[str] = Field(
        default_factory=list,
        description="Top 10-15 critical technical and domain keywords extracted from the Job Description"
    )
    matched_keywords: List[str] = Field(
        default_factory=list,
        description="Keywords from the JD that are effectively represented in the candidate's resume"
    )
    missing_critical_keywords: List[str] = Field(
        default_factory=list,
        description="Important JD keywords that are missing or underrepresented in the resume"
    )
    unsupported_missing_keywords: List[str] = Field(
        default_factory=list,
        description="Missing JD keywords that have NO factual support in the original resume and must NOT be added"
    )

    xyz_bullet_recommendations: List[str] = Field(
        default_factory=list,
        description="Specific existing bullet points from the resume rewritten into Google's X-Y-Z formula (Accomplished [X] as measured by [Y], by doing [Z])"
    )
    key_strengths: List[str] = Field(
        default_factory=list,
        description="Top 2-4 areas where the candidate already strongly matches the job requirements"
    )
    critical_gaps: List[str] = Field(
        default_factory=list,
        description="Top 2-4 critical gaps that need immediate correction to maximize ATS pass-through"
    )
    actionable_feedback: str = Field(
        description="Detailed, structured numbered feedback (in markdown) guiding the resume rewrite to exceed a score of 90"
    )

    # Hybrid scoring metadata (Eq. 4)
    hybrid_score: Optional[float] = None
    llm_score: Optional[float] = None
    tfidf_score: Optional[float] = None
    rule_score: Optional[float] = None
    keyword_coverage: Optional[float] = None
    high_weight_missing_tfidf_terms: List[str] = Field(default_factory=list)
    rule_notes: List[str] = Field(default_factory=list)
    needs_manual_review: bool = False
    used_fallback: bool = False
    alpha: float = 0.6
    beta: float = 0.2
    gamma: float = 0.2


class IterationSnapshot(BaseModel):
    """Snapshot of a single optimization cycle."""
    iteration: int
    score: float
    analysis: ATSAnalysis
    resume_content: str
    diff_summary: Optional[str] = None
    guard_result: Optional[GuardCheckResult] = None
    llm_calls: int = 0
