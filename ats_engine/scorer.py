import json
import os
import re
from typing import Any, Callable, Optional, Sequence, Tuple
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import ValidationError

from .retry_utils import QuotaExhaustedError, invoke_with_retry
from .rule_scorer import RuleBasedScorer
from .schemas import ATSAnalysis, PillarScore, RuleScoreBreakdown, TFIDFScoreBreakdown
from .tfidf_scorer import TFIDFScorer

load_dotenv()

SYSTEM_SCORING_PROMPT_TEMPLATE = """You are a Senior Technical Recruiter and Enterprise ATS (Applicant Tracking System) Evaluation Expert.
Your objective is to conduct a rigorous, objective evaluation of how well a candidate's Resume aligns with the target Job Description (JD) below.

### TARGET JOB DESCRIPTION:
{job_description}

### SCORING RUBRIC (Strict Compliance):
Calculate the score based on four weighted pillars:
1. Keyword Match (40% Weight):
   - Presence, context, and depth of hard skills, domain tools, libraries, and certifications explicitly specified in the JD.
2. Impact & Quantification (30% Weight):
   - Use of metrics (%, $, numbers, latency reductions, user scale) and strong action verbs.
   - Alignment with Google's X-Y-Z formula: "Accomplished [X] as measured by [Y], by doing [Z]".
3. Structural Parsability (15% Weight):
   - Logical section flow, standard ATS headers (Summary, Experience, Education, Skills, Projects), clean bulleting, absence of parsing hazards.
4. Role Relevancy (15% Weight):
   - Alignment of target job title, seniority level, and depth of domain experience with the role requirements.

### HARD CONSTRAINTS:
- If the resume is missing more than 3 core technical skills/frameworks explicitly required by the JD, the overall score MUST NOT exceed 75.
- If the work experience and project bullets lack quantifiable numbers/metrics, the Impact score MUST NOT exceed 60.
- Overall score MUST be an integer between 0 and 100 representing the true weighted synthesis of all 4 pillars.

### YOUR TASK:
1. Extract top 10-15 hard skills and domain requirements from the Job Description.
2. Cross-reference them against the Resume and identify matched vs missing critical keywords.
3. Explicitly identify which missing keywords / high-weight TF-IDF terms have NO factual support in the Original Resume (`unsupported_missing_keywords`) and therefore MUST NOT be fabricated or added.
4. Select 2-3 weak or unquantified bullets from the resume and rewrite them into the Google X-Y-Z formula as concrete recommendations.
5. Produce numbered, actionable feedback (`actionable_feedback`) in markdown explaining how to reach a score above 90 while keeping the resume ATS-friendly, readable, and well structured without adding unsupported claims.
6. Return the full structured evaluation conforming strictly to the requested JSON schema.
"""


def parse_llm_score_json(raw_output: Any) -> Optional[dict]:
    """
    Parse an LLM response (dict, ATSAnalysis, or raw JSON/fenced string) into a dict
    containing at least a valid numeric `overall_score` in [0, 100].
    Returns None if parsing fails.
    """
    if isinstance(raw_output, ATSAnalysis):
        return raw_output.model_dump()

    if isinstance(raw_output, dict):
        data = raw_output
    elif isinstance(raw_output, str):
        text = raw_output.strip()
        fence = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, re.IGNORECASE)
        if fence:
            text = fence.group(1).strip()
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            obj_match = re.search(r"\{[\s\S]*\}", text)
            if not obj_match:
                return None
            try:
                data = json.loads(obj_match.group(0))
            except json.JSONDecodeError:
                return None
    else:
        return None

    if not isinstance(data, dict) or "overall_score" not in data:
        return None

    try:
        score = float(data["overall_score"])
    except (TypeError, ValueError):
        return None

    if not (0.0 <= score <= 100.0):
        return None

    data["overall_score"] = int(round(score))
    return data


def _resolve_weights(
    alpha: float,
    beta: float,
    gamma: float,
    use_tfidf: bool,
) -> Tuple[float, float, float]:
    """Normalize (alpha, beta, gamma) to sum to 1.0, zeroing beta when TF-IDF is disabled."""
    if alpha < 0 or beta < 0 or gamma < 0:
        raise ValueError("Scoring weights alpha, beta, gamma must be non-negative.")

    eff_beta = beta if use_tfidf else 0.0
    total = alpha + eff_beta + gamma
    if total <= 0:
        raise ValueError("At least one scoring weight must be strictly positive.")

    return alpha / total, eff_beta / total, gamma / total


class ATSScorer:
    """
    Hybrid ATS evaluator combining:
      - LLM critic evaluation (S_LLM) at temperature 0
      - TF-IDF cosine similarity (S_TFIDF) against reference Collection A (Eq. 7)
      - Deterministic rule-based scoring (S_rule, Eq. 5 & 6)
    Hybrid score (Eq. 4): S = alpha * S_LLM + beta * S_TFIDF + gamma * S_rule
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.0,
        alpha: float = 0.6,
        beta: float = 0.2,
        gamma: float = 0.2,
        use_tfidf: bool = True,
        reference_jds: Optional[Sequence[str]] = None,
        api_key: Optional[str] = None,
        llm_client: Optional[Any] = None,
        seed: Optional[int] = None,
    ):
        resolved_model = (
            model_name
            or (os.getenv("SCORER_MODEL") or "").strip()
            or (os.getenv("MODEL_NAME") or "").strip()
            or "gemini-2.5-flash"
        )
        self.model_name = resolved_model
        self.temperature = temperature
        self.use_tfidf = use_tfidf
        self.seed = seed
        self.alpha, self.beta, self.gamma = _resolve_weights(alpha, beta, gamma, use_tfidf)

        self.rule_scorer = RuleBasedScorer()
        self.tfidf_scorer = TFIDFScorer(reference_jds=reference_jds)
        self.llm_client = llm_client

        if self.llm_client is None:
            self.api_key = api_key or os.getenv("GEMINI_API_KEY")
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY is not set. Please set it in your .env file or pass it directly.")
            kwargs = {
                "model": resolved_model,
                "temperature": temperature,
                "api_key": self.api_key,
            }
            self.base_model = ChatGoogleGenerativeAI(**kwargs)
            self.structured_model = self.base_model.with_structured_output(ATSAnalysis)
        else:
            self.api_key = api_key
            self.base_model = None
            self.structured_model = llm_client

    def _invoke_llm(self, messages: list[dict]) -> Any:
        def _call():
            if callable(self.structured_model) and not hasattr(self.structured_model, "invoke"):
                return self.structured_model(messages)
            return self.structured_model.invoke(messages)

        return invoke_with_retry(_call)

    def _build_fallback_analysis(
        self,
        rule_bd: RuleScoreBreakdown,
        tfidf_bd: TFIDFScoreBreakdown,
        reason: str,
    ) -> ATSAnalysis:
        """Rescale beta and gamma to sum to 1 when LLM score cannot be parsed (Section IV-E)."""
        denom = self.beta + self.gamma
        if denom > 0:
            w_tfidf = self.beta / denom
            w_rule = self.gamma / denom
            fallback_score = w_tfidf * tfidf_bd.score + w_rule * rule_bd.score
        else:
            fallback_score = rule_bd.score

        clamped = int(round(max(0.0, min(100.0, fallback_score))))
        kw_pct = int(round(rule_bd.keyword_coverage * 100))
        struct_pct = int(round(0.5 * (rule_bd.section_completeness + rule_bd.format_score) * 100))

        feedback_lines = [
            "1. Address missing rule-based keywords where factually supported in your background: "
            + (", ".join(rule_bd.missing_keywords[:8]) if rule_bd.missing_keywords else "None."),
            "2. Address high-weight missing TF-IDF terms where factually supported: "
            + (", ".join(tfidf_bd.high_weight_missing_terms[:8]) if tfidf_bd.high_weight_missing_terms else "None."),
        ]
        for idx, note in enumerate(rule_bd.notes, start=3):
            feedback_lines.append(f"{idx}. {note}")
        feedback_lines.append(f"{len(feedback_lines) + 1}. Note: Used deterministic fallback ({reason}).")

        return ATSAnalysis(
            overall_score=clamped,
            keyword_match=PillarScore(score=kw_pct, weight_pct=40, reasoning="Computed from rule-based keyword coverage K."),
            impact_and_quantification=PillarScore(score=clamped, weight_pct=30, reasoning="Fallback estimate from TF-IDF and rule checks."),
            structural_parsability=PillarScore(score=struct_pct, weight_pct=15, reasoning="Computed from section completeness C and format checks F."),
            role_relevance=PillarScore(score=int(round(tfidf_bd.score)), weight_pct=15, reasoning="Estimated from TF-IDF cosine similarity."),
            extracted_jd_keywords=rule_bd.jd_keywords,
            matched_keywords=rule_bd.matched_keywords,
            missing_critical_keywords=rule_bd.missing_keywords,
            unsupported_missing_keywords=[],
            xyz_bullet_recommendations=[],
            key_strengths=[],
            critical_gaps=rule_bd.notes,
            actionable_feedback="\n".join(feedback_lines),
            hybrid_score=round(fallback_score, 4),
            llm_score=None,
            tfidf_score=tfidf_bd.score,
            rule_score=rule_bd.score,
            keyword_coverage=rule_bd.keyword_coverage,
            high_weight_missing_tfidf_terms=tfidf_bd.high_weight_missing_terms,
            rule_notes=rule_bd.notes,
            needs_manual_review=False,
            used_fallback=True,
            alpha=self.alpha,
            beta=self.beta,
            gamma=self.gamma,
        )

    def evaluate(
        self,
        resume_text: str,
        job_description: str,
        original_resume: Optional[str] = None,
    ) -> ATSAnalysis:
        """Run hybrid ATS evaluation combining LLM critic, TF-IDF similarity, and rule-based checks."""
        rule_bd = self.rule_scorer.score(resume_text, job_description)
        tfidf_bd = (
            self.tfidf_scorer.score(resume_text, job_description)
            if self.use_tfidf
            else TFIDFScoreBreakdown(score=0.0, high_weight_missing_terms=[], top_jd_terms=[])
        )

        baseline = original_resume or resume_text
        missing_kw_str = ", ".join(rule_bd.missing_keywords) or "None"
        missing_tfidf_str = ", ".join(tfidf_bd.high_weight_missing_terms) or "None"
        rule_notes_str = "\n".join(f"- {n}" for n in rule_bd.notes)

        system_prompt = SYSTEM_SCORING_PROMPT_TEMPLATE.format(job_description=job_description)
        user_content = (
            f"### CANDIDATE RESUME (CURRENT VERSION):\n{resume_text}\n\n"
            f"### ORIGINAL RESUME (TRUTHFULNESS REFERENCE):\n{baseline}\n\n"
            f"### RULE-BASED & TF-IDF DIAGNOSTICS:\n"
            f"- Rule-based keyword coverage (K): {rule_bd.keyword_coverage:.2f}\n"
            f"- Missing rule-based keywords: {missing_kw_str}\n"
            f"- High-weight missing TF-IDF terms: {missing_tfidf_str}\n"
            f"- Rule-based notes:\n{rule_notes_str}\n\n"
            "Please evaluate the current resume against the job description, list numbered actionable "
            "feedback to reach >90, and explicitly flag in `unsupported_missing_keywords` any missing "
            "keywords that have no factual support in the Original Resume."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

        try:
            raw_result = self._invoke_llm(messages)
        except QuotaExhaustedError:
            raise
        except RuntimeError as e:
            if "API_KEY_INVALID" in str(e) or "GEMINI_API_KEY" in str(e):
                raise
            return self._build_fallback_analysis(rule_bd, tfidf_bd, reason=f"LLM error: {e}")
        except Exception as e:
            return self._build_fallback_analysis(rule_bd, tfidf_bd, reason=f"LLM error: {e}")

        # Parse structured or raw JSON output
        analysis: Optional[ATSAnalysis] = None
        if isinstance(raw_result, ATSAnalysis):
            analysis = raw_result
        else:
            parsed = parse_llm_score_json(raw_result)
            if parsed is not None:
                try:
                    if "keyword_match" in parsed:
                        analysis = ATSAnalysis(**parsed)
                    else:
                        # Minimal JSON score response (e.g. {"overall_score": 78, "actionable_feedback": "..."})
                        s_val = parsed["overall_score"]
                        analysis = ATSAnalysis(
                            overall_score=s_val,
                            keyword_match=PillarScore(score=s_val, weight_pct=40, reasoning="Parsed from JSON response."),
                            impact_and_quantification=PillarScore(score=s_val, weight_pct=30, reasoning="Parsed from JSON response."),
                            structural_parsability=PillarScore(score=s_val, weight_pct=15, reasoning="Parsed from JSON response."),
                            role_relevance=PillarScore(score=s_val, weight_pct=15, reasoning="Parsed from JSON response."),
                            actionable_feedback=str(parsed.get("actionable_feedback", "1. Incorporate supported missing keywords and quantify impact.")),
                            unsupported_missing_keywords=list(parsed.get("unsupported_missing_keywords", [])),
                        )
                except ValidationError:
                    analysis = None

        if analysis is None:
            return self._build_fallback_analysis(rule_bd, tfidf_bd, reason="Unparseable LLM output")

        s_llm = float(analysis.overall_score)
        s_tfidf = float(tfidf_bd.score)
        s_rule = float(rule_bd.score)
        s_hybrid = self.alpha * s_llm + self.beta * s_tfidf + self.gamma * s_rule
        s_hybrid = round(max(0.0, min(100.0, s_hybrid)), 4)

        needs_review = self.use_tfidf and abs(s_tfidf - s_llm) > 20.0

        return analysis.model_copy(
            update={
                "overall_score": int(round(s_hybrid)),
                "hybrid_score": s_hybrid,
                "llm_score": s_llm,
                "tfidf_score": s_tfidf if self.use_tfidf else None,
                "rule_score": s_rule,
                "keyword_coverage": rule_bd.keyword_coverage,
                "high_weight_missing_tfidf_terms": tfidf_bd.high_weight_missing_terms,
                "rule_notes": rule_bd.notes,
                "needs_manual_review": needs_review,
                "used_fallback": False,
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
            }
        )
