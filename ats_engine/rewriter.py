import os
from typing import Any, Optional, Tuple
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

from .guardrails import check_truthfulness_guard, extract_text_from_llm_content, verify_and_heal_resume
from .retry_utils import QuotaExhaustedError, invoke_with_retry
from .schemas import ATSAnalysis, GuardCheckResult

load_dotenv()

REWRITER_SYSTEM_PROMPT = """You are an Elite Executive Resume Writer and Enterprise ATS (Applicant Tracking System) Optimization Specialist.
Your objective is to rewrite the candidate's resume so that it achieves an ATS score of 90+ when evaluated against the target Job Description, while preserving 100% factual integrity.

### CORE PRINCIPLES & RULES:

1. GOOGLE X-Y-Z IMPACT FORMULA:
   - Every bullet in Experience and Projects MUST follow Google's standard formula:
     "Accomplished [X] as measured by [Y], by doing [Z]"
   - Start with compelling, active verbs (e.g., "Architected", "Engineered", "Optimized", "Spearheaded", "Streamlined", "Deployed").
   - Emphasize quantifiable metrics present in the Original Resume without fabricating new numbers.

2. KEYWORD INTEGRATION & ATS ALIGNMENT:
   - Naturally integrate ONLY factually supported keywords into the Technical Skills section, Professional Summary, and Project descriptions.
   - Align the headline / professional title with the target Job Title.
   - Bold critical technical terms strategically to assist both ATS parsers and human recruiters.

3. STRICT ANTI-HALLUCINATION & FACT PRESERVATION:
   - The ORIGINAL RESUME is the ONLY source of truth.
   - You may add ONLY generic soft skills (e.g., leadership, communication, collaboration, problem-solving) and the target job title headline.
   - NEVER add technical skills, tools, frameworks, employers, company names, employment dates, degrees, or numeric claims that are not present in the Original Resume.
   - Retain ALL candidate contact details (Name, Location, Email, Phone, LinkedIn, GitHub).

4. ATS-OPTIMIZED CLEAN MARKDOWN STRUCTURE:
   - Use standard single-column ATS headings:
     # [Candidate Name]
     [Contact Details: Phone | Email | LinkedIn | GitHub | Location]
     ## Professional Summary
     ## Technical Skills
     ## Professional Experience
     ## Key Projects & Portfolio
     ## Education & Certifications
   - Clean, standard bullet points using `- `.

5. OUTPUT REQUIREMENT:
   - Return ONLY the complete rewritten resume in Markdown.
   - Do NOT wrap your output in code fences (do NOT use ```markdown).
   - Do NOT include conversational greetings, explanations, or commentary.
"""


class ATSRewriter:
    """Rewrites resumes based on structured ATS feedback, original truth source, and guard retries."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.7,
        api_key: Optional[str] = None,
        llm_client: Optional[Any] = None,
        seed: Optional[int] = None,
    ):
        resolved_model = (
            model_name
            or (os.getenv("REWRITER_MODEL") or "").strip()
            or (os.getenv("MODEL_NAME") or "").strip()
            or "gemini-2.5-flash-lite"
        )
        self.model_name = resolved_model
        self.temperature = temperature
        self.seed = seed
        self.llm_client = llm_client

        if self.llm_client is None:
            self.api_key = api_key or os.getenv("GEMINI_API_KEY")
            if not self.api_key:
                raise ValueError("GEMINI_API_KEY is not set. Please set it in your .env file or pass it directly.")
            self.model = ChatGoogleGenerativeAI(
                model=resolved_model,
                temperature=temperature,
                api_key=self.api_key,
            )
        else:
            self.api_key = api_key
            self.model = llm_client

    def _invoke_llm(self, messages: list[dict]) -> str:
        def _call():
            if callable(self.model) and not hasattr(self.model, "invoke"):
                response = self.model(messages)
            else:
                response = self.model.invoke(messages)
            raw = response.content if hasattr(response, "content") else response
            return extract_text_from_llm_content(raw)

        try:
            return invoke_with_retry(_call)
        except QuotaExhaustedError:
            raise
        except RuntimeError:
            raise
        except Exception as e:
            raise RuntimeError(f"Gemini resume rewriting failed: {e}") from e

    def rewrite(
        self,
        current_resume: str,
        job_description: str,
        analysis: ATSAnalysis,
        original_baseline_resume: Optional[str] = None,
    ) -> str:
        """Execute one ATS-optimized resume rewrite pass with original resume supplied as source of truth."""
        baseline = original_baseline_resume or current_resume

        missing_kw_str = ", ".join(analysis.missing_critical_keywords) if analysis.missing_critical_keywords else "None"
        unsupported_str = (
            ", ".join(analysis.unsupported_missing_keywords)
            if analysis.unsupported_missing_keywords
            else "None explicitly flagged (verify all against Original Resume)"
        )
        tfidf_missing_str = (
            ", ".join(analysis.high_weight_missing_tfidf_terms)
            if analysis.high_weight_missing_tfidf_terms
            else "None"
        )
        xyz_examples_str = "\n".join(f"- {ex}" for ex in analysis.xyz_bullet_recommendations) or "Apply X-Y-Z formula to all bullets."

        user_content = f"""### TARGET JOB DESCRIPTION:
{job_description}

### ORIGINAL RESUME (ONLY SOURCE OF TRUTH — DO NOT INVENT FACTS BEYOND THIS):
{baseline}

### CURRENT RESUME TO REWRITE:
{current_resume}

### MISSING KEYWORDS (ONLY INTEGRATE IF SUPPORTED IN ORIGINAL RESUME):
{missing_kw_str}

### HIGH-WEIGHT MISSING TF-IDF TERMS:
{tfidf_missing_str}

### UNSUPPORTED KEYWORDS (MUST NOT BE ADDED):
{unsupported_str}

### GOOGLE X-Y-Z BULLET EXAMPLES & RECOMMENDATIONS:
{xyz_examples_str}

### ATS EVALUATOR FEEDBACK:
{analysis.actionable_feedback}

Please rewrite the resume above following all instructions. Return only the revised resume markdown.
"""

        messages = [
            {"role": "system", "content": REWRITER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        raw_rewritten = self._invoke_llm(messages)
        cleaned_resume, _ = verify_and_heal_resume(baseline, raw_rewritten)
        return cleaned_resume

    def rewrite_single_pass(self, original_resume: str, job_description: str) -> str:
        """
        Baseline B1: single-pass rewrite using the writer model with no critic loop
        and no truthfulness guard retries.
        """
        user_content = f"""### TARGET JOB DESCRIPTION:
{job_description}

### ORIGINAL RESUME:
{original_resume}

Tailor this resume to the target job description in a single pass following ATS formatting and Google X-Y-Z bullet style while staying truthful to the original resume. Return only the revised resume markdown.
"""
        messages = [
            {"role": "system", "content": REWRITER_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        raw_rewritten = self._invoke_llm(messages)
        cleaned_resume, _ = verify_and_heal_resume(original_resume, raw_rewritten)
        return cleaned_resume

    def rewrite_with_guard(
        self,
        current_resume: str,
        job_description: str,
        analysis: ATSAnalysis,
        original_baseline_resume: Optional[str] = None,
        guard_enabled: bool = True,
        max_guard_retries: int = 2,
    ) -> Tuple[str, GuardCheckResult, int]:
        """
        Rewrite resume and enforce the entity-level truthfulness guard (Section IV-F).
        If U(R', R_0) > 0 and guard_enabled is True, re-prompt the writer up to
        `max_guard_retries` (default 2) times with the unsupported items to remove.
        If unsupported claims remain, reject the rewrite and keep `current_resume`.
        Returns (selected_resume, guard_result, llm_calls).
        """
        baseline = original_baseline_resume or current_resume
        candidate = self.rewrite(
            current_resume=current_resume,
            job_description=job_description,
            analysis=analysis,
            original_baseline_resume=baseline,
        )
        llm_calls = 1

        guard_res = check_truthfulness_guard(baseline, candidate, job_description)
        if not guard_enabled or guard_res.unsupported_count == 0:
            return candidate, guard_res, llm_calls

        retries = 0
        while guard_res.unsupported_count > 0 and retries < max_guard_retries:
            retries += 1
            unsupported_list = ", ".join(guard_res.unsupported_claims)
            correction_prompt = f"""### TARGET JOB DESCRIPTION:
{job_description}

### ORIGINAL RESUME (ONLY SOURCE OF TRUTH):
{baseline}

### YOUR PREVIOUS DRAFT (CONTAINS UNSUPPORTED CLAIMS):
{candidate}

### UNSUPPORTED CLAIMS TO REMOVE IMMEDIATELY:
{unsupported_list}

Your previous draft introduced entities/claims not supported by the Original Resume ({unsupported_list}).
Remove ALL of these unsupported items while keeping the rest of the ATS formatting, Google X-Y-Z bullets, and all truthful details from the Original Resume.
Return ONLY the corrected resume markdown.
"""
            messages = [
                {"role": "system", "content": REWRITER_SYSTEM_PROMPT},
                {"role": "user", "content": correction_prompt},
            ]
            raw_retry = self._invoke_llm(messages)
            llm_calls += 1
            candidate, heal_warnings = verify_and_heal_resume(baseline, raw_retry)
            guard_res = check_truthfulness_guard(baseline, candidate, job_description)
            guard_res.warnings = heal_warnings + guard_res.warnings

        guard_res.retries_used = retries
        if guard_res.unsupported_count > 0:
            guard_res.rejected = True
            return current_resume, guard_res, llm_calls

        return candidate, guard_res, llm_calls
