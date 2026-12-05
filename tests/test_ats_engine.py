import json
import os
from pathlib import Path
import pytest

from ats_engine.schemas import ATSAnalysis, PillarScore
from ats_engine.guardrails import (
    clean_markdown_fences,
    extract_contact_info,
    verify_and_heal_resume,
    compute_resume_diff_stats,
    check_truthfulness_guard,
    extract_entities,
)
from ats_engine.pdf_generator import markdown_to_ats_pdf
from ats_engine.extractor import extract_text_from_file
from ats_engine.rule_scorer import RuleBasedScorer, compute_keyword_coverage
from ats_engine.tfidf_scorer import TFIDFScorer, DEFAULT_JD_CORPUS
from ats_engine.scorer import ATSScorer, parse_llm_score_json
from ats_engine.rewriter import ATSRewriter
from ats_engine.orchestrator import ATSOptimizationPipeline
from ats_engine.retry_utils import QuotaExhaustedError
from ats_engine.evaluation import (
    IndependentScorer,
    compute_score_agreement,
    evaluate_pairs,
    run_ablations,
    split_job_descriptions,
    wilcoxon_signed_rank,
)


SAMPLE_RESUME_MD = """# Naman Sharma
naman@example.com | +1 (555) 019-2834 | linkedin.com/in/naman-dev | github.com/naman-dev | Bengaluru, India

## Professional Summary
Senior AI Engineer with 4+ years architecting autonomous multi-agent workflows using LangGraph and Python.

## Technical Skills
- Languages: Python, TypeScript, SQL
- AI Frameworks: LangChain, LangGraph, LlamaIndex, AutoGen
- Cloud & Data: AWS, Docker, ChromaDB, Pinecone

## Professional Experience
### Lead AI Engineer | Nexus AI Labs | 2022 - Present
- Architected multi-agent customer support system using LangGraph, reducing resolution time by 42% across 50,000 monthly inquiries.
- Engineered hybrid semantic search pipeline using ChromaDB, improving query retrieval precision by 28%.

## Key Projects
### Agentic ATS Workflow
- Built modular Python evaluation pipeline with Pydantic schemas.

## Education
### B.Tech in Computer Science | Apex Institute of Technology | 2018 - 2022
"""

SAMPLE_JD = """Senior AI Engineer
We are seeking a Senior AI Engineer with deep expertise in Python, LangChain, LangGraph,
RAG pipelines, ChromaDB, AWS, Docker, and multi-agent systems to build scalable LLM services.
"""


class ScriptedCritic:
    """Scripted stand-in LLM critic returning deterministic scores or sequence of scores."""

    def __init__(self, scores=None, fixed_score=None, raw_outputs=None):
        self.scores = list(scores) if scores is not None else None
        self.fixed_score = fixed_score
        self.raw_outputs = list(raw_outputs) if raw_outputs is not None else None
        self.calls = 0

    def invoke(self, messages):
        idx = self.calls
        self.calls += 1
        if self.raw_outputs is not None:
            return self.raw_outputs[min(idx, len(self.raw_outputs) - 1)]

        if self.fixed_score is not None:
            sc = self.fixed_score
        elif self.scores is not None:
            sc = self.scores[min(idx, len(self.scores) - 1)]
        else:
            user_msg = messages[-1]["content"]
            sc = 92 if "RAG pipelines" in user_msg or "multi-agent systems" in user_msg else 78

        return ATSAnalysis(
            overall_score=sc,
            keyword_match=PillarScore(score=sc, weight_pct=40, reasoning="Scripted keyword evaluation"),
            impact_and_quantification=PillarScore(score=sc, weight_pct=30, reasoning="Scripted impact evaluation"),
            structural_parsability=PillarScore(score=95, weight_pct=15, reasoning="Clean single column"),
            role_relevance=PillarScore(score=sc, weight_pct=15, reasoning="Role alignment checked"),
            extracted_jd_keywords=["Python", "LangGraph", "LangChain", "ChromaDB", "AWS", "Docker"],
            matched_keywords=["Python", "LangGraph", "LangChain"],
            missing_critical_keywords=["RAG"],
            unsupported_missing_keywords=[],
            xyz_bullet_recommendations=["Accomplished X as measured by Y, by doing Z."],
            actionable_feedback="1. Highlight Senior AI Engineer alignment and collaboration truthfully.",
        )


class ScriptedWriter:
    """Scripted stand-in LLM writer supporting normal rewrites and scripted hallucinations."""

    def __init__(self, responses=None, inject_hallucination_once=False, always_hallucinate=False):
        self.responses = list(responses) if responses is not None else None
        self.inject_hallucination_once = inject_hallucination_once
        self.always_hallucinate = always_hallucinate
        self.calls = 0

    def invoke(self, messages):
        idx = self.calls
        self.calls += 1

        if self.responses is not None:
            return self.responses[min(idx, len(self.responses) - 1)]

        user_msg = messages[-1]["content"]
        is_guard_retry = "UNSUPPORTED CLAIMS TO REMOVE" in user_msg

        if self.always_hallucinate:
            return SAMPLE_RESUME_MD + "\n- Deployed Kubernetes clusters at Google reducing cost by 99%.\n"

        if self.inject_hallucination_once and not is_guard_retry and idx == 0:
            return SAMPLE_RESUME_MD + "\n- Deployed Kubernetes clusters reducing cost by 18%.\n"

        # Truthful rewrite: adds generic soft skills + rephrases using ONLY skills already in SAMPLE_RESUME_MD
        return SAMPLE_RESUME_MD.replace(
            "Senior AI Engineer with 4+ years architecting autonomous multi-agent workflows using LangGraph and Python.",
            "Senior AI Engineer with 4+ years architecting autonomous multi-agent workflows, cross-functional collaboration, and scalable semantic search systems using LangGraph, LangChain, ChromaDB, and Python."
        )


def test_clean_markdown_fences():
    wrapped = "```markdown\n# Candidate Name\nSummary text\n```"
    cleaned = clean_markdown_fences(wrapped)
    assert cleaned.startswith("# Candidate Name")
    assert not cleaned.endswith("```")

    chatter = "Here is the revised resume:\n\n# Candidate Name\nSummary"
    cleaned2 = clean_markdown_fences(chatter)
    assert cleaned2.startswith("# Candidate Name")


def test_extract_contact_info():
    info = extract_contact_info(SAMPLE_RESUME_MD)
    assert "naman@example.com" in info["emails"]
    assert any("555" in p for p in info["phones"])
    assert any("linkedin.com/in/naman-dev" in l for l in info["linkedin"])
    assert any("github.com/naman-dev" in g for g in info["github"])


def test_verify_and_heal_resume():
    # Simulate LLM dropping the email
    dropped_email_md = """# Naman Sharma
+1 (555) 019-2834 | Bengaluru, India

## Professional Summary
Senior AI Engineer.
"""
    healed, warnings = verify_and_heal_resume(SAMPLE_RESUME_MD, dropped_email_md)
    assert "naman@example.com" in healed
    assert any("Restored missing email" in w for w in warnings)


def test_pydantic_schema_validation():
    analysis = ATSAnalysis(
        overall_score=88,
        keyword_match=PillarScore(score=85, weight_pct=40, reasoning="Strong alignment"),
        impact_and_quantification=PillarScore(score=90, weight_pct=30, reasoning="Metrics present"),
        structural_parsability=PillarScore(score=95, weight_pct=15, reasoning="Clean single column"),
        role_relevance=PillarScore(score=85, weight_pct=15, reasoning="Matches Senior AI Engineer"),
        extracted_jd_keywords=["Python", "LangGraph", "ChromaDB"],
        matched_keywords=["Python", "LangGraph", "ChromaDB"],
        missing_critical_keywords=["Kubernetes"],
        xyz_bullet_recommendations=["Accomplished X by doing Y"],
        actionable_feedback="Refine summary and add Kubernetes exposure.",
    )
    assert analysis.overall_score == 88
    assert analysis.keyword_match.weight_pct == 40


def test_diff_stats():
    updated_md = SAMPLE_RESUME_MD + "\n- Spearheaded Kubernetes cluster deployment reducing infrastructure cost by 18%."
    stats = compute_resume_diff_stats(SAMPLE_RESUME_MD, updated_md)
    assert stats["words_after"] > stats["words_before"]
    assert "kubernetes" in stats["sample_added_terms"] or stats["added_terms_count"] > 0


def test_pdf_generation(tmp_path):
    output_pdf = tmp_path / "test_resume.pdf"
    pdf_path = markdown_to_ats_pdf(SAMPLE_RESUME_MD, str(output_pdf))
    assert os.path.exists(pdf_path)
    assert os.path.getsize(pdf_path) > 1000

    # Verify PDF magic bytes
    with open(pdf_path, "rb") as f:
        header = f.read(5)
    assert header == b"%PDF-"


def test_extractor_on_documents():
    pdf_candidate = "Documents/Resume.pdf"
    if os.path.exists(pdf_candidate):
        extracted = extract_text_from_file(pdf_candidate)
        assert len(extracted) > 500
        assert "OBJECTIVE" in extracted.upper() or "EXPERIENCE" in extracted.upper()


def test_score_parsing_and_fallback():
    parsed = parse_llm_score_json('```json\n{"overall_score": 84, "actionable_feedback": "1. Quantify impact."}\n```')
    assert parsed is not None
    assert parsed["overall_score"] == 84

    assert parse_llm_score_json("not json at all") is None
    assert parse_llm_score_json('{"overall_score": 150}') is None

    # Fallback when LLM output cannot be parsed rescales beta & gamma to sum to 1
    bad_critic = ScriptedCritic(raw_outputs=["<unparseable response>"])
    scorer = ATSScorer(
        alpha=0.6,
        beta=0.2,
        gamma=0.2,
        use_tfidf=True,
        reference_jds=DEFAULT_JD_CORPUS,
        llm_client=bad_critic,
    )
    analysis = scorer.evaluate(SAMPLE_RESUME_MD, SAMPLE_JD)
    assert analysis.used_fallback is True
    expected = 0.5 * analysis.tfidf_score + 0.5 * analysis.rule_score
    assert analysis.hybrid_score == pytest.approx(expected, abs=0.05)


def test_keyword_coverage_and_rule_score():
    k, jd_kw, _, matched, missing = compute_keyword_coverage(SAMPLE_RESUME_MD, SAMPLE_JD, top_k=12)
    assert 0.0 < k <= 1.0
    assert "python" in matched
    assert "langgraph" in matched

    rule_scorer = RuleBasedScorer(top_k_keywords=12)
    bd = rule_scorer.score(SAMPLE_RESUME_MD, SAMPLE_JD)
    expected_s = 100.0 * (0.6 * bd.keyword_coverage + 0.25 * bd.section_completeness + 0.15 * bd.format_score)
    assert bd.score == pytest.approx(expected_s, abs=0.05)
    assert bd.section_completeness == 1.0
    assert "no_tables" in bd.passed_format_checks


def test_tfidf_scorer_and_hybrid_disagreement():
    tfidf = TFIDFScorer(reference_jds=DEFAULT_JD_CORPUS)
    bd = tfidf.score(SAMPLE_RESUME_MD, SAMPLE_JD)
    assert 0.0 < bd.score <= 100.0
    assert isinstance(bd.high_weight_missing_terms, list)

    # Disagreement > 20 points flags manual review
    critic = ScriptedCritic(fixed_score=95)
    scorer = ATSScorer(
        alpha=0.6,
        beta=0.2,
        gamma=0.2,
        use_tfidf=True,
        reference_jds=DEFAULT_JD_CORPUS,
        llm_client=critic,
    )
    analysis = scorer.evaluate(SAMPLE_RESUME_MD, SAMPLE_JD)
    assert analysis.llm_score == 95.0
    expected_hybrid = 0.6 * 95.0 + 0.2 * analysis.tfidf_score + 0.2 * analysis.rule_score
    assert analysis.hybrid_score == pytest.approx(expected_hybrid, abs=0.05)
    if abs(analysis.tfidf_score - 95.0) > 20.0:
        assert analysis.needs_manual_review is True


def test_truthfulness_guard_and_retries():
    # Allows generic soft skills and target job title
    truthful_rewrite = SAMPLE_RESUME_MD.replace(
        "Senior AI Engineer with 4+ years",
        "Senior AI Engineer with leadership, cross-functional collaboration, and 4+ years",
    )
    res_ok = check_truthfulness_guard(SAMPLE_RESUME_MD, truthful_rewrite, SAMPLE_JD)
    assert res_ok.unsupported_count == 0

    # Flags fabricated skills, numbers, employers, and degrees
    hallucinated = SAMPLE_RESUME_MD + "\n- Deployed Kubernetes at Google with 99% uptime (Ph.D.).\n"
    res_bad = check_truthfulness_guard(SAMPLE_RESUME_MD, hallucinated, SAMPLE_JD)
    assert res_bad.unsupported_count >= 2
    joined = " ".join(res_bad.unsupported_claims).lower()
    assert "kubernetes" in joined
    assert "99%" in joined

    # Guard retries up to 2 times and removes hallucination
    dummy_analysis = ScriptedCritic(fixed_score=80).invoke([{"role": "user", "content": ""}])
    writer_heal = ATSRewriter(llm_client=ScriptedWriter(inject_hallucination_once=True))
    selected, guard_res, calls = writer_heal.rewrite_with_guard(
        SAMPLE_RESUME_MD, SAMPLE_JD, dummy_analysis, SAMPLE_RESUME_MD, guard_enabled=True, max_guard_retries=2
    )
    assert calls == 2
    assert guard_res.rejected is False
    assert guard_res.unsupported_count == 0
    assert "kubernetes" not in selected.lower()

    # Guard rejects after 2 retries if hallucinations persist and keeps previous version
    writer_stubborn = ATSRewriter(llm_client=ScriptedWriter(always_hallucinate=True))
    kept, guard_rej, calls_rej = writer_stubborn.rewrite_with_guard(
        SAMPLE_RESUME_MD, SAMPLE_JD, dummy_analysis, SAMPLE_RESUME_MD, guard_enabled=True, max_guard_retries=2
    )
    assert calls_rej == 3
    assert guard_rej.rejected is True
    assert kept == SAMPLE_RESUME_MD


def test_stopping_rule_target_reached(tmp_path):
    # Target reached at t = 2
    critic = ScriptedCritic(scores=[70, 80, 100])
    scorer = ATSScorer(alpha=1.0, beta=0.0, gamma=0.0, use_tfidf=False, llm_client=critic)
    rewriter = ATSRewriter(llm_client=ScriptedWriter())
    pipe = ATSOptimizationPipeline(scorer=scorer, rewriter=rewriter)
    res = pipe.run_from_text(
        SAMPLE_RESUME_MD, SAMPLE_JD, target_score=90, max_iterations=5, output_dir=str(tmp_path), generate_pdf=True
    )
    assert res.target_reached is True
    assert res.stop_reason == "target_reached"
    assert res.iterations_run == 2
    assert os.path.exists(res.report_path)
    report = json.loads(Path(res.report_path).read_text(encoding="utf-8"))
    assert len(report["iterations"]) == 3  # t=0, 1, 2
    assert os.path.exists(res.pdf_path)


def test_stopping_rule_max_iterations():
    # Steady +2 gains below target -> hits T_max = 5
    critic = ScriptedCritic(scores=[60, 62, 64, 66, 68, 70])
    scorer = ATSScorer(alpha=1.0, beta=0.0, gamma=0.0, use_tfidf=False, llm_client=critic)
    rewriter = ATSRewriter(llm_client=ScriptedWriter())
    pipe = ATSOptimizationPipeline(scorer=scorer, rewriter=rewriter, min_gain_epsilon=1.0, patience=2)
    res = pipe.run_from_text(SAMPLE_RESUME_MD, SAMPLE_JD, target_score=90, max_iterations=5, generate_pdf=False, save_artifacts=False)
    assert res.target_reached is False
    assert res.stop_reason == "max_iterations"
    assert res.iterations_run == 5


def test_stopping_rule_patience_exhausted():
    # Gains < 1.0 for two consecutive iterations (70 -> 70.4 -> 70.8)
    critic = ScriptedCritic(scores=[70, 70, 70])
    scorer = ATSScorer(alpha=1.0, beta=0.0, gamma=0.0, use_tfidf=False, llm_client=critic)
    rewriter = ATSRewriter(llm_client=ScriptedWriter())
    pipe = ATSOptimizationPipeline(scorer=scorer, rewriter=rewriter, min_gain_epsilon=1.0, patience=2)
    res = pipe.run_from_text(SAMPLE_RESUME_MD, SAMPLE_JD, target_score=90, max_iterations=5, generate_pdf=False, save_artifacts=False)
    assert res.stop_reason == "patience_exhausted"
    assert res.iterations_run == 2


def test_stopping_rule_consecutive_guard_rejections():
    critic = ScriptedCritic(scores=[70, 70, 70])
    scorer = ATSScorer(alpha=1.0, beta=0.0, gamma=0.0, use_tfidf=False, llm_client=critic)
    rewriter = ATSRewriter(llm_client=ScriptedWriter(always_hallucinate=True))
    pipe = ATSOptimizationPipeline(scorer=scorer, rewriter=rewriter, guard_enabled=True, max_guard_retries=2)
    res = pipe.run_from_text(SAMPLE_RESUME_MD, SAMPLE_JD, target_score=90, max_iterations=5, generate_pdf=False, save_artifacts=False)
    assert res.stop_reason == "guard_rejected_consecutive"
    assert res.iterations_run == 2
    assert res.final_resume_markdown == SAMPLE_RESUME_MD


def test_evaluation_harness_end_to_end(tmp_path):
    col_a, col_b = split_job_descriptions(DEFAULT_JD_CORPUS, collection_a_ratio=0.5, seed=42)
    assert len(col_a) > 0 and len(col_b) > 0
    assert set(col_a).isdisjoint(set(col_b))

    pairs = [
        (SAMPLE_RESUME_MD, SAMPLE_JD),
        (SAMPLE_RESUME_MD.replace("4+ years", "5+ years"), SAMPLE_JD),
    ]
    indep = IndependentScorer(collection_b=col_b, other_llm_client=ScriptedCritic(fixed_score=82))
    out = evaluate_pairs(
        pairs=pairs,
        collection_a=col_a,
        collection_b=col_b,
        independent_scorer=indep,
        systems=("B0", "B1", "B2", "B3"),
        seeds=(42,),
        output_dir=str(tmp_path),
        scorer_llm_client=ScriptedCritic(scores=[72, 85, 92]),
        rewriter_llm_client=ScriptedWriter(inject_hallucination_once=True),
    )

    assert set(out["summary"].keys()) == {"B0", "B1", "B2", "B3"}
    assert out["summary"]["B0"]["dS"]["mean"] == 0.0
    assert out["summary"]["B0"]["iters"]["mean"] == 0.0
    assert out["summary"]["B1"]["iters"]["mean"] == 1.0
    assert out["summary"]["B3"]["U"]["mean"] == 0.0
    assert (tmp_path / "per_pair_results.csv").exists()
    assert (tmp_path / "table_iv_summary.csv").exists()
    assert (tmp_path / "manual_audit_sample.json").exists()

    agreement = compute_score_agreement([30.0, 50.0, 80.0], [32.0, 75.0, 82.0])
    assert agreement["disagreement_count"] == 1
    assert agreement["pearson_r"] > 0.5

    w_res = wilcoxon_signed_rank([10.0, 12.0, 15.0, 8.0, 9.0], [2.0, 3.0, 4.0, 1.0, 2.0])
    assert w_res["n_nonzero"] == 5
    assert 0.0 <= w_res["p_value"] <= 1.0

    abl = run_ablations(
        pairs=pairs[:1],
        collection_a=col_a,
        collection_b=col_b,
        independent_scorer=indep,
        base_kwargs={
            "scorer_llm_client": ScriptedCritic(scores=[75, 92]),
            "rewriter_llm_client": ScriptedWriter(),
        },
    )
    assert len(abl) == 6


def test_checkpoint_resume_and_quota_propagation(tmp_path):
    col_a, col_b = split_job_descriptions(DEFAULT_JD_CORPUS, collection_a_ratio=0.5, seed=42)
    pairs = [(SAMPLE_RESUME_MD, SAMPLE_JD)]
    indep = IndependentScorer(collection_b=col_b, other_llm_client=ScriptedCritic(fixed_score=80))
    critic = ScriptedCritic(scores=[75, 92])
    writer = ScriptedWriter()

    evaluate_pairs(
        pairs=pairs,
        collection_a=col_a,
        collection_b=col_b,
        independent_scorer=indep,
        systems=("B0", "B1"),
        seeds=(42,),
        output_dir=str(tmp_path),
        scorer_llm_client=critic,
        rewriter_llm_client=writer,
    )
    assert (tmp_path / "checkpoint.jsonl").exists()
    calls_after_first = writer.calls

    # Re-running with resume_checkpoint=True must skip cached B0/B1 without calling writer again
    evaluate_pairs(
        pairs=pairs,
        collection_a=col_a,
        collection_b=col_b,
        independent_scorer=indep,
        systems=("B0", "B1"),
        seeds=(42,),
        output_dir=str(tmp_path),
        resume_checkpoint=True,
        scorer_llm_client=critic,
        rewriter_llm_client=writer,
    )
    assert writer.calls == calls_after_first

    # Daily quota error in scorer must raise QuotaExhaustedError instead of silent fallback
    def _quota_err(_messages):
        raise RuntimeError(
            "429 RESOURCE_EXHAUSTED: GenerateRequestsPerDayPerProjectPerModel-FreeTier exceeded. "
            "Please retry in 21h52m6s."
        )

    scorer = ATSScorer(reference_jds=col_a, llm_client=_quota_err)
    with pytest.raises(QuotaExhaustedError):
        scorer.evaluate(SAMPLE_RESUME_MD, SAMPLE_JD)


def test_list_content_block_normalization():
    class _BlockResponse:
        content = [
            {"type": "thinking", "thinking": "internal"},
            {"type": "text", "text": "```markdown\n# Candidate 01\nSummary\n```"},
        ]

    class _BlockWriter:
        def invoke(self, messages):
            return _BlockResponse()

    writer = ATSRewriter(llm_client=_BlockWriter())
    out = writer.rewrite_single_pass(SAMPLE_RESUME_MD, SAMPLE_JD)
    assert out.startswith("# Candidate 01")
    assert "internal" not in out
