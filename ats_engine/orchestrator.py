import json
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

from .extractor import extract_text_from_file
from .guardrails import compute_resume_diff_stats
from .pdf_generator import markdown_to_ats_pdf
from .rewriter import ATSRewriter
from .schemas import ATSAnalysis, GuardCheckResult, IterationSnapshot
from .scorer import ATSScorer


@dataclass
class OptimizationResult:
    """Summary of the ATS optimization process."""
    initial_score: int
    final_score: int
    target_score: int
    target_reached: bool
    iterations_run: int
    stop_reason: str = ""
    initial_hybrid_score: float = 0.0
    final_hybrid_score: float = 0.0
    score_history: List[Tuple[int, int]] = field(default_factory=list)
    iterations: List[IterationSnapshot] = field(default_factory=list)
    latest_analysis: Optional[ATSAnalysis] = None
    final_resume_markdown: str = ""
    pdf_path: Optional[str] = None
    diff_stats: Optional[dict] = None
    llm_calls: int = 0
    wall_time_sec: float = 0.0
    report_path: Optional[str] = None


class ATSOptimizationPipeline:
    """
    In-memory orchestrator coordinating hybrid scoring (Eq. 4-7), iterative refinement,
    entity-level truthfulness guardrails (Eq. 8), stopping criteria (Section III),
    and ATS-compliant PDF generation.
    """

    def __init__(
        self,
        scorer_model: Optional[str] = None,
        rewriter_model: Optional[str] = None,
        scorer_temperature: float = 0.0,
        rewriter_temperature: float = 0.7,
        alpha: float = 0.6,
        beta: float = 0.2,
        gamma: float = 0.2,
        use_tfidf: bool = True,
        reference_jds: Optional[Sequence[str]] = None,
        guard_enabled: bool = True,
        max_guard_retries: int = 2,
        min_gain_epsilon: float = 1.0,
        patience: int = 2,
        seed: Optional[int] = None,
        api_key: Optional[str] = None,
        scorer: Optional[ATSScorer] = None,
        rewriter: Optional[ATSRewriter] = None,
    ):
        if seed is not None:
            random.seed(seed)

        self.seed = seed
        self.guard_enabled = guard_enabled
        self.max_guard_retries = max_guard_retries
        self.min_gain_epsilon = min_gain_epsilon
        self.patience = patience

        self.scorer = scorer or ATSScorer(
            model_name=scorer_model,
            temperature=scorer_temperature,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            use_tfidf=use_tfidf,
            reference_jds=reference_jds,
            api_key=api_key,
            seed=seed,
        )
        self.rewriter = rewriter or ATSRewriter(
            model_name=rewriter_model,
            temperature=rewriter_temperature,
            api_key=api_key,
            seed=seed,
        )

    def run(
        self,
        resume_source: str,
        job_description: str,
        target_score: int = 90,
        max_iterations: int = 5,
        output_dir: str = ".",
        generate_pdf: bool = True,
        progress_callback: Optional[Callable[[str, dict], None]] = None,
        save_artifacts: bool = True,
    ) -> OptimizationResult:
        """Extract resume text from a file path and execute the ATS optimization loop."""
        if progress_callback:
            progress_callback("extract_start", {"source": resume_source})
        original_resume_md = extract_text_from_file(resume_source)
        return self.run_from_text(
            original_resume_md=original_resume_md,
            job_description=job_description,
            target_score=target_score,
            max_iterations=max_iterations,
            output_dir=output_dir,
            generate_pdf=generate_pdf,
            progress_callback=progress_callback,
            save_artifacts=save_artifacts,
        )

    def run_from_text(
        self,
        original_resume_md: str,
        job_description: str,
        target_score: int = 90,
        max_iterations: int = 5,
        output_dir: str = ".",
        generate_pdf: bool = True,
        progress_callback: Optional[Callable[[str, dict], None]] = None,
        save_artifacts: bool = True,
    ) -> OptimizationResult:
        """Execute the iterative ATS optimization loop on an in-memory Markdown resume."""
        start_time = time.perf_counter()

        def notify(event: str, data: dict):
            if progress_callback:
                progress_callback(event, data)

        out_path = Path(output_dir)
        versions_dir = out_path / "versions"
        if save_artifacts:
            versions_dir.mkdir(parents=True, exist_ok=True)
            v0_path = versions_dir / "resume_v0.md"
            v0_path.write_text(original_resume_md, encoding="utf-8")
            (out_path / "ats_corrected.md").write_text(original_resume_md, encoding="utf-8")
            (out_path / "job_description.md").write_text(job_description, encoding="utf-8")
            notify("extract_complete", {"v0_path": str(v0_path), "length": len(original_resume_md)})
        else:
            notify("extract_complete", {"v0_path": "", "length": len(original_resume_md)})

        current_resume_md = original_resume_md
        score_history: List[Tuple[int, int]] = []
        snapshots: List[IterationSnapshot] = []
        llm_calls = 0

        # Step t = 0: Evaluate initial resume R_0
        notify("scoring_start", {"iteration": 0, "max_iterations": max_iterations})
        latest_analysis = self.scorer.evaluate(
            current_resume_md, job_description, original_resume=original_resume_md
        )
        llm_calls += 1
        prev_hybrid = (
            float(latest_analysis.hybrid_score)
            if latest_analysis.hybrid_score is not None
            else float(latest_analysis.overall_score)
        )
        initial_hybrid = prev_hybrid
        initial_score = latest_analysis.overall_score
        score_history.append((0, initial_score))

        snapshots.append(
            IterationSnapshot(
                iteration=0,
                score=prev_hybrid,
                analysis=latest_analysis,
                resume_content=current_resume_md,
                guard_result=GuardCheckResult(unsupported_count=0),
                llm_calls=1,
            )
        )

        if save_artifacts:
            (out_path / "ats_score.txt").write_text(str(initial_score), encoding="utf-8")
            (out_path / "ats_feedback.md").write_text(latest_analysis.actionable_feedback, encoding="utf-8")

        notify("scoring_complete", {
            "iteration": 0,
            "score": initial_score,
            "hybrid_score": prev_hybrid,
            "analysis": latest_analysis,
        })

        target_reached = False
        stop_reason = ""
        rewrites_performed = 0
        low_gain_streak = 0
        consecutive_guard_rejections = 0

        if prev_hybrid >= float(target_score):
            target_reached = True
            stop_reason = "target_reached"
            notify("target_reached", {
                "iteration": 0,
                "score": initial_score,
                "target_score": target_score,
            })
        else:
            for t in range(1, max_iterations + 1):
                notify("rewrite_start", {"iteration": t})
                candidate_md, guard_res, rewrite_calls = self.rewriter.rewrite_with_guard(
                    current_resume=current_resume_md,
                    job_description=job_description,
                    analysis=latest_analysis,
                    original_baseline_resume=original_resume_md,
                    guard_enabled=self.guard_enabled,
                    max_guard_retries=self.max_guard_retries,
                )
                llm_calls += rewrite_calls
                rewrites_performed = t

                if guard_res.rejected:
                    consecutive_guard_rejections += 1
                    score_history.append((t, int(round(prev_hybrid))))
                    snapshots.append(
                        IterationSnapshot(
                            iteration=t,
                            score=prev_hybrid,
                            analysis=latest_analysis,
                            resume_content=current_resume_md,
                            guard_result=guard_res,
                            llm_calls=rewrite_calls,
                        )
                    )
                    notify("guard_rejected", {
                        "iteration": t,
                        "unsupported_claims": guard_res.unsupported_claims,
                        "consecutive_rejections": consecutive_guard_rejections,
                    })
                    if consecutive_guard_rejections >= 2:
                        stop_reason = "guard_rejected_consecutive"
                        break
                    continue

                consecutive_guard_rejections = 0
                current_resume_md = candidate_md

                if save_artifacts:
                    snapshot_path = versions_dir / f"resume_v{t}.md"
                    snapshot_path.write_text(current_resume_md, encoding="utf-8")
                    (out_path / "ats_corrected.md").write_text(current_resume_md, encoding="utf-8")
                    notify("rewrite_complete", {"iteration": t, "snapshot_path": str(snapshot_path)})
                else:
                    notify("rewrite_complete", {"iteration": t, "snapshot_path": ""})

                # Evaluate R_t
                notify("scoring_start", {"iteration": t, "max_iterations": max_iterations})
                next_analysis = self.scorer.evaluate(
                    current_resume_md, job_description, original_resume=original_resume_md
                )
                llm_calls += 1
                next_hybrid = (
                    float(next_analysis.hybrid_score)
                    if next_analysis.hybrid_score is not None
                    else float(next_analysis.overall_score)
                )
                next_score = next_analysis.overall_score
                score_history.append((t, next_score))

                snapshots.append(
                    IterationSnapshot(
                        iteration=t,
                        score=next_hybrid,
                        analysis=next_analysis,
                        resume_content=current_resume_md,
                        guard_result=guard_res,
                        llm_calls=rewrite_calls + 1,
                    )
                )

                if save_artifacts:
                    (out_path / "ats_score.txt").write_text(str(next_score), encoding="utf-8")
                    (out_path / "ats_feedback.md").write_text(next_analysis.actionable_feedback, encoding="utf-8")

                notify("scoring_complete", {
                    "iteration": t,
                    "score": next_score,
                    "hybrid_score": next_hybrid,
                    "analysis": next_analysis,
                })

                latest_analysis = next_analysis

                # Stopping Rule 1: Target threshold reached
                if next_hybrid >= float(target_score):
                    target_reached = True
                    stop_reason = "target_reached"
                    prev_hybrid = next_hybrid
                    notify("target_reached", {
                        "iteration": t,
                        "score": next_score,
                        "target_score": target_score,
                    })
                    break

                # Stopping Rule 3: Gain < epsilon for `patience` consecutive iterations
                gain = next_hybrid - prev_hybrid
                if gain < self.min_gain_epsilon:
                    low_gain_streak += 1
                else:
                    low_gain_streak = 0

                prev_hybrid = next_hybrid

                if low_gain_streak >= self.patience:
                    stop_reason = "patience_exhausted"
                    break

            if not stop_reason:
                stop_reason = "max_iterations"

        # Final PDF export
        pdf_path = None
        if generate_pdf:
            notify("pdf_start", {})
            try:
                pdf_dest = str(out_path / "ats_corrected_resume.pdf")
                pdf_path = markdown_to_ats_pdf(current_resume_md, pdf_dest)
                notify("pdf_complete", {"pdf_path": pdf_path})
            except Exception as e:
                notify("pdf_error", {"error": str(e)})

        diff_stats = compute_resume_diff_stats(original_resume_md, current_resume_md)
        wall_time = round(time.perf_counter() - start_time, 4)

        report_path = None
        if save_artifacts:
            report_file = out_path / "optimization_report.json"
            report_payload = {
                "initial_score": initial_score,
                "initial_hybrid_score": initial_hybrid,
                "final_score": latest_analysis.overall_score if latest_analysis else initial_score,
                "final_hybrid_score": prev_hybrid,
                "target_score": target_score,
                "target_reached": target_reached,
                "iterations_run": rewrites_performed,
                "stop_reason": stop_reason,
                "llm_calls": llm_calls,
                "wall_time_sec": wall_time,
                "job_description": job_description,
                "original_resume": original_resume_md,
                "final_resume": current_resume_md,
                "iterations": [
                    {
                        "iteration": snap.iteration,
                        "score": snap.score,
                        "llm_score": snap.analysis.llm_score,
                        "tfidf_score": snap.analysis.tfidf_score,
                        "rule_score": snap.analysis.rule_score,
                        "keyword_coverage": snap.analysis.keyword_coverage,
                        "needs_manual_review": snap.analysis.needs_manual_review,
                        "used_fallback": snap.analysis.used_fallback,
                        "unsupported_count": snap.guard_result.unsupported_count if snap.guard_result else 0,
                        "unsupported_claims": snap.guard_result.unsupported_claims if snap.guard_result else [],
                        "guard_retries": snap.guard_result.retries_used if snap.guard_result else 0,
                        "guard_rejected": snap.guard_result.rejected if snap.guard_result else False,
                        "llm_calls": snap.llm_calls,
                    }
                    for snap in snapshots
                ],
            }
            report_file.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")
            report_path = str(report_file)

        final_score = int(round(prev_hybrid)) if snapshots else initial_score

        return OptimizationResult(
            initial_score=initial_score,
            final_score=final_score,
            target_score=target_score,
            target_reached=target_reached,
            iterations_run=rewrites_performed,
            stop_reason=stop_reason,
            initial_hybrid_score=initial_hybrid,
            final_hybrid_score=prev_hybrid,
            score_history=score_history,
            iterations=snapshots,
            latest_analysis=latest_analysis,
            final_resume_markdown=current_resume_md,
            pdf_path=pdf_path,
            diff_stats=diff_stats,
            llm_calls=llm_calls,
            wall_time_sec=wall_time,
            report_path=report_path,
        )
