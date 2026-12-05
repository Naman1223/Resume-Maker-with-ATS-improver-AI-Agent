"""
Resume Maker with ATS Improver AI Agent
Main orchestrator CLI featuring in-memory agentic refinement, Google X-Y-Z
bullet enhancement, anti-hallucination guardrails, and ATS-compliant PDF export.
"""
import os
import sys
import glob
from pathlib import Path
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from ats_engine import ATSOptimizationPipeline
from ats_engine.schemas import ATSAnalysis

load_dotenv()
console = Console()

TARGET_SCORE = 90
MAX_ITERATIONS = 5


def locate_resume_file() -> str:
    """Find the resume PDF from CLI args, root dir, or Documents/ directory."""
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):
        return sys.argv[1]

    candidates = [
        "Resume.pdf",
        os.path.join("Documents", "Resume.pdf"),
        "Resume-Nitin.pdf",
        os.path.join("Documents", "Resume-Nitin.pdf"),
    ]
    for cand in candidates:
        if os.path.exists(cand):
            return cand

    # Search for any PDF in root or Documents
    found_pdfs = glob.glob("*.pdf") + glob.glob("Documents/*.pdf")
    # Exclude generated output PDFs
    valid_pdfs = [p for p in found_pdfs if "ats_corrected" not in p and "test_output" not in p]
    if valid_pdfs:
        return valid_pdfs[0]

    console.print("[bold red]No resume PDF found.[/bold red]")
    console.print("Please place your resume PDF in the directory (e.g., 'Resume.pdf') or pass it as an argument:")
    console.print("  [cyan]python ATS_looper.py my_resume.pdf[/cyan]\n")
    sys.exit(1)


def get_job_description() -> str:
    """Load JD from jd.txt, job_description.md, Documents/job_description.md, or stdin."""
    candidates = [
        "jd.txt",
        "job_description.md",
        os.path.join("Documents", "job_description.md"),
    ]
    for cand in candidates:
        if os.path.exists(cand):
            with open(cand, "r", encoding="utf-8") as f:
                content = f.read().strip()
                if content:
                    console.print(f"[bold green]✓ Loaded Job Description from {cand}[/bold green]")
                    return content

    console.print("\n[yellow]Enter or paste Job Description (Press Ctrl+Z then Enter on Windows to finish):[/yellow]")
    jd_input = sys.stdin.read().strip()
    if not jd_input:
        console.print("[bold red]Error: Empty Job Description provided. Aborting.[/bold red]")
        sys.exit(1)
    return jd_input


def display_analysis_table(analysis: ATSAnalysis, iteration: int):
    """Render a clean Rich table showing the 4-pillar scores and rationale."""
    table = Table(
        title=f"ATS Evaluation Breakdown (Iteration {iteration})",
        title_style="bold cyan",
        header_style="bold magenta",
        show_lines=True,
    )
    table.add_column("Scoring Pillar", style="bold", width=24)
    table.add_column("Weight", justify="center", width=8)
    table.add_column("Score", justify="center", width=10)
    table.add_column("Evaluator Analysis", width=55)

    def format_score(score: int) -> str:
        color = "green" if score >= 85 else ("yellow" if score >= 70 else "red")
        return f"[{color}]{score}/100[/{color}]"

    table.add_row(
        "Keyword Match",
        f"{analysis.keyword_match.weight_pct}%",
        format_score(analysis.keyword_match.score),
        analysis.keyword_match.reasoning,
    )
    table.add_row(
        "Impact & Metrics (X-Y-Z)",
        f"{analysis.impact_and_quantification.weight_pct}%",
        format_score(analysis.impact_and_quantification.score),
        analysis.impact_and_quantification.reasoning,
    )
    table.add_row(
        "Structural Parsability",
        f"{analysis.structural_parsability.weight_pct}%",
        format_score(analysis.structural_parsability.score),
        analysis.structural_parsability.reasoning,
    )
    table.add_row(
        "Role Relevance",
        f"{analysis.role_relevance.weight_pct}%",
        format_score(analysis.role_relevance.score),
        analysis.role_relevance.reasoning,
    )

    console.print(table)

    # Keywords badges
    if analysis.matched_keywords or analysis.missing_critical_keywords:
        console.print("\n[bold]Keyword Gap Analysis:[/bold]")
        if analysis.matched_keywords:
            matched_text = ", ".join(analysis.matched_keywords[:10])
            console.print(f"  [green]✓ Matched ({len(analysis.matched_keywords)}):[/green] [dim]{matched_text}[/dim]")
        if analysis.missing_critical_keywords:
            missing_text = ", ".join(analysis.missing_critical_keywords[:8])
            console.print(f"  [red]✗ Missing Critical ({len(analysis.missing_critical_keywords)}):[/red] [bold yellow]{missing_text}[/bold yellow]")

    # Google X-Y-Z Recommendations
    if analysis.xyz_bullet_recommendations:
        console.print("\n[bold cyan]Google X-Y-Z Bullet Improvement Examples:[/bold cyan]")
        for bullet in analysis.xyz_bullet_recommendations[:2]:
            console.print(f"  [dim]•[/dim] {bullet}")


def main():
    console.print(
        Panel.fit(
            "[bold cyan]Resume Maker with ATS Improver AI Agent[/bold cyan]\n"
            "[dim]Agentic Workflow with Google X-Y-Z Refinement & ATS-Compliant PDF Export[/dim]",
            border_style="cyan",
        )
    )

    # Check Gemini API Key
    if not os.getenv("GEMINI_API_KEY"):
        console.print("[bold red]Error: GEMINI_API_KEY is not set in your .env file.[/bold red]")
        console.print("Please add [cyan]GEMINI_API_KEY=your_key_here[/cyan] to [yellow].env[/yellow].")
        sys.exit(1)

    resume_path = locate_resume_file()
    console.print(f"[bold green]✓ Target Resume:[/bold green] {resume_path}")

    job_description = get_job_description()

    # Progress event handler for the in-memory pipeline
    def on_progress(event: str, data: dict):
        if event == "extract_start":
            console.print(f"[yellow]Extracting text from '{data['source']}'...[/yellow]")
        elif event == "extract_complete":
            console.print(f"[bold green]✓ Original resume baseline preserved at {data['v0_path']}[/bold green]")
        elif event == "scoring_start":
            console.print(f"\n[bold cyan]━━━  Iteration {data['iteration']}/{data['max_iterations']}  ━━━[/bold cyan]")
            console.print("[yellow]Evaluating resume alignment with target Job Description...[/yellow]")
        elif event == "scoring_complete":
            analysis = data["analysis"]
            display_analysis_table(analysis, data["iteration"])
            score = data["score"]
            console.print(f"\n[bold]Current ATS Hybrid Score: [bold green]{score}/100[/bold green][/bold]")
            if analysis.llm_score is not None:
                tfidf_part = f"{analysis.tfidf_score:.1f}" if analysis.tfidf_score is not None else "off"
                rule_part = f"{analysis.rule_score:.1f}" if analysis.rule_score is not None else "n/a"
                console.print(
                    f"  [dim]Components: S_LLM={analysis.llm_score:.1f} (α={analysis.alpha:.2f}), "
                    f"S_TFIDF={tfidf_part} (β={analysis.beta:.2f}), "
                    f"S_rule={rule_part} (γ={analysis.gamma:.2f}), K={analysis.keyword_coverage or 0:.2f}[/dim]"
                )
                if analysis.needs_manual_review:
                    console.print("  [bold yellow]⚠ Large gap (>20 pts) between S_TFIDF and S_LLM: marked for manual review[/bold yellow]")
        elif event == "guard_rejected":
            console.print(
                f"[bold red]⚠ Guard rejected rewrite at iteration {data['iteration']} "
                f"(unsupported claims: {', '.join(data['unsupported_claims'][:5])})[/bold red]"
            )
        elif event == "target_reached":
            console.print(
                f"\n[bold green]★ Target score of {data['target_score']} reached at iteration {data['iteration']}! "
                f"No further LLM calls needed.[/bold green]"
            )
        elif event == "rewrite_start":
            console.print("\n[yellow]Applying Google X-Y-Z enhancements and keyword integrations...[/yellow]")
        elif event == "rewrite_complete":
            console.print(f"[bold green]✓ Optimized resume version snapshot saved → {data['snapshot_path']}[/bold green]")
        elif event == "pdf_start":
            console.print("\n[yellow]Generating ATS-compliant vector PDF...[/yellow]")
        elif event == "pdf_complete":
            console.print(f"[bold green]✓ ATS-compliant PDF generated:[/bold green] [underline]{data['pdf_path']}[/underline]")
        elif event == "pdf_error":
            console.print(f"[bold red]✗ PDF generation warning: {data['error']}[/bold red]")

    pipeline = ATSOptimizationPipeline()
    result = pipeline.run(
        resume_source=resume_path,
        job_description=job_description,
        target_score=TARGET_SCORE,
        max_iterations=MAX_ITERATIONS,
        output_dir=".",
        generate_pdf=True,
        progress_callback=on_progress,
    )

    # ── Final Summary ────────────────────────────────────────────────────────
    console.print("\n" + "═" * 60)
    console.print("[bold cyan]OPTIMIZATION SUMMARY[/bold cyan]")
    console.print("═" * 60)

    console.print(f"• Initial Score:  [bold]{result.initial_score}/100[/bold]")
    console.print(f"• Final Score:    [bold green]{result.final_score}/100[/bold green]")
    console.print(f"• Total Passes:   [bold]{result.iterations_run}[/bold]")
    console.print(f"• Stop Reason:    [bold]{result.stop_reason}[/bold]")
    console.print(f"• LLM Calls / Time: [bold]{result.llm_calls}[/bold] calls in [bold]{result.wall_time_sec:.2f}s[/bold]")

    console.print("\n[bold]Score Progression:[/bold]")
    for iter_num, sc in result.score_history:
        bar = "█" * (sc // 4)
        console.print(f"  Iter {iter_num}: {sc:>3}/100  [cyan]{bar}[/cyan]")

    if result.diff_stats:
        stats = result.diff_stats
        console.print(f"\n[bold]Content Evolution:[/bold]")
        console.print(f"  - Word Count: {stats['words_before']} → {stats['words_after']}")
        console.print(f"  - Vocabulary / Key Terms Added: {stats['added_terms_count']}")
        if stats.get('sample_added_terms'):
            console.print(f"  - Key Terms Integrated: [dim]{', '.join(stats['sample_added_terms'][:8])}[/dim]")

    console.print("\n[bold green]Output Artifacts Ready:[/bold green]")
    console.print("  • [cyan]ats_corrected_resume.pdf[/cyan]  (ATS-compliant printable PDF)")
    console.print("  • [cyan]ats_corrected.md[/cyan]          (Refined markdown resume)")
    console.print("  • [cyan]ats_feedback.md[/cyan]           (Full recruiter feedback report)")
    console.print("  • [cyan]versions/[/cyan]                   (Complete iteration history)\n")


if __name__ == "__main__":
    main()
