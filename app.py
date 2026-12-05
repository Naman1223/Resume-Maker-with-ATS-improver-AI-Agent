import json
import os
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

from ats_engine.extractor import extract_text_from_file
from ats_engine.orchestrator import ATSOptimizationPipeline, OptimizationResult
from ats_engine.retry_utils import QuotaExhaustedError
from ats_engine.tfidf_scorer import DEFAULT_JD_CORPUS

load_dotenv()

st.set_page_config(
    page_title="AI Resume Optimizer — ATS Pipeline",
    page_icon="📄",
    layout="wide",
)


def _load_sample_pairs() -> list[dict]:
    path = Path("data/eval_pairs.json")
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return []


def _format_mean_std(entry: dict, decimals: int = 3) -> str:
    return f"{entry['mean']:.{decimals}f} ± {entry['std']:.{decimals}f}"


def _render_sidebar() -> dict:
    load_dotenv(override=True)
    st.sidebar.header("Pipeline Configuration")

    env_key = os.getenv("GEMINI_API_KEY", "")
    api_key = st.sidebar.text_input(
        "Gemini API Key",
        value=env_key,
        type="password",
        help="Loaded from .env by default. Override here if needed.",
    )

    model_choices = [
        "gemini-3-flash-preview",
        "gemini-3.6-flash",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
        "gemini-2.5-flash-lite",
        "Custom...",
    ]

    default_scorer = (os.getenv("SCORER_MODEL") or os.getenv("MODEL_NAME") or "gemini-3-flash-preview").strip()
    default_writer = (os.getenv("REWRITER_MODEL") or os.getenv("MODEL_NAME") or "gemini-3.1-flash-lite").strip()

    scorer_idx = model_choices.index(default_scorer) if default_scorer in model_choices else len(model_choices) - 1
    scorer_choice = st.sidebar.selectbox("Critic / Scorer Model (temp=0.0)", options=model_choices, index=scorer_idx)
    scorer_model = (
        st.sidebar.text_input("Custom Critic Model", value=default_scorer)
        if scorer_choice == "Custom..."
        else scorer_choice
    )

    writer_idx = model_choices.index(default_writer) if default_writer in model_choices else len(model_choices) - 1
    writer_choice = st.sidebar.selectbox("Writer Model", options=model_choices, index=writer_idx)
    rewriter_model = (
        st.sidebar.text_input("Custom Writer Model", value=default_writer)
        if writer_choice == "Custom..."
        else writer_choice
    )

    rewriter_temp = st.sidebar.slider("Writer Temperature", min_value=0.0, max_value=1.0, value=0.7, step=0.05)

    st.sidebar.subheader("Stopping & Guardrails")
    target_score = st.sidebar.slider("Target Score (τ)", min_value=70, max_value=98, value=90, step=1)
    max_iterations = st.sidebar.slider("Max Rewrites (T_max)", min_value=1, max_value=8, value=5, step=1)
    guard_enabled = st.sidebar.checkbox("Enable Truthfulness Guard (Eq. 8)", value=True)
    use_tfidf = st.sidebar.checkbox("Enable TF-IDF Scorer (Eq. 7)", value=True)

    st.sidebar.subheader("Hybrid Score Weights (Eq. 4)")
    alpha = st.sidebar.number_input("α (LLM weight)", min_value=0.0, max_value=1.0, value=0.60, step=0.05)
    beta = st.sidebar.number_input("β (TF-IDF weight)", min_value=0.0, max_value=1.0, value=0.20, step=0.05, disabled=not use_tfidf)
    gamma = st.sidebar.number_input("γ (Rule-based weight)", min_value=0.0, max_value=1.0, value=0.20, step=0.05)

    return {
        "api_key": api_key or None,
        "scorer_model": scorer_model.strip() or None,
        "rewriter_model": rewriter_model.strip() or None,
        "rewriter_temp": float(rewriter_temp),
        "target_score": int(target_score),
        "max_iterations": int(max_iterations),
        "guard_enabled": bool(guard_enabled),
        "use_tfidf": bool(use_tfidf),
        "alpha": float(alpha),
        "beta": float(beta),
        "gamma": float(gamma),
    }


def _render_result(res: OptimizationResult, original_md: str) -> None:
    st.divider()
    delta = res.final_score - res.initial_score
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Initial Score", f"{res.initial_score}/100")
    c2.metric("Final Score", f"{res.final_score}/100", delta=f"{delta:+d}")
    c3.metric("Iterations", str(res.iterations_run))
    c4.metric("Stop Reason", res.stop_reason or "completed")
    c5.metric("LLM Calls / Time", f"{res.llm_calls} / {res.wall_time_sec:.1f}s")

    analysis = res.latest_analysis
    if analysis:
        if analysis.needs_manual_review:
            st.warning(
                f"Large gap (>20 pts) between S_TFIDF ({analysis.tfidf_score:.1f}) and "
                f"S_LLM ({analysis.llm_score:.1f}): flagged for manual review."
            )
        if analysis.used_fallback:
            st.info("Used deterministic TF-IDF + rule-based fallback score for this evaluation.")

        col_left, col_right = st.columns(2)
        with col_left:
            st.subheader("4-Pillar & Hybrid Breakdown")
            pillar_df = pd.DataFrame([
                {"Pillar": "Keyword Match", "Weight": f"{analysis.keyword_match.weight_pct}%", "Score": analysis.keyword_match.score, "Reasoning": analysis.keyword_match.reasoning},
                {"Pillar": "Impact & Metrics (X-Y-Z)", "Weight": f"{analysis.impact_and_quantification.weight_pct}%", "Score": analysis.impact_and_quantification.score, "Reasoning": analysis.impact_and_quantification.reasoning},
                {"Pillar": "Structural Parsability", "Weight": f"{analysis.structural_parsability.weight_pct}%", "Score": analysis.structural_parsability.score, "Reasoning": analysis.structural_parsability.reasoning},
                {"Pillar": "Role Relevance", "Weight": f"{analysis.role_relevance.weight_pct}%", "Score": analysis.role_relevance.score, "Reasoning": analysis.role_relevance.reasoning},
            ])
            st.dataframe(pillar_df, use_container_width=True, hide_index=True)

            st.caption(
                f"S_LLM={analysis.llm_score if analysis.llm_score is not None else 'n/a'} | "
                f"S_TFIDF={analysis.tfidf_score if analysis.tfidf_score is not None else 'off'} | "
                f"S_rule={analysis.rule_score if analysis.rule_score is not None else 'n/a'} | "
                f"Keyword Coverage K={analysis.keyword_coverage if analysis.keyword_coverage is not None else 0:.2f}"
            )

        with col_right:
            st.subheader("Keyword & Guardrail Diagnostics")
            st.markdown(f"**Matched Keywords:** {', '.join(analysis.matched_keywords[:15]) or 'None'}")
            st.markdown(f"**Missing Critical Keywords:** {', '.join(analysis.missing_critical_keywords[:12]) or 'None'}")
            st.markdown(f"**High-Weight Missing TF-IDF Terms:** {', '.join(analysis.high_weight_missing_tfidf_terms[:10]) or 'None'}")
            st.markdown(f"**Unsupported Keywords (Do Not Add):** {', '.join(analysis.unsupported_missing_keywords[:10]) or 'None'}")

    if res.iterations:
        st.subheader("Iteration History")
        hist_rows = []
        for snap in res.iterations:
            hist_rows.append({
                "Iter": snap.iteration,
                "Hybrid Score": round(snap.score, 2),
                "S_LLM": snap.analysis.llm_score,
                "S_TFIDF": snap.analysis.tfidf_score,
                "S_rule": snap.analysis.rule_score,
                "K": snap.analysis.keyword_coverage,
                "U (Unsupported)": snap.guard_result.unsupported_count if snap.guard_result else 0,
                "Guard Retries": snap.guard_result.retries_used if snap.guard_result else 0,
                "Guard Rejected": snap.guard_result.rejected if snap.guard_result else False,
            })
        hist_df = pd.DataFrame(hist_rows)
        st.dataframe(hist_df, use_container_width=True, hide_index=True)
        st.line_chart(hist_df.set_index("Iter")[["Hybrid Score"]])

    st.subheader("Original vs. Optimized Resume (Markdown)")
    left_md, right_md = st.columns(2)
    with left_md:
        st.markdown("**Original Resume**")
        st.text_area("original_md_view", value=original_md, height=380, label_visibility="collapsed")
    with right_md:
        st.markdown("**Optimized Resume**")
        st.text_area("optimized_md_view", value=res.final_resume_markdown, height=380, label_visibility="collapsed")

    st.subheader("Download Artifacts")
    d1, d2, d3 = st.columns(3)
    d1.download_button(
        "Download Optimized Markdown (.md)",
        data=res.final_resume_markdown.encode("utf-8"),
        file_name="ats_corrected.md",
        mime="text/markdown",
    )
    if res.pdf_path and Path(res.pdf_path).exists():
        d2.download_button(
            "Download ATS-Compliant PDF (.pdf)",
            data=Path(res.pdf_path).read_bytes(),
            file_name="ats_corrected_resume.pdf",
            mime="application/pdf",
        )
    if res.report_path and Path(res.report_path).exists():
        d3.download_button(
            "Download Iteration Report (.json)",
            data=Path(res.report_path).read_bytes(),
            file_name="optimization_report.json",
            mime="application/json",
        )


def _render_optimizer_tab(cfg: dict) -> None:
    samples = _load_sample_pairs()
    col_input_mode, col_sample = st.columns([1, 2])
    with col_input_mode:
        input_mode = st.radio(
            "Resume Input Source",
            options=["Upload PDF / MD / TXT", "Paste Markdown / Sample"],
            horizontal=True,
        )

    resume_md = st.session_state.get("input_resume_md", "")
    jd_text = st.session_state.get("input_jd_text", "")

    if input_mode == "Upload PDF / MD / TXT":
        uploaded = st.file_uploader("Upload Resume (.pdf, .md, .txt)", type=["pdf", "md", "txt"])
        if uploaded is not None:
            suffix = Path(uploaded.name).suffix or ".pdf"
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                tmp.write(uploaded.getbuffer())
                tmp_path = tmp.name
            try:
                resume_md = extract_text_from_file(tmp_path)
                st.success(f"Extracted {len(resume_md)} characters from `{uploaded.name}`.")
            finally:
                Path(tmp_path).unlink(missing_ok=True)
    else:
        if samples:
            with col_sample:
                sample_idx = st.selectbox(
                    "Optional: Load Sample Pair from data/eval_pairs.json",
                    options=["(None)"] + [f"Pair {i + 1}" for i in range(len(samples))],
                )
                if sample_idx != "(None)":
                    idx = int(sample_idx.split()[1]) - 1
                    if st.button("Load Selected Sample"):
                        st.session_state["input_resume_md"] = samples[idx]["resume_md"]
                        st.session_state["input_jd_text"] = samples[idx]["jd_text"]
                        st.rerun()

        resume_md = st.text_area("Resume Markdown", value=resume_md, height=260, placeholder="# Candidate Name\n...")

    jd_text = st.text_area("Target Job Description", value=jd_text, height=180, placeholder="Paste target job description here...")

    if st.button("Run ATS Optimization", type="primary", use_container_width=True):
        if not resume_md.strip():
            st.error("Please upload or enter a resume before running.")
            return
        if not jd_text.strip():
            st.error("Please enter a target job description before running.")
            return

        status_box = st.status("Running AI Resume Optimizer...", expanded=True)

        def on_progress(event: str, data: dict) -> None:
            if event == "scoring_start":
                status_box.write(f"Scoring iteration {data['iteration']}...")
            elif event == "scoring_complete":
                status_box.write(f"Iteration {data['iteration']} hybrid score: **{data['score']}/100**")
            elif event == "rewrite_start":
                status_box.write(f"Rewriting iteration {data['iteration']} (with truthfulness guard)...")
            elif event == "guard_rejected":
                status_box.write(f"Guard rejected rewrite {data['iteration']}: {data['unsupported_claims']}")
            elif event == "target_reached":
                status_box.write(f"Target score {data['target_score']} reached at iteration {data['iteration']}!")

        try:
            ref_jds = [s["jd_text"] for s in samples[:18]] if len(samples) >= 18 else DEFAULT_JD_CORPUS
            pipeline = ATSOptimizationPipeline(
                scorer_model=cfg["scorer_model"],
                rewriter_model=cfg["rewriter_model"],
                rewriter_temperature=cfg["rewriter_temp"],
                alpha=cfg["alpha"],
                beta=cfg["beta"],
                gamma=cfg["gamma"],
                use_tfidf=cfg["use_tfidf"],
                reference_jds=ref_jds,
                guard_enabled=cfg["guard_enabled"],
                api_key=cfg["api_key"],
            )
            out_dir = Path("streamlit_outputs")
            res = pipeline.run_from_text(
                original_resume_md=resume_md,
                job_description=jd_text,
                target_score=cfg["target_score"],
                max_iterations=cfg["max_iterations"],
                output_dir=str(out_dir),
                generate_pdf=True,
                progress_callback=on_progress,
                save_artifacts=True,
            )
            status_box.update(label="Optimization complete!", state="complete")
            st.session_state["last_opt_result"] = res
            st.session_state["last_opt_original"] = resume_md
        except QuotaExhaustedError as exc:
            status_box.update(label="Paused on Gemini API quota", state="error")
            st.error(str(exc))
        except Exception as exc:
            status_box.update(label="Optimization failed", state="error")
            st.error(str(exc))

    if "last_opt_result" in st.session_state:
        _render_result(st.session_state["last_opt_result"], st.session_state.get("last_opt_original", resume_md))


def _render_evaluation_tab() -> None:
    st.subheader("Section VI Evaluation Results (`eval_outputs/`)")
    eval_dir = Path("eval_outputs")
    ckpt_file = eval_dir / "checkpoint.jsonl"
    stats_file = eval_dir / "evaluation_stats.json"
    per_pair_file = eval_dir / "per_pair_results.csv"

    if ckpt_file.exists():
        entries = [json.loads(l) for l in ckpt_file.read_text(encoding="utf-8").splitlines() if l.strip()]
        row_entries = [e["row"] for e in entries if e.get("type") == "row"]
        unique_pairs = sorted({r["pair"] for r in row_entries})
        st.info(f"Checkpointed progress: **{len(row_entries)}** completed runs across **{len(unique_pairs)}** pair(s) in `eval_outputs/checkpoint.jsonl`.")
    else:
        st.warning("No `eval_outputs/checkpoint.jsonl` found yet. Run `scripts/run_evaluation.py` to populate live results.")

    if stats_file.exists():
        stats = json.loads(stats_file.read_text(encoding="utf-8"))
        summary = stats.get("summary", {})
        if summary:
            st.markdown("### Table IV Summary (`mean ± std`)")
            table_rows = []
            for sys_name, metrics in summary.items():
                table_rows.append({
                    "System": sys_name,
                    "ΔS": _format_mean_std(metrics["dS"]),
                    "K": _format_mean_std(metrics["K"]),
                    "U": _format_mean_std(metrics["U"]),
                    "Iter.": _format_mean_std(metrics["iters"]),
                    "LLM Calls": _format_mean_std(metrics["llm_calls"]),
                    "Wall Time (s)": _format_mean_std(metrics["wall_time_sec"]),
                })
            st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

            chart_df = pd.DataFrame([
                {
                    "System": sys_name,
                    "Mean ΔS": metrics["dS"]["mean"],
                    "Mean K (x100)": round(metrics["K"]["mean"] * 100.0, 2),
                    "Mean U": metrics["U"]["mean"],
                }
                for sys_name, metrics in summary.items()
            ]).set_index("System")
            st.bar_chart(chart_df[["Mean ΔS", "Mean K (x100)"]])

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("### Paired Wilcoxon Signed-Rank Tests")
            st.json(stats.get("wilcoxon", {}))
        with c2:
            st.markdown("### Score Agreement (S_TFIDF vs S_LLM)")
            st.json(stats.get("score_agreement", {}))

    if per_pair_file.exists():
        st.markdown("### Per-Pair Evaluation Log")
        df_pairs = pd.read_csv(per_pair_file)
        sys_filter = st.multiselect("Filter by System", options=sorted(df_pairs["system"].unique()), default=sorted(df_pairs["system"].unique()))
        st.dataframe(df_pairs[df_pairs["system"].isin(sys_filter)], use_container_width=True, hide_index=True)


def main() -> None:
    st.title("AI Resume Optimizer — Score-Guided Agentic ATS Pipeline")
    st.caption("Hybrid Scoring (LLM + TF-IDF + Rule-Based) · Google X-Y-Z Rewriting · Entity-Level Truthfulness Guard")

    cfg = _render_sidebar()
    tab_opt, tab_eval = st.tabs(["Resume Optimizer", "Evaluation & Table IV Dashboard"])

    with tab_opt:
        _render_optimizer_tab(cfg)
    with tab_eval:
        _render_evaluation_tab()


if __name__ == "__main__":
    main()
