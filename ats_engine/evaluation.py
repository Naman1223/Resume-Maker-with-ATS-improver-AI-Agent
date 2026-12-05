import csv
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .guardrails import check_truthfulness_guard
from .orchestrator import ATSOptimizationPipeline
from .rewriter import ATSRewriter
from .rule_scorer import RuleBasedScorer
from .scorer import ATSScorer
from .tfidf_scorer import TFIDFScorer


def split_job_descriptions(
    jds: Sequence[str],
    collection_a_ratio: float = 0.5,
    seed: int = 42,
) -> Tuple[List[str], List[str]]:
    """
    Split unique job descriptions into two disjoint collections:
      - Collection A: IDF reference inside the pipeline
      - Collection B: separate IDF reference used only for independent evaluation
    """
    items = list(dict.fromkeys(jd.strip() for jd in jds if jd and jd.strip()))
    if len(items) < 2:
        raise ValueError("Need at least 2 unique job descriptions to split into Collection A and Collection B.")

    rng = random.Random(seed)
    indices = list(range(len(items)))
    rng.shuffle(indices)

    split_idx = max(1, min(len(items) - 1, int(round(len(items) * collection_a_ratio))))
    col_a = [items[i] for i in indices[:split_idx]]
    col_b = [items[i] for i in indices[split_idx:]]
    return col_a, col_b


def _mean_std(values: Sequence[float]) -> Tuple[float, float]:
    n = len(values)
    if n == 0:
        return 0.0, 0.0
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return mean, math.sqrt(var)


def pearson_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Pearson correlation coefficient between two sequences."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    mx, _ = _mean_std(x)
    my, _ = _mean_std(y)
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    den_x = math.sqrt(sum((a - mx) ** 2 for a in x))
    den_y = math.sqrt(sum((b - my) ** 2 for b in y))
    if den_x == 0.0 or den_y == 0.0:
        return 0.0
    return num / (den_x * den_y)


def _average_ranks(values: Sequence[float]) -> List[float]:
    indexed = sorted(enumerate(values), key=lambda item: item[1])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_correlation(x: Sequence[float], y: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient between two sequences."""
    if len(x) != len(y) or len(x) < 2:
        return 0.0
    return pearson_correlation(_average_ranks(x), _average_ranks(y))


def wilcoxon_signed_rank(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """
    Paired Wilcoxon signed-rank test comparing paired samples `a` and `b`.
    Uses scipy.stats.wilcoxon when installed, with a pure-Python fallback.
    """
    if len(a) != len(b) or len(a) == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0}

    diffs = [x - y for x, y in zip(a, b) if abs(x - y) > 1e-12]
    n = len(diffs)
    if n == 0:
        return {"statistic": 0.0, "p_value": 1.0, "n_nonzero": 0}

    try:
        from scipy.stats import wilcoxon  # type: ignore

        res = wilcoxon(a, b)
        return {
            "statistic": float(res.statistic),
            "p_value": float(res.pvalue),
            "n_nonzero": n,
        }
    except Exception:
        abs_diffs = [abs(d) for d in diffs]
        ranks = _average_ranks(abs_diffs)
        w_pos = sum(r for d, r in zip(diffs, ranks) if d > 0)
        w_neg = sum(r for d, r in zip(diffs, ranks) if d < 0)
        stat = min(w_pos, w_neg)

        mean_w = n * (n + 1) / 4.0
        # Tie correction for variance
        counts: Dict[float, int] = {}
        for r in ranks:
            counts[r] = counts.get(r, 0) + 1
        tie_adj = sum(c * (c * c - 1) for c in counts.values() if c > 1)
        var_w = (n * (n + 1) * (2 * n + 1) - 0.5 * tie_adj) / 24.0
        if var_w <= 0:
            return {"statistic": float(stat), "p_value": 1.0, "n_nonzero": n}
        z = (abs(stat - mean_w) - 0.5) / math.sqrt(var_w)
        z = max(0.0, z)
        p_val = math.erfc(z / math.sqrt(2.0))
        return {
            "statistic": float(stat),
            "p_value": float(min(1.0, max(0.0, p_val))),
            "n_nonzero": n,
        }


def compute_score_agreement(
    tfidf_scores: Sequence[float],
    llm_scores: Sequence[float],
    disagreement_threshold: float = 20.0,
) -> Dict[str, float]:
    """Compute Pearson/Spearman correlation and strong-disagreement rate between S_TFIDF and S_LLM."""
    n = min(len(tfidf_scores), len(llm_scores))
    if n == 0:
        return {
            "pearson_r": 0.0,
            "spearman_rho": 0.0,
            "disagreement_count": 0,
            "disagreement_rate": 0.0,
        }
    t_vals = list(tfidf_scores[:n])
    l_vals = list(llm_scores[:n])
    disagreements = sum(1 for t, l in zip(t_vals, l_vals) if abs(t - l) > disagreement_threshold)
    return {
        "pearson_r": round(pearson_correlation(t_vals, l_vals), 4),
        "spearman_rho": round(spearman_correlation(t_vals, l_vals), 4),
        "disagreement_count": disagreements,
        "disagreement_rate": round(disagreements / n, 4),
    }


class IndependentScorer:
    """
    Independent evaluator (Section VI-C) combining:
      1. Rule-based scorer (Eq. 5)
      2. A separate LLM critic at temperature 0 (default: gemini-2.5-pro)
      3. TF-IDF scorer fitted ONLY on Collection B
    """

    def __init__(
        self,
        collection_b: Sequence[str],
        other_llm_model: Optional[str] = None,
        api_key: Optional[str] = None,
        other_llm_client: Optional[Any] = None,
    ):
        resolved_other = (
            other_llm_model
            or (os.getenv("INDEPENDENT_LLM_MODEL") or "").strip()
            or (os.getenv("MODEL_NAME") or "").strip()
            or "gemini-2.5-pro"
        )
        self.rule_scorer = RuleBasedScorer()
        self.tfidf_scorer_b = TFIDFScorer(reference_jds=collection_b)
        self.other_llm_scorer = ATSScorer(
            model_name=resolved_other,
            temperature=0.0,
            alpha=1.0,
            beta=0.0,
            gamma=0.0,
            use_tfidf=False,
            api_key=api_key,
            llm_client=other_llm_client,
        )

    def score(self, resume_md: str, jd_text: str) -> Dict[str, float]:
        rule_bd = self.rule_scorer.score(resume_md, jd_text)
        tfidf_bd = self.tfidf_scorer_b.score(resume_md, jd_text)
        llm_analysis = self.other_llm_scorer.evaluate(resume_md, jd_text)
        s_other_llm = (
            float(llm_analysis.llm_score)
            if llm_analysis.llm_score is not None
            else float(llm_analysis.overall_score)
        )
        s_indep = (rule_bd.score + s_other_llm + tfidf_bd.score) / 3.0
        return {
            "independent_score": round(s_indep, 4),
            "rule_score": rule_bd.score,
            "tfidf_score_b": tfidf_bd.score,
            "other_llm_score": s_other_llm,
            "keyword_coverage": rule_bd.keyword_coverage,
        }


@dataclass
class SystemRunOutput:
    final_resume: str
    iterations: int
    llm_calls: int
    wall_time_sec: float
    stop_reason: str = ""
    pipeline_llm_score: Optional[float] = None
    pipeline_tfidf_score: Optional[float] = None


def run_system(
    system_name: str,
    resume_md: str,
    jd_text: str,
    collection_a: Optional[Sequence[str]] = None,
    scorer_model: Optional[str] = None,
    rewriter_model: Optional[str] = None,
    rewriter_temperature: float = 0.7,
    alpha: float = 0.6,
    beta: float = 0.2,
    gamma: float = 0.2,
    use_tfidf: bool = True,
    target_score: int = 90,
    max_iterations: int = 5,
    min_gain_epsilon: float = 1.0,
    patience: int = 2,
    max_guard_retries: int = 2,
    seed: Optional[int] = 42,
    api_key: Optional[str] = None,
    scorer_llm_client: Optional[Any] = None,
    rewriter_llm_client: Optional[Any] = None,
) -> SystemRunOutput:
    """Execute one of the four systems (B0, B1, B2, B3) on a single (resume, JD) pair."""
    if system_name == "B0":
        return SystemRunOutput(
            final_resume=resume_md,
            iterations=0,
            llm_calls=0,
            wall_time_sec=0.0,
            stop_reason="baseline",
        )

    if system_name == "B1":
        t0 = time.perf_counter()
        if seed is not None:
            random.seed(seed)
        rewriter = ATSRewriter(
            model_name=rewriter_model,
            temperature=rewriter_temperature,
            api_key=api_key,
            llm_client=rewriter_llm_client,
            seed=seed,
        )
        rewritten = rewriter.rewrite_single_pass(resume_md, jd_text)
        elapsed = round(time.perf_counter() - t0, 4)
        return SystemRunOutput(
            final_resume=rewritten,
            iterations=1,
            llm_calls=1,
            wall_time_sec=elapsed,
            stop_reason="single_pass",
        )

    if system_name in ("B2", "B3"):
        guard_enabled = system_name == "B3"
        scorer = ATSScorer(
            model_name=scorer_model,
            temperature=0.0,
            alpha=alpha,
            beta=beta,
            gamma=gamma,
            use_tfidf=use_tfidf,
            reference_jds=collection_a,
            api_key=api_key,
            llm_client=scorer_llm_client,
            seed=seed,
        )
        rewriter = ATSRewriter(
            model_name=rewriter_model,
            temperature=rewriter_temperature,
            api_key=api_key,
            llm_client=rewriter_llm_client,
            seed=seed,
        )
        pipeline = ATSOptimizationPipeline(
            guard_enabled=guard_enabled,
            max_guard_retries=max_guard_retries,
            min_gain_epsilon=min_gain_epsilon,
            patience=patience,
            seed=seed,
            scorer=scorer,
            rewriter=rewriter,
        )
        res = pipeline.run_from_text(
            original_resume_md=resume_md,
            job_description=jd_text,
            target_score=target_score,
            max_iterations=max_iterations,
            generate_pdf=False,
            save_artifacts=False,
        )
        return SystemRunOutput(
            final_resume=res.final_resume_markdown,
            iterations=res.iterations_run,
            llm_calls=res.llm_calls,
            wall_time_sec=res.wall_time_sec,
            stop_reason=res.stop_reason,
            pipeline_llm_score=res.latest_analysis.llm_score if res.latest_analysis else None,
            pipeline_tfidf_score=res.latest_analysis.tfidf_score if res.latest_analysis else None,
        )

    raise ValueError(f"Unknown system '{system_name}'. Expected one of B0, B1, B2, B3.")


def evaluate_pairs(
    pairs: Sequence[Tuple[str, str]],
    collection_a: Sequence[str],
    collection_b: Sequence[str],
    independent_scorer: Optional[IndependentScorer] = None,
    systems: Sequence[str] = ("B0", "B1", "B2", "B3"),
    seeds: Sequence[int] = (42,),
    output_dir: Optional[str] = None,
    manual_sample_size: int = 20,
    resume_checkpoint: bool = True,
    verbose: bool = False,
    **system_kwargs: Any,
) -> Dict[str, Any]:
    """
    Run evaluation across all (resume, JD) pairs and seeds, compute Table III & IV metrics,
    paired Wilcoxon signed-rank tests (B3 vs B1, B3 vs B2), and optionally export CSV/audit files.
    Supports incremental JSONL checkpointing inside `output_dir` so interrupted runs can resume.
    """
    indep = independent_scorer or IndependentScorer(
        collection_b=collection_b,
        api_key=system_kwargs.get("api_key"),
    )

    checkpoint_path = Path(output_dir) / "checkpoint.jsonl" if output_dir else None
    cached_bases: Dict[int, Dict[str, float]] = {}
    cached_records: Dict[Tuple[int, int, str], Dict[str, Any]] = {}

    if checkpoint_path and resume_checkpoint and checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            entry = json.loads(line)
            if entry.get("type") == "base":
                cached_bases[int(entry["pair"])] = entry["scores"]
            elif entry.get("type") == "row":
                r = entry["row"]
                cached_records[(int(r["pair"]), int(r["seed"]), str(r["system"]))] = entry

    if checkpoint_path:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    def _append_checkpoint(payload: dict) -> None:
        if checkpoint_path:
            with open(checkpoint_path, "a", encoding="utf-8") as cf:
                cf.write(json.dumps(payload, ensure_ascii=False) + "\n")

    rows: List[Dict[str, Any]] = []
    final_resumes_by_sys: Dict[str, List[Dict[str, Any]]] = {s: [] for s in systems}
    agreement_tfidf: List[float] = []
    agreement_llm: List[float] = []

    total_pairs = len(pairs)
    for pair_idx, (r0, jd) in enumerate(pairs):
        if pair_idx in cached_bases:
            base_scores = cached_bases[pair_idx]
        else:
            base_scores = indep.score(r0, jd)
            cached_bases[pair_idx] = base_scores
            _append_checkpoint({"type": "base", "pair": pair_idx, "scores": base_scores})
        base_s = base_scores["independent_score"]

        for s in systems:
            seed_list = [seeds[0]] if s == "B0" else list(seeds)
            last_resume = r0
            last_claims: List[str] = []

            for seed in seed_list:
                rec_key = (pair_idx, seed, s)
                if rec_key in cached_records:
                    rec = cached_records[rec_key]
                    row = rec["row"]
                    last_resume = rec["final_resume"]
                    last_claims = rec["auto_unsupported_claims"]
                    agreement_tfidf.append(rec["agreement_tfidf"])
                    agreement_llm.append(rec["agreement_llm"])
                    rows.append(row)
                    if verbose:
                        print(f"[resume] pair {pair_idx + 1}/{total_pairs} | seed={seed} | {s} -> dS={row['dS']}")
                    continue

                if s == "B0":
                    out = SystemRunOutput(
                        final_resume=r0,
                        iterations=0,
                        llm_calls=0,
                        wall_time_sec=0.0,
                        stop_reason="baseline",
                    )
                    eval_scores = base_scores
                else:
                    out = run_system(
                        s,
                        r0,
                        jd,
                        collection_a=collection_a,
                        seed=seed,
                        **system_kwargs,
                    )
                    eval_scores = indep.score(out.final_resume, jd)

                guard_res = check_truthfulness_guard(r0, out.final_resume, jd)

                if out.pipeline_tfidf_score is not None and out.pipeline_llm_score is not None:
                    ag_t = out.pipeline_tfidf_score
                    ag_l = out.pipeline_llm_score
                else:
                    ag_t = eval_scores["tfidf_score_b"]
                    ag_l = eval_scores["other_llm_score"]

                agreement_tfidf.append(ag_t)
                agreement_llm.append(ag_l)

                row = {
                    "pair": pair_idx,
                    "seed": seed,
                    "system": s,
                    "dS": round(eval_scores["independent_score"] - base_s, 4),
                    "K": round(eval_scores["keyword_coverage"], 4),
                    "U": guard_res.unsupported_count,
                    "iters": out.iterations,
                    "llm_calls": out.llm_calls,
                    "wall_time_sec": out.wall_time_sec,
                    "S_base": base_s,
                    "S_final": eval_scores["independent_score"],
                    "S_rule": eval_scores["rule_score"],
                    "S_tfidf_B": eval_scores["tfidf_score_b"],
                    "S_other_llm": eval_scores["other_llm_score"],
                    "stop_reason": out.stop_reason,
                    "unsupported_claims": "; ".join(guard_res.unsupported_claims),
                }
                rows.append(row)
                last_resume = out.final_resume
                last_claims = guard_res.unsupported_claims

                _append_checkpoint({
                    "type": "row",
                    "row": row,
                    "final_resume": last_resume,
                    "auto_unsupported_claims": last_claims,
                    "agreement_tfidf": ag_t,
                    "agreement_llm": ag_l,
                })
                if verbose:
                    print(
                        f"[done] pair {pair_idx + 1}/{total_pairs} | seed={seed} | {s} | "
                        f"dS={row['dS']:+.2f} | K={row['K']:.2f} | U={row['U']} | iters={row['iters']}"
                    )

            final_resumes_by_sys[s].append({
                "pair": pair_idx,
                "system": s,
                "original_resume": r0,
                "job_description": jd,
                "final_resume": last_resume,
                "auto_unsupported_claims": last_claims,
                "manual_unsupported_count": None,
                "human_readability_1_to_5": None,
                "human_accuracy_1_to_5": None,
            })

    # Aggregate mean +/- std per system
    summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    metric_cols = ["dS", "K", "U", "iters", "llm_calls", "wall_time_sec"]
    for s in systems:
        sys_rows = [r for r in rows if r["system"] == s]
        summary[s] = {}
        for col in metric_cols:
            mean_val, std_val = _mean_std([float(r[col]) for r in sys_rows])
            summary[s][col] = {"mean": round(mean_val, 3), "std": round(std_val, 3)}

    # Paired Wilcoxon tests on pair-level means of dS: B3 vs B1 and B3 vs B2
    def _pair_mean_ds(sys_name: str) -> List[float]:
        vals: List[float] = []
        for idx in range(len(pairs)):
            p_rows = [r["dS"] for r in rows if r["system"] == sys_name and r["pair"] == idx]
            vals.append(sum(p_rows) / len(p_rows) if p_rows else 0.0)
        return vals

    wilcoxon_results: Dict[str, Dict[str, float]] = {}
    if "B3" in systems:
        b3_vals = _pair_mean_ds("B3")
        for other in ("B1", "B2"):
            if other in systems:
                wilcoxon_results[f"B3_vs_{other}"] = wilcoxon_signed_rank(b3_vals, _pair_mean_ds(other))

    agreement = compute_score_agreement(agreement_tfidf, agreement_llm)

    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # Write per-pair CSV
        if rows:
            per_pair_csv = out_path / "per_pair_results.csv"
            with open(per_pair_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                writer.writeheader()
                writer.writerows(rows)

        # Write Table IV summary CSV
        summary_csv = out_path / "table_iv_summary.csv"
        with open(summary_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["system", "dS_mean", "dS_std", "K_mean", "K_std", "U_mean", "U_std", "iters_mean", "iters_std", "llm_calls_mean", "wall_time_sec_mean"])
            for s in systems:
                st = summary[s]
                writer.writerow([
                    s,
                    st["dS"]["mean"], st["dS"]["std"],
                    st["K"]["mean"], st["K"]["std"],
                    st["U"]["mean"], st["U"]["std"],
                    st["iters"]["mean"], st["iters"]["std"],
                    st["llm_calls"]["mean"],
                    st["wall_time_sec"]["mean"],
                ])

        # Write random manual audit sample (up to `manual_sample_size` per system)
        rng = random.Random(seeds[0] if seeds else 42)
        audit_samples: Dict[str, List[Dict[str, Any]]] = {}
        for s in systems:
            items = final_resumes_by_sys[s]
            k = min(manual_sample_size, len(items))
            audit_samples[s] = rng.sample(items, k) if k > 0 else []
        (out_path / "manual_audit_sample.json").write_text(
            json.dumps(audit_samples, indent=2), encoding="utf-8"
        )

        (out_path / "evaluation_stats.json").write_text(
            json.dumps(
                {
                    "summary": summary,
                    "wilcoxon": wilcoxon_results,
                    "score_agreement": agreement,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return {
        "rows": rows,
        "summary": summary,
        "wilcoxon": wilcoxon_results,
        "score_agreement": agreement,
    }


def run_ablations(
    pairs: Sequence[Tuple[str, str]],
    collection_a: Sequence[str],
    collection_b: Sequence[str],
    independent_scorer: Optional[IndependentScorer] = None,
    base_kwargs: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Run single-factor ablations over T_max, writer temperature, (alpha, beta, gamma),
    TF-IDF on/off, and truthfulness guard on/off (Section VI-B / Table III).
    """
    base = dict(base_kwargs or {})
    indep = independent_scorer or IndependentScorer(
        collection_b=collection_b,
        api_key=base.get("api_key"),
    )

    configs: List[Tuple[str, Dict[str, Any]]] = [
        ("default_B3", {}),
        ("T_max=2", {"max_iterations": 2}),
        ("writer_temp=0.2", {"rewriter_temperature": 0.2}),
        ("weights_0.5_0.25_0.25", {"alpha": 0.5, "beta": 0.25, "gamma": 0.25}),
        ("tfidf_off", {"use_tfidf": False}),
        ("guard_off_B2", {"systems": ("B2",)}),
    ]

    results: List[Dict[str, Any]] = []
    for label, overrides in configs:
        cfg = dict(base)
        systems = overrides.pop("systems", ("B3",)) if "systems" in overrides else ("B3",)
        cfg.update(overrides)
        res = evaluate_pairs(
            pairs=pairs,
            collection_a=collection_a,
            collection_b=collection_b,
            independent_scorer=indep,
            systems=systems,
            **cfg,
        )
        sys_key = systems[0]
        results.append({
            "ablation": label,
            "system": sys_key,
            **res["summary"][sys_key],
        })

    return results
