"""
CLI evaluation runner for AI Resume Optimizer (Section VI & Table IV).

Usage:
  1. Prepare a JSON file of pairs: [{"resume_md": "...", "jd_text": "..."}, ...]
     and optional Collection A / Collection B JD lists, OR point to directories:
       python scripts/run_evaluation.py --pairs-json data/eval_pairs.json --output-dir eval_outputs
  2. Run a quick offline scripted verification (no API calls):
       python scripts/run_evaluation.py --scripted-demo --output-dir eval_outputs_demo
"""
import argparse
import json
import sys
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ats_engine.evaluation import evaluate_pairs, run_ablations, split_job_descriptions
from ats_engine.retry_utils import QuotaExhaustedError
from ats_engine.tfidf_scorer import DEFAULT_JD_CORPUS


def _load_pairs(pairs_json: str) -> Tuple[List[Tuple[str, str]], List[str]]:
    payload = json.loads(Path(pairs_json).read_text(encoding="utf-8"))
    pairs = [(item["resume_md"], item["jd_text"]) for item in payload]
    jds = [item["jd_text"] for item in payload]
    return pairs, jds


def _scripted_demo_data():
    pairs = [
        (
            "# Candidate A\na@example.com | +1 (555) 111-2222\n## Summary\nPython developer.\n## Technical Skills\n- Languages: Python, SQL\n## Experience\n### Engineer | Acme Corp | 2021 - Present\n- Built Python ETL jobs reducing runtime by 25%.\n## Education\n### B.S. CS | State University | 2020\n",
            "Senior Python Backend Engineer\nLooking for Python, SQL, FastAPI, Docker, and ETL experience to build backend APIs.",
        ),
        (
            "# Candidate B\nb@example.com | +1 (555) 333-4444\n## Summary\nML Engineer.\n## Technical Skills\n- ML: PyTorch, Python, Docker\n## Experience\n### ML Engineer | Beta Labs | 2022 - Present\n- Trained PyTorch NLP models improving accuracy by 12% across 10,000 samples.\n## Education\n### M.S. AI | Tech Institute | 2022\n",
            "Machine Learning Engineer\nSeeking PyTorch, Python, Docker, MLflow, and NLP model deployment experience.",
        ),
    ]
    col_a, col_b = split_job_descriptions(DEFAULT_JD_CORPUS, seed=42)
    return pairs, col_a, col_b


def main():
    parser = argparse.ArgumentParser(description="Run Section VI ATS Evaluation Harness")
    parser.add_argument("--pairs-json", type=str, help="Path to JSON list of {resume_md, jd_text} pairs")
    parser.add_argument("--output-dir", type=str, default="eval_outputs", help="Directory for CSV and audit artifacts")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Random seeds for B1/B2/B3 runs")
    parser.add_argument("--systems", type=str, nargs="+", default=["B0", "B1", "B2", "B3"], help="Systems to evaluate")
    parser.add_argument("--max-pairs", type=int, default=None, help="Optional cap on number of pairs to run (helpful for free-tier quotas)")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint.jsonl in output-dir")
    parser.add_argument("--run-ablations", action="store_true", help="Also run single-factor ablations")
    parser.add_argument("--scripted-demo", action="store_true", help="Run with scripted stand-in LLM (no live API calls)")
    args = parser.parse_args()

    if args.scripted_demo:
        from tests.test_ats_engine import ScriptedCritic, ScriptedWriter
        from ats_engine.evaluation import IndependentScorer

        pairs, col_a, col_b = _scripted_demo_data()
        indep = IndependentScorer(
            collection_b=col_b,
            other_llm_client=ScriptedCritic(fixed_score=80),
        )
        res = evaluate_pairs(
            pairs=pairs,
            collection_a=col_a,
            collection_b=col_b,
            independent_scorer=indep,
            systems=args.systems,
            seeds=args.seeds,
            output_dir=args.output_dir,
            resume_checkpoint=not args.no_resume,
            verbose=True,
            scorer_llm_client=ScriptedCritic(),
            rewriter_llm_client=ScriptedWriter(),
        )
        print("Scripted Demo Summary:", json.dumps(res["summary"], indent=2))
        print("Wilcoxon:", json.dumps(res["wilcoxon"], indent=2))
        print("Score Agreement:", json.dumps(res["score_agreement"], indent=2))
        return

    if not args.pairs_json:
        raise SystemExit("Provide --pairs-json <file> for live evaluation, or --scripted-demo for offline harness verification.")

    pairs, all_jds = _load_pairs(args.pairs_json)
    col_a, col_b = split_job_descriptions(all_jds, seed=args.seeds[0])
    if args.max_pairs is not None:
        pairs = pairs[:args.max_pairs]

    try:
        res = evaluate_pairs(
            pairs=pairs,
            collection_a=col_a,
            collection_b=col_b,
            systems=args.systems,
            seeds=args.seeds,
            output_dir=args.output_dir,
            resume_checkpoint=not args.no_resume,
            verbose=True,
        )
    except QuotaExhaustedError as exc:
        ckpt = Path(args.output_dir) / "checkpoint.jsonl"
        done_rows = 0
        done_pairs = set()
        if ckpt.exists():
            for line in ckpt.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                entry = json.loads(line)
                if entry.get("type") == "row":
                    done_rows += 1
                    done_pairs.add(entry["row"]["pair"])
        print(f"\n[PAUSED ON API QUOTA] {exc}")
        print(
            f"Saved {done_rows} completed system runs across {len(done_pairs)} pair(s) in {ckpt}.\n"
            "Wait for quota reset (or switch the exhausted model in .env) and re-run the same command to resume."
        )
        raise SystemExit(2)

    print("Table IV Summary:", json.dumps(res["summary"], indent=2))
    print("Wilcoxon:", json.dumps(res["wilcoxon"], indent=2))
    print("Score Agreement:", json.dumps(res["score_agreement"], indent=2))

    if args.run_ablations:
        try:
            abl = run_ablations(pairs=pairs, collection_a=col_a, collection_b=col_b)
            print("Ablations:", json.dumps(abl, indent=2))
        except QuotaExhaustedError as exc:
            print(f"\n[ABLATIONS PAUSED ON API QUOTA] {exc}")
            raise SystemExit(2)


if __name__ == "__main__":
    main()
