"""CLI Entry Point for Phase 6.1 Reproducible Evaluation.

Usage:
    python -m evaluation.run
    python -m evaluation.run --no-gen  (Run retrieval benchmark only)
    python -m evaluation.run --repetitions 3 --warmup 2
"""

import sys
import argparse
from pathlib import Path
from datetime import datetime, timezone

from evaluation.dataset import get_default_dataset, load_dataset_from_json
from evaluation.runner import EvaluationRunner
from evaluation.report import save_results_json, generate_markdown_report, save_markdown_report


def main():
    parser = argparse.ArgumentParser(description="Run Phase 6.1 RAG Evaluation Suite")
    parser.add_argument(
        "--no-gen",
        action="store_true",
        help="Skip LLM generation evaluation and run retrieval benchmark only.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=2,
        help="Number of warm-up iterations (default: 2)",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=3,
        help="Number of measured repetitions per query (default: 3)",
    )
    parser.add_argument(
        "--dataset-file",
        type=str,
        default="evaluation/datasets/benchmark_v3.json",
        help="Path to dataset JSON file (default: evaluation/datasets/benchmark_v3.json)",
    )
    args = parser.parse_args()

    print("=" * 80)
    print("PHASE 6.1 / 7.2: BENCHMARK INTEGRITY & EVALUATION HARNESS")
    print("=" * 80)

    dataset_path = Path(args.dataset_file)
    if dataset_path.exists():
        dataset = load_dataset_from_json(dataset_path)
        print(f"Loaded {len(dataset)} evaluation cases from {dataset_path}.")
    else:
        dataset = get_default_dataset()
        print(f"Loaded {len(dataset)} default evaluation cases.")

    stem_lower = dataset_path.stem.lower()
    inferred_ver = "3.0" if "v3" in stem_lower else ("2.0" if "v2" in stem_lower else ("1.0" if "v1" in stem_lower else "custom"))

    runner = EvaluationRunner(
        dataset=dataset,
        k_values=(1, 3, 5),
        warmup_iterations=args.warmup,
        measured_repetitions=args.repetitions,
        dataset_version=inferred_ver,
    )
    print(f"Warmup iterations: {args.warmup} | Measured repetitions: {args.repetitions}")
    print("Executing full benchmark suite across Dense, BM25, Hybrid, and Reranking...")

    run_gen = not args.no_gen
    results = runner.run_full_evaluation(run_generation=run_gen)

    # 1. Save machine-readable JSON
    timestamp_slug = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    json_path = Path("evaluation/results") / f"eval_results_{timestamp_slug}.json"
    save_results_json(results, json_path)
    print(f"[✓] Saved raw JSON results to: {json_path}")

    # 2. Save human-readable Markdown report
    report_md = generate_markdown_report(results)
    report_path = Path("evaluation/reports/EVALUATION_REPORT.md")
    save_markdown_report(report_md, report_path)
    print(f"[✓] Saved Markdown evaluation report to: {report_path}")

    # 3. Print CrossEncoder Audit Summary
    reranker_diag = results.get("reranker_diagnostics", {})
    print("\n" + "=" * 80)
    print("CROSS-ENCODER EXECUTION AUDIT")
    print("=" * 80)
    print(f"Configured Model : {reranker_diag.get('model_identifier', 'unknown')}")
    print(f"Actual Backend   : {reranker_diag.get('actual_reranking_backend', 'unknown')}")
    print(f"Model Load Status: {reranker_diag.get('model_load_status', 'unknown')}")
    if reranker_diag.get("fallback_reason"):
        print(f"Fallback Reason  : {reranker_diag.get('fallback_reason')}")
    print(f"Init / Check Time: {reranker_diag.get('model_initialization_time_ms', 0.0):.2f} ms")
    print("=" * 80)

    # 4. Print Retrieval Summary to Console
    print("\n" + "=" * 80)
    print("RETRIEVAL SUMMARY (Mean across answerable queries)")
    print("=" * 80)
    print(f"{'Strategy':<20} | {'Recall@1':<8} | {'Recall@3':<8} | {'Precision@3':<11} | {'MRR':<8} | {'Mean Lat':<10} | {'P95 Lat'}")
    print("-" * 80)

    agg = results.get("aggregated_retrieval", {})
    labels = {
        "dense": "Dense (ChromaDB)",
        "keyword": "Keyword (BM25)",
        "hybrid": "Hybrid (RRF)",
        "hybrid_rerank": "Hybrid + Rerank",
    }
    for m, label in labels.items():
        data = agg.get(m, {})
        perc = data.get("latency_percentiles", {})
        mean_l = perc.get("mean", data.get("avg_latency_ms", 0.0))
        p95_l = perc.get("p95", 0.0)
        print(
            f"{label:<20} | "
            f"{data.get('recall@1', 0.0):<8.4f} | "
            f"{data.get('recall@3', 0.0):<8.4f} | "
            f"{data.get('precision@3', 0.0):<11.4f} | "
            f"{data.get('mrr', 0.0):<8.4f} | "
            f"{mean_l:.2f} ms   | "
            f"{p95_l:.2f} ms"
        )
    print("=" * 80)

    gen = results.get("aggregated_generation", {})
    if gen:
        print("\n" + "=" * 80)
        print("GENERATION & GROUNDING SUMMARY")
        print("=" * 80)
        print(f"Mean Token F1 (Heuristic) : {gen.get('mean_token_f1', 0.0):.4f}")
        print(f"Fallback Accuracy         : {gen.get('fallback_accuracy', 0.0) * 100:.1f}%")
        print(f"Citation Precision        : {gen.get('mean_citation_precision', 0.0):.4f}")
        print(f"Grounding Status Counts   : {gen.get('grounding_status_breakdown', {})}")
        print("=" * 80)

    print("\nEvaluation successfully completed.")


if __name__ == "__main__":
    main()
