"""
CSE 445: Machine Learning - Assignment #3 (Problem #2)
benchmark_runner.py: Multi-Trace Autonomous Agent Runner, Self-Healing Test & Latency Profiler
Author: ASM Tayeeb (ID: 2231942042)

Usage:
  1. Offline verification of all 6 ML tools (no Ollama required):
       python benchmark_runner.py --offline-check
  2. Live WSL2 Ollama benchmark (generates logs/execution_logs.txt & logs/latency_benchmark.md):
       python benchmark_runner.py --model llama3.2:3b
"""

import os
import sys
import json
import argparse
import statistics
from datetime import datetime

from ml_tools import AVAILABLE_TOOLS
from react_agent import run_agent_loop

TRACES = [
    {
        "id": "trace_1_clinical_baseline",
        "title": "Trace 1: Multi-Tool Clinical Screening Comparison (Breast Cancer)",
        "max_iterations": 8,
        "prompt": (
            "Analyze the breast_cancer dataset using load_dataset_summary, then train both a "
            "random_forest via train_sklearn_model and a baseline PyTorch MLP via train_pytorch_mlp. "
            "Compare their test accuracies and cross-validation stability, and recommend the best model "
            "for clinical screening."
        ),
    },
    {
        "id": "trace_2_advanced_tools_wine",
        "title": "Trace 2: Advanced Tools (PCA + GridSearchCV SVC + Regularized PyTorch MLP on Wine)",
        "max_iterations": 10,
        "prompt": (
            "On the wine dataset: (1) apply PCA with 5 components using feature_selection_and_pca, "
            "(2) run GridSearchCV hyperparameter tuning for svc using tune_hyperparameters, and "
            "(3) train a regularized deep PyTorch MLP (hidden_dims=[64, 32], dropout_rate=0.2, "
            "use_batchnorm=true, scheduler_type='step') via train_regularized_pytorch_mlp. "
            "Summarize all metrics and explain the bias-variance and dimensionality reduction trade-offs."
        ),
    },
    {
        "id": "trace_3_self_healing_and_benchmark",
        "title": "Trace 3: Self-Healing Error Recovery & 3-Algorithm x 2-Dataset CV Benchmark",
        "max_iterations": 14,
        "prompt": (
            "First, deliberately test feature_selection_and_pca on the iris dataset with method='pca' "
            "and n_components=20; when it fails with a shape mismatch error, diagnose the error and "
            "self-heal by retrying with a valid n_components=2. "
            "Second, run a cross-validation benchmark evaluating 3 algorithms — logistic_regression "
            "(train_sklearn_model), random_forest (train_sklearn_model), and tuned svc "
            "(tune_hyperparameters with model_type='svc', search_type='grid', cv=5) — across 2 datasets: "
            "wine and breast_cancer. Present the final experimental comparison in a clean Markdown table "
            "showing Dataset, Algorithm, Test Accuracy, 5-Fold CV Mean Accuracy, and CV Std Dev, "
            "followed by statistical analysis."
        ),
    },
]


def run_offline_check():
    """Executes all 6 ML tools directly without Ollama to verify the Python environment."""
    print("Running offline ML tool verification...")
    checks = [
        ("load_dataset_summary(breast_cancer)", AVAILABLE_TOOLS["load_dataset_summary"]("breast_cancer")),
        ("train_sklearn_model(wine, logistic_regression)", AVAILABLE_TOOLS["train_sklearn_model"]("wine", "logistic_regression")),
        ("train_sklearn_model(wine, random_forest)", AVAILABLE_TOOLS["train_sklearn_model"]("wine", "random_forest")),
        ("tune_hyperparameters(wine, svc)", AVAILABLE_TOOLS["tune_hyperparameters"]("wine", "svc", "grid", 5)),
        ("train_sklearn_model(breast_cancer, logistic_regression)", AVAILABLE_TOOLS["train_sklearn_model"]("breast_cancer", "logistic_regression")),
        ("train_sklearn_model(breast_cancer, random_forest)", AVAILABLE_TOOLS["train_sklearn_model"]("breast_cancer", "random_forest")),
        ("tune_hyperparameters(breast_cancer, svc)", AVAILABLE_TOOLS["tune_hyperparameters"]("breast_cancer", "svc", "grid", 5)),
        ("feature_selection_and_pca(wine, pca, 5)", AVAILABLE_TOOLS["feature_selection_and_pca"]("wine", "pca", 5)),
        ("feature_selection_and_pca(iris, pca, 20) [Expected Error]", AVAILABLE_TOOLS["feature_selection_and_pca"]("iris", "pca", 20)),
        ("train_regularized_pytorch_mlp(breast_cancer)", AVAILABLE_TOOLS["train_regularized_pytorch_mlp"]("breast_cancer")),
    ]
    for label, res in checks:
        print(f"\n[{label}]\n  -> {res}")
    print("\nAll offline ML tool checks completed cleanly.")


def run_live_benchmarks(model_name: str):
    """Runs all 3 multi-step traces via local Ollama and saves logs + latency summary."""
    os.makedirs("logs", exist_ok=True)
    combined_logs = []
    latency_rows = []
    all_tok_s = []
    all_wall = []

    for trace in TRACES:
        print(f"\n{'#' * 78}\nRUNNING: {trace['title']}\n{'#' * 78}")
        per_trace_log = os.path.join("logs", f"{trace['id']}.log")
        res = run_agent_loop(
            user_query=trace["prompt"],
            max_iterations=trace["max_iterations"],
            model_name=model_name,
            log_path=per_trace_log,
        )
        combined_logs.append(f"### {trace['title']}\n" + res["trace_text"])

        metrics = res["step_metrics"]
        total_wall = sum(m["wall_time_s"] for m in metrics)
        avg_tok_s = statistics.mean([m["tokens_per_sec"] for m in metrics if m["tokens_per_sec"] > 0] or [0.0])
        total_eval_tokens = sum(m["eval_tokens"] for m in metrics)
        all_tok_s.extend([m["tokens_per_sec"] for m in metrics if m["tokens_per_sec"] > 0])
        all_wall.append(total_wall)

        latency_rows.append({
            "trace": trace["title"],
            "steps": res["steps_used"],
            "recoveries": res["recovery_events"],
            "completed": res["completed"],
            "total_wall_s": round(total_wall, 2),
            "total_eval_tokens": total_eval_tokens,
            "avg_tokens_per_sec": round(avg_tok_s, 2),
        })

    # Write combined execution logs
    exec_log_file = os.path.join("logs", "execution_logs.txt")
    with open(exec_log_file, "w", encoding="utf-8") as f:
        f.write(f"CSE 445 Assignment #3 - Autonomous LLM Agent Execution Logs\n")
        f.write(f"Generated: {datetime.now().isoformat(timespec='seconds')} | Model: {model_name}\n\n")
        f.write("\n\n".join(combined_logs))

    # Write Markdown latency benchmark summary
    lat_md_file = os.path.join("logs", "latency_benchmark.md")
    overall_tok_s = round(statistics.mean(all_tok_s), 2) if all_tok_s else 0.0
    md_lines = [
        f"# WSL2 Local LLM Latency Benchmark ({model_name})",
        f"Generated: {datetime.now().isoformat(timespec='seconds')}",
        "",
        "| Trace | Steps | Self-Healing Recoveries | Completed | Total Wall Time (s) | Generated Tokens | Avg Throughput (tok/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in latency_rows:
        md_lines.append(
            f"| {row['trace']} | {row['steps']} | {row['recoveries']} | "
            f"{'Yes' if row['completed'] else 'No'} | {row['total_wall_s']} | "
            f"{row['total_eval_tokens']} | {row['avg_tokens_per_sec']} |"
        )
    md_lines.append("")
    md_lines.append(f"**Overall Mean Generation Throughput:** {overall_tok_s} tokens/sec")
    with open(lat_md_file, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines) + "\n")

    print(f"\nSaved combined logs to: {exec_log_file}")
    print(f"Saved latency report to: {lat_md_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CSE 445 Assignment #3 Benchmark Runner")
    parser.add_argument("--offline-check", action="store_true", help="Verify all 6 ML tools without Ollama")
    parser.add_argument("--model", type=str, default="llama3.2:3b", help="Local Ollama model name")
    args = parser.parse_args()

    if args.offline_check:
        run_offline_check()
    else:
        run_live_benchmarks(model_name=args.model)
