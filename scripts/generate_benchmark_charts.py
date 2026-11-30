"""Visualization generator script for Milestone 5 Benchmark Evaluation.

Persevex AI/ML Internship - Automated Content Tagging for Blogs
Generates 5 publication-grade charts saved in reports/figures/:
1. model_f1_comparison.png (Micro-F1, Macro-F1, Weighted-F1)
2. precision_recall_at_3_comparison.png (Precision@3, Recall@3)
3. per_category_f1_comparison.png (All 20 Scopus Categories)
4. inference_latency_comparison.png (Latency breakdown: Median, P95, Short vs Long)
5. review_recommendation_rate.png (Review coverage & operational flags)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_JSON = PROJECT_ROOT / "artifacts" / "benchmark_results.json"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Set clean scientific plotting style
plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.sans-serif"] = ["Segoe UI", "DejaVu Sans", "Helvetica", "Arial"]
plt.rcParams["font.size"] = 10
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["axes.labelsize"] = 10
plt.rcParams["xtick.labelsize"] = 9
plt.rcParams["ytick.labelsize"] = 9
plt.rcParams["legend.fontsize"] = 9
plt.rcParams["figure.titlesize"] = 14

COLORS = {
    "m1": "#64748b",  # Slate gray for Baseline
    "m2": "#0284c7",  # Bright Corporate Blue for TF-IDF + OvR
    "m3": "#7c3aed",  # Deep Violet for Sentence Transformers
    "dark": "#0f172a",
    "accent": "#f59e0b",
}


def load_results() -> dict:
    with open(RESULTS_JSON, "r", encoding="utf-8") as f:
        return json.load(f)


def plot_f1_comparison(data: dict) -> None:
    """Figure 1: Global F1-Score Comparison."""
    fig, ax = plt.subplots(figsize=(8, 5), dpi=300)

    models = [
        "Model 1: Keyword",
        "Model 2: TF-IDF + OvR",
        "Model 3: Transformers",
    ]
    m_keys = [
        "Model 1: Keyword Baseline",
        "Model 2: TF-IDF + OvR Logistic Regression",
        "Model 3: Sentence Transformers with Chunking",
    ]

    micro_f1 = [data["models"][k]["global_metrics"]["micro_f1"] for k in m_keys]
    macro_f1 = [data["models"][k]["global_metrics"]["macro_f1"] for k in m_keys]
    weighted_f1 = [data["models"][k]["global_metrics"]["weighted_f1"] for k in m_keys]

    x = np.arange(len(models))
    width = 0.25

    rects1 = ax.bar(x - width, micro_f1, width, label="Micro-F1", color="#0284c7")
    rects2 = ax.bar(x, macro_f1, width, label="Macro-F1", color="#7c3aed")
    rects3 = ax.bar(x + width, weighted_f1, width, label="Weighted-F1", color="#0d9488")

    ax.set_ylabel("F1 Score")
    ax.set_title("Multi-Label F1-Score Comparison on Untouched Test Set (N=300)", pad=15, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="semibold")
    ax.set_ylim(0, 0.8)
    ax.legend(frameon=True, loc="upper left")

    # Value labels
    for rects in [rects1, rects2, rects3]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    fig_path = FIGURES_DIR / "model_f1_comparison.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved: {fig_path.name}")


def plot_pr_at_3_comparison(data: dict) -> None:
    """Figure 2: Precision@3 and Recall@3 Comparison."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)

    models = ["Model 1\nKeyword Baseline", "Model 2\nTF-IDF + OvR", "Model 3\nSentence Transformers"]
    m_keys = [
        "Model 1: Keyword Baseline",
        "Model 2: TF-IDF + OvR Logistic Regression",
        "Model 3: Sentence Transformers with Chunking",
    ]

    p3 = [data["models"][k]["global_metrics"]["precision_at_3"] for k in m_keys]
    r3 = [data["models"][k]["global_metrics"]["recall_at_3"] for k in m_keys]

    x = np.arange(len(models))
    width = 0.32

    rects1 = ax.bar(x - width / 2, p3, width, label="Precision@3 (Top-3 Relevance)", color="#3b82f6")
    rects2 = ax.bar(x + width / 2, r3, width, label="Recall@3 (Ground Truth Coverage)", color="#10b981")

    ax.set_ylabel("Score")
    ax.set_title("Precision@3 vs. Recall@3 Comparison Across Models", pad=15, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(models, fontweight="semibold")
    ax.set_ylim(0, 1.0)
    ax.legend(frameon=True, loc="upper left")

    for rects in [rects1, rects2]:
        for rect in rects:
            height = rect.get_height()
            ax.annotate(
                f"{height:.3f}",
                xy=(rect.get_x() + rect.get_width() / 2, height),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )

    plt.tight_layout()
    fig_path = FIGURES_DIR / "precision_recall_at_3_comparison.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved: {fig_path.name}")


def plot_per_category_comparison(data: dict) -> None:
    """Figure 3: Per-Category F1-Score Breakdown across all 20 Scopus Categories."""
    fig, ax = plt.subplots(figsize=(14, 6.5), dpi=300)

    cats = data["categories"]
    m1_dict = {r["category"]: r["f1"] for r in data["models"]["Model 1: Keyword Baseline"]["per_category"]}
    m2_dict = {r["category"]: r["f1"] for r in data["models"]["Model 2: TF-IDF + OvR Logistic Regression"]["per_category"]}
    m3_dict = {r["category"]: r["f1"] for r in data["models"]["Model 3: Sentence Transformers with Chunking"]["per_category"]}

    f1_m1 = [m1_dict[c] for c in cats]
    f1_m2 = [m2_dict[c] for c in cats]
    f1_m3 = [m3_dict[c] for c in cats]

    x = np.arange(len(cats))
    width = 0.27

    ax.bar(x - width, f1_m1, width, label="Model 1: Keyword", color="#94a3b8")
    ax.bar(x, f1_m2, width, label="Model 2: TF-IDF + OvR", color="#0284c7")
    ax.bar(x + width, f1_m3, width, label="Model 3: Transformers", color="#7c3aed")

    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Category F1-Score Breakdown Across All 20 Scopus Subject Areas (Test Split N=300)", pad=15, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, rotation=0, fontweight="semibold")
    ax.set_ylim(0, 0.95)
    ax.legend(frameon=True, loc="upper right")

    # Add divider line separating top-10 frequent from bottom-10 rare categories
    ax.axvline(x=9.5, color="#cbd5e1", linestyle="--", linewidth=1.5)
    ax.text(4.5, 0.88, "Frequent Categories (Support: 25-60)", ha="center", fontsize=9, fontstyle="italic", color="#475569")
    ax.text(14.5, 0.88, "Rare Categories (Support: 8-20)", ha="center", fontsize=9, fontstyle="italic", color="#475569")

    plt.tight_layout()
    fig_path = FIGURES_DIR / "per_category_f1_comparison.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved: {fig_path.name}")


def plot_latency_comparison(data: dict) -> None:
    """Figure 4: Operational Latency Breakdown (Median, P95, Short vs Long)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.8), dpi=300)

    models = ["Model 1\nKeyword", "Model 2\nTF-IDF", "Model 3\nTransformer"]
    m_keys = [
        "Model 1: Keyword Baseline",
        "Model 2: TF-IDF + OvR Logistic Regression",
        "Model 3: Sentence Transformers with Chunking",
    ]

    medians = [data["models"][k]["latency_stats"]["median_ms"] for k in m_keys]
    p95s = [data["models"][k]["latency_stats"]["p95_ms"] for k in m_keys]

    short_lats = [data["models"][k]["latency_stats"]["short_article_mean_ms"] for k in m_keys]
    long_lats = [data["models"][k]["latency_stats"]["long_article_mean_ms"] for k in m_keys]

    x = np.arange(len(models))
    w = 0.35

    # Subplot 1: Median vs P95 Latency (Log Scale)
    rects1 = ax1.bar(x - w / 2, medians, w, label="Median Latency (ms)", color="#0284c7")
    rects2 = ax1.bar(x + w / 2, p95s, w, label="P95 Latency (ms)", color="#f59e0b")
    ax1.set_yscale("log")
    ax1.set_ylabel("Latency (ms, Logarithmic Scale)")
    ax1.set_title("Median vs. P95 Inference Latency", pad=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, fontweight="semibold")
    ax1.legend(frameon=True, loc="upper left")

    for rects in [rects1, rects2]:
        for rect in rects:
            h = rect.get_height()
            ax1.annotate(f"{h:.1f}ms", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    # Subplot 2: Short vs Long Article Latency
    rects3 = ax2.bar(x - w / 2, short_lats, w, label="Short Articles (<3k words)", color="#10b981")
    rects4 = ax2.bar(x + w / 2, long_lats, w, label="Long Articles (>=3k words)", color="#6366f1")
    ax2.set_yscale("log")
    ax2.set_ylabel("Mean Latency (ms, Logarithmic Scale)")
    ax2.set_title("Short vs. Long Article Latency Breakdown", pad=12, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, fontweight="semibold")
    ax2.legend(frameon=True, loc="upper left")

    for rects in [rects3, rects4]:
        for rect in rects:
            h = rect.get_height()
            ax2.annotate(f"{h:.1f}ms", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5)

    plt.tight_layout()
    fig_path = FIGURES_DIR / "inference_latency_comparison.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved: {fig_path.name}")


def plot_review_rate_comparison(data: dict) -> None:
    """Figure 5: Review Recommendation Rate and Operational Flag Coverage."""
    fig, ax = plt.subplots(figsize=(7, 4.5), dpi=300)

    models = ["Model 1: Keyword", "Model 2: TF-IDF + OvR", "Model 3: Transformers"]
    m_keys = [
        "Model 1: Keyword Baseline",
        "Model 2: TF-IDF + OvR Logistic Regression",
        "Model 3: Sentence Transformers with Chunking",
    ]

    rev_pct = [data["models"][k]["review_stats"]["review_recommended_pct"] for k in m_keys]
    rev_counts = [data["models"][k]["review_stats"]["review_recommended_count"] for k in m_keys]

    colors = ["#94a3b8", "#f59e0b", "#94a3b8"]
    bars = ax.bar(models, rev_pct, color=colors, width=0.45, edgecolor="#475569", linewidth=1.2)

    ax.set_ylabel("Review Flagged Rate (%)")
    ax.set_title("Human-in-the-Loop Review Recommendation Rate (N=300)", pad=15, fontweight="bold")
    ax.set_ylim(0, 15)

    for bar, pct, count in zip(bars, rev_pct, rev_counts):
        height = bar.get_height()
        ax.annotate(
            f"{pct:.1f}%\n({count} / 300 articles)",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    plt.tight_layout()
    fig_path = FIGURES_DIR / "review_recommendation_rate.png"
    plt.savefig(fig_path, dpi=300)
    plt.close()
    print(f"Saved: {fig_path.name}")


def main() -> None:
    print(f"Loading benchmark results from: {RESULTS_JSON}")
    data = load_results()

    print(f"Generating benchmark charts into: {FIGURES_DIR}")
    plot_f1_comparison(data)
    plot_pr_at_3_comparison(data)
    plot_per_category_comparison(data)
    plot_latency_comparison(data)
    plot_review_rate_comparison(data)

    print("All 5 benchmark charts generated successfully!")


if __name__ == "__main__":
    main()
