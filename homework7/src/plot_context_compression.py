#!/usr/bin/env python3
"""Plot measured context compression and gold-fact token retention."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]


def main():
    summary = json.loads((ROOT / "results/summary.json").read_text())
    hybrid = summary["Hybrid_BM25_TFIDF"]
    x = [hybrid["packed_context_mean_tokens"][str(cap)] for cap in (128, 256, 512)]
    y = [hybrid["mean_evidence_fact_token_recall"][str(cap)] for cap in (128, 256, 512)]
    x.append(hybrid["by_k"]["5"]["mean_context_tokens"])
    y.append(hybrid["mean_full_context_evidence_fact_token_recall"])
    labels = [
        "128-token budget",
        "256-token budget",
        "512-token budget",
        "Full top-5 documents",
    ]
    fig, ax = plt.subplots(figsize=(8, 5.2))
    ax.plot(x, y, color="#526d9a", linewidth=1.8, alpha=0.7, zorder=1)
    for xi, yi, label, color, marker in zip(
        x,
        y,
        labels,
        ("#c85b3c", "#e39a42", "#2e8b72", "#334e7d"),
        ("o", "s", "^", "D"),
        strict=True,
    ):
        ax.scatter(
            xi,
            yi,
            s=90,
            color=color,
            marker=marker,
            edgecolor="white",
            linewidth=1.0,
            zorder=2,
            label=label,
        )
        ax.annotate(
            f"{yi:.3f}", (xi, yi), xytext=(5, 8), textcoords="offset points", fontsize=9
        )
    ax.set_xscale("log")
    ax.set_xlabel("Mean context size (cl100k tokens/query, log scale)")
    ax.set_ylabel("Mean gold evidence-fact token recall")
    ax.set_title("Query-aware sentence packing: context cost vs evidence retention")
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.22, which="both")
    ax.legend(loc="lower right", fontsize=8, frameon=True)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/context_compression.png", dpi=180)
    print(f"wrote context_compression.png from {ROOT / 'results/summary.json'}")


if __name__ == "__main__":
    main()
