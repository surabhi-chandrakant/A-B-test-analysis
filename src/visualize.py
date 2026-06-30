"""
visualize.py
-------------
Generates charts that make the results easy to communicate to
non-technical stakeholders (a requirement explicitly listed in the JD).

Outputs PNGs into the outputs/ folder.
"""

import pandas as pd
import matplotlib.pyplot as plt
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ab_test_data.csv")
OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    # 1. Retention rate by group, with error bars (95% CI)
    summary = df.groupby("group")["retained_day7"].agg(["mean", "count", "std"])
    summary["se"] = summary["std"] / summary["count"] ** 0.5
    summary["ci95"] = 1.96 * summary["se"]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar(summary.index, summary["mean"], yerr=summary["ci95"], capsize=8,
           color=["#7f8c8d", "#2980b9"])
    ax.set_ylabel("Day-7 Retention Rate")
    ax.set_title("Day-7 Retention: Control vs Treatment (95% CI)")
    for i, v in enumerate(summary["mean"]):
        ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "retention_comparison.png"), dpi=150)
    plt.close()

    # 2. Session count distribution by group
    fig, ax = plt.subplots(figsize=(7, 5))
    for grp, color in zip(["control", "treatment"], ["#7f8c8d", "#2980b9"]):
        subset = df[df["group"] == grp]["sessions_7d"]
        ax.hist(subset, bins=range(0, 20), alpha=0.6, label=grp, color=color, density=True)
    ax.set_xlabel("Sessions in first 7 days")
    ax.set_ylabel("Density")
    ax.set_title("Session Count Distribution by Group")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "session_distribution.png"), dpi=150)
    plt.close()

    # 3. Revenue by group (boxplot, log scale to handle skew - only paying users)
    paying = df[df["revenue_7d"] > 0]
    fig, ax = plt.subplots(figsize=(6, 5))
    paying.boxplot(column="revenue_7d", by="group", ax=ax)
    ax.set_yscale("log")
    ax.set_ylabel("Revenue (USD, log scale, paying users only)")
    ax.set_title("Revenue Distribution by Group (Paying Users)")
    plt.suptitle("")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "revenue_distribution.png"), dpi=150)
    plt.close()

    print(f"Charts saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
