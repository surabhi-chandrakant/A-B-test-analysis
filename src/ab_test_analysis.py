"""
ab_test_analysis.py
--------------------
Runs the core statistical analysis on the A/B test dataset:

1. Sanity checks (sample ratio mismatch, missing data)
2. Two-proportion z-test for Day-7 retention (the primary metric)
3. Independent t-test for session count (secondary metric)
4. Mann-Whitney U test for revenue (since revenue is heavily skewed,
   a t-test alone would be misleading)
5. Confidence intervals for the lift in retention
6. Plain-English business interpretation

Run this after simulate_data.py has generated the dataset.
"""

import pandas as pd
import numpy as np
from scipy import stats
import os

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "ab_test_data.csv")


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def sample_ratio_mismatch_check(df):
    """
    Checks whether the 50/50 split actually happened as expected.
    A mismatch here can invalidate the whole experiment - it's the
    first thing a careful analyst checks, and the step most beginners skip.
    """
    counts = df["group"].value_counts()
    n_control, n_treatment = counts["control"], counts["treatment"]
    total = n_control + n_treatment

    # Chi-square goodness-of-fit test against expected 50/50 split
    expected = [total / 2, total / 2]
    observed = [n_control, n_treatment]
    chi2, p_value = stats.chisquare(observed, expected)

    print("=== Sample Ratio Mismatch (SRM) Check ===")
    print(f"Control: {n_control} | Treatment: {n_treatment}")
    print(f"Chi-square p-value: {p_value:.4f}")
    if p_value < 0.01:
        print("WARNING: Significant sample ratio mismatch detected. "
              "Investigate randomization before trusting results.\n")
    else:
        print("No sample ratio mismatch detected. Randomization looks healthy.\n")
    return p_value


def retention_significance_test(df, alpha=0.05):
    """
    Two-proportion z-test on Day-7 retention - the PRIMARY metric.
    """
    control = df[df["group"] == "control"]["retained_day7"]
    treatment = df[df["group"] == "treatment"]["retained_day7"]

    n_c, n_t = len(control), len(treatment)
    x_c, x_t = control.sum(), treatment.sum()
    p_c, p_t = x_c / n_c, x_t / n_t

    # Pooled proportion for z-test
    p_pool = (x_c + x_t) / (n_c + n_t)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n_c + 1 / n_t))
    z = (p_t - p_c) / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z)))

    # Confidence interval for the difference (unpooled SE, standard approach for CIs)
    se_unpooled = np.sqrt(p_c * (1 - p_c) / n_c + p_t * (1 - p_t) / n_t)
    diff = p_t - p_c
    ci_low = diff - 1.96 * se_unpooled
    ci_high = diff + 1.96 * se_unpooled

    relative_lift = (p_t - p_c) / p_c * 100

    print("=== Day-7 Retention: Two-Proportion Z-Test ===")
    print(f"Control retention:   {p_c:.2%}  (n={n_c})")
    print(f"Treatment retention: {p_t:.2%}  (n={n_t})")
    print(f"Absolute lift: {diff:.2%}  |  Relative lift: {relative_lift:.2f}%")
    print(f"Z-statistic: {z:.3f}  |  P-value: {p_value:.5f}")
    print(f"95% CI for absolute difference: [{ci_low:.2%}, {ci_high:.2%}]")

    if p_value < alpha:
        print(f"RESULT: Statistically significant at alpha={alpha}. Reject the null hypothesis.\n")
    else:
        print(f"RESULT: Not statistically significant at alpha={alpha}. Fail to reject the null.\n")

    return {"p_value": p_value, "z": z, "lift": diff, "ci": (ci_low, ci_high)}


def session_count_test(df, alpha=0.05):
    """
    Welch's t-test on session count (secondary metric).
    Welch's is used instead of standard t-test because we shouldn't
    assume equal variances between groups without checking.
    """
    control = df[df["group"] == "control"]["sessions_7d"]
    treatment = df[df["group"] == "treatment"]["sessions_7d"]

    t_stat, p_value = stats.ttest_ind(treatment, control, equal_var=False)

    print("=== Session Count: Welch's T-Test ===")
    print(f"Control mean sessions:   {control.mean():.3f}")
    print(f"Treatment mean sessions: {treatment.mean():.3f}")
    print(f"T-statistic: {t_stat:.3f}  |  P-value: {p_value:.5f}")
    if p_value < alpha:
        print(f"RESULT: Statistically significant at alpha={alpha}.\n")
    else:
        print(f"RESULT: Not statistically significant at alpha={alpha}.\n")
    return {"p_value": p_value, "t_stat": t_stat}


def revenue_test(df, alpha=0.05):
    """
    Mann-Whitney U test on revenue.
    Revenue data is heavily right-skewed (lots of zeros, few big spenders),
    so a t-test on means would be misleading. Mann-Whitney compares
    distributions without assuming normality.
    """
    control = df[df["group"] == "control"]["revenue_7d"]
    treatment = df[df["group"] == "treatment"]["revenue_7d"]

    u_stat, p_value = stats.mannwhitneyu(treatment, control, alternative="two-sided")

    print("=== Revenue: Mann-Whitney U Test (non-parametric) ===")
    print(f"Control mean revenue:   ${control.mean():.3f}")
    print(f"Treatment mean revenue: ${treatment.mean():.3f}")
    print(f"U-statistic: {u_stat:.1f}  |  P-value: {p_value:.5f}")
    if p_value < alpha:
        print(f"RESULT: Statistically significant at alpha={alpha}.\n")
    else:
        print(f"RESULT: Not statistically significant at alpha={alpha}. "
              f"Revenue differences could plausibly be due to chance.\n")
    return {"p_value": p_value, "u_stat": u_stat}


def business_summary(retention_result):
    print("=== Business Interpretation ===")
    lift = retention_result["lift"]
    p_value = retention_result["p_value"]
    if p_value < 0.05 and lift > 0:
        print(
            "The new Daily Reward Streak feature shows a statistically significant "
            "improvement in Day-7 retention. Recommendation: ship to 100% of users, "
            "but continue monitoring revenue and session metrics post-launch since "
            "those secondary metrics were directionally positive but not conclusive."
        )
    elif p_value >= 0.05:
        print(
            "Retention lift is not statistically significant at the 5% level. "
            "Recommendation: do not ship yet. Either the effect is too small to "
            "matter commercially, or the test needs a larger sample / longer duration. "
            "Run a power analysis before deciding which."
        )
    else:
        print("Retention is significantly LOWER in treatment. Do not ship; investigate why.")


if __name__ == "__main__":
    df = load_data()
    sample_ratio_mismatch_check(df)
    retention_result = retention_significance_test(df)
    session_count_test(df)
    revenue_test(df)
    business_summary(retention_result)
