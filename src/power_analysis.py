"""
power_analysis.py
------------------
Two things every entry-level candidate skips and every interviewer asks about:

1. "How many users did you NEED for this test before running it?"
2. "What's the statistical power of your result?"

This script answers both, using the retention metric as the example.
"""

from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize
import math


def required_sample_size(baseline_rate, mde_absolute, alpha=0.05, power=0.80):
    """
    Calculates the minimum sample size PER GROUP needed to detect a given
    minimum detectable effect (MDE), before running the experiment.

    baseline_rate: expected control group conversion/retention rate
    mde_absolute: smallest absolute lift worth detecting (e.g. 0.02 = 2 points)
    """
    treatment_rate = baseline_rate + mde_absolute
    effect_size = proportion_effectsize(treatment_rate, baseline_rate)

    analysis = NormalIndPower()
    n_per_group = analysis.solve_power(
        effect_size=effect_size, alpha=alpha, power=power, ratio=1.0
    )
    return math.ceil(n_per_group)


def achieved_power(baseline_rate, treatment_rate, n_per_group, alpha=0.05):
    """
    Given the sample size we ACTUALLY had, what power did the test have
    to detect the observed effect? Useful for interpreting a
    non-significant result: was it truly "no effect" or "underpowered"?
    """
    effect_size = proportion_effectsize(treatment_rate, baseline_rate)
    analysis = NormalIndPower()
    power = analysis.solve_power(
        effect_size=effect_size, nobs1=n_per_group, alpha=alpha, ratio=1.0
    )
    return power


if __name__ == "__main__":
    print("=== Pre-Experiment Sample Size Planning ===")
    baseline = 0.28          # known baseline Day-7 retention
    mde = 0.02                # smallest lift worth caring about: 2 percentage points
    n_needed = required_sample_size(baseline, mde)
    print(f"Baseline retention: {baseline:.0%}")
    print(f"Minimum detectable effect: {mde:.0%} (absolute)")
    print(f"Required sample size PER GROUP: {n_needed:,}")
    print(f"Required TOTAL sample size: {n_needed * 2:,}\n")

    print("=== Post-Experiment Power Check ===")
    observed_treatment_rate = 0.32  # example: what we actually observed
    n_actual = 10000  # users per group we actually had
    power = achieved_power(baseline, observed_treatment_rate, n_actual)
    print(f"With {n_actual:,} users per group, observed effect "
          f"({baseline:.0%} -> {observed_treatment_rate:.0%}):")
    print(f"Statistical power achieved: {power:.2%}")
    if power < 0.80:
        print("Power is below the conventional 80% threshold. "
              "A 'non-significant' result here would be inconclusive, "
              "not proof of no effect.")
    else:
        print("Power is adequate. We can trust a non-significant result "
              "as genuine evidence of no meaningful effect.")
