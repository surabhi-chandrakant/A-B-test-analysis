"""
simulate_data.py
-----------------
Generates a synthetic A/B test dataset for a mobile game experiment.

Scenario:
A gaming company tests a new "Daily Reward Streak" feature.
Control group  (A) = old reward system
Treatment group (B) = new streak-based reward system

Hypothesis: The new system increases Day-7 retention and session count.

This script creates realistic, slightly noisy data on purpose —
real datasets are never clean, and an analyst should be able to handle that.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_USERS = 20000  # total players in the experiment


def simulate_ab_data(n_users=N_USERS):
    user_ids = np.arange(1, n_users + 1)

    # Randomly assign users to control (A) or treatment (B) - 50/50 split
    group = np.random.choice(["control", "treatment"], size=n_users, p=[0.5, 0.5])

    # Simulate player country (affects baseline behavior, adds realism/noise)
    country = np.random.choice(
        ["US", "UK", "IN", "BR", "DE"], size=n_users, p=[0.35, 0.15, 0.25, 0.15, 0.10]
    )

    # Simulate device type
    device = np.random.choice(["iOS", "Android"], size=n_users, p=[0.4, 0.6])

    # Baseline Day-7 retention probability (control group)
    base_retention_prob = 0.28

    # Treatment effect: new reward system increases retention by ~4 percentage points
    treatment_effect = 0.04

    retention_prob = np.where(
        group == "treatment",
        base_retention_prob + treatment_effect,
        base_retention_prob,
    )

    # Add small country-level noise so the effect isn't perfectly uniform (realism)
    country_noise = {
        "US": 0.00, "UK": -0.01, "IN": 0.02, "BR": -0.02, "DE": 0.01
    }
    noise_array = np.array([country_noise[c] for c in country])
    retention_prob = np.clip(retention_prob + noise_array, 0.01, 0.99)

    # Simulate binary Day-7 retention outcome
    retained_day7 = np.random.binomial(1, retention_prob)

    # Simulate session count in first 7 days (Poisson, treatment slightly higher)
    base_sessions_lambda = 5.0
    session_lambda = np.where(group == "treatment", base_sessions_lambda * 1.10, base_sessions_lambda)
    sessions_7d = np.random.poisson(session_lambda)

    # Simulate revenue per user (most users pay $0, some convert - realistic skew)
    pay_prob = np.where(group == "treatment", 0.06, 0.05)
    paid = np.random.binomial(1, pay_prob)
    revenue = np.where(
        paid == 1,
        np.round(np.random.lognormal(mean=1.8, sigma=0.6, size=n_users), 2),
        0.0
    )

    df = pd.DataFrame({
        "user_id": user_ids,
        "group": group,
        "country": country,
        "device": device,
        "sessions_7d": sessions_7d,
        "retained_day7": retained_day7,
        "revenue_7d": revenue,
    })

    # Inject a small amount of missing data on purpose (real data is messy)
    missing_idx = np.random.choice(df.index, size=int(0.01 * n_users), replace=False)
    df.loc[missing_idx, "device"] = np.nan

    return df


if __name__ == "__main__":
    df = simulate_ab_data()
    out_path = os.path.join(os.path.dirname(__file__), "..", "data", "ab_test_data.csv")
    df.to_csv(out_path, index=False)
    print(f"Simulated dataset saved to: {out_path}")
    print(df.groupby("group").agg(
        users=("user_id", "count"),
        retention_rate=("retained_day7", "mean"),
        avg_sessions=("sessions_7d", "mean"),
        avg_revenue=("revenue_7d", "mean"),
    ))
