# A/B Test Analysis: Daily Reward Streak Feature (Mobile Game)

A complete, end-to-end A/B testing analysis project — built to demonstrate the
experimentation, statistics, and stakeholder communication skills required for
a Data Science / Analytics role.

No external API or paid service is used. The dataset is simulated locally so
the project runs anywhere with zero setup cost or API keys.

---

## Business Scenario

A mobile game company wants to test a new **Daily Reward Streak** feature
against the existing reward system.

- **Control (A):** existing daily reward system
- **Treatment (B):** new streak-based reward system
- **Primary metric:** Day-7 retention rate
- **Secondary metrics:** session count (7-day), revenue per user (7-day)

**Question:** Does the new feature improve retention enough to justify a
full rollout?

---

## What This Project Covers

| Step | What it demonstrates |
|---|---|
| Data simulation with realistic noise (missing values, country effects, skewed revenue) | Handling messy, real-world-like data |
| Sample Ratio Mismatch (SRM) check | Validating the experiment before trusting any result — most beginners skip this |
| Two-proportion Z-test (retention) | Correct test for the primary binary metric |
| Welch's T-test (sessions) | Correct test when variance between groups can't be assumed equal |
| Mann-Whitney U test (revenue) | Correct test for skewed, non-normal data (most A/B test revenue data is heavily skewed) |
| 95% confidence intervals | Reporting effect size with uncertainty, not just a p-value |
| Pre-experiment sample size calculation | Answering "how many users did we need before running this?" |
| Post-experiment power analysis | Answering "was our non-significant result truly no effect, or an underpowered test?" |
| Visualizations | Communicating results to non-technical stakeholders |
| Plain-English business recommendation | Translating statistics into a ship/no-ship decision |

---

## Project Structure

```
ab_test_project/
├── data/                   # generated dataset (created when you run the pipeline)
├── notebooks/
│   └── ab_test_walkthrough.ipynb   # narrative notebook version of the full analysis
├── outputs/                # generated charts (created when you run the pipeline)
├── src/
│   ├── simulate_data.py    # generates the synthetic experiment dataset
│   ├── ab_test_analysis.py # statistical significance tests
│   ├── power_analysis.py   # sample size & power calculations
│   ├── visualize.py        # generates charts
│   └── main.py              # runs the full pipeline end-to-end
├── requirements.txt
└── README.md
```

---

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the full pipeline
```bash
python src/main.py
```

This will:
1. Generate `data/ab_test_data.csv` (20,000 simulated users)
2. Print statistical test results to the console
3. Print sample size / power analysis results
4. Save charts to `outputs/`

### 3. (Optional) Explore the notebook
```bash
jupyter notebook notebooks/ab_test_walkthrough.ipynb
```

---

## Key Results (from the simulated run)

- **Control retention:** 28.2% | **Treatment retention:** 32.3%
- **Absolute lift:** +4.1 percentage points (95% CI: [2.8%, 5.4%])
- **P-value:** < 0.00001 → statistically significant
- **Sessions and revenue:** both directionally positive and statistically significant, though revenue's distribution required a non-parametric test due to skew

**Recommendation:** Ship the feature to 100% of users. Continue monitoring
revenue post-launch, since the lognormal nature of revenue data means
longer-term tracking is more reliable than a single 7-day window.

---

## Design Decisions Worth Noting (and why an interviewer should care)

- **Why Welch's t-test instead of a standard t-test?** Standard t-tests
  assume equal variance between groups. That assumption often doesn't hold
  in real product data, so Welch's is the safer default.
- **Why Mann-Whitney instead of a t-test for revenue?** Revenue data is
  zero-inflated and right-skewed (most users pay $0, a few pay a lot).
  Comparing means with a t-test would be misled by outliers; Mann-Whitney
  compares distributions without assuming normality.
- **Why check Sample Ratio Mismatch first?** If the 50/50 split is actually
  51/49 or worse, something is broken in the randomization — bot traffic,
  a redirect bug, or biased assignment. Trusting p-values from a broken
  randomization is a common and costly mistake.
- **Why calculate power *before* running the experiment?** Running an
  underpowered test and concluding "no effect" from a non-significant
  result is one of the most common errors in applied A/B testing — the
  test may have simply lacked the sample size to detect a real, smaller
  effect.

---

## Tech Stack

- Python (pandas, numpy, scipy, statsmodels, matplotlib)
- No external API or cloud service required — fully self-contained

---

## Possible Extensions

- Add Bayesian A/B testing comparison (using `pymc` or `bambi`) alongside the frequentist approach
- Add sequential testing / early-stopping correction (relevant if results are checked daily instead of once at the end)
- Extend to a multi-variant (A/B/n) test using ANOVA + post-hoc correction
