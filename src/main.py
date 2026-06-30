"""
main.py
-------
Runs the full A/B test analysis pipeline end-to-end:
1. Simulate data
2. Run statistical tests
3. Run power analysis
4. Generate charts

Usage:
    python src/main.py
"""

import subprocess
import sys
import os

SCRIPT_DIR = os.path.dirname(__file__)


def run_step(script_name, label):
    print(f"\n{'='*60}\nSTEP: {label}\n{'='*60}")
    result = subprocess.run([sys.executable, os.path.join(SCRIPT_DIR, script_name)])
    if result.returncode != 0:
        print(f"Step '{label}' failed. Stopping pipeline.")
        sys.exit(1)


if __name__ == "__main__":
    run_step("simulate_data.py", "Simulating A/B test dataset")
    run_step("ab_test_analysis.py", "Running statistical significance tests")
    run_step("power_analysis.py", "Running sample size & power analysis")
    run_step("visualize.py", "Generating charts")
    print("\nPipeline complete. Check the outputs/ folder for charts "
          "and the console output above for statistical results.")
