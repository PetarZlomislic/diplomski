"""The robustness-eval dashboard: compute quotas, job submission, live state and results.

Deliberately outside src/: src/ is what bootstrap.py installs on a Kaggle kernel or an HF Job
and must stay free of platform specifics, which tests/test_env.py enforces. Like scripts/, the
dashboard orchestrates those platforms from the outside, so it lives beside them instead.
"""
