"""Access to the scripts/ modules, which are loose scripts rather than a package.

`submit.py` and `plan.py` are the single source of truth for submitting jobs, reading quotas
and predicting cost. The dashboard reuses them instead of reimplementing any of it; this
module only makes them importable and loads the same .env the CLI loads.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = ROOT / "scripts"

if str(SCRIPTS) not in sys.path:  # submit.py does a bare `import plan`, so scripts/ must be on it
    sys.path.insert(0, str(SCRIPTS))

import plan  # noqa: E402
import submit  # noqa: E402

submit.load_env(ROOT / ".env")  # same settings the CLI sees: HF_TOKEN, HF_BUCKET, KAGGLE_KERNEL

__all__ = ["ROOT", "SCRIPTS", "plan", "submit"]
