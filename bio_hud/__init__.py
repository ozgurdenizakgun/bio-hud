"""BIO-HUD: closed-loop biometric autopilot."""

__version__ = "1.0.0"

import os

# The signal windows are tiny; splitting them over all cores only burns CPU.
# Must be set before NumPy is imported.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
