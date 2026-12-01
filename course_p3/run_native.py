"""run_perf.py with RAPID-LLM's extended GEMM backend switched off (used by cost_model_check.py).

RAPID-LLM prices a matrix multiply with its native tile model when min(M, N) < 128 and with the
extended backend (extended_timing.py) otherwise. Returning None sends every GEMM to the native model.
"""

import os
import runpy
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import extended_timing  # noqa: E402

extended_timing.ExtendedRooflineGemmBackend.gemm_latency_s = lambda *args, **kwargs: None
runpy.run_path(os.path.join(REPO, "run_perf.py"), run_name="__main__")
