"""Does RAPID-LLM's switch between GEMM cost models at 128 rows change the conclusions?

    python course_p3/cost_model_check.py   -> course_p3/results/cost_model_check.csv (about 1 min)

Repeats the prompt-512 A100/H100 comparison with every GEMM priced by the native model, next to the
default, which uses the extended backend once min(M, N) >= 128 (extended_timing.py). With b = 8 the
FFN and projection matrices reach 128 rows at batch 16.
"""

import csv
import os
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from evaluate import HW_A100, HW_H100, WORKERS, diff_param  # noqa: E402
from runner import make_model_config, run_config  # noqa: E402

BATCHES = (1, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256)
CONFIGS = (None, (8, 4), (16, 4))
NATIVE = os.path.join(HERE, "run_native.py")


def decode_s(job):
    hw, batch, cfg, native = job
    pp = diff_param(*cfg, False) if cfg else None
    model = make_model_config(batch=batch, prompt=512, output=128, project_param=pp)
    return run_config(model, hw, script=NATIVE if native else None).decode_s


def main():
    jobs = [(hw, b, c, n) for hw in (HW_A100, HW_H100) for b in BATCHES for c in CONFIGS for n in (False, True)]
    with ThreadPoolExecutor(WORKERS) as ex:
        time_s = dict(zip(jobs, ex.map(decode_s, jobs), strict=True))
    rows = []
    for hw, gpu in ((HW_A100, "A100"), (HW_H100, "H100")):
        for cfg in CONFIGS[1:]:
            for batch in BATCHES:
                default, native = (
                    time_s[hw, batch, None, n] / time_s[hw, batch, cfg, n] for n in (False, True)
                )
                rows.append({"gpu": gpu, "b": cfg[0], "R": cfg[1], "B": batch,
                             "speedup_default": round(default, 3), "speedup_native": round(native, 3)})
    path = os.path.join(HERE, "results", "cost_model_check.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
