"""Run the complete study end-to-end and copy figures/tables into report/."""
import runpy
import shutil
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS = ["env_info", "q1_data_leakage", "q2_classification", "q3_regression",
         "q4_trees_ensembles", "q5_selection"]

if __name__ == "__main__":
    import sys
    only = sys.argv[1:] or STEPS
    for s in STEPS:
        if s in only:
            t = time.time()
            print(f"===== {s} =====", flush=True)
            runpy.run_path(str(Path(__file__).parent / f"{s}.py"), run_name="__main__")
            print(f"===== {s} finished in {time.time() - t:.1f}s =====", flush=True)
    for sub in ["figures", "tables"]:
        dst = ROOT / "report" / sub
        dst.mkdir(parents=True, exist_ok=True)
        for f in (ROOT / "results" / sub).iterdir():
            shutil.copy2(f, dst / f.name)
    print("copied results into report/")
