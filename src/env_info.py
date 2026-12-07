"""Writes a compact hardware/software summary to results/environment.txt and a LaTeX table."""
import os
import platform
import sys
from importlib.metadata import version

import pandas as pd

from common import RES, SEED, save_table


def ram_gb():
    try:
        import ctypes

        class M(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong),
                        ("b", ctypes.c_ulonglong), ("c", ctypes.c_ulonglong), ("d", ctypes.c_ulonglong),
                        ("e", ctypes.c_ulonglong), ("f", ctypes.c_ulonglong)]
        m = M(); m.dwLength = ctypes.sizeof(M)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return round(m.ullTotalPhys / 2**30, 1)
    except Exception:
        try:
            return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
        except Exception:
            return "n/a"


rows = [("OS", platform.platform()), ("CPU", platform.processor() or platform.machine()),
        ("Logical cores", os.cpu_count()), ("RAM (GB)", ram_gb()), ("GPU", "not used"),
        ("Python", sys.version.split()[0])]
rows += [(p, version(p)) for p in ["numpy", "pandas", "scikit-learn", "scipy", "matplotlib"]]
rows += [("Random seed", SEED), ("Parallelism", "n_jobs=-1 (all cores) where supported")]
df = pd.DataFrame(rows, columns=["item", "value"])
df["value"] = df["value"].astype(str)
(RES / "environment.txt").write_text("\n".join(f"{a}: {b}" for a, b in rows), encoding="utf-8")
save_table(df, "environment", "Computing environment used for all reported experiments.")
print(df.to_string(index=False))
