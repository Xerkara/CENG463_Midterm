"""Build the submission archive: python src/make_zip.py <StudentID>
Creates CENG463_Midterm_<StudentID>.zip next to the project folder (excludes .venv and caches)."""
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sid = sys.argv[1] if len(sys.argv) > 1 else "StudentID"
out = ROOT.parent / f"CENG463_Midterm_{sid}.zip"
skip_dirs = {".venv", "__pycache__", ".ipynb_checkpoints", ".git", "_BENI_OKU"}
skip_ext = {".aux", ".log", ".out", ".toc", ".synctex.gz", ".pyc"}
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in ROOT.rglob("*"):
        rel = f.relative_to(ROOT)
        if f.is_dir() or skip_dirs & set(rel.parts) or f.suffix in skip_ext:
            continue
        if f.name in {"KOPYA_KAGIDI.md", "TESLIM_ONCESI_YAPILACAKLAR.md"} or f.name.endswith("_log.txt"):
            continue
        z.write(f, Path(f"CENG463_Midterm_{sid}") / rel)
print("wrote", out, f"({out.stat().st_size / 2**20:.1f} MB)")
