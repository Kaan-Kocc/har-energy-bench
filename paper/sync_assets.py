#!/usr/bin/env python3
"""Copy the generated figures and tables from ../results into this paper folder.

    python sync_assets.py            # then: latexmk -pdf main.tex  (or upload the folder to Overleaf)
"""
import glob
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")

for sub, pattern in (("figures", "*.pdf"), ("tables", "*.tex")):
    dst = os.path.join(HERE, sub)
    os.makedirs(dst, exist_ok=True)
    files = glob.glob(os.path.join(RESULTS, sub, pattern))
    for f in files:
        shutil.copy2(f, dst)
    print(f"copied {len(files)} {sub}")
