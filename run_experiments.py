#!/usr/bin/env python3
"""Run all experiments of the study.

    python run_experiments.py                 # full protocol (about 50 min on 2 cores)
    python run_experiments.py --quick         # smoke test (a few minutes)
    python run_experiments.py --exp main      # only E1
    python run_experiments.py --data-dir "path/to/UCI HAR Dataset"

Experiments
    E1 main     : full training set (n = 7,352), REPS_MAIN repetitions for each thread
                  setting (1 thread and all cores), interleaved with alternating order
    E2 scaling  : training sizes n in SCALING_SIZES, single thread, REPS_SCALING repetitions

Each block (experiment, n, repetition, threads) runs in a fresh Python process
(aibench/worker.py). Results are appended to results/raw/<exp>.jsonl; blocks
already present are skipped, so an interrupted run can simply be restarted.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from aibench import config, data, sysinfo  # noqa: E402

THREAD_VARS = ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"]


def blocks(quick: bool, only: str | None):
    reps_main = config.QUICK["reps_main"] if quick else config.REPS_MAIN
    reps_sc = config.QUICK["reps_scaling"] if quick else config.REPS_SCALING
    sizes = config.QUICK["sizes"] if quick else config.SCALING_SIZES
    out = []
    if only in (None, "main"):
        for r in range(reps_main):               # thread settings interleaved,
            pair = [("main", config.N_TRAIN_FULL, r, t) for t in config.THREADS_MAIN]
            out += pair if r % 2 == 0 else pair[::-1]   # alternating order
    if only in (None, "scaling"):
        sc = [("scaling", n, r, config.THREADS_SCALING) for n in sizes for r in range(reps_sc)]
        random.Random(2026).shuffle(sc)          # avoid confounding size with run time
        out += sc
    return out


def done_keys(path: str) -> set:
    keys = set()
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                keys.add((r["exp"], r["n_train"], r["rep"], r["threads"], r["model"]))
    return keys


def run_block(exp, n, rep, threads, cache, out, extra=None, record=True):
    # Thread budget is fixed explicitly for every library, so "all cores"
    # means all cores even if the shell environment says otherwise.
    env = dict(os.environ)
    n_threads = threads if threads > 0 else (os.cpu_count() or 1)
    for v in THREAD_VARS:
        env[v] = str(n_threads)
    cmd = [sys.executable, "-I", os.path.join(HERE, "aibench", "worker.py"),
           "--exp", exp, "--n", str(n), "--rep", str(rep), "--threads", str(threads),
           "--cache", cache, "--out", out,
           "--min-window", str(config.MIN_WINDOW_S), "--max-batch", str(config.MAX_BATCH),
           "--country", config.COUNTRY_ISO]
    if not record:
        cmd.append("--no-record")
    if extra:
        cmd += extra
    return subprocess.run(cmd, env=env).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--exp", choices=["main", "scaling"], default=None)
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"),
                    help="folder with (or for) the UCI HAR files")
    ap.add_argument("--results", default=os.path.join(HERE, "results"))
    args = ap.parse_args()

    raw_dir = os.path.join(args.results, "raw" if not args.quick else "raw_quick")
    os.makedirs(raw_dir, exist_ok=True)
    cache = os.path.join(args.data_dir, "har_cache.npz")

    # 1) data (download if needed) + description
    d = data.load(args.data_dir, cache)
    with open(os.path.join(args.results, "dataset.json"), "w") as fh:
        json.dump(data.describe(d), fh, indent=2)
    del d

    # 2) machine description
    info = sysinfo.collect()
    with open(os.path.join(args.results, "system.json"), "w") as fh:
        json.dump(info, fh, indent=2)
    print(f"[run] {info['cpu_model']} | {info['logical_cpus']} logical CPUs | "
          f"{info['ram_total_GB']} GB RAM | {info['os_pretty']} | Python {info['python']}")

    # 3) tracker overhead probe (documented in the paper)
    from aibench import measure
    probe = measure.overhead_probe(measure.Meter(country_iso=config.COUNTRY_ISO))
    with open(os.path.join(args.results, "tracker_overhead.json"), "w") as fh:
        json.dump(probe, fh, indent=2)

    # 4) global warm-up block (not recorded)
    print("[run] warm-up block (not recorded)")
    run_block("warmup", config.SCALING_SIZES[2], 999, 1, cache, os.devnull, record=False)

    # 5) experiment blocks
    todo = blocks(args.quick, args.exp)
    t_start = time.time()
    for i, (exp, n, rep, thr) in enumerate(todo, 1):
        out = os.path.join(raw_dir, f"{exp}.jsonl")
        if all((exp, n, rep, thr, m) in done_keys(out) for m in config.MODELS):
            continue
        elapsed = time.time() - t_start
        print(f"[run] block {i}/{len(todo)}  exp={exp} n={n} rep={rep} threads={thr or 'all'}  "
              f"(elapsed {elapsed/60:.1f} min)", flush=True)
        rc = run_block(exp, n, rep, thr, cache, out)
        if rc != 0:
            print(f"[run] WARNING: block failed with exit code {rc}", flush=True)
    print(f"[run] finished in {(time.time() - t_start)/60:.1f} min. Raw results in {raw_dir}")
    print("[run] next: python analyze_results.py")


if __name__ == "__main__":
    main()
