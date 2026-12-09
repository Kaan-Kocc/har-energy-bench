"""Run ONE experimental block in a fresh process and append JSON lines.

A block = (experiment, training size n, repetition r, thread setting).
Inside a block all six models are trained and evaluated on exactly the same
data (same subsample, same scaling, same seed) in a randomised order, so the
models form paired observations per block. Running every block in a new
process keeps memory measurements clean (no allocator carry-over between
blocks) and makes the thread settings reliable (they are fixed through
environment variables before numpy/scikit-learn are imported).

Usage (normally called by run_experiments.py):
    python -m aibench.worker --exp main --n 7352 --rep 0 --threads 0 \
        --cache data/har.npz --out results/raw/main.jsonl
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--exp", required=True)
    p.add_argument("--n", type=int, required=True, help="training-set size")
    p.add_argument("--rep", type=int, required=True, help="repetition index = random seed")
    p.add_argument("--threads", type=int, default=0, help="0 = all cores, k = k threads")
    p.add_argument("--models", default="LR,KNN,SVM,DT,RF,HGB")
    p.add_argument("--cache", required=True, help="path of the .npz dataset cache")
    p.add_argument("--out", required=True, help="JSONL file to append results to")
    p.add_argument("--min-window", type=float, default=1.0)
    p.add_argument("--max-batch", type=int, default=10000)
    p.add_argument("--country", default="TUR")
    p.add_argument("--no-record", action="store_true", help="warm-up block, results not saved")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)

    import numpy as np
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler

    from aibench import data, measure, metrics, models

    n_jobs = -1 if args.threads == 0 else args.threads

    # ---- data: subsample (stratified, seed = rep) and standardise ---------
    d = data.load(cache_path=args.cache)
    Xtr, ytr, Xte, yte = d["X_train"], d["y_train"], d["X_test"], d["y_test"]
    if args.n < len(ytr):
        idx, _ = train_test_split(np.arange(len(ytr)), train_size=args.n,
                                  stratify=ytr, random_state=args.rep)
        idx = np.sort(idx)
        Xtr, ytr = Xtr[idx], ytr[idx]
    scaler = StandardScaler().fit(Xtr)
    Xtr = np.ascontiguousarray(scaler.transform(Xtr))
    Xte = np.ascontiguousarray(scaler.transform(Xte))
    classes = np.unique(ytr)

    # small stratified warm-up set (untimed): loads code paths and thread pools
    rng = np.random.default_rng(10_000 + args.rep)
    warm_idx = np.concatenate([rng.choice(np.flatnonzero(ytr == c), 20, replace=False) for c in classes])

    meter = measure.Meter(min_window_s=args.min_window, max_batch=args.max_batch,
                          country_iso=args.country)
    model_list = args.models.split(",")
    order = list(np.random.default_rng(7919 * args.rep + args.n + 13 * args.threads).permutation(model_list))

    records = []
    for pos, name in enumerate(order):
        # warm-up
        w = models.build(name, args.rep, n_jobs).fit(Xtr[warm_idx], ytr[warm_idx])
        w.predict(Xte[:64])
        del w

        # training (fit) -----------------------------------------------------
        fit_rec, model = meter.run(lambda: models.build(name, args.rep, n_jobs).fit(Xtr, ytr))
        # inference on the whole test set ----------------------------------
        pred_rec, y_pred = meter.run(lambda: model.predict(Xte))

        # metrics and model size: computed outside the measured windows
        perf = metrics.compute(yte, y_pred, models.scores(model, Xte), model.classes_)
        size = models.describe_fitted(name, model, Xtr.shape[1])

        rec = {
            "exp": args.exp, "rep": args.rep, "seed": args.rep, "n_train": int(len(ytr)),
            "n_test": int(len(yte)), "n_features": int(Xtr.shape[1]), "threads": args.threads,
            "model": name, "order": pos,
            **{f"fit_{k}": v for k, v in fit_rec.items()},
            **{f"pred_{k}": v for k, v in pred_rec.items()},
            **perf, **size,
            "pred_latency_us": pred_rec["time_s"] / len(yte) * 1e6,
            "pred_energy_uJ_per_sample": pred_rec["energy_J"] / len(yte) * 1e6,
            "peak_method": meter.peak.method,
            "omp_env": measure.env_threads(),
            **measure.thread_info(),
            **meter.energy.info,
            "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        }
        records.append(rec)
        print(f"  {name:4s} fit {fit_rec['time_s']:8.3f}s  pred {pred_rec['time_s']:8.4f}s  "
              f"E_fit {fit_rec['energy_J']:8.2f}J  dRAM {fit_rec['dpeak_MB']:7.1f}MB  "
              f"F1 {perf['f1']:.4f}", flush=True)
        del model, y_pred
        measure.cleanup()

    if not args.no_record:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "a", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    # make the package importable when run as a script with `python -I`
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
