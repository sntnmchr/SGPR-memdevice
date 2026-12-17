#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""RMSE of the two ANNs for the training points and for the other measured points.

The networks are not trained again. The weights stored by run_ann_baseline.py
(<ann-root>/spice/runs_ann/ann_fixed_ep500/ann_fc*.txt) and by run_ann_wang.py
(<sgpr-root>/spice/runs/ann_wang/ann_wang_weights.npz and ann_wang_scaler.json) are loaded,
and the polarization is predicted with the measured electric field and state, as for rmse_python.

  python3 eval_ann_split.py --sgpr-root /path/to/sgpr_memcapacitor --ann-root /path/to/ANN_memcapacitor --out ann_split.csv

Columns: rmse_all (all the points of the test file), rmse_train (points that are also in the training
file), rmse_unseen (the other points) [uC/cm^2].
"""
import argparse, csv, glob, importlib.util, json, os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def seen_mask(te, tr):
    key = ["Time", "E", "P", "S"]
    return te[key].merge(tr[key].drop_duplicates(), how="left", on=key, indicator=True)["_merge"].eq("both").values


def newest(parent, name, needed):
    """<parent>/<name> if it holds the file `needed`; otherwise the newest <parent>/<name>* that holds it."""
    d = os.path.join(parent, name)
    if os.path.exists(os.path.join(d, needed)):
        return d
    c = [x for x in glob.glob(d + "*") if os.path.exists(os.path.join(x, needed))]
    return max(c, key=lambda x: os.path.getmtime(os.path.join(x, needed))) if c else d


def rows_of(name, run_dir, err, seen):
    rms = lambda m: float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else float("nan")
    every = np.ones(len(err), bool)
    return dict(model=name, run_dir=run_dir, n_all=len(err), n_train=int(seen.sum()), n_unseen=int((~seen).sum()),
                rmse_all=rms(every), rmse_train=rms(seen), rmse_unseen=rms(~seen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sgpr-root", required=True, help="sgpr_memcapacitor/ (data and the run directory of run_ann_wang.py)")
    ap.add_argument("--ann-root", default=None, help="ANN_memcapacitor/ (run directory of run_ann_baseline.py)")
    ap.add_argument("--train", default="data/fix/Memcap_PZT_train.csv", help="relative to --sgpr-root")
    ap.add_argument("--test", default="data/fix/Memcap_PZT1-10V.csv", help="relative to --sgpr-root")
    ap.add_argument("--ann1-dir", default=None, help="default: <ann-root>/spice/runs_ann/ann_fixed_ep500 (or the newest ann_fixed_ep500* with weights)")
    ap.add_argument("--ann4-dir", default=None, help="default: <sgpr-root>/spice/runs/ann_wang (or the newest ann_wang* with weights)")
    ap.add_argument("--out", default=None, help="csv to which the rows are appended")
    a = ap.parse_args()
    sgpr_root = os.path.abspath(os.path.expanduser(a.sgpr_root))
    te = pd.read_csv(os.path.join(sgpr_root, a.test)); tr = pd.read_csv(os.path.join(sgpr_root, a.train))
    seen = seen_mask(te, tr)
    print("test file: %d points, of which %d are in the training file and %d are not" % (len(te), seen.sum(), (~seen).sum()), flush=True)
    rows = []

    d1 = a.ann1_dir or (newest(os.path.join(os.path.abspath(os.path.expanduser(a.ann_root)), "spice", "runs_ann"), "ann_fixed_ep500", "ann_fc1.weight.txt") if a.ann_root else None)
    if d1 and os.path.exists(os.path.join(d1, "ann_fc1.weight.txt")):
        b = load("run_ann_baseline")
        p = {k: np.loadtxt(os.path.join(d1, "ann_%s.txt" % k)) for k in ("fc1.weight", "fc1.bias", "fc2.weight", "fc2.bias")}
        err = (b.predict(p, te["S"].values, te["E"].values / b.SCALE_E) - te["P"].values) * 1e6
        rows.append(rows_of("ANN (1 hidden layer)", d1, err, seen))
    else:
        print("ANN with one hidden layer: weights were not found (%s)" % d1, flush=True)

    d4 = a.ann4_dir or newest(os.path.join(sgpr_root, "spice", "runs"), "ann_wang", "ann_wang_weights.npz")
    if os.path.exists(os.path.join(d4, "ann_wang_weights.npz")):
        w = load("run_ann_wang")
        z = np.load(os.path.join(d4, "ann_wang_weights.npz"))
        n = len([k for k in z.files if k.startswith("w")])
        layers = [(z["w%d" % k], z["b%d" % k]) for k in range(1, n + 1)]
        j = json.load(open(os.path.join(d4, "ann_wang_scaler.json")))
        sc = w.Scaler.__new__(w.Scaler)
        sc.xmin = np.array(j["xmin"], dtype=np.float64); sc.xrng = np.array(j["xrng"], dtype=np.float64)
        sc.ymin = float(j["ymin"]); sc.yrng = float(j["yrng"])
        err = (w.predict(layers, sc, w.features(te)) - te["P"].values) * 1e6
        rows.append(rows_of("ANN (4 hidden layers)", d4, err, seen))
    else:
        print("ANN with four hidden layers: weights were not found (%s)" % d4, flush=True)

    for r in rows:
        print("%-22s all %.4f | training points %.4f | other %d points %.4f [uC/cm^2]   (%s)"
              % (r["model"], r["rmse_all"], r["rmse_train"], r["n_unseen"], r["rmse_unseen"], r["run_dir"]), flush=True)
    if a.out and rows:
        out = os.path.abspath(os.path.expanduser(a.out)); os.makedirs(os.path.dirname(out), exist_ok=True)
        new = not os.path.exists(out)
        with open(out, "a", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0]))
            if new: wr.writeheader()
            wr.writerows(rows)
    if not rows:
        sys.exit(1)


if __name__ == "__main__":
    main()
