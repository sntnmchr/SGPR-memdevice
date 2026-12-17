#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Re-measure the ANN baseline of Table 3 under the same conditions as the SGPR.

The network and the training settings are those of ann-train.py (2-64-1, tanh, SGD lr=0.001,
batch size 100, 500 epochs, no shuffle, seed 0).  The only change is the shape of the network
output passed to the loss function:

    ann-train.py :  loss = criterion(net(X), t)             # (100,1) vs (100,) -> broadcast to (100,100)
    this script  :  loss = criterion(net(X).squeeze(1), t)  # mean squared error over the batch

--as-is reproduces ann-train.py without the fix.

The training data, the test data, and the SPICE deck are taken from the SGPR project so that the
ANN and the SGPR are compared with the same data and the same transient analysis.

  python3 run_ann_baseline.py --ann-root /path/to/ANN_memcapacitor --sgpr-root /path/to/sgpr_memcapacitor

Outputs: <ann-root>/spice/runs_ann/<tag>/ and one line in <ann-root>/results/ann_baseline.csv
"""
import argparse, csv, os, re, shutil, socket, subprocess, sys, time
from string import Template
import numpy as np
import pandas as pd

SCALE_P = 10 ** 5
SCALE_E = 10 ** 5


def train(ann_root, train_file, fix, threads, epochs):
    import torch
    sys.path.insert(0, ann_root)
    from utils.ann_cls import Net
    torch.manual_seed(0)
    torch.set_num_threads(threads)
    d = pd.read_csv(train_file)
    X = torch.stack((torch.Tensor(d["S"].values), torch.Tensor(d["E"].values / SCALE_E)), dim=1)
    t = torch.Tensor(d["P"].values * SCALE_P)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(X, t), 100)
    net = Net()
    optimizer = torch.optim.SGD(net.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    import warnings; warnings.filterwarnings("ignore", message="Using a target size")
    start = time.time()
    for _ in range(epochs):
        for xb, tb in loader:
            optimizer.zero_grad()
            y = net(xb)
            if fix:
                y = y.squeeze(1)
            loss = criterion(y, tb)
            loss.backward()
            optimizer.step()
    train_time = time.time() - start
    p = {k: v.detach().numpy().astype(float) for k, v in net.named_parameters()}
    return p, train_time, len(d), float(loss.item())


def predict(p, S, x_e):
    X = np.stack((np.asarray(S, float), np.asarray(x_e, float)), axis=1)
    h = np.tanh(X @ p["fc1.weight"].T + p["fc1.bias"])
    return (h @ p["fc2.weight"].reshape(-1) + float(p["fc2.bias"].reshape(-1)[0])) / SCALE_P


def export(p, ann_root, sgpr_root, run_dir):
    inc = os.path.join(run_dir, "includes")
    os.makedirs(inc, exist_ok=True); os.makedirs(os.path.join(run_dir, "output"), exist_ok=True)
    # ANN Verilog-A module (unchanged) under the file name that the SGPR deck loads
    shutil.copy(os.path.join(ann_root, "spice", "memcap_sgpr.va"), os.path.join(inc, "memcapcitor_sgpr.va"))
    shutil.copy(os.path.join(ann_root, "spice", "gp_utils.va"), inc)
    shutil.copy(os.path.join(sgpr_root, "spice", "memcapacitor.sp"), run_dir)
    def temp(name, text):
        with open(os.path.join(ann_root, "utils", name + ".temp.va")) as f:
            out = Template(f.read()).substitute({name: text})
        with open(os.path.join(inc, name + ".va"), "w") as f:
            f.write(out)
    r = lambda v: repr(float(v))
    temp("fc1_bias", ",\\\n".join(r(v) for v in p["fc1.bias"]) + "\\")
    temp("fc1_weight", ",\\\n".join(",".join(r(v) for v in row) for row in p["fc1.weight"]) + "\\")
    temp("fc2_bias", r(p["fc2.bias"].reshape(-1)[0]) + "\\")
    temp("fc2_weight", ",".join(r(v) for v in p["fc2.weight"].reshape(-1)) + "\\")


def read_lis(fn):
    rows = []; started = False; runtime = cpu = float("nan"); host = ""
    with open(fn, errors="ignore") as f:
        for line in f:
            if "transient analysis" in line:
                started = True; continue
            m = re.search(r"job total runtime\s+([\d.eE+-]+)", line)
            if m: runtime = float(m.group(1))
            m = re.search(r"total cpu time\s+([\d.eE+-]+)", line)
            if m: cpu = float(m.group(1))
            m = re.search(r"HOSTNAME:\s*(\S+)", line)
            if m: host = m.group(1)
            if started and "job concluded" not in line:
                q = line.split()
                if len(q) >= 4:
                    try: rows.append([float(v) for v in q[:4]])
                    except ValueError: pass
    if not rows:
        raise RuntimeError("no transient data in " + fn)
    return pd.DataFrame(np.array(rows), columns=["Time", "V", "P", "S"]), runtime, cpu, host


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann-root", default=".", help="ANN_memcapacitor/")
    ap.add_argument("--sgpr-root", required=True, help="sgpr_memcapacitor/ (training data, test data, and SPICE deck)")
    ap.add_argument("--train", default="data/fix/Memcap_PZT_train.csv", help="relative to --sgpr-root")
    ap.add_argument("--test", default="data/fix/Memcap_PZT1-10V.csv", help="relative to --sgpr-root")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--as-is", action="store_true", help="keep the output shape of ann-train.py (no fix)")
    ap.add_argument("--hspice", default="hspice")
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--dry-run", action="store_true", help="skip HSPICE")
    ap.add_argument("--out", default=None, help="result csv (default: <ann-root>/results/ann_baseline.csv)")
    a = ap.parse_args()

    ann_root = os.path.abspath(os.path.expanduser(a.ann_root)); sgpr_root = os.path.abspath(os.path.expanduser(a.sgpr_root))
    for base, n in ((ann_root, "utils/ann_cls.py"), (ann_root, "spice/memcap_sgpr.va"), (sgpr_root, "spice/memcapacitor.sp"),
                    (sgpr_root, a.train), (sgpr_root, a.test)):
        if not os.path.exists(os.path.join(base, n)):
            sys.exit("not found: " + os.path.join(base, n))
    tag = "ann_%s_ep%d" % ("asis" if a.as_is else "fixed", a.epochs)
    run_dir = os.path.join(ann_root, "spice", "runs_ann", tag)
    print("==== %s : training (%d threads)" % (tag, a.threads), flush=True)
    p, train_time, n_train, last_loss = train(ann_root, os.path.join(sgpr_root, a.train), not a.as_is, a.threads, a.epochs)
    export(p, ann_root, sgpr_root, run_dir)
    for k, v in p.items():
        np.savetxt(os.path.join(run_dir, "ann_%s.txt" % k), v)

    te = pd.read_csv(os.path.join(sgpr_root, a.test))
    err = (predict(p, te["S"].values, te["E"].values / SCALE_E) - te["P"].values) * 1e6
    row = dict(tag=tag, fix=int(not a.as_is), epochs=a.epochs, N=n_train, Ntest=len(te), threads=a.threads,
               train_time=train_time, final_loss=last_loss, rmse_python=float(np.sqrt(np.mean(err ** 2))),
               sim="none", host=socket.gethostname(), hspice_runtime="", hspice_cpu_time="", rmse_spice_all="")
    if not a.dry_run:
        rts = []; cpus = []
        for _ in range(a.repeat):
            with open(os.path.join(run_dir, "output", "hspice_stdout.txt"), "w") as log:
                subprocess.call(a.hspice.split() + ["-i", "memcapacitor.sp", "-o", "output/output"],
                                cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
            try:
                sim, rt, cpu, host = read_lis(os.path.join(run_dir, "output", "output.lis"))
            except (RuntimeError, IOError) as e:
                sys.exit("HSPICE did not produce transient data (%s). See %s/output/" % (e, run_dir))
            rts.append(rt); cpus.append(cpu)
        es = (np.interp(te["Time"].values, sim["Time"].values, sim["P"].values) - te["P"].values) * 1e6
        sim.to_csv(os.path.join(run_dir, "output", "sim_data.csv"), index=False)
        row.update(sim="hspice", host=host or row["host"], hspice_runtime=float(np.mean(rts)),
                   hspice_cpu_time=float(np.mean(cpus)), rmse_spice_all=float(np.sqrt(np.mean(es ** 2))))
    out = os.path.abspath(os.path.expanduser(a.out)) if a.out else os.path.join(ann_root, "results", "ann_baseline.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        if new: wr.writeheader()
        wr.writerow(row)
    print("  N=%d train=%.2fs runtime=%s rmse_python=%.3f rmse_spice=%s [uC/cm^2]"
          % (n_train, train_time, row["hspice_runtime"], row["rmse_python"], row["rmse_spice_all"]), flush=True)


if __name__ == "__main__":
    main()
