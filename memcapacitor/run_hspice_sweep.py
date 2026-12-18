#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train the memcapacitor SGPR model, export it to Verilog-A, run HSPICE, and collect
the training time, the HSPICE runtime, and the RMSE for each (kernel, Z, stop rule).

Run it in the root of sgpr_memcapacitor/, or give that directory with --root, e.g.

  python3 run_hspice_sweep.py --root /path/to/sgpr_memcapacitor --kernels RBF --Z 20 100 300 1000 2000 3000
  python3 run_hspice_sweep.py --kernels RBF Matern32 Matern52 RQ --Z 100 300 --stop none full
  python3 run_hspice_sweep.py --model gpr                 # GPR without sparsity (all the training points)

The training settings are those of sgpr-train.py (scaling, inducing-point layout,
Adam lr=0.01, at most 500 iterations, jitter doubling on failure).
  --stop none  : no optimization. The hyperparameters and the inducing points are kept at
                 their initial values, and only W is calculated in closed form.
  --stop full  : run all the iterations (500)
  --stop neg   : stop when loss < 0 (same as sgpr-train.py)
Each run is written to spice/runs/<kernel>_Z<Z>_<stop>/ and one line per run is
appended to results/hspice_sweep.csv.
--dry-run skips HSPICE and evaluates the exported model with a Python emulation of
memcapcitor_sgpr.va (state logic and predictive mean) on the input waveform of the deck.

Length scale of the kernel function (initial value; it is kept when --stop none is given):
  --ls-s 1         : 1 for the state S (setting of sgpr-train.py; default)
  --ls-s interval  : the largest interval between adjacent values of S in the training file
  --ls-s <number>  : the given value
  --ls-e <number>  : value for the scaled electric field (default 1)
Layout of the initial inducing points (the Z points are divided equally into the groups below; each
group has one value of S and its points are at equal intervals of E):
  --layout implemented : layout of sgpr-train.py (default). 20 groups: one at each of the states
                         +-1, +-2, +-4 to +-9, and two at each of +10 and -10; none at +-3
  --layout states3     : the second groups at +10 and -10 are placed at +3 and -3 (20 groups)
  --layout training    : as states3, but only the states of the training file (16 groups for
                         Memcap_PZT_train.csv; Z should be a multiple of the number of groups)
rmse_python is calculated for all the points of the test file. rmse_python_train is for the points
that are also in the training file, and rmse_python_unseen is for the other points.
"""
import argparse, csv, os, re, shutil, subprocess, sys, time
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
SCALE_P = 10 ** 5
SCALE_E = 10 ** 5
D_CM = 0.000024          # film thickness [cm] used in read_plot_data.py (E = V / d)
V_TO_X = 2.4             # newX[1] = V / 2.4 in memcapcitor_sgpr.va (= V / d / SCALE_E)

# (state value, lower E, upper E) : same layout as sgpr-train.py
LAYOUT = [(10.0, -4.2, 4.2), (-10.0, -4.2, 4.2), (1.0, 0.0, 0.4), (2.0, 0.0, 0.8), (10.0, 0.0, 1.2),
          (4.0, 0.0, 1.6), (5.0, 0.0, 2.0), (6.0, 0.0, 2.4), (7.0, 0.0, 3.6), (8.0, 0.0, 4.0),
          (9.0, 0.0, 4.2), (-1.0, 0.0, 4.2), (-2.0, 0.0, 4.2), (-10.0, 0.0, 4.2), (-4.0, 0.0, 4.2),
          (-5.0, 0.0, 4.2), (-6.0, 0.0, 4.2), (-7.0, 0.0, 4.2), (-8.0, 0.0, 4.2), (-9.0, 0.0, 4.2)]

# kernel part of gp_utils.va ; kxx[i] holds the squared scaled distance before this line
KERNEL_VA = {
    "RBF": "    /* RBF kernel */\\\n    kxx[i] = variance * exp(-0.5 * kxx[i]);\\\n",
    "Matern32": "    /* Matern 3/2 kernel */\\\n    kxx[i] = sqrt(3.0 * (kxx[i] + 1.0e-12));\\\n"
                "    kxx[i] = variance * (1.0 + kxx[i]) * exp(-kxx[i]);\\\n",
    "Matern52": "    /* Matern 5/2 kernel */\\\n    kxx[i] = sqrt(5.0 * (kxx[i] + 1.0e-12));\\\n"
                "    kxx[i] = variance * (1.0 + kxx[i] + kxx[i] * kxx[i] / 3.0) * exp(-kxx[i]);\\\n",
    "RQ": "    /* rational quadratic kernel */\\\n"
          "    kxx[i] = variance * pow(1.0 + 0.5 * kxx[i] / `ALPHA, -`ALPHA);\\\n",
}

GP_UTILS_HEAD = """// multiplier two vectors
// ans = A * B
`define dot(A, B, ans, i)\\
  ans = 0;\\
  for (i = 0; i < `N; i = i + 1) begin\\
    ans = ans + A[i] * B[i];\\
  end

// generate covariance between trainX and newX
`define culc_kx(newX, trainX, lengthscale, variance, kxx, i, j)\\
  for (i = 0; i < `N; i = i + 1) begin\\
    kxx[i] = 0;\\
    /* calculation the distance */\\
    for (j = 0; j < `X_DIM; j = j + 1) begin\\
      kxx[i] = kxx[i] + pow(newX[j] - trainX[`X_DIM * i + j], 2) / pow(lengthscale[j], 2);\\
    end\\
"""
GP_UTILS_TAIL = """  end

`define gp(newX, Xu, lengthscale, variance, kxx, w_vec, Ids, i, j)\\
  `culc_kx(newX, Xu, lengthscale, variance, kxx, i, j);\\
  `dot(kxx, w_vec, Ids, i);
"""


def kernel_np(name, r2, variance, alpha):
    """Same formulas as KERNEL_VA (used by the emulation)."""
    if name == "RBF":
        return variance * np.exp(-0.5 * r2)
    if name == "Matern32":
        a = np.sqrt(3.0 * (r2 + 1.0e-12)); return variance * (1.0 + a) * np.exp(-a)
    if name == "Matern52":
        a = np.sqrt(5.0 * (r2 + 1.0e-12)); return variance * (1.0 + a + a * a / 3.0) * np.exp(-a)
    if name == "RQ":
        return variance * np.power(1.0 + 0.5 * r2 / alpha, -alpha)
    raise ValueError(name)


def length_scale_s(spec, train_file):
    """Length scale of S: a number, or 'interval' (largest interval between adjacent values of S in the training file)."""
    if str(spec) == "interval":
        s = np.sort(pd.read_csv(train_file)["S"].unique())
        return float(np.max(np.diff(s)))
    return float(spec)


def layout(name, train_file):
    """Groups (state, lower E, upper E) of the initial inducing points."""
    if name == "implemented":
        return LAYOUT
    lay = list(LAYOUT)
    lay[4] = (3.0, 0.0, 1.2); lay[13] = (-3.0, 0.0, 4.2)      # the second groups at +10 and -10
    if name == "training":
        states = set(float(v) for v in pd.read_csv(train_file)["S"].unique())
        lay = [g for g in lay if g[0] in states]
    return lay


def train_gpr(kname, train_file, threads, ls=(1.0, 1.0)):
    """GPR without sparsity and without optimization: the hyperparameters are kept at the same
    initial values as the SGPR (length scale 1, variance 1, noise 0.01), and the weight vector
    (K + noise I)^-1 y is calculated with utils/gpr_cls.py.  The model is exported in the same
    Verilog-A format as the SGPR, with all the training inputs in place of the inducing points."""
    import torch, pyro
    import pyro.contrib.gp as gp
    sys.path.insert(0, ROOT)
    from utils.gpr_cls import GPRegression as GPR
    torch.set_num_threads(threads)
    pyro.set_rng_seed(0); pyro.clear_param_store()
    tr = pd.read_csv(train_file)
    X = torch.stack((torch.Tensor(tr["S"].values), torch.Tensor(tr["E"].values / SCALE_E)), dim=1)
    y = torch.Tensor(tr["P"].values * SCALE_P)
    ls = torch.tensor([float(ls[0]), float(ls[1])])
    kernel = {"RBF": gp.kernels.RBF, "Matern32": gp.kernels.Matern32,
              "Matern52": gp.kernels.Matern52, "RQ": gp.kernels.RationalQuadratic}[kname](input_dim=2, lengthscale=ls)
    gpr = GPR(X, y, kernel, noise=X.new_tensor(0.01), jitter=1e-6)
    fails = 0
    start = time.time()
    while True:
        try:
            with torch.no_grad():
                gpr.cache_preds()
            break
        except (ValueError, RuntimeError):
            fails += 1
            gpr.jitter = gpr.jitter * 2
            if gpr.jitter > 1.0:
                raise
    train_time = time.time() - start
    alpha = float(gpr.kernel.scale_mixture.detach()) if kname == "RQ" else 1.0
    model = dict(kernel=kname, xu=X.numpy().astype(float),
                 w=gpr.tmp2_cached.detach().numpy().astype(float).reshape(-1),
                 lengthscale=gpr.kernel.lengthscale.detach().numpy().astype(float),
                 variance=float(gpr.kernel.variance.detach()), alpha=alpha)
    info = dict(N=len(tr), iters=0, jitter_retries=fails, final_loss=float("nan"), train_time=train_time,
                jitter=float(torch.as_tensor(gpr.jitter)), noise=float(gpr.noise.detach()))
    return model, info


def train(kname, z, stop, train_file, threads, lr=0.01, epoc=500, ls=(1.0, 1.0), lay=LAYOUT):
    import torch, pyro
    import pyro.contrib.gp as gp
    sys.path.insert(0, ROOT)
    from utils.sgpr_cls import SparseGPRegression as SGPR

    torch.set_num_threads(threads)
    pyro.set_rng_seed(0); pyro.clear_param_store()
    tr = pd.read_csv(train_file)
    X = torch.stack((torch.Tensor(tr["S"].values), torch.Tensor(tr["E"].values / SCALE_E)), dim=1)
    y = torch.Tensor(tr["P"].values * SCALE_P)
    ls = torch.tensor([float(ls[0]), float(ls[1])])
    kernel = {"RBF": gp.kernels.RBF, "Matern32": gp.kernels.Matern32,
              "Matern52": gp.kernels.Matern52, "RQ": gp.kernels.RationalQuadratic}[kname](input_dim=2, lengthscale=ls)
    n = z // len(lay)
    xu0 = torch.Tensor([[s, e] for (s, lo, hi) in lay for e in np.linspace(lo, hi, n)])
    sgpr = SGPR(X, y, kernel, Xu=xu0, jitter=1e-6, noise=X.new_tensor(0.01))
    optimizer = torch.optim.Adam(sgpr.parameters(), lr=lr)
    loss_fn = pyro.infer.TraceMeanField_ELBO().differentiable_loss
    it = 0; fails = 0; last = float("nan")
    start = time.time()
    if stop == "none":
        # closed-form solution only; the jitter is doubled until the Cholesky factorization succeeds
        while True:
            try:
                with torch.no_grad():
                    sgpr.cache_preds()
                break
            except (ValueError, RuntimeError):
                fails += 1
                sgpr.jitter = sgpr.jitter * 2
                if sgpr.jitter > 1.0:
                    raise
        epoc = 0
    for _ in range(epoc):
        try:
            optimizer.zero_grad()
            loss = loss_fn(sgpr.model, sgpr.guide)
            loss.backward(); optimizer.step()
            last = loss.item(); it += 1
            sgpr.cache_preds()
            if stop == "neg" and last < 0:
                break
        except (ValueError, RuntimeError):
            fails += 1
            sgpr.jitter = sgpr.jitter * 2
            if sgpr.jitter > 1.0:
                break
    train_time = time.time() - start
    if stop != "none":
        sgpr.cache_preds()
    alpha = float(sgpr.kernel.scale_mixture.detach()) if kname == "RQ" else 1.0
    model = dict(kernel=kname, xu=sgpr.Xu.detach().numpy().astype(float),
                 w=sgpr.tmp2_cached.detach().numpy().astype(float).reshape(-1),
                 lengthscale=sgpr.kernel.lengthscale.detach().numpy().astype(float),
                 variance=float(sgpr.kernel.variance.detach()), alpha=alpha)
    info = dict(N=len(tr), iters=it, jitter_retries=fails, final_loss=last, train_time=train_time,
                jitter=float(sgpr.jitter.detach()), noise=float(sgpr.noise.detach()))
    return model, info


def export(model, run_dir):
    inc = os.path.join(run_dir, "includes")
    os.makedirs(inc, exist_ok=True)
    os.makedirs(os.path.join(run_dir, "output"), exist_ok=True)
    src = os.path.join(ROOT, "spice")
    shutil.copy(os.path.join(src, "includes", "memcapcitor_sgpr.va"), inc)
    shutil.copy(os.path.join(src, "memcapacitor.sp"), run_dir)
    with open(os.path.join(inc, "variables.va"), "w") as f:
        f.write("`define N %d\n`define X_DIM 2\n\n`define LENGTHSCALE {\\\n%s\\\n}\n\n`define VARIANCE %r\n\n`define ALPHA %r\n"
                % (len(model["xu"]), ",\\\n".join(repr(float(v)) for v in model["lengthscale"]),
                   model["variance"], model["alpha"]))
    with open(os.path.join(inc, "w_vec.va"), "w") as f:
        f.write("// woodbury vector\n`define W_VEC {\\\n%s\\\n};\n" % ",\\\n".join(repr(float(v)) for v in model["w"]))
    with open(os.path.join(inc, "xu.va"), "w") as f:
        f.write("`define XU {\\\n%s\\\n}\n" % ",\\\n".join(",".join(repr(float(v)) for v in x) for x in model["xu"]))
    with open(os.path.join(inc, "gp_utils.va"), "w") as f:
        f.write(GP_UTILS_HEAD + KERNEL_VA[model["kernel"]] + GP_UTILS_TAIL)


def run_hspice(run_dir, cmd):
    t0 = time.time()
    with open(os.path.join(run_dir, "output", "hspice_stdout.txt"), "w") as log:
        ret = subprocess.call(cmd.split() + ["-i", "memcapacitor.sp", "-o", "output/output"],
                              cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
    return ret, time.time() - t0


def read_lis(fn):
    """time, V(a1,a2), V(q_out)=P, V(s_out)=S, -I(vin) ; plus runtimes printed by HSPICE"""
    rows = []; started = False; runtime = cpu = float("nan")
    with open(fn, errors="ignore") as f:
        for line in f:
            if "transient analysis" in line:
                started = True; continue
            m = re.search(r"job total runtime\s+([\d.eE+-]+)", line)
            if m: runtime = float(m.group(1))
            m = re.search(r"total cpu time\s+([\d.eE+-]+)", line)
            if m: cpu = float(m.group(1))
            if started and "job concluded" not in line:
                p = line.split()
                if len(p) >= 4:                       # time, V, P, S (, I)
                    try: rows.append([float(v) for v in p[:4]])
                    except ValueError: pass
    if not rows:
        raise RuntimeError("no transient data in " + fn)
    return pd.DataFrame(np.array(rows), columns=["Time", "V", "P", "S"]), runtime, cpu


def diagnose(run_dir, ret):
    """Print what HSPICE reported when no transient data were found."""
    print("  !! HSPICE did not produce transient data (return code %s)" % ret)
    print("     run directory: " + run_dir)
    for name in ("hspice_stdout.txt", "output.lis", "output.valog"):
        fn = os.path.join(run_dir, "output", name)
        if not os.path.exists(fn):
            print("     %s : not created" % name); continue
        lines = open(fn, errors="ignore").read().split("\n")
        hits = [l for l in lines if re.search(r"error|abort|fail|cannot|unable|not found|lic:|licens|\*pvaE\*", l, re.I)]
        print("     ---- %s (%d lines) : lines that mention an error or the license" % (name, len(lines)))
        for l in hits[:25]: print("     | " + l[:200])
        print("     ---- %s : last 15 lines" % name)
        for l in lines[-15:]: print("     | " + l[:200])


def read_pwl(deck):
    txt = open(deck, errors="ignore").read()
    line = next(l for l in txt.split("\n") if l.strip().lower().startswith("vin"))
    pts = re.findall(r"([\d.]+)us\s+(-?[\d.]+)V", line)
    t = np.array([float(a) for a, _ in pts]) * 1e-6; v = np.array([float(b) for _, b in pts])
    m = re.search(r"\.tran\s+([\d.]+)us\s+([\d.]+)us", txt)
    return t, v, float(m.group(1)) * 1e-6, float(m.group(2)) * 1e-6


def emulate(model, deck):
    """Python emulation of memcapcitor_sgpr.va on the PWL input of the deck (no circuit solver)."""
    tp, vp, step, stop_t = read_pwl(deck)
    T = np.arange(0.0, stop_t + step / 2, step); V = np.interp(T, tp, vp)
    S = np.empty_like(T); s = -10.0; v_prev = 0.0; t_prev = None
    for k in range(len(T)):
        v = V[k]
        slope = (v - v_prev) / (T[k] - t_prev) if (t_prev is not None and T[k] > t_prev) else 0.0
        if v >= 9.8: s = 10.0
        elif v <= -9.8: s = -10.0
        elif (s == -10.0) or (s < 0 and v > abs(s)):
            if slope < 0 and v > 0.9: s = v_prev
        elif s != -10.0 and s != 10.0 and s > 0:
            if slope > 0: s = -s
        S[k] = s; v_prev = v; t_prev = T[k]
    return pd.DataFrame(dict(Time=T, V=V, P=predict(model, S, V / V_TO_X), S=S))


def predict(model, S, x_e):
    xn = np.stack((np.asarray(S, dtype=float), np.asarray(x_e, dtype=float)), axis=1)
    P = np.empty(len(xn))
    step = max(1, int(6e5 // len(model["xu"])))            # limits the size of the temporary arrays
    for a in range(0, len(xn), step):
        d = (xn[a:a + step, None, :] - model["xu"][None, :, :]) / model["lengthscale"][None, None, :]
        P[a:a + step] = kernel_np(model["kernel"], (d ** 2).sum(-1), model["variance"], model["alpha"]) @ model["w"]
    return P / SCALE_P


def seen_mask(te, train_file):
    """True for the rows of the test data that are also in the training file."""
    key = ["Time", "E", "P", "S"]
    tr = pd.read_csv(train_file)[key].drop_duplicates()
    return te[key].merge(tr, how="left", on=key, indicator=True)["_merge"].eq("both").values


def evaluate(sim, model, test_file, t_skip, train_file=None):
    """rmse_spice_*: simulated P interpolated to the measured time points vs measured P.
       rmse_python : exported model evaluated at the measured E with the state given in the csv
                     (same evaluation as sgpr-train.py; independent of the input waveform of the deck).
       With train_file, rmse_python for the points in the training file and for the other points is added."""
    te = pd.read_csv(test_file)
    t = te["Time"].values
    p = np.interp(t, sim["Time"].values, sim["P"].values)
    err = (p - te["P"].values) * 1e6                             # uC/cm^2
    k = t >= t_skip
    ep = (predict(model, te["S"].values, te["E"].values / SCALE_E) - te["P"].values) * 1e6
    out = (float(np.sqrt(np.mean(err ** 2))), float(np.sqrt(np.mean(err[k] ** 2))),
           float(np.sqrt(np.mean(ep ** 2))))
    if train_file is None:
        return out
    seen = seen_mask(te, train_file)
    rms = lambda m: float(np.sqrt(np.mean(ep[m] ** 2))) if m.any() else float("nan")
    return out + (rms(seen), rms(~seen), int((~seen).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None,
                    help="path to sgpr_memcapacitor/ (default: current directory, then the directory of this script)")
    ap.add_argument("--model", default="sgpr", choices=["sgpr", "gpr"],
                    help="gpr: GPR without sparsity and without optimization (--Z and --stop are ignored)")
    ap.add_argument("--kernels", nargs="+", default=["RBF"], choices=list(KERNEL_VA))
    ap.add_argument("--Z", nargs="+", type=int, default=[20, 100, 300, 1000, 2000, 3000])
    ap.add_argument("--stop", nargs="+", default=["none"], choices=["none", "full", "neg"])
    ap.add_argument("--train", default="./data/fix/Memcap_PZT_train.csv")
    ap.add_argument("--test", default="./data/fix/Memcap_PZT1-10V.csv")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--hspice", default="hspice", help="HSPICE command (e.g. hspice or hspice64)")
    ap.add_argument("--repeat", type=int, default=1, help="number of HSPICE runs (the runtimes are averaged)")
    ap.add_argument("--t-skip", type=float, default=250e-6,
                    help="rmse_spice_after_skip excludes the measured points before this time [s]")
    ap.add_argument("--dry-run", action="store_true", help="skip HSPICE and use the Python emulation")
    ap.add_argument("--suffix", default="", help="text added to the name of the run directory (e.g. _all)")
    ap.add_argument("--out", default="./results/hspice_sweep2.csv")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64"],
                    help="floating point type used in the training (float64: double precision)")
    ap.add_argument("--ls-s", default="1",
                    help="length scale of the state S: a number, or 'interval' (largest interval between adjacent values of S in the training file)")
    ap.add_argument("--ls-e", type=float, default=1.0, help="length scale of the scaled electric field")
    ap.add_argument("--layout", default="implemented", choices=["implemented", "states3", "training"],
                    help="layout of the initial inducing points (see the head of this file)")
    ap.add_argument("--train-repeat", type=int, default=1,
                    help="number of trainings for the runs without optimization and for the GPR. The models are identical; "
                         "train_time is the median and train_time_first is the first one. A run with optimization is trained once.")
    ap.add_argument("--no-warmup", action="store_true",
                    help="do not make the HSPICE run that precedes the first measured run (it is made in spice/runs/_warmup and is not counted)")
    a = ap.parse_args()
    import torch
    torch.set_default_dtype(getattr(torch, a.dtype))

    global ROOT
    need = [os.path.join("utils", "sgpr_cls.py"), os.path.join("spice", "memcapacitor.sp"),
            os.path.join("spice", "includes", "memcapcitor_sgpr.va")]
    cands = [a.root] if a.root else [os.getcwd(), ROOT]
    for c in cands:
        c = os.path.abspath(os.path.expanduser(c))
        if all(os.path.exists(os.path.join(c, n)) for n in need):
            ROOT = c; break
    else:
        sys.exit("sgpr_memcapacitor/ was not found (needs %s).\nRun this script in that directory or give it with --root.\nsearched: %s"
                 % (", ".join(need), ", ".join(str(c) for c in cands)))
    os.chdir(ROOT)
    print("root: " + ROOT, flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    fields = ["run", "kernel", "Z", "stop", "N", "iters", "jitter_retries", "final_loss", "train_time",
              "sim", "hspice_runtime", "hspice_cpu_time", "wall_time", "rmse_spice_all", "rmse_spice_after_skip", "rmse_python",
              "lengthscale_S", "lengthscale_E", "variance", "alpha", "jitter", "noise", "host", "threads", "train_file", "test_file",
              "train_time_first", "train_repeat", "hspice_repeat",
              "rmse_python_train", "rmse_python_unseen", "n_unseen", "ls_s_setting", "ls_s_initial", "ls_e_initial"]
    new = not os.path.exists(a.out)
    if not new:                                   # a file written by an earlier version keeps its own columns
        with open(a.out, newline="") as fi:
            old = next(csv.reader(fi), None)
        if old and old != fields:
            print("note: %s has the columns of an earlier version; the columns added later are not written to it" % a.out, flush=True)
            fields = old
    warmed = a.no_warmup or a.dry_run
    with open(a.out, "a", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=fields, extrasaction="ignore")
        if new: wr.writeheader()
        if a.model == "gpr":
            a.Z = [0]; a.stop = ["none"]
        ls0 = (length_scale_s(a.ls_s, a.train), a.ls_e)
        print("length scale (initial value): S %g (--ls-s %s), E %g" % (ls0[0], a.ls_s, ls0[1]), flush=True)
        lay0 = layout(a.layout, a.train)
        if a.layout != "implemented":
            print("layout of the inducing points: %s (%d groups; states %s)" % (a.layout, len(lay0), " ".join("%g" % g[0] for g in lay0)), flush=True)
        for kname in a.kernels:
            for z in a.Z:
                for stop in a.stop:
                    tag = (("GPR_%s_none" % kname) if a.model == "gpr" else "%s_Z%d_%s" % (kname, z, stop)) + a.suffix
                    run_dir = os.path.join(ROOT, "spice", "runs", tag)
                    print("==== %s : training" % tag, flush=True)
                    reps = max(1, a.train_repeat) if (a.model == "gpr" or stop == "none") else 1
                    ts = []
                    for _ in range(reps):
                        if a.model == "gpr":
                            model, info = train_gpr(kname, a.train, a.threads, ls=ls0)
                        else:
                            model, info = train(kname, z, stop, a.train, a.threads, ls=ls0, lay=lay0)
                        ts.append(info["train_time"])
                    info.update(train_time=float(np.median(ts)), train_time_first=ts[0], train_repeat=reps,
                                hspice_repeat=0 if a.dry_run else a.repeat)
                    export(model, run_dir)
                    if not warmed:                      # one HSPICE run that is not counted (license checkout, file cache)
                        wdir = os.path.join(ROOT, "spice", "runs", "_warmup" + a.suffix)
                        export(model, wdir)
                        try:
                            run_hspice(wdir, a.hspice)
                        except OSError as e:
                            sys.exit("could not start HSPICE with the command '%s' (%s). Give the command with --hspice." % (a.hspice, e))
                        warmed = True
                        print("  (one HSPICE run was made in spice/runs/_warmup%s before the measurement; it is not counted)" % a.suffix, flush=True)
                    row = dict(run=tag, kernel=("GPR_" + kname) if a.model == "gpr" else kname, Z=len(model["xu"]), stop=stop, train_file=a.train, test_file=a.test,
                               host=__import__("socket").gethostname(), threads=a.threads,
                               lengthscale_S=model["lengthscale"][0], lengthscale_E=model["lengthscale"][1],
                               variance=model["variance"], alpha=model["alpha"], **info)
                    if a.dry_run:
                        sim = emulate(model, os.path.join(run_dir, "memcapacitor.sp"))
                        row.update(sim="emulation", hspice_runtime="", hspice_cpu_time="", wall_time="")
                    else:
                        rts = []; cpus = []; walls = []
                        for _ in range(a.repeat):
                            try:
                                ret, wall = run_hspice(run_dir, a.hspice)
                            except OSError as e:
                                sys.exit("could not start HSPICE with the command '%s' (%s). Give the command with --hspice." % (a.hspice, e))
                            try:
                                sim, rt, cpu = read_lis(os.path.join(run_dir, "output", "output.lis"))
                            except (RuntimeError, IOError):
                                diagnose(run_dir, ret)
                                sys.exit(1)
                            rts.append(rt); cpus.append(cpu); walls.append(wall)
                        row.update(sim="hspice", hspice_runtime=float(np.mean(rts)),
                                   hspice_cpu_time=float(np.mean(cpus)), wall_time=float(np.mean(walls)))
                    (row["rmse_spice_all"], row["rmse_spice_after_skip"], row["rmse_python"],
                     row["rmse_python_train"], row["rmse_python_unseen"], row["n_unseen"]) = evaluate(sim, model, a.test, a.t_skip, a.train)
                    row.update(ls_s_setting=a.ls_s, ls_s_initial=ls0[0], ls_e_initial=ls0[1])
                    sim.to_csv(os.path.join(run_dir, "output", "sim_data.csv"), index=False)
                    wr.writerow(row); fo.flush()
                    print("  iters=%d train=%.3fs (first %.3fs, %d run%s) runtime=%s rmse_spice=%.3f (after %.0f us: %.3f) rmse_python=%.3f (training points %.3f, other %d points %.3f) [uC/cm^2]"
                          % (row["iters"], row["train_time"], row["train_time_first"], reps, "" if reps == 1 else "s", row["hspice_runtime"],
                             row["rmse_spice_all"], a.t_skip * 1e6, row["rmse_spice_after_skip"], row["rmse_python"],
                             row["rmse_python_train"], row["n_unseen"], row["rmse_python_unseen"]), flush=True)


if __name__ == "__main__":
    main()
