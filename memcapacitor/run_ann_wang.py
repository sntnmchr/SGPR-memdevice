#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ANN baseline with the network structure and the training settings of the published code of
"A Data-Driven ANN-Based Model for FeCAP and FeFET: Orienting to SPICE and Circuit Design"
(https://github.com/wangkayn/FeCAP-ANN-Model, ann_model.py), trained with the memcapacitor data and
simulated with the SPICE deck of the SGPR project.

  network  : 2 -> 36 -> 180 -> 210 -> 180 -> 1, LeakyReLU, dropout 5 %
  training : Adam (learning rate 0.001), MSE loss, batch size 32, at most 1000 epochs,
             early stopping on a validation set (patience 50), seed 42, single precision

Differences from that code (the data of this study come from one device):
  inputs  : state S and electric field E, which are the inputs of the SGPR model
            (that code: voltage, number of cycles, previous polarization, thickness)
  scaling : minimum and maximum of the training data for the inputs and the output
            (that code: quantile transform of the inputs), so that the model can be written in Verilog-A
  split   : 80 % / 20 % of the training file at random; the 20 % is the validation set of the early stopping
            (that code: split by device)

The Verilog-A module has the state logic of spice/includes/memcapcitor_sgpr.va of the SGPR project; only the
calculation of the polarization is replaced with the network. The deck (spice/memcapacitor.sp) is used unchanged.

  python3 run_ann_wang.py --sgpr-root /path/to/sgpr_memcapacitor --out /path/to/results/ann_wang.csv

Before the training, the module is compiled and simulated once with the untrained network
(spice/runs/_check_ann_wang*). This run is not counted; it shows a problem of the Verilog-A code or of the
license before the time of the training is spent.

--reference NAME ... : HSPICE is also run in copies of the existing run directories spice/runs/NAME
(for example RBF_Z300_none_f64b), so that the runtime of a model of the table is measured in the same session.

Outputs: <sgpr-root>/spice/runs/ann_wang<suffix>/ and one line in the csv file given with --out.
"""
import argparse, csv, json, os, re, shutil, socket, subprocess, sys, time
import numpy as np
import pandas as pd

HIDDEN = (36, 180, 210, 180)
SEED = 42
BATCH_SIZE = 32
LR = 0.001
MAX_EPOCHS = 1000
PATIENCE = 50
DROPOUT = 0.05
LEAK = 0.01                 # negative slope of LeakyReLU (default of PyTorch)
VAL_FRACTION = 0.2
SCALE_E = 10 ** 5           # E [V/cm] / SCALE_E, as in the other models
V_TO_X = 2.4                # newX[1] = V / 2.4 in the Verilog-A module (= V / d / SCALE_E)


# ----------------------------------------------------------------------------------------------------- model
def build_model(n_in=2, hidden=HIDDEN):
    import torch.nn as nn
    layers, n = [], n_in
    for h in hidden:
        layers += [nn.Linear(n, h), nn.LeakyReLU(LEAK), nn.Dropout(DROPOUT)]
        n = h
    layers.append(nn.Linear(n, 1))
    return nn.Sequential(*layers)


def features(df):
    """inputs of the model: state S and scaled electric field"""
    return np.stack((df["S"].values.astype(np.float64), df["E"].values.astype(np.float64) / SCALE_E), axis=1)


class Scaler:
    """minimum and range of the training part of the data"""

    def __init__(self, x, y):
        self.xmin = x.min(axis=0); self.xrng = x.max(axis=0) - self.xmin
        self.ymin = float(y.min()); self.yrng = float(y.max() - y.min())

    def fx(self, x): return (x - self.xmin) / self.xrng
    def fy(self, y): return (y - self.ymin) / self.yrng


def split(train_df, seed=SEED):
    np.random.seed(seed)
    x = features(train_df); y = train_df["P"].values.astype(np.float64)
    idx = np.random.permutation(len(x)); n_val = int(round(VAL_FRACTION * len(x)))
    return x, y, idx[n_val:], idx[:n_val]


def train(train_df, threads, seed=SEED, max_epochs=MAX_EPOCHS, patience=PATIENCE, log_every=20):
    """Returns the layers of the network with the smallest validation loss, the scaler, and the record of the training."""
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    torch.set_num_threads(threads)
    x, y, i_tr, i_val = split(train_df, seed)
    torch.manual_seed(seed)
    sc = Scaler(x[i_tr], y[i_tr])
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    x_tr, y_tr = t(sc.fx(x[i_tr])), t(sc.fy(y[i_tr])).unsqueeze(1)
    x_va, y_va = t(sc.fx(x[i_val])), t(sc.fy(y[i_val])).unsqueeze(1)
    loader = DataLoader(TensorDataset(x_tr, y_tr), batch_size=BATCH_SIZE, shuffle=True)
    model = build_model(x.shape[1]); opt = torch.optim.Adam(model.parameters(), lr=LR); crit = nn.MSELoss()
    best, best_state, best_epoch, wait, epochs = float("inf"), None, 0, 0, 0
    t0 = time.time()
    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); loss = crit(model(xb), yb); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            val = crit(model(x_va), y_va).item()
        epochs = epoch
        if val < best:
            best, best_epoch, wait = val, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if epoch % log_every == 0 or wait >= patience or epoch == max_epochs:
            print("    epoch %d  validation loss %.3e  best %.3e at epoch %d  (%.0f s)" % (epoch, val, best, best_epoch, time.time() - t0), flush=True)
        if wait >= patience:
            break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    rec = dict(train_time=train_time, epochs=epochs, best_epoch=best_epoch, val_loss=best, N_train=len(i_tr), N_val=len(i_val))
    return layers_of(model), sc, rec


def untrained(train_df, seed=SEED):
    """network before the training, for the check of the Verilog-A code"""
    import torch
    x, y, i_tr, _ = split(train_df, seed)
    torch.manual_seed(seed)
    return layers_of(build_model(x.shape[1])), Scaler(x[i_tr], y[i_tr])


def layers_of(model):
    """list of (W [out, in], b [out]) in double precision"""
    import torch.nn as nn
    return [(m.weight.detach().numpy().astype(np.float64), m.bias.detach().numpy().astype(np.float64)) for m in model if isinstance(m, nn.Linear)]


def predict(layers, sc, x):
    """Polarization [C/cm^2]. The same calculation as the Verilog-A module: scaling of the inputs, network, inverse scaling."""
    h = (np.atleast_2d(np.asarray(x, dtype=np.float64)) - sc.xmin) / sc.xrng
    for k, (w, b) in enumerate(layers):
        h = h @ w.T + b
        if k < len(layers) - 1:
            h = np.where(h > 0, h, LEAK * h)                                # LeakyReLU
    return h.ravel() * sc.yrng + sc.ymin


# ------------------------------------------------------------------------------------------------- Verilog-A
ACT_VA = {       # LeakyReLU; the second form is tried when HSPICE does not accept the first one
    "if": "    if (hout[i] < 0) begin\\\n      hout[i] = %r * hout[i];\\\n    end\\\n" % LEAK,
    "abs": "    hout[i] = %r * hout[i] + %r * abs(hout[i]);\\\n" % (0.5 * (1 + LEAK), 0.5 * (1 - LEAK)),
}
ANN_UTILS_HEAD = """// hout[i] = LeakyReLU(B[i] + sum_j W[n_in * i + j] * hin[j])
`define ann_hidden(W, B, hin, hout, n_out, n_in, i, j)\\
  for (i = 0; i < n_out; i = i + 1) begin\\
    hout[i] = B[i];\\
    for (j = 0; j < n_in; j = j + 1) begin\\
      hout[i] = hout[i] + W[n_in * i + j] * hin[j];\\
    end\\
"""
ANN_UTILS_TAIL = """  end

// ans = sum_j W[j] * hin[j]
`define ann_out(W, hin, ans, n_in, j)\\
  ans = 0;\\
  for (j = 0; j < n_in; j = j + 1) begin\\
    ans = ans + W[j] * hin[j];\\
  end
"""

# State logic: the statements of spice/includes/memcapcitor_sgpr.va of the SGPR project.
MODULE_VA = """`include "constants.vams"
`include "disciplines.vams"
`include "./ann_weights.va"
`include "./ann_utils.va"

module memcap(Nt, Nb);

	inout Nt, Nb;
	electrical Nt, Nb, s_out, q_out;

	parameter integer count_ini = 1 from[1:inf];
%(params)s
	parameter real tstep = 1e-9 from (0:inf);	// Max. internal timestep (s)

	real c_time;	// Current timestep (s)
	real p_time;	// Previous timestep (s)

	real newX[0:1];
	real xn[0:1];
%(hidden)s
	real ann_y;
	real i,j;
	real p_out;
	real S;

	integer Count;

	real V_max;
	real V_prev;
	real slope;

	analog begin

		@(initial_step)  begin
			S = -10;
			V_prev = 0;
			Count = count_ini;
		end

		$bound_step(tstep);	// Bound the time step
		c_time = $abstime;
		V_max = V(Nt,Nb);

		slope = (V_max - V_prev) / (c_time - p_time);

		// state
		if (V_max >= 9.8)
			S = 10;

		else if (V_max <= -9.8)
			S = -10 ;

		else if ((S == -10) || (S < 0 && V_max > abs(S))) begin
			if (slope < 0 && V_max > 0.9 )
				S = V_prev;
		end

		else if (S !=-10 && S !=10  && S > 0) begin
			if (slope > 0 )
				S = -S;
		end

		// network
		newX[0] = S;
		newX[1] = V(Nt,Nb) / 2.4 ;
		xn[0] = (newX[0] - (%(xmin0)r)) / (%(xrng0)r);
		xn[1] = (newX[1] - (%(xmin1)r)) / (%(xrng1)r);

%(forward)s
		p_out = (ann_y + (%(b_out)r)) * (%(yrng)r) + (%(ymin)r);

		// outputs
		I(Nt,Nb) <+ ddt(p_out)/ pow(10,6);
		V(q_out) <+ p_out;
		V(s_out) <+ S;

		V_prev = V(Nt,Nb);
		p_time = $abstime;

	end


endmodule
"""


def va_list(v, per_line=4):
    v = [repr(float(x)) for x in np.asarray(v).reshape(-1)]
    return ",\\\n".join(",".join(v[k:k + per_line]) for k in range(0, len(v), per_line))


def export(layers, sc, sgpr_root, run_dir, act="if"):
    for w, b in layers:
        if not (np.all(np.isfinite(w)) and np.all(np.isfinite(b))):
            sys.exit("the network has a weight that is not finite; the Verilog-A files were not written")
    inc = os.path.join(run_dir, "includes")
    os.makedirs(inc, exist_ok=True); os.makedirs(os.path.join(run_dir, "output"), exist_ok=True)
    shutil.copy(os.path.join(sgpr_root, "spice", "memcapacitor.sp"), run_dir)
    n_hid = len(layers) - 1
    with open(os.path.join(inc, "ann_weights.va"), "w") as f:                 # W in the order W[n_in * i + j] (row i = unit i of the layer)
        for k, (w, b) in enumerate(layers[:-1], 1):
            f.write("`define fc%d_weight {\\\n%s\\\n}\n\n" % (k, va_list(w)))
            f.write("`define fc%d_bias {\\\n%s\\\n}\n\n" % (k, va_list(b)))
        f.write("`define fc%d_weight {\\\n%s\\\n}\n" % (n_hid + 1, va_list(layers[-1][0])))
    with open(os.path.join(inc, "ann_utils.va"), "w") as f:
        f.write(ANN_UTILS_HEAD + ACT_VA[act] + ANN_UTILS_TAIL)
    params, hidden, forward, prev, n_prev = [], [], [], "xn", layers[0][0].shape[1]
    for k, (w, b) in enumerate(layers[:-1], 1):
        n_out, n_in = w.shape
        params.append("\tparameter real fc%d_weight[0:%d] = `fc%d_weight;" % (k, n_out * n_in - 1, k))
        params.append("\tparameter real fc%d_bias[0:%d] = `fc%d_bias;" % (k, n_out - 1, k))
        hidden.append("\treal h%d[0:%d];" % (k, n_out - 1))
        forward.append("\t\t`ann_hidden(fc%d_weight, fc%d_bias, %s, h%d, %d, %d, i, j);" % (k, k, prev, k, n_out, n_in))
        prev, n_prev = "h%d" % k, n_out
    params.append("\tparameter real fc%d_weight[0:%d] = `fc%d_weight;" % (n_hid + 1, n_prev - 1, n_hid + 1))
    forward.append("\t\t`ann_out(fc%d_weight, %s, ann_y, %d, j);" % (n_hid + 1, prev, n_prev))
    with open(os.path.join(inc, "memcapcitor_sgpr.va"), "w") as f:            # the file name that the deck loads
        f.write(MODULE_VA % dict(params="\n".join(params), hidden="\n".join(hidden), forward="\n".join(forward),
                                 xmin0=float(sc.xmin[0]), xrng0=float(sc.xrng[0]), xmin1=float(sc.xmin[1]), xrng1=float(sc.xrng[1]),
                                 b_out=float(layers[-1][1][0]), yrng=sc.yrng, ymin=sc.ymin))


# ---------------------------------------------------------------------------------------------------- HSPICE
def run_hspice(run_dir, cmd):
    t0 = time.time()
    with open(os.path.join(run_dir, "output", "hspice_stdout.txt"), "w") as log:
        ret = subprocess.call(cmd.split() + ["-i", "memcapacitor.sp", "-o", "output/output"],
                              cwd=run_dir, stdout=log, stderr=subprocess.STDOUT)
    return ret, time.time() - t0


def read_lis(fn):
    """time, V(a1,a2), V(q_out)=P, V(s_out)=S, -I(vin) ; plus runtimes printed by HSPICE"""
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
                p = line.split()
                if len(p) >= 4:                       # time, V, P, S (, I)
                    try: rows.append([float(v) for v in p[:4]])
                    except ValueError: pass
    if not rows:
        raise RuntimeError("no transient data in " + fn)
    return pd.DataFrame(np.array(rows), columns=["Time", "V", "P", "S"]), runtime, cpu, host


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
    sys.stdout.flush()


def hspice_once(run_dir, cmd, fatal=True):
    """One HSPICE run. Returns None when there are no transient data and fatal is False."""
    try:
        ret, wall = run_hspice(run_dir, cmd)
    except OSError as e:
        sys.exit("could not start HSPICE with the command '%s' (%s). Give the command with --hspice." % (cmd, e))
    try:
        sim, rt, cpu, host = read_lis(os.path.join(run_dir, "output", "output.lis"))
    except (RuntimeError, IOError):
        diagnose(run_dir, ret)
        if fatal: sys.exit(1)
        return None
    return sim, rt, cpu, wall, host


def banner(run_dir):
    """version line of HSPICE in output.lis"""
    try:
        with open(os.path.join(run_dir, "output", "output.lis"), errors="ignore") as f:
            for line in f:
                if "HSPICE --" in line: return line.strip(" *\n")
    except IOError:
        pass
    return ""


def va_difference(layers, sc, sim):
    """|P printed by HSPICE - network evaluated in Python with the S and V printed by HSPICE| [uC/cm^2]: median, 99th percentile.
       The values of the .lis file have five digits and S changes in steps, so that a few points differ; a wrong order of the
       weights in the Verilog-A files would give a large median."""
    d = np.abs(predict(layers, sc, np.stack((sim["S"].values, sim["V"].values / V_TO_X), axis=1)) - sim["P"].values) * 1e6
    return float(np.median(d)), float(np.percentile(d, 99))


def reference_run(root, name, cmd, repeat):
    """HSPICE in a copy of an existing run directory (deck and includes); mean runtime [s]"""
    src = os.path.abspath(os.path.expanduser(name)) if "/" in name else os.path.join(root, "spice", "runs", name)
    name = os.path.basename(src.rstrip("/"))
    if not (os.path.exists(os.path.join(src, "memcapacitor.sp")) and os.path.isdir(os.path.join(src, "includes"))):
        print("  reference %s : not found (%s), skipped" % (name, src), flush=True)
        return None
    dst = os.path.join(root, "spice", "runs", "_ref_" + name)
    shutil.rmtree(dst, ignore_errors=True)
    os.makedirs(os.path.join(dst, "output"))
    shutil.copy(os.path.join(src, "memcapacitor.sp"), dst); shutil.copytree(os.path.join(src, "includes"), os.path.join(dst, "includes"))
    rts = []
    for _ in range(repeat + 1):
        res = hspice_once(dst, cmd, fatal=False)
        if res is None:
            print("  reference %s : HSPICE did not run, skipped" % name, flush=True)
            return None
        rts.append(res[1])
    rts = rts[1:]                                                             # the first run is not counted
    print("  reference %s : runtime %.4f s (mean of %d runs: %s)" % (name, float(np.mean(rts)), repeat, " ".join("%.2f" % r for r in rts)), flush=True)
    return float(np.mean(rts))


def read_pwl(deck):
    txt = open(deck, errors="ignore").read()
    line = next(l for l in txt.split("\n") if l.strip().lower().startswith("vin"))
    pts = re.findall(r"([\d.]+)us\s+(-?[\d.]+)V", line)
    t = np.array([float(a) for a, _ in pts]) * 1e-6; v = np.array([float(b) for _, b in pts])
    m = re.search(r"\.tran\s+([\d.]+)us\s+([\d.]+)us", txt)
    return t, v, float(m.group(1)) * 1e-6, float(m.group(2)) * 1e-6


def emulate(layers, sc, deck):
    """Python emulation of the Verilog-A module on the PWL input of the deck (no circuit solver)."""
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
    return pd.DataFrame(dict(Time=T, V=V, P=predict(layers, sc, np.stack((S, V / V_TO_X), axis=1)), S=S))


def loadavg():
    try: return " ".join(open("/proc/loadavg").read().split()[:3])
    except OSError: return ""


# ------------------------------------------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sgpr-root", required=True, help="sgpr_memcapacitor/ (training data, test data, and SPICE deck)")
    ap.add_argument("--train", default="data/fix/Memcap_PZT_train.csv", help="relative to --sgpr-root")
    ap.add_argument("--test", default="data/fix/Memcap_PZT1-10V.csv", help="relative to --sgpr-root")
    ap.add_argument("--threads", type=int, default=10)
    ap.add_argument("--hspice", default="hspice")
    ap.add_argument("--repeat", type=int, default=3, help="number of HSPICE runs (the runtimes are averaged)")
    ap.add_argument("--train-repeat", type=int, default=1, help="number of trainings (train_time is the median)")
    ap.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--t-skip", type=float, default=250e-6, help="rmse_spice_after_skip excludes the measured points before this time [s]")
    ap.add_argument("--suffix", default="", help="text added to the name of the run directory")
    ap.add_argument("--reference", nargs="*", default=[],
                    help="existing run directories (names in spice/runs, or paths); HSPICE is run in copies of them (spice/runs/_ref_*)")
    ap.add_argument("--dry-run", action="store_true", help="skip HSPICE and use the Python emulation")
    ap.add_argument("--no-check", action="store_true", help="do not run HSPICE with the untrained network before the training")
    ap.add_argument("--out", required=True, help="result csv (one line is appended)")
    a = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(a.sgpr_root))
    for n in ("spice/memcapacitor.sp", a.train, a.test):
        if not os.path.exists(os.path.join(root, n)):
            sys.exit("not found: " + os.path.join(root, n))
    out = os.path.abspath(os.path.expanduser(a.out))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    tag = "ann_wang" + a.suffix
    run_dir = os.path.join(root, "spice", "runs", tag)
    tr = pd.read_csv(os.path.join(root, a.train)); te = pd.read_csv(os.path.join(root, a.test))
    import torch
    print("==== %s  (%s, host %s, load average %s)" % (tag, time.strftime("%F %T"), socket.gethostname(), loadavg()), flush=True)
    print("  python %s  torch %s  numpy %s  pandas %s" % (sys.version.split()[0], torch.__version__, np.__version__, pd.__version__), flush=True)

    act = "if"
    if not (a.dry_run or a.no_check):       # Verilog-A code and license, before the training; also the HSPICE run that is not counted
        cdir = os.path.join(root, "spice", "runs", "_check_ann_wang" + a.suffix)
        layers0, sc0 = untrained(tr)
        for act in ACT_VA:
            shutil.rmtree(cdir, ignore_errors=True)
            export(layers0, sc0, root, cdir, act)
            res = hspice_once(cdir, a.hspice, fatal=False)
            if res is not None: break
            print("  the Verilog-A module with LeakyReLU written as '%s' did not run" % act, flush=True)
        else:
            sys.exit("HSPICE did not run the Verilog-A module; the training was not started")
        med, p99 = va_difference(layers0, sc0, res[0])
        print("  %s" % banner(cdir), flush=True)
        print("  check with the untrained network (LeakyReLU written as '%s'): runtime %.2f s (not counted)" % (act, res[1]), flush=True)
        print("    difference between HSPICE and the network evaluated in Python: median %.2e, 99th percentile %.2e uC/cm^2" % (med, p99), flush=True)
        if med > 0.1:
            sys.exit("the Verilog-A module does not reproduce the network; the training was not started")

    refs = {}
    if not a.dry_run:
        for name in a.reference:
            r = reference_run(root, name, a.hspice, a.repeat)
            if r is not None: refs[os.path.basename(name.rstrip("/"))] = r

    print("  training (%d threads, load average %s)" % (a.threads, loadavg()), flush=True)
    ts = []
    for _ in range(max(1, a.train_repeat)):
        layers, sc, rec = train(tr, a.threads, max_epochs=a.max_epochs, patience=a.patience)
        ts.append(rec["train_time"])
    rec.update(train_time=float(np.median(ts)), train_time_first=ts[0], train_repeat=len(ts))
    export(layers, sc, root, run_dir, act)
    np.savez(os.path.join(run_dir, "ann_wang_weights.npz"), **{"w%d" % k: w for k, (w, _) in enumerate(layers, 1)},
             **{"b%d" % k: b for k, (_, b) in enumerate(layers, 1)})
    with open(os.path.join(run_dir, "ann_wang_scaler.json"), "w") as f:
        json.dump(dict(xmin=sc.xmin.tolist(), xrng=sc.xrng.tolist(), ymin=sc.ymin, yrng=sc.yrng), f, indent=1)

    ep = (predict(layers, sc, features(te)) - te["P"].values) * 1e6
    et = (predict(layers, sc, features(tr)) - tr["P"].values) * 1e6
    row = dict(tag=tag, hidden="-".join(str(h) for h in HIDDEN), activation="LeakyReLU", va_form=act, N=len(tr), Ntest=len(te), threads=a.threads,
               seed=SEED, n_params=int(sum(w.size + b.size for w, b in layers)), **rec,
               rmse_python=float(np.sqrt(np.mean(ep ** 2))), rmse_python_train_file=float(np.sqrt(np.mean(et ** 2))),
               sim="emulation", host=socket.gethostname(), hspice_repeat=0, hspice_runtime="", hspice_cpu_time="", wall_time="",
               rmse_spice_all="", rmse_spice_after_skip="", va_diff_median="", va_diff_p99="", loadavg_end="",
               reference=";".join("%s=%.4f" % kv for kv in refs.items()))
    if a.dry_run:
        sim = emulate(layers, sc, os.path.join(run_dir, "memcapacitor.sp"))
    else:
        rts, cpus, walls = [], [], []
        for _ in range(a.repeat):
            sim, rt, cpu, wall, host = hspice_once(run_dir, a.hspice)
            rts.append(rt); cpus.append(cpu); walls.append(wall)
        med, p99 = va_difference(layers, sc, sim)
        row.update(sim="hspice", host=host or row["host"], hspice_repeat=a.repeat, hspice_runtime=float(np.mean(rts)),
                   hspice_cpu_time=float(np.mean(cpus)), wall_time=float(np.mean(walls)), va_diff_median=med, va_diff_p99=p99)
        print("  HSPICE runtimes: %s s" % " ".join("%.2f" % r for r in rts), flush=True)
        print("  difference between HSPICE and the network evaluated in Python: median %.2e, 99th percentile %.2e uC/cm^2" % (med, p99), flush=True)
    t = te["Time"].values
    es = (np.interp(t, sim["Time"].values, sim["P"].values) - te["P"].values) * 1e6
    row.update(rmse_spice_all=float(np.sqrt(np.mean(es ** 2))), rmse_spice_after_skip=float(np.sqrt(np.mean(es[t >= a.t_skip] ** 2))),
               loadavg_end=loadavg())
    sim.to_csv(os.path.join(run_dir, "output", "sim_data.csv"), index=False)

    new = not os.path.exists(out)
    with open(out, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        if new: wr.writeheader()
        wr.writerow(row)
    print("  parameters=%d epochs=%d (best %d) train=%.2fs runtime=%s rmse_spice=%.3f (after %.0f us: %.3f) rmse_python=%.3f (training file: %.3f) [uC/cm^2]"
          % (row["n_params"], row["epochs"], row["best_epoch"], row["train_time"], row["hspice_runtime"], row["rmse_spice_all"], a.t_skip * 1e6,
             row["rmse_spice_after_skip"], row["rmse_python"], row["rmse_python_train_file"]), flush=True)
    print("results: %s\nfinished (%s, load average %s)" % (out, time.strftime("%F %T"), loadavg()), flush=True)


if __name__ == "__main__":
    main()
