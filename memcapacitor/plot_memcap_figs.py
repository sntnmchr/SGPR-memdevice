#! /usr/bin/env python3
"""Figures of the memcapacitor section.

  python3 plot_memcap_figs.py single --sim <run>/output/sim_data.csv --meas data/fix/Memcap_PZT1-10V.csv --out figs
      -> T-E.pdf, T-P.pdf, E-P.pdf     (measured data and HSPICE result; colors follow |state| as in utils/plot_MLmodel.py)
  python3 plot_memcap_figs.py nn --run <MNIST project>/spice/runs_nn/mnist_set0_rerun --out figs
      -> MNIST_result.pdf              (noise-added input images, charges of the label electrodes, classified labels)
"""
import argparse, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D

D_CM = 2.4e-5            # thickness used in memcapacitor.sp / read_plot_data.py (E = V / d)
CM = mcolors.LinearSegmentedColormap.from_list(
    "cmthermal", [(i / 4, c) for i, c in enumerate(['#1c3f75', '#068fb9', '#f1e235', '#d64e8b', '#ad324b'])], 256)


def state_colors(s):
    return plt.cm.ScalarMappable(norm=plt.Normalize(0, 10), cmap=CM).to_rgba(np.abs(s))


def legend(ax, **kw):
    h = [Line2D([], [], marker="o", ls="", color="#222222", ms=4, label="Meas."),
         Line2D([], [], color="#d64e8b", lw=2, label="Sim.")]
    ax.legend(handles=h, **kw)


def single(a):
    # The figures are drawn at the printed size (0.46 of the text width),
    # so that the font size in the paper equals the size given here.
    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    sim = pd.read_csv(a.sim); me = pd.read_csv(a.meas)
    ts, es, ps = sim["Time"] * 1e6, sim["V"] / D_CM * 1e-3, sim["P"] * 1e6
    tm, em, pm = me["Time"] * 1e6, me["E"] * 1e-3, me["P"] * 1e6
    col = state_colors(sim["S"].values)
    os.makedirs(a.out, exist_ok=True)

    def leg(ax, **kw):
        h = [Line2D([], [], marker="o", ls="", color="#222222", ms=2.5, label="Meas."),
             Line2D([], [], color="#d64e8b", lw=1.2, label="Sim.")]
        ax.legend(handles=h, fontsize=9.5, handlelength=1.2, borderpad=0.3, labelspacing=0.2, handletextpad=0.4, **kw)

    for name, ym, ys, yl, ylim in (("T-E", em, es, "Electric field [kV/cm]", (-500, 500)),
                                   ("T-P", pm, ps, r"Polarization [$\mathrm{\mu C/cm^2}$]", (-50, 50))):
        fig, ax = plt.subplots(figsize=(2.53, 2.05), constrained_layout=True)
        ax.scatter(tm, ym, s=5, color="#222222", zorder=1, linewidths=0, rasterized=True)
        ax.scatter(ts, ys, s=0.3, color=col, zorder=3, linewidths=0, rasterized=True)
        ax.set_xlabel(r"Time [$\mathrm{\mu s}$]"); ax.set_ylabel(yl); ax.set_ylim(ylim[0], ylim[1] * 1.6); ax.set_xticks([0, 5000, 10000])
        ax.grid(linestyle="dotted", linewidth=0.4, alpha=0.6); leg(ax, ncol=2, loc="upper right", columnspacing=0.8)
        fig.savefig(os.path.join(a.out, name + ".pdf"), dpi=600); plt.close(fig)
    fig, ax = plt.subplots(figsize=(2.53, 2.2), constrained_layout=True)
    for x in (ax, ax.inset_axes([0.72, 0.08, 0.26, 0.66])):
        x.scatter(em, pm, s=5, color="#222222", zorder=1, linewidths=0, rasterized=True)
        x.scatter(es, ps, s=0.2, color=col, zorder=3, linewidths=0, rasterized=True)
        x.grid(linestyle="dotted", linewidth=0.4, alpha=0.6)
    ins = ax.child_axes[0]; ins.set_xlim(-5, 55); ins.set_ylim(-10, 17); ins.tick_params(labelsize=8, pad=1.5, length=2)
    ax.indicate_inset_zoom(ins, edgecolor="black", linewidth=0.6)
    ax.set_xlim(-500, 500); ax.set_ylim(-50, 42)
    ax.set_xlabel("Electric field [kV/cm]"); ax.set_ylabel(r"Polarization [$\mathrm{\mu C/cm^2}$]")
    leg(ax, loc="upper left")
    fig.savefig(os.path.join(a.out, "E-P.pdf"), dpi=600); plt.close(fig)
    print("written: %s/{T-E,T-P,E-P}.pdf" % a.out)


def nn(a):
    # Drawn at the printed size (the full text width, 5.5 in).
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                         "axes.linewidth": 0.6, "pdf.fonttype": 42})
    Q = np.loadtxt(a.charge or os.path.join(a.run, "output", "charge.csv"), delimiter=",")        # [input image, label]
    img = np.load(a.images or os.path.join(a.run, "operation_images.npy")).reshape(10, 28, 28)
    fig = plt.figure(figsize=(5.5, 3.5))
    gs = fig.add_gridspec(6, 9, width_ratios=[0.8, 0.5, 2.6, 0.5, 0.25, 0.8, 0.5, 2.6, 0.5], height_ratios=[0.2, 1, 1, 1, 1, 1],
                          hspace=0.42, wspace=0.0, left=0.005, right=0.995, top=0.955, bottom=0.10)
    for c in (0, 5):
        for k, t in ((0, "IN"), (3, "OUT")):
            ax = fig.add_subplot(gs[0, c + k]); ax.axis("off")
            ax.text(0.5, 0.0, t, ha="center", va="bottom", fontsize=10, fontweight="bold")
    for d in range(10):
        r, c = 1 + d % 5, 5 * (d // 5)
        ax = fig.add_subplot(gs[r, c]); ax.imshow(img[d], cmap="gray", vmin=0, vmax=255); ax.axis("off")
        ax = fig.add_subplot(gs[r, c + 2])
        bars = ax.bar(range(10), Q[d] * 1e6, width=0.6, color="lightsteelblue")
        bars[int(Q[d].argmax())].set_color("steelblue")
        ax.set_xticks(range(10)); ax.set_ylabel(r"Q [$\mathrm{\mu C}$]", labelpad=2)
        ax.tick_params(length=2, pad=1.5)
        if d % 5 == 4: ax.set_xlabel("Label", labelpad=1)
        else: ax.set_xticklabels([])
        ax = fig.add_subplot(gs[r, c + 3]); ax.axis("off")
        ax.text(0.5, 0.5, str(int(Q[d].argmax())), ha="center", va="center", fontsize=16, color="#1f5582")
    os.makedirs(a.out, exist_ok=True)
    fig.savefig(os.path.join(a.out, "MNIST_result.pdf")); plt.close(fig)
    print("written: %s/MNIST_result.pdf" % a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("single"); p.add_argument("--sim", required=True); p.add_argument("--meas", required=True); p.add_argument("--out", default="figs")
    p = sub.add_parser("nn"); p.add_argument("--run"); p.add_argument("--charge"); p.add_argument("--images"); p.add_argument("--out", default="figs")
    a = ap.parse_args()
    single(a) if a.cmd == "single" else nn(a)
