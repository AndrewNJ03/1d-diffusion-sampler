"""
report_figures.py: figures and a numbers summary for the NUEN 647 final report
(final_report/figures/). Reads the study pickles in OUT_ROOT; computes nothing new.

  fig_angle_sensitivity.png   copy of output_graphs_inverse/angle_sensitivity.png
  fig_reference.png           6D FOM reference, per-chain marginals + R-hat
  fig_2d_accuracy.png         2D KL(ref || surrogate) vs N and vs FOM training time
  fig_calib_v2.png            S16 bias, FOM ranks, 2D coverage vs N
  fig_6d_emulator.png         6D RMSE and z-rms vs N (3 LHS designs per N)
  fig_6d_w1.png               6D max marginal W1 / prior width vs N
  fig_6d_coverage.png         6D 90 % coverage per method (all coverage batches pooled)

Sampler comparison figures come from sampler_comparison.py.

Run:  python3 report_figures.py
"""

import os
import sys
import glob
import shutil
import pickle
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_figures as mf  # noqa: E402
from make_figures import C, LBL, INK, MUTED, GRID, _load2d, _w1_rows, _n_axis  # noqa: E402
from uq_setup import OUT_ROOT, TEX  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "final_report", "figures")
RC = {"font.size": 15, "axes.titlesize": 16, "legend.fontsize": 12.5}
LIK = {"mean": "mean-only", "s2": "$s^2$-aware"}


def fig_2d_accuracy():
    D = _load2d("study_2d_v2")
    Ns = np.array(D["N_LIST"])
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for kind in ("gp", "ge"):
            for lik, ls in (("mean", "--"), ("s2", "-")):
                kl = np.array([[D["res0"][f"{kind}|N{N}|r{r}|{lik}"]["kl"] for r in range(3)] for N in Ns])
                kl = np.maximum(kl, 1e-5)
                cost = Ns * (D["t_grad"] if kind == "ge" else D["t_val"])
                for ax, x in ((axes[0], Ns), (axes[1], cost)):
                    ax.plot(x, np.median(kl, 1), ls=ls, color=C[kind], marker="o", ms=7,
                            label=f"{LBL[kind]}, {LIK[lik]}")
                    if lik == "s2":
                        ax.fill_between(x, kl.min(1), kl.max(1), color=C[kind], alpha=0.13, lw=0)
        for ax in axes:
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.axhline(0.01, color=MUTED, lw=1, ls=":")
            ax.set_ylabel("KL(reference ‖ surrogate)")
        _n_axis(axes[0], Ns)
        axes[0].set_xlabel("training transport solves, N")
        axes[1].set_xlabel("FOM time to make the training data [s]")
        axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[0].set_title("Posterior error vs N", color=INK)
        axes[1].set_title("Posterior error vs FOM cost", color=INK)
        axes[0].legend(loc="lower left", fontsize=11.5)
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "fig_2d_accuracy.png"), dpi=200)
        plt.close()


def fig_6d_emulator():
    rows = pickle.load(open(os.path.join(OUT_ROOT, "surrogate_6d", "part_a_designs.pkl"), "rb"))
    g = defaultdict(list)
    for r in rows:
        g[(r["kind"], r["N"])].append(r)
    Ns = sorted({r["N"] for r in rows})
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for kind in ("gp", "ge"):
            for ax, key in ((axes[0], "rmse"), (axes[1], "zrms")):
                v = np.array([[r[key] for r in g[(kind, N)]] for N in Ns])
                med = np.median(v, 1)
                ax.errorbar(Ns, med, yerr=[med - v.min(1), v.max(1) - med], color=C[kind], marker="o", ms=7,
                            capsize=4, lw=2.2, label=LBL[kind])
        axes[0].axhline(0.0104, color=MUTED, lw=1, ls=":")
        axes[0].text(Ns[0], 0.0115, "data noise σ = 0.0104", color=MUTED, fontsize=12)
        axes[1].axhline(1.0, color=MUTED, lw=1, ls=":")
        axes[1].text(Ns[-1], 1.05, "calibrated (z-rms = 1)", color=MUTED, fontsize=12, ha="right")
        for ax in axes:
            ax.set_xscale("log"); _n_axis(ax, Ns)
            ax.set_xlabel("training transport solves, N")
        axes[0].set_yscale("log")
        axes[0].set_ylabel("RMSE of log current")
        axes[1].set_ylabel("z-rms = rms(error / s)")
        axes[1].set_ylim(0.8, 9)
        axes[1].set_yscale("log")
        axes[1].set_yticks([1, 2, 3, 5, 8], ["1", "2", "3", "5", "8"])
        axes[1].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[0].set_title("6D emulator error (500 prior draws)", color=INK)
        axes[1].set_title("6D predictive variance: too small if > 1", color=INK)
        axes[0].legend(loc="upper right")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "fig_6d_emulator.png"), dpi=200)
        plt.close()


def fig_6d_w1():
    rows = _w1_rows()
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(8, 5.2))
        for kind in ("gp", "ge"):
            for uv, ls in ((False, "--"), (True, "-")):
                rr = sorted([r for (k, u), r in rows.items() if k.startswith(kind) and u == uv],
                            key=lambda r: int(r["key"].split("N")[1]))
                x = [int(r["key"].split("N")[1]) for r in rr]
                ax.plot(x, [r["w1max"] for r in rr], ls=ls, color=C[kind], marker="o", ms=7,
                        label=f"{LBL[kind]}, {LIK['s2' if uv else 'mean']}")
                for xi, r in zip(x, rr):
                    if r["rhat"].max() >= 1.05:
                        ax.plot(xi, r["w1max"], "o", ms=14, mfc="none", mec=MUTED, mew=1.3)
        ax.plot([], [], "o", ms=12, mfc="none", mec=MUTED, label="surrogate chains: max $\\hat R$ ≥ 1.05")
        ax.set_xscale("log"); ax.set_yscale("log"); _n_axis(ax, [10, 20, 40, 80, 160])
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("training transport solves, N")
        ax.set_ylabel("max marginal W1 / prior width")
        ax.set_title("6D + beam: surrogate vs HMC reference posterior", color=INK)
        ax.legend(fontsize=11, loc="lower left")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "fig_6d_w1.png"), dpi=200)
        plt.close()


def coverage_6d_table():
    files = sorted(glob.glob(os.path.join(OUT_ROOT, "coverage_6d", "coverage_6d_s*.pkl")))
    hit, ok, conv_hit = defaultdict(list), defaultdict(int), defaultdict(list)
    R = 0
    for f in files:
        P = pickle.load(open(f, "rb"))
        meths = list(dict.fromkeys(m for _, m in P["res"]))
        for r in range(P["R"]):
            zt = P["z_true"][r]
            for m in meths:
                q = P["res"][(r, m)]
                h = (q["q05"] <= zt) & (zt <= q["q95"])
                hit[m].append(h)
                if q["rhat"] < 1.05:
                    ok[m] += 1
                    conv_hit[m].append(h)
        R += P["R"]
    return {m: dict(cov=np.mean(hit[m], 0), n_ok=ok[m], cov_conv=(np.mean(conv_hit[m], 0) if conv_hit[m] else None))
            for m in hit}, R, len(files)


def fig_6d_coverage():
    T, R, nb = coverage_6d_table()
    order = ["FOM", "FOM-disc", "gp|N80|mean", "gp|N80|s2", "ge|N80|mean", "ge|N80|s2"]
    names = ["FOM\ni.i.d.", "FOM\nbias+cov", "GP\nmean-only", "GP\n$s^2$-aware", "GE-GP\nmean-only",
             "GE-GP\n$s^2$-aware"]
    cols = [C["fom"], C["fom"], C["gp"], C["gp"], C["ge"], C["ge"]]
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(10, 5.0))
        band = 1.96 * np.sqrt(0.09 / R)
        ax.axhspan(0.9 - band, 0.9 + band, color=GRID, alpha=0.9, lw=0)
        ax.axhline(0.9, color=MUTED, lw=1.2)
        for i, m in enumerate(order):
            c = T[m]["cov"]
            ax.bar(i, c.mean(), color=cols[i], alpha=0.35 if "mean" in m or m == "FOM" else 0.85, width=0.65)
            ax.plot(np.full(7, i) + np.linspace(-0.22, 0.22, 7), c, "o", color=INK, ms=4)
            ax.text(i, 0.34, f"$\\hat R$<1.05\n{T[m]['n_ok']}/{R}", ha="center", fontsize=11, color=INK,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.9))
        ax.set_xticks(range(len(order)), names, fontsize=12.5)
        ax.set_ylim(0.3, 1.02)
        ax.set_ylabel("coverage of 90 % interval")
        ax.set_title(f"6D coverage over {R} datasets, N = 80 (bars: mean of 7 parameters; dots: each)",
                     color=INK, fontsize=14)
        ax.grid(axis="x")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "fig_6d_coverage.png"), dpi=200)
        plt.close()


def numbers():
    """Print every number the report quotes, straight from the pickles."""
    D = _load2d("study_2d_v2")
    B = _load2d("study_2d_v3_disc")
    print(f"timing (idle): {1e3 * D['t_val']:.2f} ms, {1e3 * D['t_grad']:.2f} ms, ratio {D['t_grad'] / D['t_val']:.2f}")
    print("\n2D KL (median [min, max] over 3 designs)")
    for kind in ("gp", "ge"):
        for lik in ("mean", "s2"):
            s = []
            for N in D["N_LIST"]:
                kl = [D["res0"][f"{kind}|N{N}|r{r}|{lik}"]["kl"] for r in range(3)]
                s.append(f"N{N}: {np.median(kl):.2g} [{min(kl):.2g},{max(kl):.2g}]")
            print(f"  {kind} {lik:4s} " + "  ".join(s))
    print("\n2D coverage (disc noise model, 200 datasets)  [Sigma_t,S, c_S]")
    th = B["thetas"]
    for m in ["disc:FOM"] + [f"disc:{k}|N{N}|r0|{l}" for k in ("gp", "ge") for N in B["N_LIST"] for l in ("mean", "s2")]:
        c = np.mean([[B["res"][r][m]["lo90"][j] <= th[r][j] <= B["res"][r][m]["hi90"][j] for j in range(2)]
                     for r in range(len(th))], 0)
        print(f"  {m:24s} {c[0]:.3f} {c[1]:.3f}  mean {c.mean():.3f}")
    A = _load2d("study_2d_v2")
    for key, lab in (("FOM", "iid"), ):
        th2 = A["thetas"]
        c = np.mean([[A["res"][r][key]["lo90"][j] <= th2[r][j] <= A["res"][r][key]["hi90"][j] for j in range(2)]
                     for r in range(len(th2))], 0)
        print(f"  FOM iid noise model coverage {c}")
    from scipy.stats import kstest
    for res, key, lab in ((A["res"], "FOM", "iid"), (B["res"], "disc:FOM", "disc")):
        for j in range(2):
            pit = np.array([res[r][key]["cdf"][j] for r in range(len(th))])
            print(f"  PIT {lab} param {j}: mean {pit.mean():.2f}  KS p {kstest(pit, 'uniform').pvalue:.2g}")
    rows = pickle.load(open(os.path.join(OUT_ROOT, "surrogate_6d", "part_a_designs.pkl"), "rb"))
    g = defaultdict(list)
    for r in rows:
        g[(r["kind"], r["N"])].append(r)
    print("\n6D emulator: median RMSE [min,max], median z-rms, median fit time")
    for k in sorted(g):
        v = np.array([r["rmse"] for r in g[k]])
        z = np.array([r["zrms"] for r in g[k]])
        print(f"  {k[0]} N{k[1]:4d}  {np.median(v):.3g} [{v.min():.3g},{v.max():.3g}]  z {np.median(z):.2f}"
              f"  fit {np.median([r['fit_time'] for r in g[k]]):.1f}s")
    print("\n6D W1 (max over 7 / prior width), max R-hat, truth in 90 %, long-chain flag")
    for (k, uv), r in sorted(_w1_rows().items(), key=lambda kv: (kv[0][0][:2], int(kv[0][0].split('N')[1]), kv[0][1])):
        print(f"  {k:8s} {'s2' if uv else 'mean':4s} W1 {r['w1max']:.3f}  argmax {TEX[int(np.argmax(r['w1']))]:16s}"
              f" R-hat {r['rhat'].max():.3f}  cover {sum(r['cover'])}/7  long={r['long']}")
    T, R, nb = coverage_6d_table()
    print(f"\n6D coverage, {nb} batches, R = {R}")
    for m, t in T.items():
        cc = "" if t["cov_conv"] is None else f"  converged-only mean {t['cov_conv'].mean():.2f}"
        print(f"  {m:13s} " + " ".join(f"{c:.2f}" for c in t["cov"]) + f"  mean {t['cov'].mean():.2f}"
              f"  R-hat ok {t['n_ok']}/{R}{cc}")
    ref = pickle.load(open(os.path.join(OUT_ROOT, "reference_6d_long", "reference_6d.pkl"), "rb"))
    print("\nreference_6d_long")
    for rw in ref["rows"]:
        print(f"  {rw['name']:10s} R-hat {rw['rhat']:.3f}  ESS bulk {rw['ess_bulk']:.0f} tail {rw['ess_tail']:.0f}")
    print("  divergences", [r["divergences"] for r in ref["res"]], " accept", [round(r["accept"], 2) for r in ref["res"]])
    print("  grad evals per chain", [r["n_grad"] for r in ref["res"]])
    z = np.vstack([r["z"] for r in ref["res"]])
    q = np.quantile(z, [0.05, 0.5, 0.95], 0)
    for j, n in enumerate(ref["names"]):
        print(f"  {n:10s} truth {ref['z_true'][j]:.3f}  median {q[1, j]:.3f}  90% [{q[0, j]:.3f}, {q[2, j]:.3f}]")


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    mf.FIG = FIG
    shutil.copy(os.path.join(HERE, "output_graphs_inverse", "angle_sensitivity.png"),
                os.path.join(FIG, "fig_angle_sensitivity.png"))
    mf.fig_reference()
    mf.fig_calib_v2()
    fig_2d_accuracy()
    fig_6d_emulator()
    fig_6d_w1()
    fig_6d_coverage()
    numbers()
    print("figures in", FIG)
