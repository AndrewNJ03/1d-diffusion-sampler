"""
make_figures.py: figures for the Hw4 progress talk from the study pickles.

  fig_reference.png   6D FOM reference: per-chain marginals + R-hat (chain agreement)
  fig_accuracy.png    KL(ref || surrogate) vs N and vs FOM time (2D); emulator RMSE vs N (6D)
  fig_coverage.png    90 % coverage vs N (2D, R datasets) + SBC histograms at one N

Colors: GP slot 1 blue, GE-GP slot 2 orange, FOM dark gray; likelihood by line
style (dashed = mean-only, solid = s^2-aware).
"""

import os
import sys
import pickle

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: E402,F401

sys.path.insert(0, os.path.dirname(__file__))
from uq_setup import OUT_ROOT, TEX, SIGMA_J0  # noqa: E402

C = {"gp": "#2a78d6", "ge": "#eb6834", "fom": "#3d3d3a"}
LBL = {"gp": "GP", "ge": "GE-GP"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
    "legend.frameon": False, "savefig.dpi": 200, "figure.facecolor": "white",
})
FIG = os.path.join(OUT_ROOT, "figures")


def _timing():
    p = os.path.join(OUT_ROOT, "timing.pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


# ------------------------------------------------------------------ #

def fig_reference():
    p = os.path.join(OUT_ROOT, "reference_6d_long", "reference_6d.pkl")
    if not os.path.exists(p):
        return
    R = pickle.load(open(p, "rb"))
    ch = np.array([r["z"] for r in R["res"]])
    m = ch.shape[0]
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.2))
    shades = plt.cm.Greys(np.linspace(0.45, 0.9, m))
    for j, ax in enumerate(axes.ravel()):
        if j >= ch.shape[2]:
            ax.axis("off")
            ax.text(0.0, 0.5, f"{m} chains, dispersed prior starts\n"
                    f"{ch.shape[1]} draws each after warmup\n"
                    f"accepted only if every $\\hat R$ < 1.05\n\n"
                    f"converged: {'yes' if R['converged'] else 'NO'}",
                    fontsize=13, va="center", color=INK)
            continue
        lo, hi = np.quantile(ch[:, :, j], [0.001, 0.999])
        bins = np.linspace(lo, hi, 40)
        for c in range(m):
            h, e = np.histogram(ch[c, :, j], bins=bins, density=True)
            ax.plot(0.5 * (e[1:] + e[:-1]), h, color=shades[c], lw=1.2)
        ax.axvline(R["z_true"][j], color="#e34948", lw=1.5, ls=":")
        rh = R["rows"][j]["rhat"]
        ax.set_title(f"{TEX[j]}   $\\hat R$ = {rh:.2f}", color=INK if rh < 1.05 else "#b3261e", fontsize=13)
        ax.set_yticks([])
        ax.grid(False)
    fig.suptitle("FOM reference posterior: one line per chain (red dotted = truth)", fontsize=14, color=INK)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_reference.png"))
    plt.close()


def _load2d():
    p = os.path.join(OUT_ROOT, "study_2d", "study_2d.pkl")
    return pickle.load(open(p, "rb")) if os.path.exists(p) else None


def fig_accuracy():
    D = _load2d()
    A = None
    pa = os.path.join(OUT_ROOT, "surrogate_6d", "part_a.pkl")
    if os.path.exists(pa):
        A = pickle.load(open(pa, "rb"))
    T = _timing()
    ncol = 2 + (A is not None)
    fig, axes = plt.subplots(1, ncol, figsize=(5.2 * ncol, 4.4))
    if D is not None:
        Ns = np.array(D["N_LIST"])
        t_val, t_grad = (T["t_val"], T["t_grad"]) if T else (D["t_val"], D["t_grad"])
        for kind in ("gp", "ge"):
            for lik, ls in (("mean", "--"), ("s2", "-")):
                kl = np.array([[D["res0"].get(f"{kind}|N{N}|r{r}|{lik}", {}).get("kl", np.nan)
                                for r in range(3)] for N in Ns])
                med = np.nanmedian(kl, axis=1)
                cost = Ns * (t_grad if kind == "ge" else t_val)
                lab = f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}"
                for ax, x in ((axes[0], Ns), (axes[1], cost)):
                    ax.plot(x, np.maximum(med, 1e-5), ls=ls, color=C[kind], marker="o", ms=6, label=lab)
                    if lik == "s2":
                        ax.fill_between(x, np.maximum(np.nanmin(kl, 1), 1e-5), np.maximum(np.nanmax(kl, 1), 1e-5),
                                        color=C[kind], alpha=0.12, lw=0)
        for ax in axes[:2]:
            ax.set_xscale("log"); ax.set_yscale("log")
            ax.axhline(0.01, color=MUTED, lw=1, ls=":")
            ax.set_ylabel("KL(reference ‖ surrogate)")
        axes[0].text(Ns[-1], 0.012, "KL = 0.01", color=MUTED, fontsize=10, ha="right")
        axes[0].set_xlabel("training points N")
        axes[1].set_xlabel("FOM time for training data [s]")
        axes[1].xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axes[0].set_title("2D: posterior error vs N", color=INK)
        axes[1].set_title("2D: posterior error vs FOM cost", color=INK)
        axes[0].legend(fontsize=9.5)
    if A is not None:
        ax = axes[2]
        for kind in ("gp", "ge"):
            rec = [r for r in A["info"] if r["kind"] == kind]
            ax.plot([r["N"] for r in rec], [r["rmse"] for r in rec], color=C[kind], marker="o", ms=6, label=LBL[kind])
        ax.axhline(0.0104, color=MUTED, lw=1, ls=":")
        ax.text(10, 0.0115, "data noise σ = 0.0104", color=MUTED, fontsize=10)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("training points N"); ax.set_ylabel("RMSE of log current (prior draws)")
        ax.set_title("6D: emulator error vs N", color=INK)
        ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_accuracy.png"))
    plt.close()


def fig_coverage(N_sbc=20):
    D = _load2d()
    if D is None:
        return
    th, res = D["thetas"], D["res"]
    R = len(th)
    Ns = np.array(D["N_LIST"])
    band = 1.96 * np.sqrt(0.9 * 0.1 / R)

    def cov(meth):
        return np.mean([[res[r][meth]["lo90"][j] <= th[r][j] <= res[r][meth]["hi90"][j] for j in range(2)]
                        for r in range(R)], axis=0)

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw=dict(width_ratios=[1, 1, 1.05]))
    cf = cov("FOM")
    for j, ax in enumerate(axes[:2]):
        ax.axhspan(0.9 - band, 0.9 + band, color=GRID, alpha=0.9, lw=0)
        ax.axhline(0.9, color=MUTED, lw=1)
        ax.axhline(cf[j], color=C["fom"], lw=1.5, ls="-.", label=f"FOM posterior ({cf[j]:.2f})")
        for kind in ("gp", "ge"):
            for lik, ls in (("mean", "--"), ("s2", "-")):
                y = [cov(f"{kind}|N{N}|r0|{lik}")[j] for N in Ns]
                ax.plot(Ns, y, ls=ls, color=C[kind], marker="o", ms=6,
                        label=f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}")
        ax.set_xscale("log"); ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("training points N"); ax.set_ylabel("coverage of 90 % interval")
        ax.set_title(f"{TEX[[0, 3][j]]}: coverage over {R} datasets", color=INK)
    axes[0].legend(fontsize=9, loc="lower right")
    # SBC: PIT of the truth (uniform if calibrated)
    ax = axes[2]
    bins = np.linspace(0, 1, 11)
    for kind, lik, ls in (("gp", "mean", "--"), ("gp", "s2", "-"), ("ge", "s2", "-")):
        pit = np.concatenate([[res[r][f"{kind}|N{N_sbc}|r0|{lik}"]["cdf"][j] for r in range(R)] for j in range(2)])
        h, _ = np.histogram(pit, bins=bins)
        ax.step(bins, np.append(h, h[-1]), where="post", color=C[kind], ls=ls,
                label=f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}")
    pit = np.concatenate([[res[r]["FOM"]["cdf"][j] for r in range(R)] for j in range(2)])
    h, _ = np.histogram(pit, bins=bins)
    ax.step(bins, np.append(h, h[-1]), where="post", color=C["fom"], ls="-.", label="FOM")
    ax.axhline(2 * R / 10, color=MUTED, lw=1)
    ax.set_xlabel("posterior CDF at the truth (SBC rank / L)"); ax.set_ylabel("count (both parameters)")
    ax.set_title(f"SBC ranks at N = {N_sbc} (flat = calibrated)", color=INK)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_coverage.png"))
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_reference()
    fig_accuracy()
    fig_coverage()
    print("figures in", FIG)
