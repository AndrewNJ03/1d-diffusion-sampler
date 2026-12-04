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


def _load2d(name="study_2d_v2"):
    p = os.path.join(OUT_ROOT, name, "study_2d.pkl")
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
        t_val, t_grad = D["t_val"], D["t_grad"]     # measured on an idle machine at the start of the run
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


def fig_coverage(N_sbc=20, name="study_2d_v3_disc", pre="disc:", fname="fig_coverage.png"):
    D = _load2d(name)
    if D is None:
        return
    th, res = D["thetas"], D["res"]
    R = len(th)
    Ns = np.array(D["N_LIST"])
    band = 1.96 * np.sqrt(0.9 * 0.1 / R)

    def cov(meth):
        meth = pre + meth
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
        pit = np.concatenate([[res[r][f"{pre}{kind}|N{N_sbc}|r0|{lik}"]["cdf"][j] for r in range(R)] for j in range(2)])
        h, _ = np.histogram(pit, bins=bins)
        ax.step(bins, np.append(h, h[-1]), where="post", color=C[kind], ls=ls,
                label=f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}")
    pit = np.concatenate([[res[r][pre + "FOM"]["cdf"][j] for r in range(R)] for j in range(2)])
    h, _ = np.histogram(pit, bins=bins)
    ax.step(bins, np.append(h, h[-1]), where="post", color=C["fom"], ls="-.", label="FOM")
    ax.axhline(2 * R / 10, color=MUTED, lw=1)
    ax.set_xlabel("posterior CDF at the truth (SBC rank / L)"); ax.set_ylabel("count (both parameters)")
    ax.set_title(f"SBC ranks at N = {N_sbc} (flat = calibrated)", color=INK)
    ax.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, fname))
    plt.close()


def fig_model_error():
    """Why the discrepancy model matters: coherent per-output bias, and FOM SBC ranks before/after."""
    A, B = _load2d("study_2d_v2"), _load2d("study_2d_v3_disc")
    if A is None or B is None or B.get("disc") is None:
        return
    Dd = B["disc"]["samples"]                     # data model - inference model, log units
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.6), gridspec_kw=dict(width_ratios=[1.25, 1]))
    ax = axes[0]
    ang = ["0°", "30°", "45°", "60°", "70°", "80°"]
    x = np.arange(6)
    for f, (lab, col, off) in enumerate((("reflected $J_L$", C["gp"], -0.17), ("transmitted $J_R$", C["ge"], 0.17))):
        mu, sd = 100 * Dd[:, f::2].mean(0), 100 * Dd[:, f::2].std(0)
        ax.errorbar(x + off, mu, yerr=sd, fmt="o", color=col, ms=8, capsize=4, lw=2, label=lab)
    ax.axhline(0, color=MUTED, lw=1)
    ax.axhspan(-0.3, 0.3, color=GRID, alpha=0.6, lw=0)
    ax.text(5.45, 0.24, "old i.i.d. allowance ±0.3 %", ha="right", color=MUTED, fontsize=10)
    ax.set_xticks(x, ang); ax.set_xlabel("beam angle")
    ax.set_ylabel("fine − S16 model [% of current]")
    ax.set_title("Discretization error is a coherent bias, not noise", color=INK)
    ax.legend(fontsize=10, loc="lower left")
    ax = axes[1]
    R = len(A["thetas"])
    bins = np.linspace(0, 1, 11)
    for res, key, ls, lab in ((A["res"], "FOM", "--", "i.i.d. σ_model"), (B["res"], "disc:FOM", "-", "bias + covariance")):
        pit = np.concatenate([[res[r][key]["cdf"][j] for r in range(R)] for j in range(2)])
        h, _ = np.histogram(pit, bins=bins)
        ax.step(bins, np.append(h, h[-1]), where="post", color=C["fom"], ls=ls, lw=2.2, label=lab)
    ax.axhline(2 * R / 10, color=MUTED, lw=1)
    ax.set_xlabel("posterior CDF at the truth"); ax.set_ylabel("count (both parameters)")
    ax.set_title(f"FOM posterior ranks, {R} datasets (flat = calibrated)", color=INK)
    ax.legend(fontsize=10, loc="upper left")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_model_error.png"))
    plt.close()


def fig_6d_posteriors():
    p = os.path.join(OUT_ROOT, "surrogate_6d", "part_b.pkl")
    if not os.path.exists(p):
        return
    Bp = pickle.load(open(p, "rb"))
    rows = Bp["rows"]
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for kind in ("gp", "ge"):
        for uv, ls in ((False, "--"), (True, "-")):
            rr = sorted([r for r in rows if r["key"].startswith(kind) and r["use_var"] == uv],
                        key=lambda r: int(r["key"].split("N")[1]))
            ax.plot([int(r["key"].split("N")[1]) for r in rr], [r["w1max"] for r in rr], ls=ls, color=C[kind],
                    marker="o", ms=6, label=f"{LBL[kind]}, {'s$^2$-aware' if uv else 'mean-only'}")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("training points N"); ax.set_ylabel("max marginal W1 / prior width")
    ax.set_title("6D: surrogate posterior vs converged FOM reference", color=INK)
    ax.legend(fontsize=9.5)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_6d_posteriors.png"))
    plt.close()


# ------------------------------------------------------------------ #
# Talk v2 composites                                                 #
# ------------------------------------------------------------------ #

def _n_axis(ax, Ns):
    ax.set_xticks(list(Ns), [str(int(n)) for n in Ns])
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def _w1_rows():
    """6D posterior W1 rows: reference-length chains where available (part_b_long), else short."""
    d = os.path.join(OUT_ROOT, "surrogate_6d")
    rows = {}
    import glob
    longs = sorted(glob.glob(os.path.join(d, "part_b_long*.pkl")))
    for p in [os.path.join(d, "part_b.pkl")] + longs:
        if os.path.exists(p):
            is_long = os.path.basename(p).startswith("part_b_long")
            for r in pickle.load(open(p, "rb"))["rows"]:
                k = (r["key"], r["use_var"])
                # a long run replaces the short one only if its chains agree at least as well
                # (long GE-GP s^2 runs can have chains stuck in spurious prior-corner modes)
                if k in rows and is_long and r["rhat"].max() > rows[k]["rhat"].max():
                    rows[k]["long_rejected"] = dict(w1max=r["w1max"], rhat=r["rhat"].max())
                    continue
                rows[k] = dict(r, long=is_long)
    return rows


def fig_cost_v2():
    D = _load2d("study_2d_v2")
    rows = _w1_rows()
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.0))
    Ns = np.array(D["N_LIST"])
    ax = axes[0]
    for kind in ("gp", "ge"):
        for lik, ls in (("mean", "--"), ("s2", "-")):
            kl = np.array([[D["res0"].get(f"{kind}|N{N}|r{r}|{lik}", {}).get("kl", np.nan) for r in range(3)] for N in Ns])
            ax.plot(Ns, np.maximum(np.nanmedian(kl, 1), 1e-5), ls=ls, color=C[kind], marker="o", ms=7,
                    label=f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}")
    ax.axhline(0.01, color=MUTED, lw=1, ls=":")
    ax.text(Ns[-1], 0.012, "KL = 0.01", color=MUTED, fontsize=11, ha="right")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("transport solves for training (N)"); ax.set_ylabel("KL(reference ‖ surrogate)")
    ax.set_title("2 parameters: exact grid posterior", color=INK)
    _n_axis(ax, Ns)
    ax.legend(fontsize=10.5)
    ax = axes[1]
    for kind in ("gp", "ge"):
        for uv, ls in ((False, "--"), (True, "-")):
            rr = sorted([r for (k, u), r in rows.items() if k.startswith(kind) and u == uv],
                        key=lambda r: int(r["key"].split("N")[1]))
            x = [int(r["key"].split("N")[1]) for r in rr]
            ax.plot(x, [r["w1max"] for r in rr], ls=ls, color=C[kind], marker="o", ms=7,
                    label=f"{LBL[kind]}, {'$s^2$-aware' if uv else 'mean-only'}")
            for xi, r in zip(x, rr):
                if r["rhat"].max() >= 1.05:
                    ax.plot(xi, r["w1max"], "o", ms=13, mfc="none", mec=MUTED, mew=1.2)
    ax.plot([], [], "o", ms=11, mfc="none", mec=MUTED, label="R̂ ≥ 1.05 (not yet accepted)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("transport solves for training (N)"); ax.set_ylabel("max marginal W1 / prior width")
    ax.set_title("6 parameters + beam: vs converged HMC reference", color=INK)
    _n_axis(ax, [10, 20, 40, 80, 160])
    ax.legend(fontsize=10.5, loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_cost_v2.png"))
    plt.close()


def fig_calib_v2():
    A, B = _load2d("study_2d_v2"), _load2d("study_2d_v3_disc")
    Dd = B["disc"]["samples"]
    R = len(A["thetas"])
    th = A["thetas"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    ax = axes[0]
    x = np.arange(6)
    for f, (lab, col, off) in enumerate((("reflected $J_L$", C["gp"], -0.17), ("transmitted $J_R$", C["ge"], 0.17))):
        ax.errorbar(x + off, 100 * Dd[:, f::2].mean(0), yerr=100 * Dd[:, f::2].std(0), fmt="o", color=col, ms=8,
                    capsize=4, lw=2, label=lab)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xticks(x, ["0°", "30°", "45°", "60°", "70°", "80°"]); ax.set_xlabel("beam angle")
    ax.set_ylabel("fine − S16 model [% of current]")
    ax.set_title("S16 error is a coherent bias", color=INK)
    ax.legend(fontsize=10.5, loc="lower left")
    ax = axes[1]
    bins = np.linspace(0, 1, 11)
    for res, key, ls, lab in ((A["res"], "FOM", "--", "i.i.d. σ_model"), (B["res"], "disc:FOM", "-", "bias + covariance")):
        pit = np.concatenate([[res[r][key]["cdf"][j] for r in range(R)] for j in range(2)])
        h, _ = np.histogram(pit, bins=bins)
        ax.step(bins, np.append(h, h[-1]), where="post", color=C["fom"], ls=ls, lw=2.2, label=lab)
    ax.axhline(2 * R / 10, color=MUTED, lw=1)
    ax.set_xlabel("posterior CDF at the truth"); ax.set_ylabel("count")
    ax.set_title(f"FOM ranks, {R} datasets (flat = calibrated)", color=INK)
    ax.legend(fontsize=10.5, loc="upper left")
    ax = axes[2]
    Ns = np.array(B["N_LIST"])
    band = 1.96 * np.sqrt(0.09 / R)
    ax.axhspan(0.9 - band, 0.9 + band, color=GRID, alpha=0.9, lw=0)
    ax.axhline(0.9, color=MUTED, lw=1)

    def cov(res, m):
        return np.mean([[res[r][m]["lo90"][j] <= th[r][j] <= res[r][m]["hi90"][j] for j in range(2)]
                        for r in range(R)])
    ax.axhline(cov(B["res"], "disc:FOM"), color=C["fom"], ls="-.", lw=1.5, label="FOM")
    for kind in ("gp", "ge"):
        for lik, ls in (("mean", "--"), ("s2", "-")):
            ax.plot(Ns, [cov(B["res"], f"disc:{kind}|N{N}|r0|{lik}") for N in Ns], ls=ls, color=C[kind],
                    marker="o", ms=7, label=f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}")
    ax.set_xscale("log"); ax.set_ylim(0.25, 1.0)
    ax.set_xlabel("transport solves for training (N)"); ax.set_ylabel("90 % interval coverage (both params)")
    ax.set_title(f"2-parameter coverage, {R} datasets", color=INK)
    _n_axis(ax, Ns)
    ax.legend(fontsize=9.5, loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG, "fig_calib_v2.png"))
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG, exist_ok=True)
    fig_reference()
    fig_accuracy()
    fig_coverage()
    fig_model_error()
    fig_6d_posteriors()
    fig_cost_v2()
    fig_calib_v2()
    print("figures in", FIG)


def fig_status():
    """Elevator-pitch status slide: 2D KL vs N, 6D W1 vs N, FOM ranks before/after the bias model."""
    D, B = _load2d("study_2d_v2"), _load2d("study_2d_v3_disc")
    rows = _w1_rows()
    with plt.rc_context({"font.size": 15, "axes.titlesize": 16.5, "legend.fontsize": 12.5}):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5.0))
        ax = axes[0]
        Ns = np.array(D["N_LIST"])
        for kind in ("gp", "ge"):
            for lik, ls in (("mean", "--"), ("s2", "-")):
                kl = np.array([[D["res0"].get(f"{kind}|N{N}|r{r}|{lik}", {}).get("kl", np.nan) for r in range(3)]
                               for N in Ns])
                ax.plot(Ns, np.maximum(np.nanmedian(kl, 1), 1e-5), ls=ls, color=C[kind], marker="o", ms=7,
                        label=f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}")
        ax.axhline(0.01, color=MUTED, lw=1, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); _n_axis(ax, Ns)
        ax.set_xlabel("training solves N"); ax.set_ylabel("KL(reference ‖ surrogate)")
        ax.set_title("2 params: posterior error", color=INK)
        ax.legend(loc="lower left")
        ax = axes[1]
        for kind in ("gp", "ge"):
            for uv, ls in ((False, "--"), (True, "-")):
                rr = sorted([r for (k, u), r in rows.items() if k.startswith(kind) and u == uv],
                            key=lambda r: int(r["key"].split("N")[1]))
                ax.plot([int(r["key"].split("N")[1]) for r in rr], [r["w1max"] for r in rr], ls=ls,
                        color=C[kind], marker="o", ms=7)
        ax.set_xscale("log"); ax.set_yscale("log"); _n_axis(ax, [10, 20, 40, 80, 160])
        ax.set_xlabel("training solves N"); ax.set_ylabel("max marginal W1 / prior width")
        ax.set_title("6 params + beam: vs HMC reference", color=INK)
        ax.set_yticks([0.02, 0.05, 0.1, 0.2, 0.5], ["0.02", "0.05", "0.1", "0.2", "0.5"])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax = axes[2]
        A = D
        R = len(A["thetas"])
        bins = np.linspace(0, 1, 11)
        for res, key, ls, lab in ((A["res"], "FOM", "--", "i.i.d. noise"), (B["res"], "disc:FOM", "-", "bias + covariance")):
            pit = np.concatenate([[res[r][key]["cdf"][j] for r in range(R)] for j in range(2)])
            h, _ = np.histogram(pit, bins=bins)
            ax.step(bins, np.append(h, h[-1]), where="post", color=C["fom"], ls=ls, lw=2.4, label=lab)
        ax.axhline(2 * R / 10, color=MUTED, lw=1)
        ax.set_xlabel("posterior CDF at the truth"); ax.set_ylabel("count (200 datasets)")
        ax.set_title("FOM ranks: flat = calibrated", color=INK)
        ax.legend(loc="upper left")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "fig_status.png"))
        plt.close()


def fig_status2():
    """Elevator pitch status: two final 2D panels, large type. Left KL vs N, right 90 % coverage vs N."""
    D, B = _load2d("study_2d_v2"), _load2d("study_2d_v3_disc")
    th = B["thetas"]
    R = len(th)
    with plt.rc_context({"font.size": 16, "axes.titlesize": 17, "legend.fontsize": 13.5}):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        ax = axes[0]
        Ns = np.array(D["N_LIST"])
        for kind in ("gp", "ge"):
            for lik, ls in (("mean", "--"), ("s2", "-")):
                kl = np.array([[D["res0"].get(f"{kind}|N{N}|r{r}|{lik}", {}).get("kl", np.nan) for r in range(3)]
                               for N in Ns])
                ax.plot(Ns, np.maximum(np.nanmedian(kl, 1), 1e-5), ls=ls, color=C[kind], marker="o", ms=8, lw=2.4,
                        label=f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}")
        ax.axhline(0.01, color=MUTED, lw=1.2, ls=":")
        ax.set_xscale("log"); ax.set_yscale("log"); _n_axis(ax, Ns)
        ax.set_xlabel("training transport solves, N"); ax.set_ylabel("KL(reference ‖ surrogate)")
        ax.set_title("Posterior error (lower is better)", color=INK)
        ax = axes[1]
        band = 1.96 * np.sqrt(0.09 / R)
        ax.axhspan(0.9 - band, 0.9 + band, color=GRID, alpha=0.9, lw=0)
        ax.axhline(0.9, color=MUTED, lw=1.2)

        def cov(m):
            return np.mean([[B["res"][r][m]["lo90"][j] <= th[r][j] <= B["res"][r][m]["hi90"][j] for j in range(2)]
                            for r in range(R)])
        ax.axhline(cov("disc:FOM"), color=C["fom"], ls="-.", lw=2, label="full-order")
        for kind in ("gp", "ge"):
            for lik, ls in (("mean", "--"), ("s2", "-")):
                ax.plot(Ns, [cov(f"disc:{kind}|N{N}|r0|{lik}") for N in Ns], ls=ls, color=C[kind], marker="o",
                        ms=8, lw=2.4, label=f"{LBL[kind]}, {'mean-only' if lik == 'mean' else '$s^2$-aware'}")
        ax.set_xscale("log"); _n_axis(ax, Ns); ax.set_ylim(0.25, 1.0)
        ax.set_xlabel("training transport solves, N"); ax.set_ylabel("coverage of 90 % interval")
        ax.set_title(f"Calibration over {R} datasets", color=INK)
        ax.legend(loc="lower right")
        plt.tight_layout()
        plt.savefig(os.path.join(FIG, "fig_status2.png"))
        plt.close()
