"""
sampler_comparison.py: adaptive Metropolis (AM) vs HMC on the 6D + log J0 FOM posterior,
at equal cost, for the final report.

Both samplers see the identical problem:
  - target: the reference log posterior in logit space u (uq_setup.make_logpost on the
    dataset stored in reference_6d_long), so the box edges are gone for both;
  - starts: the same 8 dispersed prior draws, each moved to the optimizer end point
    (as reference_6d._chain_from_start does) -- optimizer cost is not counted for either;
  - initial proposal scale: the Gauss-Newton (Laplace) covariance at that point, used as
    the AM proposal covariance and as the HMC initial metric.
The only difference is the transition kernel.

Cost is counted in FOM-equivalent solves: a value-only solve costs 1, a solve with the
adjoint Jacobian costs T_GRAD / T_VAL (1.45, measured on an idle machine in study_2d_v2).

Burn-in rule: AM discards the first half of each chain prefix (the usual rule); HMC discards
its warmup (1000 iterations, adaptation of step size and dense metric), whose cost is charged.

Outputs  OUT_ROOT/sampler_comparison/sampler_comparison.pkl and figures in
final_report/figures/ (fig_sampler_convergence.png, fig_sampler_marginals.png).

Run:  OMP_NUM_THREADS=1 python3 sampler_comparison.py [plot]
"""

import os
import sys
import time
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(__file__))
from uq_core import hmc, rhat, ess_bulk  # noqa: E402
from uq_setup import OUT_ROOT, make_problem, make_logpost, dispersed_inits, TEX  # noqa: E402
from inverse_uq import adaptive_metropolis  # noqa: E402

OUT = os.path.join(OUT_ROOT, "sampler_comparison")
FIGDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_report", "figures")
T_VAL, T_GRAD = 1.309e-3, 1.902e-3          # study_2d_v2 t_val, t_grad (idle machine)
GRAD_COST = T_GRAD / T_VAL
N_CHAINS = 8
HMC_WARMUP, HMC_SAMPLES, HMC_CHUNK = 1000, 3000, 50
TRAJ_LEN, MAX_STEPS = 2.0, 64                # reference_6d settings
AM_THIN = 10


def value_target(lp):
    """log target in u space without the gradient (one value-only FOM solve)."""
    def f(u):
        uth = u[:lp.p]
        th = lp.box.to_theta(uth)
        lj = u[lp.p]
        m = lp.model(th, grad=False)[0]
        ll = lp._lik(m, np.zeros_like(m), lj)[0]
        val = ll + lp.box.log_jac(uth) - 0.5 * ((lj - lp.J0m) / lp.J0s) ** 2
        return float(val) if np.isfinite(val) else -np.inf
    return f


def _start(lp, u_start):
    u0 = lp.find_mode(u_start, maxiter=500)
    try:
        C0 = lp.gn_metric(u0)
        np.linalg.cholesky(C0)
    except np.linalg.LinAlgError:
        C0 = np.eye(lp.dim)
    return u0, C0


def run_am(lp, u_start, n_steps, seed):
    u0, C0 = _start(lp, u_start)
    ch, acc = adaptive_metropolis(value_target(lp), u0, C0, n_steps, np.random.default_rng(seed))
    z = lp.z_from_u(ch[::AM_THIN])
    return dict(z=z, cost=np.arange(1, len(z) + 1) * AM_THIN * 1.0, accept=acc)


def run_am_phys(lp, u_start, n_steps, seed):
    """
    The original inverse_uq.py setting: AM in physical coordinates z = (theta, log J0), proposals
    outside the prior box rejected, proposal covariance = Laplace covariance mapped to z.
    Same start points and budget as run_am, so only the coordinates differ.
    """
    u0, Cu = _start(lp, u_start)
    D = np.append(lp.box.dtheta_du(u0[:lp.p]), 1.0)
    Cz = Cu * np.outer(D, D)
    fu = value_target(lp)

    def fz(z):
        th = z[:lp.p]
        if np.any(th <= lp.lo) or np.any(th >= lp.hi):
            return -np.inf
        u = lp.u_from_z(z)
        return fu(u) - lp.box.log_jac(u[:lp.p])      # density in z: drop the logit Jacobian
    ch, acc = adaptive_metropolis(fz, lp.z_from_u(u0), Cz, n_steps, np.random.default_rng(seed))
    z = ch[::AM_THIN]
    return dict(z=z, cost=np.arange(1, len(z) + 1) * AM_THIN * 1.0, accept=acc)


def main_phys(n_jobs=8):
    """Adds the physical-coordinate AM arm to an existing sampler_comparison.pkl."""
    p = os.path.join(OUT, "sampler_comparison.pkl")
    D = pickle.load(open(p, "rb"))
    ref = pickle.load(open(os.path.join(OUT_ROOT, "reference_6d_long", "reference_6d.pkl"), "rb"))
    prob = make_problem(np.arange(6), nuisance_J0=True)
    lp = make_logpost(prob, prob["fom"], ref["d"])
    starts = dispersed_inits(lp, N_CHAINS, 2027)
    t0 = time.perf_counter()
    res = Parallel(n_jobs=n_jobs)(delayed(run_am_phys)(lp, starts[c], D["am_steps"], 500 + c)
                                  for c in range(N_CHAINS))
    print(f"AM-phys done in {time.perf_counter() - t0:.0f}s", flush=True)
    D["am_phys"] = res
    D["diag_am_phys"] = diagnostics([a["z"] for a in res], [a["cost"] for a in res], D["budgets"], "half")
    with open(p, "wb") as f:
        pickle.dump(D, f)
    summary(D)


def run_hmc(lp, u_start, seed):
    """Warmup in one call, then sampling in chunks so the cost of every draw is known."""
    u0, C0 = _start(lp, u_start)
    rng = np.random.default_rng(seed)
    w = hmc(lp, u0, HMC_WARMUP, 1, rng, metric0=C0, traj_len=TRAJ_LEN, max_steps=MAX_STEPS)
    C, eps, u = w["metric"], w["eps"], w["samples"][-1]
    n_grad = w["n_grad"]
    warm_cost = n_grad * GRAD_COST
    zs, costs, div, accs = [], [], 0, []
    for _ in range(HMC_SAMPLES // HMC_CHUNK):
        r = hmc(lp, u, 0, HMC_CHUNK, rng, metric0=C, traj_len=TRAJ_LEN, max_steps=MAX_STEPS, eps0=eps)
        u = r["samples"][-1]
        zs.append(lp.z_from_u(r["samples"]))
        # spread the chunk's gradient evaluations evenly over its draws
        costs.append((n_grad + r["n_grad"] * np.arange(1, HMC_CHUNK + 1) / HMC_CHUNK) * GRAD_COST)
        n_grad += r["n_grad"]
        div += r["divergences"]
        accs.append(r["accept"])
    return dict(z=np.vstack(zs), cost=np.concatenate(costs), warm_cost=warm_cost, divergences=div,
                accept=float(np.mean(accs)), eps=eps)


def diagnostics(chains, costs, budgets, burn):
    """
    Max R-hat and min bulk ESS over parameters at each budget. chains: list of (n_i, d) with per-draw
    cumulative cost; burn='half' drops the first half of each prefix, otherwise burn is ignored
    (HMC draws are all post-warmup).
    """
    out = []
    for B in budgets:
        pre = [c[cost <= B] for c, cost in zip(chains, costs)]
        n = min(len(p) for p in pre)
        if burn == "half":
            pre = [p[:n][n // 2:] for p in pre]
        else:
            pre = [p[:n] for p in pre]
        if min(len(p) for p in pre) < 20:
            out.append((np.nan, np.nan, np.full(7, np.nan)))
            continue
        ch = np.array(pre)
        r = rhat(ch)
        out.append((r.max(), ess_bulk(ch).min(), r))
    return out


def main(n_jobs=8):
    os.makedirs(OUT, exist_ok=True)
    ref = pickle.load(open(os.path.join(OUT_ROOT, "reference_6d_long", "reference_6d.pkl"), "rb"))
    prob = make_problem(np.arange(6), nuisance_J0=True)
    lp = make_logpost(prob, prob["fom"], ref["d"])
    starts = dispersed_inits(lp, N_CHAINS, 2027)
    # AM budget: match the HMC reference cost (~240k gradient solves per chain = ~350k value solves)
    am_steps = int(np.mean([r["n_grad"] for r in ref["res"]]) * GRAD_COST)
    print(f"AM {am_steps} steps per chain; HMC {HMC_WARMUP}+{HMC_SAMPLES} iterations; grad cost {GRAD_COST:.2f}",
          flush=True)
    t0 = time.perf_counter()
    jobs = [("am", c) for c in range(N_CHAINS)] + [("hmc", c) for c in range(N_CHAINS)]
    res = Parallel(n_jobs=n_jobs)(
        delayed(run_am if k == "am" else run_hmc)(lp, starts[c], *((am_steps, 500 + c) if k == "am" else (900 + c,)))
        for k, c in jobs)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)
    am, hm = res[:N_CHAINS], res[N_CHAINS:]
    budgets = np.geomspace(5e3, min(am_steps, min(h["cost"][-1] for h in hm)), 14)
    D = dict(am=am, hmc=hm, budgets=budgets, am_steps=am_steps, grad_cost=GRAD_COST,
             diag_am=diagnostics([a["z"] for a in am], [a["cost"] for a in am], budgets, "half"),
             diag_hmc=diagnostics([h["z"] for h in hm], [h["cost"] for h in hm], budgets, None),
             ref_z=np.vstack([r["z"] for r in ref["res"]]), z_true=ref["z_true"],
             width=np.append(prob["hi"] - prob["lo"], np.sqrt(12) * 0.05))
    with open(os.path.join(OUT, "sampler_comparison.pkl"), "wb") as f:
        pickle.dump(D, f)
    summary(D)
    return D


def summary(D):
    from scipy.stats import wasserstein_distance
    ks = [k for k in ("am_phys", "am", "hmc") if "diag_" + k in D]
    print(f"\n{'budget':>10s}  " + "  ".join(f"{k + ' R/ESS':>18s}" for k in ks))
    for i, B in enumerate(D["budgets"]):
        print(f"{B:10.0f}  " + "  ".join(f"{D['diag_' + k][i][0]:9.3f} {D['diag_' + k][i][1]:8.0f}" for k in ks))
    print("\nfinal per-parameter R-hat")
    for k in ks:
        print(f"  {k:8s}", np.round(D["diag_" + k][-1][2], 3))
    print("HMC warmup cost per chain (FOM-equiv):", np.round([h["warm_cost"] for h in D["hmc"]], -2))
    print("HMC divergences per chain:", [h["divergences"] for h in D["hmc"]],
          " accept:", np.round([h["accept"] for h in D["hmc"]], 2))
    for k in ks[:-1]:
        print(f"{k} accept:", np.round([a["accept"] for a in D[k]], 3))
    wref = {}
    for k, burn in [(k, k != "hmc") for k in ks]:
        s = np.vstack([c["z"][len(c["z"]) // 2:] if burn else c["z"] for c in D[k]])
        w1 = [wasserstein_distance(s[:, j], D["ref_z"][:, j]) / D["width"][j] for j in range(7)]
        wref[k] = max(w1)
        print(f"{k.upper():4s} pooled vs reference_6d_long: max W1/width {max(w1):.3f}  "
              f"(per param {np.round(w1, 3)})")
    # LaTeX macros for the report
    hm = [(B, d[0]) for B, d in zip(D["budgets"], D["diag_hmc"]) if np.isfinite(d[0])]
    passB = next((B for i, (B, r) in enumerate(hm) if all(rr < 1.05 for _, rr in hm[i:])), np.nan)

    def k_(x):
        return f"{x / 1e3:.0f}\\,k" if np.isfinite(x) else "n/a"
    macros = dict(AMsteps=k_(D["am_steps"]), AMRhatFinal=f"{D['diag_am'][-1][0]:.2f}",
                  AMESSFinal=f"{D['diag_am'][-1][1]:.0f}", HMCRhatFinal=f"{D['diag_hmc'][-1][0]:.3f}",
                  HMCESSFinal=f"{D['diag_hmc'][-1][1]:.0f}", HMCpassBudget=k_(passB),
                  HMCWref=f"{wref['hmc']:.3f}", AMWref=f"{wref['am']:.3f}",
                  AMaccept=f"{100 * np.mean([a['accept'] for a in D['am']]):.1f}",
                  HMCaccept=f"{100 * min(h['accept'] for h in D['hmc']):.0f}--{100 * max(h['accept'] for h in D['hmc']):.0f}\\,\\%",
                  HMCwarm=k_(np.mean([h['warm_cost'] for h in D['hmc']])),
                  ESSratio=f"{D['diag_hmc'][-1][1] / D['diag_am'][-1][1]:.1f}")
    if "am_phys" in D:
        macros.update(PHRhatFinal=f"{D['diag_am_phys'][-1][0]:.2f}", PHESSFinal=f"{D['diag_am_phys'][-1][1]:.0f}",
                      PHWref=f"{wref['am_phys']:.3f}",
                      PHaccept=f"{100 * np.mean([a['accept'] for a in D['am_phys']]):.1f}")
    p = os.path.join(os.path.dirname(FIGDIR), "sampler_numbers.tex")
    with open(p, "w") as f:
        f.write("% written by sampler_comparison.py summary()\n")
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print("wrote", p)


# ------------------------------------------------------------------ #
# Figures                                                            #
# ------------------------------------------------------------------ #

def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = pickle.load(open(os.path.join(OUT, "sampler_comparison.pkl"), "rb"))
    os.makedirs(FIGDIR, exist_ok=True)
    MUTED, GRID, INK = "#52514e", "#e4e3df", "#0b0b0b"
    rc = {"font.size": 15, "axes.titlesize": 15.5, "legend.fontsize": 12.5, "axes.grid": True, "grid.color": GRID,
          "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 200,
          "lines.linewidth": 2.4, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED}
    arms = [a for a in (("am_phys", "AM, physical coordinates (original setup)", "#c9a227", plt.cm.YlOrBr),
                        ("am", "AM, logit coordinates", "#7a7a7a", plt.cm.Greys),
                        ("hmc", "HMC, logit coordinates + adjoint gradients", "#a3282b", plt.cm.Reds))
            if a[0] in D]
    B = D["budgets"]
    worst = int(np.nanargmax(D["diag_" + arms[0][0]][-1][2]))
    burn = {"am_phys": True, "am": True, "hmc": False}
    with plt.rc_context(rc):
        n = len(arms)
        fig = plt.figure(figsize=(16, 3.2 * n + 0.6))
        gs = fig.add_gridspec(n, 2, width_ratios=[1, 1.35], hspace=0.55, wspace=0.22)
        gl = gs[:, 0].subgridspec(2, 1, hspace=0.35)
        ax = fig.add_subplot(gl[0])
        rmax = 1.0
        for k, lab, col, _ in arms:
            r = np.array([d[0] for d in D["diag_" + k]], float)
            rmax = max(rmax, np.nanmax(r))
            ax.plot(B, r, "o-", color=col, ms=6, label=lab)
        ax.axhline(1.05, color=MUTED, ls=":", lw=1.5)
        ax.text(B[0], 1.055, "accept: $\\hat R$ < 1.05", color=MUTED, fontsize=12, va="bottom")
        ax.set_xscale("log")
        ax.set_ylim(1.0, min(rmax, 2.0) * 1.02)
        ax.set_ylabel("worst $\\hat R$ (7 parameters)")
        ax.set_title("(a) Chain agreement vs cost", color=INK)
        ax.legend(loc="upper right", fontsize=11.5)
        ax = fig.add_subplot(gl[1])
        for k, lab, col, _ in arms:
            ax.plot(B, [d[1] for d in D["diag_" + k]], "o-", color=col, ms=6)
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlabel("FOM-equivalent transport solves per chain")
        ax.set_ylabel("smallest bulk ESS")
        ax.set_title("(b) Independent draws vs cost", color=INK)
        lo_hi = np.quantile(D["ref_z"][:, worst], [0.001, 0.999])
        letters = "cdef"
        for row, (k, lab, col, cmap) in enumerate(arms):
            ax = fig.add_subplot(gs[row, 1])
            cols = cmap(np.linspace(0.45, 0.95, N_CHAINS))
            for c, ch in enumerate(D[k]):
                ax.plot(ch["cost"], ch["z"][:, worst], color=cols[c], lw=0.5, alpha=0.85)
            if k == "hmc":
                wc = np.mean([h["warm_cost"] for h in D["hmc"]])
                ax.axvspan(0, wc, color=GRID, alpha=0.8, lw=0)
                ax.text(wc / 2, lo_hi[1], "warmup", ha="center", va="top", color=MUTED, fontsize=12)
            ax.axhline(D["z_true"][worst], color=INK, ls=":", lw=1.2)
            ax.set_xlim(0, max(B)); ax.set_ylim(*lo_hi)
            ax.set_ylabel(TEX[worst])
            acc = np.mean([c["accept"] for c in D[k]])
            short = {"am_phys": "AM, physical coords", "am": "AM, logit coords", "hmc": "HMC"}[k]
            ax.set_title(f"({letters[row]}) {short}: {TEX[worst]} trace, acceptance {100 * acc:.0f}%", color=INK)
            if row == n - 1:
                ax.set_xlabel("FOM-equivalent transport solves per chain")
        fig.savefig(os.path.join(FIGDIR, "fig_sampler_convergence.png"), bbox_inches="tight")
        plt.close(fig)

        fig, axes = plt.subplots(n, 7, figsize=(18, 2.8 * n), sharex="col")
        for row, (k, lab, col, cmap) in enumerate(arms):
            cols = cmap(np.linspace(0.45, 0.95, N_CHAINS))
            for j in range(7):
                ax = axes[row, j]
                lo, hi = np.quantile(D["ref_z"][:, j], [0.001, 0.999])
                bins = np.linspace(lo, hi, 35)
                for c, ch in enumerate(D[k]):
                    z = ch["z"][len(ch["z"]) // 2:] if burn[k] else ch["z"]
                    h, e = np.histogram(z[:, j], bins=bins, density=True)
                    ax.plot(0.5 * (e[1:] + e[:-1]), h, color=cols[c], lw=1.2)
                ax.axvline(D["z_true"][j], color=INK, ls=":", lw=1.2)
                ax.set_yticks([]); ax.grid(False)
                r = D["diag_" + k][-1][2][j]
                ax.set_title(f"{TEX[j]}  $\\hat R$={r:.2f}", fontsize=13, color="#b3261e" if r >= 1.05 else INK)
                if j == 0:
                    ax.set_ylabel({"am_phys": "AM phys.", "am": "AM logit", "hmc": "HMC"}[k], fontsize=14)
        fig.suptitle("Per-chain marginals at equal cost (one line per chain; dotted = truth)", fontsize=16)
        plt.tight_layout()
        fig.savefig(os.path.join(FIGDIR, "fig_sampler_marginals.png"), bbox_inches="tight")
        plt.close(fig)
    print("figures in", FIGDIR)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "plot":
        plot()
    elif len(sys.argv) > 1 and sys.argv[1] == "summary":
        summary(pickle.load(open(os.path.join(OUT, "sampler_comparison.pkl"), "rb")))
    else:
        main()
        plot()
