"""
reference_6d.py: FOM reference posterior over (Sigma_t x3, c x3, log J0) with
explicit checks that the chains explore the posterior and agree.

1. Synthetic data at the truth (fine model, sigma_meas = 0.01, J0 from its prior).
2. Mode census: L-BFGS in the unconstrained space from n_chains dispersed prior
   draws. If the end points have different log posteriors, there are separate
   local modes and that is reported.
3. HMC (adjoint gradients, dense adapted metric), one chain per end point.
4. Diagnostics: rank-normalized split R-hat, bulk/tail ESS, per-chain 5/50/95 %
   quantiles, divergences. Accepted only if every R-hat < 1.05.

Run:  OMP_NUM_THREADS=1 python3 reference_6d.py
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
from uq_core import hmc, summarize_chains  # noqa: E402
from uq_setup import (OUT_ROOT, THETA_TRUE, SIGMA, SIGMA_MEAS, SIGMA_MODEL, SIGMA_J0, NAMES,  # noqa: E402
                      make_problem, synth_data, make_logpost, dispersed_inits)


def _chain_from_start(lp, u_start, n_warmup, n_samples, seed, traj_len, max_steps):
    u0 = lp.find_mode(u_start, maxiter=500)
    lp0 = lp(u0)[0]
    rng = np.random.default_rng(seed)
    try:
        metric0 = lp.gn_metric(u0)
        np.linalg.cholesky(metric0)
    except np.linalg.LinAlgError:
        metric0 = None
    res = hmc(lp, u0, n_warmup, n_samples, rng, metric0=metric0, traj_len=traj_len, max_steps=max_steps)
    res.update(z=lp.z_from_u(res["samples"]), start_z=lp.z_from_u(u_start), opt_z=lp.z_from_u(u0), opt_lp=lp0)
    return res


def run_reference(lp, n_chains, n_warmup, n_samples, seed, traj_len=2.0, max_steps=64, n_jobs=None):
    starts = dispersed_inits(lp, n_chains, seed)
    return Parallel(n_jobs=n_jobs or n_chains)(
        delayed(_chain_from_start)(lp, starts[c], n_warmup, n_samples, seed * 1000 + c, traj_len, max_steps)
        for c in range(n_chains))


def main(n_chains=8, n_warmup=1000, n_samples=1500, seed=0, out=os.path.join(OUT_ROOT, "reference_6d")):
    os.makedirs(out, exist_ok=True)
    prob = make_problem(np.arange(6), nuisance_J0=True)
    rng = np.random.default_rng(seed)
    d, logJ0_true = synth_data(prob, THETA_TRUE, rng)
    lp = make_logpost(prob, prob["fom"], d)
    names = NAMES + ["log_J0"]
    z_true = np.append(THETA_TRUE, logJ0_true)
    print(f"6D reference: sigma_meas={SIGMA_MEAS}, sigma_model={SIGMA_MODEL}, sigma={SIGMA:.4f}, "
          f"sigma_J0={SIGMA_J0}; log J0 true = {logJ0_true:.4f}")

    t0 = time.perf_counter()
    res = run_reference(lp, n_chains, n_warmup, n_samples, seed + 1)
    wall = time.perf_counter() - t0
    chains = np.array([r["z"] for r in res])

    print("\nMode census (optimizer end points from dispersed prior starts):")
    for c, r in enumerate(res):
        print(f"  chain {c}: log post {r['opt_lp']:10.2f}   "
              + " ".join(f"{v:7.3f}" for v in r["opt_z"]))
    print("\nHMC per chain:")
    for c, r in enumerate(res):
        print(f"  chain {c}: accept {r['accept']:.2f}  eps {r['eps']:.3f}  divergences {r['divergences']}  "
              f"gradient evals {r['n_grad']}")
    rows = summarize_chains(chains, names)
    print(f"\n{'param':>10s}{'truth':>8s}{'R-hat':>7s}{'ESSb':>7s}{'ESSt':>7s}   per-chain median (min..max of 5%, 95%)")
    for j, rw in enumerate(rows):
        cq = rw["chain_q"]
        print(f"{rw['name']:>10s}{z_true[j]:8.3f}{rw['rhat']:7.3f}{rw['ess_bulk']:7.0f}{rw['ess_tail']:7.0f}   "
              f"med {cq[:, 1].min():.3f}..{cq[:, 1].max():.3f}  "
              f"q05 {cq[:, 0].min():.3f}..{cq[:, 0].max():.3f}  q95 {cq[:, 2].min():.3f}..{cq[:, 2].max():.3f}")
    ok = all(rw["rhat"] < 1.05 for rw in rows)
    print(f"\nConverged (all R-hat < 1.05): {ok};  wall {wall:.0f}s, "
          f"{sum(r['n_grad'] for r in res)} FOM gradient evaluations")
    with open(os.path.join(out, "reference_6d.pkl"), "wb") as f:
        pickle.dump(dict(d=d, z_true=z_true, names=names, res=res, rows=rows, converged=ok, wall=wall), f)
    return res


if __name__ == "__main__":
    main()
