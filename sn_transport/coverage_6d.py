"""
coverage_6d.py: coverage of 90 % credible intervals over repeated 6D datasets
(the proposal's Sec. 3.5 at reduced R).

For each dataset r: theta_r ~ prior, log J0 ~ N(0, 0.05^2), data from the fine
model + noise. Posteriors, each sampled with the reference scheme (dispersed
prior starts, optimizer, HMC) but shorter chains:

  FOM        i.i.d. sigma (sigma_meas + sigma_model)
  FOM-disc   correlated discrepancy: bias + Cov from 480 paired prior runs
  gp/ge N80  mean-only and s^2-aware likelihoods (i.i.d. sigma)

Recorded per (r, method): 5/95 % quantiles, posterior CDF at the truth and
max R-hat, so non-converged posteriors can be excluded or flagged.

Run:  OMP_NUM_THREADS=1 python3 coverage_6d.py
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
from uq_core import LogPosterior, rhat  # noqa: E402
from uq_setup import (OUT_ROOT, SIGMA, SIGMA_MEAS, SIGMA_J0, make_problem, synth_data,  # noqa: E402
                      make_logpost, dispersed_inits)
from reference_6d import _chain_from_start  # noqa: E402

OUT = os.path.join(OUT_ROOT, "coverage_6d")


def discrepancy_6d():
    """
    (bias, Sigma) for the 6D likelihood. discrepancy_6d.npy stores delta = log J_inference - log J_data
    (columns 6:), so the data-minus-model bias is its negative.
    """
    A = np.load(os.path.join(OUT_ROOT, "discrepancy_6d.npy"))
    D = -A[:, 6:]
    return D.mean(axis=0), SIGMA_MEAS ** 2 * np.eye(D.shape[1]) + np.cov(D.T)


def _task(lp, u0, n_warmup, n_samples, seed):
    r = _chain_from_start(lp, u0, n_warmup, n_samples, seed, 2.0, 64)
    return r["z"]


def main(R=30, n_chains=4, n_warmup=500, n_samples=1000, N=80, seed=2024, n_jobs=12, out_name="coverage_6d.pkl"):
    os.makedirs(OUT, exist_ok=True)
    prob = make_problem(np.arange(6), nuisance_J0=True)
    A = pickle.load(open(os.path.join(OUT_ROOT, "surrogate_6d", "part_a.pkl"), "rb"))
    surs = {k: A["surs"][f"{k}|N{N}"] for k in ("gp", "ge")}
    bias, Sig = discrepancy_6d()
    rng = np.random.default_rng(seed)
    thetas = rng.uniform(prob["lo"], prob["hi"], (R, 6))
    data, zt = [], []
    for t in thetas:
        d, lj = synth_data(prob, t, rng)
        data.append(d)
        zt.append(np.append(t, lj))
    zt = np.array(zt)

    def posteriors(d):
        yield "FOM", make_logpost(prob, prob["fom"], d)
        yield "FOM-disc", LogPosterior(prob["fom"], d, SIGMA, prob["lo"], prob["hi"], logJ0_prior=(0.0, SIGMA_J0),
                                       noise_cov=Sig, bias=bias)
        for k, s in surs.items():
            for uv in (False, True):
                yield f"{k}|N{N}|{'s2' if uv else 'mean'}", make_logpost(prob, s, d, use_var=uv)

    jobs = []
    for r in range(R):
        for meth, lp in posteriors(data[r]):
            starts = dispersed_inits(lp, n_chains, seed + 7 * r)
            jobs += [((r, meth), lp, starts[c], seed * 100 + 10 * r + c) for c in range(n_chains)]
    print(f"6D coverage: R={R}, {len(jobs)} chains", flush=True)
    t0 = time.perf_counter()
    out = Parallel(n_jobs=n_jobs)(delayed(_task)(lp, u0, n_warmup, n_samples, sd) for _, lp, u0, sd in jobs)
    print(f"done in {time.perf_counter() - t0:.0f}s", flush=True)

    res = {}
    for tag in dict.fromkeys(j[0] for j in jobs):
        ch = np.array([z for (t, *_), z in zip(jobs, out) if t == tag])
        s = ch.reshape(-1, ch.shape[2])
        res[tag] = dict(q05=np.quantile(s, 0.05, 0), q95=np.quantile(s, 0.95, 0),
                        cdf=(s < zt[tag[0]]).mean(0), rhat=rhat(ch).max())
    with open(os.path.join(OUT, out_name), "wb") as f:
        pickle.dump(dict(res=res, thetas=thetas, z_true=zt, R=R, N=N), f)

    meths = list(dict.fromkeys(t[1] for t in res))
    print(f"\n90 % coverage over {R} datasets, per parameter (Sigma_t S D C, c S D C, log J0); [n with R-hat<1.05]")
    for m in meths:
        cov = np.mean([(res[(r, m)]["q05"] <= zt[r]) & (zt[r] <= res[(r, m)]["q95"]) for r in range(R)], 0)
        ok = sum(res[(r, m)]["rhat"] < 1.05 for r in range(R))
        print(f"  {m:14s} " + " ".join(f"{c:.2f}" for c in cov) + f"   mean {cov.mean():.2f}  [{ok}/{R}]")


if __name__ == "__main__":
    main()
