"""
surrogate_6d.py: GP vs GE-GP surrogates of the 12 log currents over all six
material parameters.

Part A (emulator accuracy, no posterior needed): for N in N_LIST train GP and
GE-GP on an LHS design, measure RMSE on 500 prior draws, the calibration of
the predictive variance (z-rms, 1 = calibrated), FOM time and fit time.

Part B (posterior accuracy): only if the FOM reference in reference_6d.pkl
passed R-hat < 1.05, sample each surrogate posterior (both likelihoods) with
the same HMC + diagnostics and report the max marginal W1 / prior width.

Run:  OMP_NUM_THREADS=1 python3 surrogate_6d.py [A|B]
"""

import os
import sys
import time
import pickle

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.stats import wasserstein_distance

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from lhs_generation import latin_hypercube_sample  # noqa: E402
from sn_surrogates import GPSurrogate, fom_training_data  # noqa: E402
from uq_core import rhat  # noqa: E402
from uq_setup import OUT_ROOT, SIGMA_J0, make_problem, make_logpost  # noqa: E402
from reference_6d import run_reference  # noqa: E402

N_LIST = (10, 20, 40, 80, 160)
GE_MAX_N = 160  # feasible since GPSurrogate fits the GE-GP with the analytic LML gradient
OUT = os.path.join(OUT_ROOT, "surrogate_6d")


def part_a(n_jobs=12):
    os.makedirs(OUT, exist_ok=True)
    prob = make_problem(np.arange(6), nuisance_J0=True)
    fom, lo, hi = prob["fom"], prob["lo"], prob["hi"]
    rng = np.random.default_rng(7)
    Xt = rng.uniform(lo, hi, (500, 6))
    Yt, _, _ = fom_training_data(fom, Xt, False)
    th = 0.5 * (lo + hi)
    t0 = time.perf_counter(); [fom(th) for _ in range(40)]; t_val = (time.perf_counter() - t0) / 40
    t0 = time.perf_counter(); [fom(th, grad=True) for _ in range(40)]; t_grad = (time.perf_counter() - t0) / 40
    print(f"FOM cost {1e3 * t_val:.2f} ms, with Jacobian {1e3 * t_grad:.2f} ms")
    info, surs = [], {}
    for N in N_LIST:
        X = latin_hypercube_sample(N, np.column_stack([lo, hi]), random_state=N)
        Y, G, _ = fom_training_data(fom, X, True)
        for kind in ("gp", "ge"):
            if kind == "ge" and N > GE_MAX_N:
                continue
            sur = GPSurrogate(lo, hi, kind, n_restarts=2, n_jobs=n_jobs).fit(X, Y, G)
            m, v = sur.batch(Xt)
            e = m - Yt
            rec = dict(kind=kind, N=N, rmse=float(np.sqrt(np.mean(e ** 2))),
                       zrms=float(np.sqrt(np.mean(e ** 2 / (v + 1e-300)))),
                       fit_time=sur.fit_time, fom_time=N * (t_grad if kind == "ge" else t_val))
            info.append(rec)
            surs[f"{kind}|N{N}"] = sur
            print(f"  {kind} N={N:4d}: rmse {rec['rmse']:.2e}  z-rms {rec['zrms']:.2f}  fit {rec['fit_time']:.0f}s",
                  flush=True)
    with open(os.path.join(OUT, "part_a.pkl"), "wb") as f:
        pickle.dump(dict(info=info, surs=surs, t_val=t_val, t_grad=t_grad), f)


def _chain_task(lp, u_start, n_warmup, n_samples, seed):
    from reference_6d import _chain_from_start
    return _chain_from_start(lp, u_start, n_warmup, n_samples, seed, 2.0, 64)


def part_b(n_chains=4, n_warmup=500, n_samples=1000, n_jobs=12, min_N=0, out_name="part_b.pkl", only_N=None):
    """
    Every (surrogate, likelihood, chain) is one task in a single process pool. Chains start from
    the same dispersed-prior + optimizer scheme as the reference; the same R-hat is recorded.
    """
    from joblib import Parallel, delayed
    from uq_setup import dispersed_inits
    ref = pickle.load(open(os.path.join(OUT_ROOT, "reference_6d_long", "reference_6d.pkl"), "rb"))
    if not ref["converged"]:
        print("Reference posterior did not pass R-hat < 1.05; surrogate posteriors are not graded against it.")
        return
    A = pickle.load(open(os.path.join(OUT, "part_a.pkl"), "rb"))
    prob = make_problem(np.arange(6), nuisance_J0=True)
    ref_s = np.vstack([r["z"] for r in ref["res"]])
    width = np.append(prob["hi"] - prob["lo"], np.sqrt(12) * SIGMA_J0)
    jobs = []
    for key, sur in A["surs"].items():
        if int(key.split("N")[1]) < min_N or (only_N is not None and int(key.split("N")[1]) != only_N):
            continue
        for use_var in (False, True):
            lp = make_logpost(prob, sur, ref["d"], use_var=use_var)
            starts = dispersed_inits(lp, n_chains, 11)
            jobs += [((key, use_var), lp, starts[c], 11000 + c) for c in range(n_chains)]
    t0 = time.perf_counter()
    out = Parallel(n_jobs=n_jobs)(delayed(_chain_task)(lp, u0, n_warmup, n_samples, sd)
                                  for _, lp, u0, sd in jobs)
    print(f"{len(jobs)} chains in {time.perf_counter() - t0:.0f}s")
    rows = []
    for tag in dict.fromkeys(j[0] for j in jobs):
        ch = np.array([o["z"] for (t, *_), o in zip(jobs, out) if t == tag])
        s = ch.reshape(-1, ch.shape[2])
        w1 = [wasserstein_distance(s[:, j], ref_s[:, j]) / width[j] for j in range(7)]
        q = np.quantile(s, [0.05, 0.95], axis=0)
        cover = [(q[0, j] <= ref["z_true"][j] <= q[1, j]) for j in range(7)]
        rows.append(dict(key=tag[0], use_var=tag[1], w1=w1, w1max=max(w1), rhat=rhat(ch), cover=cover,
                         width90=(q[1] - q[0]) / width))
        print(f"  {tag[0]:10s} {'s2' if tag[1] else 'mean':4s}  max W1/width {max(w1):.3f}  "
              f"max R-hat {rhat(ch).max():.3f}  truth in 90% CI: {sum(cover)}/7", flush=True)
    with open(os.path.join(OUT, out_name), "wb") as f:
        pickle.dump(dict(rows=rows, ref_width90=(np.quantile(ref_s, 0.95, 0) - np.quantile(ref_s, 0.05, 0)) / width), f)


if __name__ == "__main__":
    {"A": part_a, "B": part_b}[sys.argv[1] if len(sys.argv) > 1 else "A"]()
