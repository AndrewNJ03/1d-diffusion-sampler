"""
study_2d.py: the two-parameter version of the surrogate inverse-UQ study
(proposal "absolute minimum project").

Active: Sigma_t,S and c_S (best-identified pair); the other four parameters
are fixed at the truth and J0 is known. Same 6 beam angles, 12 log currents,
noise model from uq_setup.py.

In 2D the posterior is computed on a grid, so no sampler is involved and the
reference is exact up to grid resolution:
  - grid posterior with adaptive zoom: a 241^2 grid over the prior box locates
    the mass, then a 61^2 grid is fitted around it and re-zoomed until the
    window contains everything above exp(-30) of the peak and no more than
    1e-6 of the mass touches an interior window edge;
  - accuracy vs training budget: joint KL(ref || surrogate) and max marginal
    W1 / prior width, for GP and GE-GP, both likelihoods, N in {10..160},
    3 LHS designs per N;
  - coverage over R repeated datasets (theta_r from the prior, data from the
    fine model + noise): 90 % central-interval coverage and SBC ranks for the
    FOM posterior and all surrogate/likelihood combinations.

Run:  OMP_NUM_THREADS=1 python3 study_2d.py      (~30-40 min on 12 cores)
"""

import os
import sys
import time
import pickle
from functools import partial

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "common"))
from lhs_generation import latin_hypercube_sample  # noqa: E402
from sn_surrogates import GPSurrogate, fom_training_data  # noqa: E402
from uq_core import gaussian_loglik  # noqa: E402
from uq_setup import (OUT_ROOT, THETA_TRUE, MU0S, SIGMA, SIGMA_MEAS, SIGMA_MODEL, make_problem,  # noqa: E402
                      synth_data)

ACTIVE = [0, 3]
N_LIST = (10, 20, 40, 80, 160)
N_DESIGNS = 3
N_COARSE, N_FINE = 241, 61
LOG_CUT = 30.0


# ------------------------------------------------------------------ #
# Grid posterior                                                     #
# ------------------------------------------------------------------ #

def loglik(m, v, d, use_var, noise=None):
    """noise None: i.i.d. sigma^2; else (bias, Sigma): correlated model-discrepancy likelihood."""
    if noise is not None:
        bias, Sig = noise
        return gaussian_loglik(d - bias - m, Sig, v if use_var else None)[0]
    S = SIGMA ** 2 + (v if use_var else 0.0)
    return -0.5 * np.sum((d - m) ** 2 / S + np.log(S), axis=-1)


def _grid(lo, hi, n):
    a = np.linspace(lo[0], hi[0], n)
    b = np.linspace(lo[1], hi[1], n)
    A, B = np.meshgrid(a, b, indexing="ij")
    return a, b, np.column_stack([A.ravel(), B.ravel()])


def _window_from(a, b, L, lo_box, hi_box, pad):
    keep = L > L.max() - LOG_CUT
    ia, ib = np.where(keep)
    ha, hb = a[1] - a[0], b[1] - b[0]
    wlo = np.array([a[ia.min()] - pad * ha, b[ib.min()] - pad * hb])
    whi = np.array([a[ia.max()] + pad * ha, b[ib.max()] + pad * hb])
    return np.maximum(wlo, lo_box), np.minimum(whi, hi_box)


def grid_posterior(model_batch, d, use_var, coarse, lo_box, hi_box, max_iter=6, noise=None):
    """
    model_batch(Theta) -> (m, v). coarse = (a, b, m, v) precomputed on the box grid.
    Returns dict(a, b, logp (n,n) normalized log density, pmf (n,n), iters, edge_mass).
    """
    a, b, mc, vc = coarse
    L = loglik(mc, vc, d, use_var, noise).reshape(len(a), len(b))
    wlo, whi = _window_from(a, b, L, lo_box, hi_box, pad=2.0)
    for it in range(max_iter):
        fa, fb, pts = _grid(wlo, whi, N_FINE)
        m, v = model_batch(pts)
        Lf = loglik(m, v, d, use_var, noise).reshape(N_FINE, N_FINE)
        pmf = np.exp(Lf - Lf.max())
        pmf /= pmf.sum()
        # mass on window edges that are interior to the prior box
        edge = 0.0
        if wlo[0] > lo_box[0] + 1e-12: edge = max(edge, pmf[0, :].sum())
        if whi[0] < hi_box[0] - 1e-12: edge = max(edge, pmf[-1, :].sum())
        if wlo[1] > lo_box[1] + 1e-12: edge = max(edge, pmf[:, 0].sum())
        if whi[1] < hi_box[1] - 1e-12: edge = max(edge, pmf[:, -1].sum())
        nlo, nhi = _window_from(fa, fb, Lf, lo_box, hi_box, pad=3.0)
        if edge > 1e-6:                       # grow the window
            c, h = 0.5 * (wlo + whi), (whi - wlo)
            nlo, nhi = np.maximum(c - h, lo_box), np.minimum(c + h, hi_box)
        elif np.prod(nhi - nlo) > 0.4 * np.prod(whi - wlo):
            break                             # resolved: the mass fills the window
        wlo, whi = nlo, nhi
    logZ = Lf.max() + np.log(np.exp(Lf - Lf.max()).sum() * (fa[1] - fa[0]) * (fb[1] - fb[0]))
    return dict(a=fa, b=fb, logp=Lf - logZ, pmf=pmf, iters=it + 1, edge=edge)


def marginal_cdf(post, axis):
    """Marginal CDF on cell edges for parameter `axis` (0 or 1)."""
    x = post["a"] if axis == 0 else post["b"]
    pm = post["pmf"].sum(axis=1 - axis)
    h = x[1] - x[0]
    edges = np.concatenate([[x[0] - h / 2], x + h / 2])
    return edges, np.concatenate([[0.0], np.cumsum(pm)])


def quantile(post, axis, q):
    e, F = marginal_cdf(post, axis)
    return np.interp(q, F, e)


def cdf_at(post, axis, x):
    e, F = marginal_cdf(post, axis)
    return float(np.interp(x, e, F))


def w1_marginal(p, q, axis, width):
    ep, Fp = marginal_cdf(p, axis)
    eq, Fq = marginal_cdf(q, axis)
    x = np.linspace(min(ep[0], eq[0]), max(ep[-1], eq[-1]), 4000)
    return np.trapezoid(np.abs(np.interp(x, ep, Fp, 0, 1) - np.interp(x, eq, Fq, 0, 1)), x) / width


def kl_on_ref(ref, model_batch, d, use_var, q_post, noise=None):
    """KL(ref || q) on the reference grid; q normalized on its own grid."""
    _, _, pts = _grid([ref["a"][0], ref["b"][0]], [ref["a"][-1], ref["b"][-1]], N_FINE)
    m, v = model_batch(pts)
    # log normalizer of q from its own grid
    Lq_own = q_post["logp"]           # already normalized there; recover logZ via one point
    _, _, qpts = _grid([q_post["a"][0], q_post["b"][0]], [q_post["a"][-1], q_post["b"][-1]], N_FINE)
    mq, vq = model_batch(qpts[:1])
    logZq = loglik(mq, vq, d, use_var, noise)[0] - Lq_own.ravel()[0]
    logq = loglik(m, v, d, use_var, noise) - logZq
    p = ref["pmf"].ravel()
    lp = ref["logp"].ravel()
    mask = p > 0
    return float(np.sum(p[mask] * (lp[mask] - logq[mask])))


# ------------------------------------------------------------------ #
# Helpers for parallel FOM work                                      #
# ------------------------------------------------------------------ #

def _fom_chunk(pts):
    prob = make_problem(ACTIVE, False)
    return prob["fom"].batch(pts)


def fom_batch_parallel(pts, n_jobs=12):
    chunks = np.array_split(pts, n_jobs * 4)
    res = Parallel(n_jobs=n_jobs)(delayed(_fom_chunk)(c) for c in chunks)
    return np.vstack([r[0] for r in res]), np.vstack([r[1] for r in res])


def _coverage_one(r, d, th_true, coarse_all, surrogates, lo, hi, noises=None):
    """
    All posteriors for one dataset. Returns {method: dict(lo90, hi90, cdf_truth, kl, w1)}.
    noises: {name: None | (bias, Sigma)}; method keys are prefixed "name:" except for "iid".
    """
    prob = make_problem(ACTIVE, False)
    fom = prob["fom"]
    out = {}
    for nm, noise in (noises or {"iid": None}).items():
        pre = "" if nm == "iid" else f"{nm}:"
        ref = grid_posterior(fom.batch, d, False, coarse_all["fom"], lo, hi, noise=noise)
        out[pre + "FOM"] = _summ(ref, th_true)
        for key, sur in surrogates.items():
            for use_var in (False, True):
                meth = f"{pre}{key}|{'s2' if use_var else 'mean'}"
                sur_batch = partial(sur.batch, need_var=use_var)     # mean-only: skip the variance solves
                q = grid_posterior(sur_batch, d, use_var, coarse_all[key], lo, hi, noise=noise)
                s = _summ(q, th_true)
                s["kl"] = kl_on_ref(ref, sur_batch, d, use_var, q, noise)
                s["w1"] = max(w1_marginal(ref, q, j, hi[j] - lo[j]) for j in range(2))
                out[meth] = s
    return r, out


def _disc_chunk(Th):
    prob = make_problem(ACTIVE, False)
    th = np.tile(THETA_TRUE, (len(Th), 1))
    th[:, ACTIVE] = Th
    return np.array([np.log(prob["exp_data"].currents(t, MU0S)).ravel() - np.log(prob["exp"].currents(t, MU0S)).ravel()
                     for t in th])


def estimate_discrepancy(lo, hi, n=300, seed=12345, n_jobs=12):
    """
    Mean and covariance of delta = log J_data_model - log J_inference_model over the prior (paired
    runs of the two resolutions), so that d = m(theta) + delta + noise and the likelihood residual is
    d - bias - m(theta). Draws are independent of every test dataset. Returns (bias, Cov_delta, samples).
    """
    Th = np.random.default_rng(seed).uniform(lo, hi, (n, len(lo)))
    D = np.vstack(Parallel(n_jobs=n_jobs)(delayed(_disc_chunk)(c) for c in np.array_split(Th, 4 * n_jobs)))
    return D.mean(axis=0), np.cov(D.T), D


def _summ(post, th):
    return dict(lo90=[quantile(post, j, 0.05) for j in range(2)],
                hi90=[quantile(post, j, 0.95) for j in range(2)],
                cdf=[cdf_at(post, j, th[j]) for j in range(2)],
                edge=post["edge"], iters=post["iters"])


# ------------------------------------------------------------------ #

def main(R=200, seed=0, out=os.path.join(OUT_ROOT, "study_2d"), n_jobs=12, discrepancy=False, include_iid=True):
    os.makedirs(out, exist_ok=True)
    t_start = time.perf_counter()
    prob = make_problem(ACTIVE, False)
    lo, hi = prob["lo"], prob["hi"]
    fom = prob["fom"]
    print(f"2D study: active Sigma_t,S and c_S; sigma_meas={SIGMA_MEAS}, sigma_model={SIGMA_MODEL}, "
          f"sigma={SIGMA:.4f}; J0 known")

    # FOM cost per point (serial timing, currents only vs currents + Jacobian)
    th = THETA_TRUE[ACTIVE]
    for g in (False, True):
        fom(th, grad=g)
    t0 = time.perf_counter(); [fom(th, grad=False) for _ in range(40)]; t_val = (time.perf_counter() - t0) / 40
    t0 = time.perf_counter(); [fom(th, grad=True) for _ in range(40)]; t_grad = (time.perf_counter() - t0) / 40
    print(f"FOM cost: {1e3 * t_val:.2f} ms (currents), {1e3 * t_grad:.2f} ms (with Jacobian), "
          f"ratio {t_grad / t_val:.2f}")

    # Coarse box grid, FOM once (data independent)
    a, b, pts_c = _grid(lo, hi, N_COARSE)
    t0 = time.perf_counter()
    mc, vc = fom_batch_parallel(pts_c, n_jobs)
    print(f"coarse FOM grid {N_COARSE}^2 in {time.perf_counter() - t0:.0f}s")
    coarse_all = {"fom": (a, b, mc, vc)}

    # Surrogates: kind x N x design
    surrogates, train_info = {}, []
    for N in N_LIST:
        for rep in range(N_DESIGNS):
            X = latin_hypercube_sample(N, np.column_stack([lo, hi]), random_state=1000 * rep + N)
            Y, G, t_fom = fom_training_data(fom, X, True)
            for kind in ("gp", "ge"):
                sur = GPSurrogate(lo, hi, kind, n_restarts=3, n_jobs=n_jobs).fit(X, Y, G)
                key = f"{kind}|N{N}|r{rep}"
                surrogates[key] = sur
                coarse_all[key] = (a, b) + sur.batch(pts_c)
                train_info.append(dict(key=key, kind=kind, N=N, rep=rep, fit_time=sur.fit_time,
                                       fom_time=N * (t_grad if kind == "ge" else t_val)))
            print(f"  N={N:4d} design {rep}: fit gp {train_info[-2]['fit_time']:.1f}s, "
                  f"ge {train_info[-1]['fit_time']:.1f}s")

    # Test error of each surrogate
    rng = np.random.default_rng(seed + 99)
    Xt = rng.uniform(lo, hi, (400, 2))
    Yt, _ = fom_batch_parallel(Xt, n_jobs)
    for ti in train_info:
        m, v = surrogates[ti["key"]].batch(Xt)
        ti["rmse"] = float(np.sqrt(np.mean((m - Yt) ** 2)))
        ti["zrms"] = float(np.sqrt(np.mean((m - Yt) ** 2 / (v + 1e-300))))

    # Noise models: always the i.i.d. one; optionally the estimated correlated discrepancy
    noises = {"iid": None} if include_iid else {}
    disc = None
    if discrepancy:
        bias, Cd, Dsamp = estimate_discrepancy(lo, hi, n_jobs=n_jobs)
        noises["disc"] = (bias, SIGMA_MEAS ** 2 * np.eye(len(bias)) + Cd)
        disc = dict(bias=bias, cov=Cd, samples=Dsamp)
        print(f"discrepancy: mean bias {100 * bias.min():.2f}..{100 * bias.max():.2f} %, "
              f"sd {100 * np.sqrt(np.diag(Cd)).min():.2f}..{100 * np.sqrt(np.diag(Cd)).max():.2f} %")

    # Datasets: r = 0 is the truth; r >= 1 draws theta from the prior
    rng = np.random.default_rng(seed)
    thetas = np.vstack([THETA_TRUE[ACTIVE], rng.uniform(lo, hi, (R - 1, 2))])
    data = np.array([synth_data(prob, t, rng)[0] for t in thetas])

    # Only the r=0 dataset uses every design replicate; coverage uses design 0 (keeps runtime sane)
    sur_cov = {k: s for k, s in surrogates.items() if k.endswith("r0")}
    t0 = time.perf_counter()
    res0 = _coverage_one(0, data[0], thetas[0], coarse_all, surrogates, lo, hi, noises)[1]
    res = Parallel(n_jobs=n_jobs, verbose=0)(
        delayed(_coverage_one)(r, data[r], thetas[r], coarse_all, sur_cov, lo, hi, noises) for r in range(R))
    res = dict(res)
    print(f"posteriors for {R} datasets in {time.perf_counter() - t0:.0f}s")

    with open(os.path.join(out, "study_2d.pkl"), "wb") as f:
        pickle.dump(dict(thetas=thetas, data=data, res=res, res0=res0, train_info=train_info,
                         t_val=t_val, t_grad=t_grad, lo=lo, hi=hi, N_LIST=N_LIST, disc=disc,
                         sigma_meas=SIGMA_MEAS, sigma_model=SIGMA_MODEL), f)

    # Text summary
    meths = list(res[0].keys())
    print("\nCoverage of 90 % central intervals over", R, "datasets  [Sigma_t,S, c_S]")
    for mth in meths:
        cov = np.mean([[res[r][mth]["lo90"][j] <= thetas[r][j] <= res[r][mth]["hi90"][j]
                        for j in range(2)] for r in range(R)], axis=0)
        print(f"  {mth:22s} {cov[0]:.3f} {cov[1]:.3f}")
    print(flush=True)
    print(f"\ntotal {time.perf_counter() - t_start:.0f}s; saved {out}/study_2d.pkl")


if __name__ == "__main__":
    main()
