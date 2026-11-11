"""
sn_surrogates.py: forward models for the inverse problem, with a common
interface model(theta, grad) -> (m, v, dm, dv) over the active parameters.

  FOMModel        S_N log currents (+ adjoint Jacobian); v = 0
  GPSurrogate     one GP per log current, trained on an LHS design
                  kind="gp": standard GP (sklearn, ARD-RBF + white noise)
                  kind="ge": gradient-enhanced GP (repository GEGaussianProcess,
                             joint value-and-gradient ARD-RBF kernel)

Both GP kinds are evaluated with the same predictor: mean, latent predictive
variance s^2, and their exact gradients w.r.t. theta (needed by HMC). Inputs
are mapped to [0,1]^p by the prior box, each output is standardized, and the
gradients the GE-GP conditions on are chain-ruled into that space.
"""

import os
import sys
import time

import warnings

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "sklearn_implementation"))
from scipy.linalg import cho_solve, solve_triangular  # noqa: E402
from slab_experiment import SlabExperiment  # noqa: E402,F401


class FOMModel:
    """Log exiting currents of the S_N model, as a function of the active parameters."""

    def __init__(self, exp, mu0s, theta_fixed, active):
        self.exp, self.mu0s = exp, np.asarray(mu0s, float)
        self.theta_fixed = np.asarray(theta_fixed, float)
        self.active = np.asarray(active, int)
        self.n_evals = 0

    def full(self, th):
        t = self.theta_fixed.copy()
        t[self.active] = th
        return t

    def __call__(self, th, grad=False):
        self.n_evals += 1
        n = 2 * len(self.mu0s)
        if grad:
            J, dJ = self.exp.currents_and_jacobian(self.full(th), self.mu0s)
            dm = (dJ / J[:, :, None]).reshape(n, -1)[:, self.active]
            return np.log(J).ravel(), np.zeros(n), dm, np.zeros_like(dm)
        J = self.exp.currents(self.full(th), self.mu0s)
        return np.log(J).ravel(), np.zeros(n), None, None

    def batch(self, Theta):
        m = np.array([self(t)[0] for t in np.atleast_2d(Theta)])
        return m, np.zeros_like(m)


def fom_training_data(fom, Theta, with_grad):
    """Run the FOM on a design. Returns Y (N,n), G (N,n,p) or None, wall time [s]."""
    t0 = time.perf_counter()
    Y, G = [], []
    for th in Theta:
        m, _, dm, _ = fom(th, grad=with_grad)
        Y.append(m)
        G.append(dm)
    return np.array(Y), (np.array(G) if with_grad else None), time.perf_counter() - t0


# ------------------------------------------------------------------ #
# Per-output GP fit (run in parallel over outputs)                   #
# ------------------------------------------------------------------ #

def _fit_one(kind, Xn, y, g, n_restarts):
    """Returns (sf2, ells2 (p,), noise_f2, noise_d2) for one standardized output."""
    p = Xn.shape[1]
    warnings.filterwarnings("ignore")
    if kind == "gp":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
        kern = (ConstantKernel(1.0, (1e-3, 1e3)) * RBF(np.ones(p), (1e-3, 1e3))
                + WhiteKernel(1e-4, (1e-10, 1e-1)))
        gp = GaussianProcessRegressor(kernel=kern, n_restarts_optimizer=n_restarts,
                                      normalize_y=False, random_state=0).fit(Xn, y)
        k = gp.kernel_
        return (k.k1.k1.constant_value, np.atleast_1d(k.k1.k2.length_scale) ** 2,
                k.k2.noise_level, 0.0)
    from ge_gpr import GEGaussianProcess
    ge = GEGaussianProcess(active_dims=np.arange(p), n_restarts=n_restarts).fit(Xn, y, g)
    sf2, ells2, nf2, nd2 = ge._parse_theta(ge.theta_)
    return sf2, ells2, nf2, nd2


class GPSurrogate:
    def __init__(self, lo, hi, kind="gp", n_restarts=2, jitter=1e-8, n_jobs=-1):
        if kind not in ("gp", "ge"):
            raise ValueError("kind must be 'gp' or 'ge'")
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.rng_ = self.hi - self.lo
        self.kind, self.n_restarts, self.jitter, self.n_jobs = kind, n_restarts, jitter, n_jobs

    def fit(self, Theta, Y, G=None):
        t0 = time.perf_counter()
        Xn = (np.asarray(Theta) - self.lo) / self.rng_
        self.ymu, self.ysd = Y.mean(axis=0), Y.std(axis=0) + 1e-12
        Z = (Y - self.ymu) / self.ysd
        n_out, p = Y.shape[1], Xn.shape[1]
        Gz = None
        if self.kind == "ge":
            Gz = G * self.rng_[None, None, :] / self.ysd[None, :, None]
        hyp = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one)(self.kind, Xn, Z[:, k], None if Gz is None else Gz[:, k, :], self.n_restarts)
            for k in range(n_out))
        self.X, self.p, self.n_out = Xn, p, n_out
        self.sf2 = np.array([h[0] for h in hyp])
        self.ells2 = np.array([h[1] for h in hyp])
        self.L, self.alpha = [], []
        for k, (sf2, ells2, nf2, nd2) in enumerate(hyp):
            L = np.linalg.cholesky(self._K(sf2, ells2, nf2, nd2))
            y_aug = Z[:, k] if self.kind == "gp" else np.concatenate([Z[:, k], Gz[:, k, :].ravel()])
            self.L.append(L)
            self.alpha.append(cho_solve((L, True), y_aug))
        self.alpha = np.array(self.alpha)
        self.fit_time = time.perf_counter() - t0
        self.hyper = hyp
        return self

    def _K(self, sf2, ells2, nf2, nd2):
        X, p = self.X, self.X.shape[1]
        M = len(X)
        R = X[:, None, :] - X[None, :, :]
        Kff = sf2 * np.exp(-0.5 * np.sum(R ** 2 / ells2, axis=2))
        if self.kind == "gp":
            return Kff + (nf2 + self.jitter) * np.eye(M)
        Kfd = (Kff[:, :, None] * R / ells2).reshape(M, M * p)
        RmRn = R[:, :, :, None] * R[:, :, None, :] / (ells2[:, None] * ells2[None, :])
        Kdd = (Kff[:, :, None, None] * (np.eye(p) / ells2[:, None] - RmRn)).transpose(0, 2, 1, 3).reshape(M * p, M * p)
        n = M * (1 + p)
        K = np.empty((n, n))
        K[:M, :M] = Kff + nf2 * np.eye(M)
        K[:M, M:] = Kfd
        K[M:, :M] = Kfd.T
        K[M:, M:] = Kdd + nd2 * np.eye(M * p)
        return K + 1e-6 * np.eye(n)       # same jitter as GEGaussianProcess

    # -------------------------------------------------------------- #
    def _kstar(self, k, xs):
        """xs (B,p) normalized -> k* (B, n_aug)."""
        R = xs[:, None, :] - self.X[None, :, :]
        kff = self.sf2[k] * np.exp(-0.5 * np.sum(R ** 2 / self.ells2[k], axis=2))
        if self.kind == "gp":
            return kff
        B = len(xs)
        return np.hstack([kff, (kff[:, :, None] * R / self.ells2[k]).reshape(B, -1)])

    def batch(self, Theta, chunk=4096):
        Xs = (np.atleast_2d(Theta) - self.lo) / self.rng_
        B = len(Xs)
        m = np.empty((B, self.n_out))
        v = np.empty((B, self.n_out))
        for a in range(0, B, chunk):
            xs = Xs[a:a + chunk]
            for k in range(self.n_out):
                ks = self._kstar(k, xs)
                m[a:a + chunk, k] = ks @ self.alpha[k]
                w = solve_triangular(self.L[k], ks.T, lower=True, check_finite=False)
                v[a:a + chunk, k] = np.maximum(self.sf2[k] - np.sum(w ** 2, axis=0), 0.0)
        return self.ymu + self.ysd * m, self.ysd ** 2 * v

    def __call__(self, th, grad=False):
        xs = ((np.asarray(th) - self.lo) / self.rng_)[None, :]
        if not grad:
            m, v = self.batch(th)
            return m[0], v[0], None, None
        p, M = self.p, len(self.X)
        r = xs[0][None, :] - self.X                                      # (M, p)
        m, v = np.empty(self.n_out), np.empty(self.n_out)
        dm, dv = np.empty((self.n_out, p)), np.empty((self.n_out, p))
        for k in range(self.n_out):
            e2 = self.ells2[k]
            kff = self.sf2[k] * np.exp(-0.5 * np.sum(r ** 2 / e2, axis=1))  # (M,)
            dkff = -kff[:, None] * r / e2                                 # d k / d x*_n  (M, p)
            if self.kind == "gp":
                ks, dk = kff, dkff
            else:
                kfd = (kff[:, None] * r / e2).ravel()
                dkfd = kff[:, None, None] * (np.eye(p) / e2[:, None] - (r / e2)[:, :, None] * (r / e2)[:, None, :])
                ks = np.concatenate([kff, kfd])
                dk = np.vstack([dkff, dkfd.reshape(M * p, p)])
            w = solve_triangular(self.L[k], ks, lower=True, check_finite=False)
            a = solve_triangular(self.L[k], w, lower=True, trans="T", check_finite=False)
            m[k] = ks @ self.alpha[k]
            var = self.sf2[k] - w @ w
            dm[k] = dk.T @ self.alpha[k]
            if var > 0:
                v[k], dv[k] = var, -2.0 * dk.T @ a
            else:
                v[k], dv[k] = 0.0, 0.0
        sc = self.ysd[:, None] / self.rng_[None, :]
        return (self.ymu + self.ysd * m, self.ysd ** 2 * v, sc * dm, (self.ysd[:, None] * sc) * dv)
