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
from scipy.linalg.blas import dtrsv  # noqa: E402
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

    def __call__(self, th, grad=False, need_var=True):
        self.n_evals += 1
        n = 2 * len(self.mu0s)
        if grad:
            J, dJ = self.exp.currents_and_jacobian(self.full(th), self.mu0s)
            dm = (dJ / J[:, :, None]).reshape(n, -1)[:, self.active]
            return np.log(J).ravel(), np.zeros(n), dm, np.zeros_like(dm)
        J = self.exp.currents(self.full(th), self.mu0s)
        return np.log(J).ravel(), np.zeros(n), None, None

    def batch(self, Theta, need_var=True):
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

def ge_nlml_and_grad(theta, X, y_aug, jitter=1e-6):
    """
    Negative log marginal likelihood of the GE-GP and its exact gradient.

    Same kernel, layout and hyperparameters as GEGaussianProcess:
    theta = [log sf, log ell_1..p, log noise_f, log noise_d]. With W = K^-1 - alpha alpha^T,
    d nlml / d theta_j = 0.5 * sum(W * dK/d theta_j); the blocks of dK are formed in
    closed form from s = 1/ell^2 (d/d log ell_k = -2 s_k d/d s_k).
    """
    M, p = X.shape
    sf2 = np.exp(2 * theta[0])
    s = np.exp(-2 * theta[1:1 + p])
    nf2, nd2 = np.exp(2 * theta[1 + p]), np.exp(2 * theta[2 + p])
    R = X[:, None, :] - X[None, :, :]                               # (M, M, p)
    Kff = sf2 * np.exp(-0.5 * np.sum(R ** 2 * s, axis=2))
    Rs = R * s
    Kfd = Kff[:, :, None] * Rs                                      # (M, M, p)
    Kdd = Kff[:, :, None, None] * (np.diag(s)[None, None] - Rs[:, :, :, None] * Rs[:, :, None, :])
    n = M * (1 + p)
    K = np.empty((n, n))
    K[:M, :M] = Kff + nf2 * np.eye(M)
    K[:M, M:] = Kfd.reshape(M, M * p)
    K[M:, :M] = K[:M, M:].T
    K[M:, M:] = Kdd.transpose(0, 2, 1, 3).reshape(M * p, M * p) + nd2 * np.eye(M * p)
    K[np.diag_indices(n)] += jitter
    try:
        L = np.linalg.cholesky(K)
    except np.linalg.LinAlgError:
        return 1e10, np.zeros_like(theta)
    alpha = cho_solve((L, True), y_aug)
    nlml = 0.5 * y_aug @ alpha + np.sum(np.log(np.diag(L))) + 0.5 * n * np.log(2 * np.pi)
    W = cho_solve((L, True), np.eye(n)) - np.outer(alpha, alpha)
    Wff = W[:M, :M]
    Wfd = W[:M, M:].reshape(M, M, p)
    Wdd = W[M:, M:].reshape(M, p, M, p).transpose(0, 2, 1, 3)       # (M, M, p, p)
    g = np.empty_like(theta)
    # signal variance: every noiseless entry scales with sf2
    g[0] = np.sum(Wff * Kff) + 2 * np.sum(Wfd * Kfd) + np.sum(Wdd * Kdd)
    # length scales
    R2 = R ** 2
    Aff = Wff * Kff
    Bfd = np.sum(Wfd * Kfd, axis=2)
    Cdd = np.sum(Wdd * Kdd, axis=(2, 3))
    for k in range(p):
        d_ff = -0.5 * np.sum(Aff * R2[:, :, k])
        d_fd = -0.5 * np.sum(Bfd * R2[:, :, k]) + np.sum(Wfd[:, :, k] * Kff * R[:, :, k])
        d_dd = (-0.5 * np.sum(Cdd * R2[:, :, k]) + np.sum(Wdd[:, :, k, k] * Kff)
                - np.sum(Kff[:, :, None] * R[:, :, k, None] * Rs * Wdd[:, :, k, :])
                - np.sum(Kff[:, :, None] * Rs * R[:, :, k, None] * Wdd[:, :, :, k]))
        g[1 + k] = -2 * s[k] * 0.5 * (d_ff + 2 * d_fd + d_dd)
    g[1 + p] = nf2 * np.trace(Wff)
    g[2 + p] = nd2 * np.trace(W[M:, M:])
    return nlml, g


def fit_ge_hyper(Xn, y, G, n_restarts=2, seed=0):
    """L-BFGS-B on ge_nlml_and_grad with GEGaussianProcess's bounds, start and restart scheme."""
    from scipy.optimize import minimize
    p = Xn.shape[1]
    y_aug = np.concatenate([y, G.ravel()])
    bounds = [(-5.0, 5.0)] * (1 + p) + [(-10.0, 0.0), (-10.0, 0.0)]
    theta0 = np.zeros(3 + p)
    theta0[1 + p] = theta0[2 + p] = np.log(1e-3)
    rng = np.random.default_rng(seed)
    best = None
    for r in range(n_restarts + 1):
        th = theta0 if r == 0 else np.concatenate([rng.uniform(-2, 2, 1 + p), rng.uniform(-8, -2, 2)])
        res = minimize(ge_nlml_and_grad, th, args=(Xn, y_aug), jac=True, method="L-BFGS-B",
                       bounds=bounds, options=dict(maxiter=500))
        if best is None or res.fun < best.fun:
            best = res
    t = best.x
    return np.exp(2 * t[0]), np.exp(2 * t[1:1 + p]), np.exp(2 * t[1 + p]), np.exp(2 * t[2 + p])


def _fit_one(kind, Xn, y, g, n_restarts, ge_fitter="analytic"):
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
    if ge_fitter == "analytic":
        return fit_ge_hyper(Xn, y, g, n_restarts)
    from ge_gpr import GEGaussianProcess
    ge = GEGaussianProcess(active_dims=np.arange(p), n_restarts=n_restarts).fit(Xn, y, g)
    sf2, ells2, nf2, nd2 = ge._parse_theta(ge.theta_)
    return sf2, ells2, nf2, nd2


class GPSurrogate:
    def __init__(self, lo, hi, kind="gp", n_restarts=2, jitter=1e-8, n_jobs=-1, ge_fitter="analytic",
                 trend="none"):
        if kind not in ("gp", "ge"):
            raise ValueError("kind must be 'gp' or 'ge'")
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.rng_ = self.hi - self.lo
        self.kind, self.n_restarts, self.jitter, self.n_jobs = kind, n_restarts, jitter, n_jobs
        self.ge_fitter = ge_fitter     # "analytic" (exact LML gradient) or "repo" (GEGaussianProcess, FD gradient)
        if trend not in ("none", "linear"):
            raise ValueError("trend must be 'none' or 'linear'")
        self.trend = trend             # "linear": GP on residuals of a least-squares plane b0 + b.x

    def fit(self, Theta, Y, G=None):
        t0 = time.perf_counter()
        Xn = (np.asarray(Theta) - self.lo) / self.rng_
        self.ymu, self.ysd = Y.mean(axis=0), Y.std(axis=0) + 1e-12
        Z = (Y - self.ymu) / self.ysd
        Gz = None
        if self.kind == "ge":
            Gz = G * self.rng_[None, None, :] / self.ysd[None, :, None]
        n_out, p = Y.shape[1], Xn.shape[1]
        self.b0, self.b = np.zeros(n_out), np.zeros((n_out, p))
        if self.trend == "linear":
            # values: z = b0 + b.x ; GE-GP also fits gradient rows: dz/dx = b
            D = np.hstack([np.ones((len(Xn), 1)), Xn])
            if self.kind == "ge":
                Dg = np.hstack([np.zeros((len(Xn) * p, 1)), np.tile(np.eye(p), (len(Xn), 1))])
                D = np.vstack([D, Dg])
            for k in range(n_out):
                t = Z[:, k] if self.kind == "gp" else np.concatenate([Z[:, k], Gz[:, k, :].ravel()])
                c = np.linalg.lstsq(D, t, rcond=None)[0]
                self.b0[k], self.b[k] = c[0], c[1:]
            Z = Z - self.b0[None, :] - Xn @ self.b.T
            if self.kind == "ge":
                Gz = Gz - self.b[None, :, :]
        hyp = Parallel(n_jobs=self.n_jobs)(
            delayed(_fit_one)(self.kind, Xn, Z[:, k], None if Gz is None else Gz[:, k, :], self.n_restarts,
                              self.ge_fitter)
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
        self.calibrated = False      # set True to multiply s^2 by the LOO factor var_scale
        self.fit_time = time.perf_counter() - t0
        self.hyper = hyp
        return self

    def __getattr__(self, name):
        # var_scale (LOO variance inflation) costs a K^-1 per output, so it is computed on first
        # use instead of at every fit; it is only read when calibrated=True.
        if name == "var_scale" and "L" in self.__dict__:
            self.var_scale = np.array([self._loo_scale(k) for k in range(self.n_out)])
            return self.var_scale
        raise AttributeError(name)

    def _loo_scale(self, k):
        """
        Leave-one-out variance inflation for output k: mean of e_i^2 / var_i over training points,
        where point i's whole block (its value and, for GE-GP, its gradients) is left out.
        Closed form from K^-1 and alpha (Rasmussen & Williams 5.4.2, block version).
        """
        L, a = self.L[k], self.alpha[k]
        n = L.shape[0]
        Kinv = cho_solve((L, True), np.eye(n))
        M, p = len(self.X), self.p
        z2 = []
        for i in range(M):
            I = [i] if self.kind == "gp" else [i] + list(M + i * p + np.arange(p))
            B = np.linalg.inv(Kinv[np.ix_(I, I)])          # LOO predictive covariance of the block
            e = B @ a[I]                                     # LOO residual (truth - prediction)
            z2.append(e[0] ** 2 / B[0, 0])
        return float(np.mean(z2))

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

    def batch(self, Theta, chunk=4096, need_var=True):
        """Mean and predictive variance on a batch. need_var=False skips the O(n^2) solves (v = 0)."""
        Xs = (np.atleast_2d(Theta) - self.lo) / self.rng_
        B = len(Xs)
        m = np.empty((B, self.n_out))
        v = np.zeros((B, self.n_out))
        for a in range(0, B, chunk):
            xs = Xs[a:a + chunk]
            for k in range(self.n_out):
                ks = self._kstar(k, xs)
                m[a:a + chunk, k] = ks @ self.alpha[k] + self.b0[k] + xs @ self.b[k]
                if need_var:
                    w = solve_triangular(self.L[k], ks.T, lower=True, check_finite=False)
                    v[a:a + chunk, k] = np.maximum(self.sf2[k] - np.sum(w ** 2, axis=0), 0.0)
        sc = self.var_scale if self.calibrated else 1.0
        return self.ymu + self.ysd * m, sc * self.ysd ** 2 * v

    def __call__(self, th, grad=False, need_var=True):
        """
        (m, v, dm, dv) at one point. need_var=False returns v = dv = 0 and skips the two O(n^2)
        triangular solves per output; the mean and its gradient then cost O(n p) per output.
        """
        xs = ((np.asarray(th) - self.lo) / self.rng_)[None, :]
        if not grad:
            m, v = self.batch(th, need_var=need_var)
            return m[0], v[0], None, None
        p, M, K = self.p, len(self.X), self.n_out
        r = xs[0][None, :] - self.X                                      # (M, p)
        e2 = self.ells2[:, None, :]                                      # (K, 1, p)
        q = r[None, :, :] / e2                                           # (K, M, p)
        kff = self.sf2[:, None] * np.exp(-0.5 * np.sum(r[None, :, :] ** 2 / e2, axis=2))   # (K, M)
        dkff = -kff[:, :, None] * q                                      # d k / d x*_n  (K, M, p)
        if self.kind == "gp":
            ks, dk = kff, dkff
        else:
            dkfd = kff[:, :, None, None] * (np.eye(p)[None, None] / e2[:, :, :, None]
                                            - q[:, :, :, None] * q[:, :, None, :])   # (K, M, p, p)
            ks = np.concatenate([kff, (kff[:, :, None] * q).reshape(K, M * p)], axis=1)
            dk = np.concatenate([dkff, dkfd.reshape(K, M * p, p)], axis=1)
        m = np.einsum("kn,kn->k", ks, self.alpha) + self.b0 + self.b @ xs[0]
        dm = np.matmul(self.alpha[:, None, :], dk)[:, 0, :] + self.b
        v, dv = np.zeros(K), np.zeros((K, p))
        if need_var:
            for k in range(K):
                # L w = k*, L^T a = w, on U = L^T (a Fortran-ordered view of L: BLAS takes it without a copy)
                U = self.L[k].T
                w = dtrsv(U, ks[k], lower=0, trans=1)
                var = self.sf2[k] - w @ w
                if var > 0:
                    v[k], dv[k] = var, -2.0 * (dtrsv(U, w, lower=0, trans=0) @ dk[k])
        sc = self.ysd[:, None] / self.rng_[None, :]
        vs = self.var_scale if self.calibrated else np.ones(self.n_out)
        return (self.ymu + self.ysd * m, vs * self.ysd ** 2 * v, sc * dm, (vs * self.ysd)[:, None] * sc * dv)
