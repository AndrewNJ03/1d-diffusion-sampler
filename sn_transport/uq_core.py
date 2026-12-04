"""
uq_core.py: likelihoods, sampler and convergence diagnostics shared by the
reference (FOM) and surrogate posteriors of the layered-slab inverse problem.

Statistical model (log currents, K angles x 2 faces = n data):

    d = log J0 + m(theta) + eps,   eps ~ N(0, diag(sigma^2 + v(theta)))

  m(theta)  model log currents (FOM, or surrogate posterior mean)
  v(theta)  0 for the FOM and for the mean-only likelihood; the surrogate
            predictive variance s^2(theta) for the variance-aware likelihood
  sigma^2   sigma_meas^2 + sigma_model^2

Prior: theta uniform on a box, log J0 ~ N(mean, sd^2) or fixed (known beam).

Sampling is done in u = (logit((theta - lo)/(hi - lo)), log J0), so the box
constraint disappears and the target is smooth; the log-Jacobian of the
transform is included. The sampler is HMC with a dense metric adapted in
windowed warmup (as in Stan) and dual-averaging step size. Every forward model
used here provides exact gradients (adjoint for the FOM, analytic for the GPs),
which is what makes HMC affordable.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import norm, rankdata


# ------------------------------------------------------------------ #
# Box <-> unconstrained transform                                    #
# ------------------------------------------------------------------ #

class LogitBox:
    def __init__(self, lo, hi):
        self.lo = np.asarray(lo, float)
        self.w = np.asarray(hi, float) - self.lo

    def to_theta(self, u):
        return self.lo + self.w * expit(u)

    def to_u(self, theta):
        s = np.clip((np.asarray(theta) - self.lo) / self.w, 1e-12, 1 - 1e-12)
        return np.log(s) - np.log1p(-s)

    def log_jac(self, u):
        """log |d theta / d u| summed over coordinates (last axis)."""
        return np.sum(np.log(self.w) - np.logaddexp(0.0, -u) - np.logaddexp(0.0, u), axis=-1)

    def dtheta_du(self, u):
        s = expit(u)
        return self.w * s * (1 - s)

    def grad_log_jac(self, u):
        return 1.0 - 2.0 * expit(u)


# ------------------------------------------------------------------ #
# Log posterior                                                      #
# ------------------------------------------------------------------ #

def gaussian_loglik(res, Sigma, v=None):
    """
    log N(res | 0, Sigma + diag(v)) up to the 2 pi constant, batched over leading axes of res.
    Returns (ll, res, S^-1) where S^-1 is for the last point when batched (used for gradients).
    """
    res = np.asarray(res, float)
    if v is None:
        L = np.linalg.cholesky(Sigma)
        z = np.linalg.solve(L, res.reshape(-1, res.shape[-1]).T)
        ll = (-0.5 * np.sum(z ** 2, axis=0) - np.sum(np.log(np.diag(L)))).reshape(res.shape[:-1])
        return ll, res, np.linalg.inv(Sigma)
    S = Sigma + v[..., :, None] * np.eye(Sigma.shape[0])
    Sinv = np.linalg.inv(S)
    ll = -0.5 * np.einsum("...i,...ij,...j->...", res, Sinv, res) - 0.5 * np.linalg.slogdet(S)[1]
    return ll, res, Sinv


class LogPosterior:
    """
    Parameters
    ----------
    model : callable model(theta, grad, need_var) -> (m, v, dm, dv) with shapes (n,), (n,), (n,p), (n,p);
            optional model.batch(Theta, need_var) -> (m (B,n), v (B,n)). need_var=False lets the
            model skip the predictive variance (v, dv may then be zero); it is set to use_var.
    d     : (n,) log data
    sigma : scalar total data std (meas + model error)
    lo, hi: prior box of the active parameters
    logJ0_prior : (mean, sd) to infer log J0 as a nuisance, or None to fix it at logJ0_fixed
    use_var : include the model's predictive variance in the likelihood
    """

    def __init__(self, model, d, sigma, lo, hi, logJ0_prior=None, logJ0_fixed=0.0, use_var=False,
                 noise_cov=None, bias=None):
        """noise_cov (n,n) replaces sigma^2 I and bias (n,) is subtracted from the data, for a
        correlated model-discrepancy term; with both None this is the i.i.d. model above."""
        self.model, self.d, self.sigma2 = model, np.asarray(d, float).ravel(), float(sigma) ** 2
        n = self.d.size
        self.Sigma = self.sigma2 * np.eye(n) if noise_cov is None else np.asarray(noise_cov, float)
        self.bias = np.zeros(n) if bias is None else np.asarray(bias, float)
        self.iid = noise_cov is None
        self.box = LogitBox(lo, hi)
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)
        self.p = len(self.lo)
        self.nuis = logJ0_prior is not None
        self.J0m, self.J0s = logJ0_prior if self.nuis else (logJ0_fixed, None)
        self.use_var = use_var
        self.dim = self.p + int(self.nuis)

    # z = (theta, log J0) in physical space -------------------------
    def z_from_u(self, u):
        u = np.asarray(u)
        th = self.box.to_theta(u[..., :self.p])
        return np.concatenate([th, u[..., self.p:]], axis=-1) if self.nuis else th

    def u_from_z(self, z):
        z = np.asarray(z)
        u = self.box.to_u(z[..., :self.p])
        return np.concatenate([u, z[..., self.p:]], axis=-1) if self.nuis else u

    def _lik(self, m, v, logJ0):
        res = self.d - self.bias - logJ0 - m
        if self.iid:
            S = self.sigma2 + (v if self.use_var else 0.0)
            ll = -0.5 * np.sum(res ** 2 / S + np.log(S), axis=-1)
            return ll, res, S
        return gaussian_loglik(res, self.Sigma, v if self.use_var else None)

    def logpost_theta_batch(self, Theta, logJ0=None):
        """Unnormalized log posterior density in theta space for a batch (grid use; J0 fixed)."""
        m, v = self.model.batch(Theta, need_var=self.use_var)
        lj = self.J0m if logJ0 is None else logJ0
        return self._lik(m, v, lj)[0]

    def __call__(self, u):
        """log target in u space and its gradient."""
        u = np.asarray(u, float)
        uth = u[:self.p]
        th = self.box.to_theta(uth)
        lj = u[self.p] if self.nuis else self.J0m
        m, v, dm, dv = self.model(th, grad=True, need_var=self.use_var)
        ll, res, S = self._lik(m, v, lj)
        if self.iid:
            g_m = res / S                                  # d ll / d m
            g_v = 0.5 * res ** 2 / S ** 2 - 0.5 / S        # d ll / d v
        else:
            Sinv = S                                       # gaussian_loglik returns S^-1 here
            g_m = Sinv @ res
            g_v = 0.5 * g_m ** 2 - 0.5 * np.diag(Sinv)
        g_th = g_m @ dm
        if self.use_var:
            g_th = g_th + g_v @ dv
        g_u = g_th * self.box.dtheta_du(uth) + self.box.grad_log_jac(uth)
        lp = ll + self.box.log_jac(uth)
        if self.nuis:
            lp -= 0.5 * ((lj - self.J0m) / self.J0s) ** 2
            g_u = np.append(g_u, g_m.sum() - (lj - self.J0m) / self.J0s ** 2)
        if not np.isfinite(lp):
            return -np.inf, np.zeros_like(u)
        return lp, g_u

    def gn_metric(self, u):
        """Inverse Gauss-Newton Hessian of -log target in u space (initial HMC metric)."""
        uth = u[:self.p]
        m, v, dm, _ = self.model(self.box.to_theta(uth), grad=True, need_var=self.use_var)
        S = self.Sigma + np.diag(v if self.use_var else np.zeros_like(m))
        Jz = dm * self.box.dtheta_du(uth)[None, :]
        if self.nuis:
            Jz = np.hstack([Jz, np.ones((len(m), 1))])
        H = Jz.T @ np.linalg.solve(S, Jz)
        s = expit(uth)
        H[np.arange(self.p), np.arange(self.p)] += 2 * s * (1 - s)
        if self.nuis:
            H[-1, -1] += 1.0 / self.J0s ** 2
        return np.linalg.inv(H + 1e-9 * np.eye(self.dim))

    def find_mode(self, u0, maxiter=300):
        res = minimize(lambda u: tuple(-a for a in self(u)), u0, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=maxiter))
        return res.x


# ------------------------------------------------------------------ #
# HMC with windowed dense-metric adaptation                          #
# ------------------------------------------------------------------ #

class _DualAveraging:
    def __init__(self, eps0, delta=0.8, gamma=0.05, t0=10.0, kappa=0.75):
        self.mu, self.delta, self.gamma, self.t0, self.kappa = np.log(10 * eps0), delta, gamma, t0, kappa
        self.Hbar, self.logeps_bar, self.t = 0.0, np.log(eps0), 0

    def update(self, acc):
        self.t += 1
        eta = 1.0 / (self.t + self.t0)
        self.Hbar = (1 - eta) * self.Hbar + eta * (self.delta - acc)
        logeps = self.mu - np.sqrt(self.t) / self.gamma * self.Hbar
        w = self.t ** (-self.kappa)
        self.logeps_bar = w * logeps + (1 - w) * self.logeps_bar
        return np.exp(logeps)


def _warmup_windows(n_warmup, init=75, term=50, first=25):
    """Stan-style slow-adaptation window end points."""
    ends, start, size = [], init, first
    last = n_warmup - term
    while start + size < last:
        nxt = start + size
        if nxt + 2 * size > last:      # final window absorbs the remainder
            nxt = last
        ends.append(nxt)
        start, size = nxt, size * 2
    if not ends or ends[-1] != last:
        ends.append(last)
    return ends


def hmc(target, u0, n_warmup, n_samples, rng, metric0=None, traj_len=3.0, max_steps=96, eps0=0.1):
    """
    target(u) -> (log density, gradient). Returns dict with samples (n_samples, d) in u space,
    acceptance, divergences, gradient evaluations, final step size and metric.
    """
    d = len(u0)
    C = np.eye(d) if metric0 is None else np.array(metric0)
    L = np.linalg.cholesky(C)
    u = np.array(u0, float)
    lp, g = target(u)
    eps = eps0
    da = _DualAveraging(eps)
    ends = set(_warmup_windows(n_warmup))
    win_start, win = 75, []
    out = np.empty((n_samples, d))
    n_grad, n_div, accs = 0, 0, []

    for it in range(n_warmup + n_samples):
        warm = it < n_warmup
        p0 = np.linalg.solve(L.T, rng.standard_normal(d))      # p ~ N(0, C^{-1})
        H0 = -lp + 0.5 * p0 @ C @ p0
        n_steps = int(min(max_steps, max(1, np.ceil(traj_len * rng.uniform(0.5, 1.5) / eps))))
        uu, pp, gg = u.copy(), p0 + 0.5 * eps * g, g
        lpp = lp
        ok = True
        for s in range(n_steps):
            uu = uu + eps * (C @ pp)
            lpp, gg = target(uu)
            n_grad += 1
            if not np.isfinite(lpp):
                ok = False
                break
            if s < n_steps - 1:
                pp = pp + eps * gg
        if ok:
            pp = pp + 0.5 * eps * gg
            H1 = -lpp + 0.5 * pp @ C @ pp
            dH = H1 - H0
            acc = float(np.exp(min(0.0, -dH))) if np.isfinite(dH) else 0.0
            if not np.isfinite(dH) or dH > 1000:
                n_div += (not warm)
        else:
            acc = 0.0
            n_div += (not warm)
        if rng.uniform() < acc:
            u, lp, g = uu, lpp, gg

        if warm:
            eps = da.update(acc)
            if it >= 75:
                win.append(u.copy())
            if it + 1 in ends:
                W = np.array(win)
                n = len(W)
                Cw = np.cov(W.T) if n > d + 1 else np.diag(np.var(W, axis=0) + 1e-6)
                C = (n / (n + 5.0)) * Cw + 1e-3 * (5.0 / (n + 5.0)) * np.eye(d)
                L = np.linalg.cholesky(C)
                win = []
                da = _DualAveraging(eps)
            if it == n_warmup - 1:
                eps = np.exp(da.logeps_bar)
        else:
            out[it - n_warmup] = u
            accs.append(acc)
    return dict(samples=out, accept=float(np.mean(accs)), divergences=n_div, n_grad=n_grad,
                eps=eps, metric=C)


# ------------------------------------------------------------------ #
# Diagnostics (Vehtari et al. 2021: rank-normalized split R-hat, ESS)#
# ------------------------------------------------------------------ #

def _z_scale(x):
    r = rankdata(x.ravel(), method="average").reshape(x.shape)
    return norm.ppf((r - 3.0 / 8.0) / (x.size + 0.25))


def _rhat_basic(ch):
    m, n = ch.shape
    W = ch.var(axis=1, ddof=1).mean()
    B = n * ch.mean(axis=1).var(ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W)


def _split(ch):
    n = ch.shape[1] // 2
    return np.vstack([ch[:, :n], ch[:, -n:]])


def rhat(chains):
    """Rank-normalized split R-hat (max of bulk and folded), per parameter. chains: (m, n, d)."""
    out = []
    for j in range(chains.shape[2]):
        x = _split(chains[:, :, j])
        bulk = _rhat_basic(_z_scale(x))
        fold = _rhat_basic(_z_scale(np.abs(x - np.median(x))))
        out.append(max(bulk, fold))
    return np.array(out)


def _ess_basic(ch):
    m, n = ch.shape
    f = np.fft.rfft(ch - ch.mean(axis=1, keepdims=True), n=2 * n, axis=1)
    acov = np.fft.irfft(f * np.conj(f), axis=1)[:, :n] / n
    chain_var = acov[:, 0] * n / (n - 1)
    W = chain_var.mean()
    var_plus = W * (n - 1) / n + (ch.mean(axis=1).var(ddof=1) if m > 1 else 0.0)
    rho = 1.0 - (W - acov.mean(axis=0)) / var_plus
    rho[0] = 1.0
    # Geyer initial positive + monotone sequence
    tau, prev = -1.0, np.inf
    for t in range(0, n - 1, 2):
        pair = rho[t] + rho[t + 1]
        if pair < 0:
            break
        pair = min(pair, prev)
        prev = pair
        tau += 2 * pair
    return m * n / max(tau, 1.0 / np.log10(m * n))


def ess_bulk(chains):
    return np.array([_ess_basic(_z_scale(_split(chains[:, :, j]))) for j in range(chains.shape[2])])


def ess_tail(chains, q=(0.05, 0.95)):
    out = []
    for j in range(chains.shape[2]):
        x = _split(chains[:, :, j])
        e = [_ess_basic((x <= np.quantile(x, qq)).astype(float)) for qq in q]
        out.append(min(e))
    return np.array(out)


def summarize_chains(chains, names, qs=(0.05, 0.5, 0.95)):
    """Per-parameter R-hat, ESS, and per-chain quantiles (to show chain-to-chain consistency)."""
    R, Eb, Et = rhat(chains), ess_bulk(chains), ess_tail(chains)
    perq = np.quantile(chains, qs, axis=1)       # (len(qs), m, d)
    rows = []
    for j, n in enumerate(names):
        rows.append(dict(name=n, rhat=R[j], ess_bulk=Eb[j], ess_tail=Et[j],
                         chain_q=perq[:, :, j].T))  # (m, len(qs))
    return rows
