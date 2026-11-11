"""
uq_setup.py: one place for the problem definition used by the reference,
surrogate and coverage studies, so every study sees identical settings.

Noise model (stated explicitly, per proposal feedback):
  sigma_meas  = 0.01   std of log(measured current), i.e. 1 % relative noise per current
  sigma_model = 0.003  S_N discretization allowance; the S16 / 25 cells/cm inference model
                       differs from the 100 cells/cm S48 data model by 0.07-0.33 % at the truth
  sigma       = sqrt(sigma_meas^2 + sigma_model^2) = 0.0104
  log J0 ~ N(0, 0.05^2)  (5 % beam-strength uncertainty) when J0 is a nuisance parameter

Results go OUTSIDE the repository (default /root/1d_diffusion_sampler/sn_uq_results,
override with SN_UQ_OUT).
"""

import os

import numpy as np
from joblib import Parallel, delayed

from slab_experiment import SlabExperiment
from slab_params import DEFAULT_THETA_TRUE
from sn_surrogates import FOMModel
from uq_core import LogPosterior, hmc

OUT_ROOT = os.environ.get("SN_UQ_OUT", "/root/1d_diffusion_sampler/sn_uq_results")

THETA_TRUE = np.array(DEFAULT_THETA_TRUE)
BEAM_DEG = (0.0, 30.0, 45.0, 60.0, 70.0, 80.0)
MU0S = np.cos(np.deg2rad(BEAM_DEG))
SIGMA_MEAS = 0.01
SIGMA_MODEL = 0.003
SIGMA = float(np.hypot(SIGMA_MEAS, SIGMA_MODEL))
SIGMA_J0 = 0.05
MODEL_RES = dict(cells_per_cm=25, n_angles=16)    # inference model
DATA_RES = dict(cells_per_cm=100, n_angles=48)    # synthetic-data model
NAMES = ["Sigma_t_S", "Sigma_t_D", "Sigma_t_C", "c_S", "c_D", "c_C"]
TEX = [r"$\Sigma_{t,S}$", r"$\Sigma_{t,D}$", r"$\Sigma_{t,C}$", r"$c_S$", r"$c_D$", r"$c_C$", r"$\log J_0$"]


def make_problem(active, nuisance_J0):
    exp = SlabExperiment(**MODEL_RES)
    exp_data = SlabExperiment(**DATA_RES)
    lo, hi = exp.sampler.bounds[active, 0], exp.sampler.bounds[active, 1]
    return dict(exp=exp, exp_data=exp_data, active=np.asarray(active), lo=lo, hi=hi,
                nuisance=nuisance_J0,
                fom=FOMModel(exp, MU0S, THETA_TRUE, active))


def synth_data(prob, theta_act, rng, logJ0=None):
    """Log data from the fine model + noise. Returns (d (12,), logJ0_true)."""
    th = THETA_TRUE.copy()
    th[prob["active"]] = theta_act
    if logJ0 is None:
        logJ0 = SIGMA_J0 * rng.standard_normal() if prob["nuisance"] else 0.0
    J = prob["exp_data"].currents(th, MU0S)
    return logJ0 + np.log(J).ravel() + SIGMA_MEAS * rng.standard_normal(J.size), logJ0


def make_logpost(prob, model, d, use_var=False):
    return LogPosterior(model, d, SIGMA, prob["lo"], prob["hi"],
                        logJ0_prior=(0.0, SIGMA_J0) if prob["nuisance"] else None,
                        logJ0_fixed=0.0, use_var=use_var)


def dispersed_inits(lp, n, seed):
    """Independent prior draws (theta uniform, log J0 from its prior) mapped to u space."""
    rng = np.random.default_rng(seed)
    th = rng.uniform(lp.lo, lp.hi, size=(n, lp.p))
    z = np.hstack([th, rng.normal(lp.J0m, lp.J0s, size=(n, 1))]) if lp.nuis else th
    return lp.u_from_z(z)


def _one_chain(lp, u0, n_warmup, n_samples, seed, traj_len):
    rng = np.random.default_rng(seed)
    try:
        metric0 = lp.gn_metric(u0)
        np.linalg.cholesky(metric0)
    except np.linalg.LinAlgError:
        metric0 = None
    res = hmc(lp, u0, n_warmup, n_samples, rng, metric0=metric0, traj_len=traj_len)
    res["z"] = lp.z_from_u(res["samples"])
    return res


def run_chains(lp, n_chains, n_warmup, n_samples, seed, traj_len=3.0, n_jobs=None):
    inits = dispersed_inits(lp, n_chains, seed)
    return Parallel(n_jobs=n_jobs or n_chains)(
        delayed(_one_chain)(lp, inits[c], n_warmup, n_samples, seed * 1000 + c, traj_len)
        for c in range(n_chains))
