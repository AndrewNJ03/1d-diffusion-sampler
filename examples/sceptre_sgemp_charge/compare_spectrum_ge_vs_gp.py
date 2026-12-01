"""
compare_spectrum_ge_vs_gp.py: GE-GPR vs standard GP on the PITHON spectrum knobs
(E0, a, Ec, fK) of generate_samples.py, with the adjoint gradients from
spectrum_sensitivity.py.

Same rules as compare_ge_vs_gp.py, whose fitting, metrics, summary and plots this
reuses: both models get the same training and held-out cases, values, kernel family,
hyperparameter ranges, jitter and restarts, scaled from the training subset only.

What it adds is how well each model has learned the dependence on EACH knob: at every
held-out case both models' posterior-mean gradients are compared with the adjoint
dq/dθ_k, giving one error per knob,

    eps_grad_k = || dq̂/dθ_k − dq/dθ_k ||_2 / || dq/dθ_k ||_2   over the held-out cases,

plotted against M in <study>_parameter_learning.png, one panel per knob. GE-GPR sees
gradients only at training cases, so this is a held-out test for it as well.

Inputs: --inputs spectrum (default) uses the sampled spectrum knobs. --inputs all adds
the sampled thicknesses, which needs a table made with --geometry-table.

Outputs in --out-dir:
  comparison_results.csv, comparison_summary.csv, predictions.npz, run_info.json
  <study>_learning_curves.png      held-out eps_q against M and against solves
  <study>_parameter_learning.png   held-out gradient error per knob against M
  <study>_length_scales.png        fitted length scale per knob against M
  <study>_gradient_parity.png      predicted vs adjoint dq/dθ_k at the largest M
  <study>_calibration.png, <study>_parity.png, <study>_bands_<knob>.png

    python3 compare_spectrum_ge_vs_gp.py --table RESULTS/qoi_spectrum_adjoint.csv --out-dir RESULTS/spectrum_cmp
    python3 compare_spectrum_ge_vs_gp.py --synthetic --out-dir /tmp/spectrum_cmp     # no transport data
"""

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed

from band_plots import ge_hyperparameters, gp_hyperparameters, predict_ge, predict_gp
from compare_ge_vs_gp import (GE, GP, MODEL_STYLE, SOLVES_PER_CASE, _curve, _style_axes, fit_pair, metrics,
                              plot_calibration, plot_learning_curves, plot_parity, plot_slices, pool_sizes,
                              print_summary, relative_l2_error, split_cases, summarize, write_csv)
from generate_samples import (GEOMETRY_BOUNDS, SPECTRUM_BOUNDS, SPECTRUM_PARAMS, build_design,
                              group_values, spectrum_jacobian, write_cases)
from spectrum_sensitivity import (GEOMETRY_INPUTS, GRADIENT_COLUMN, SPECTRUM_TABLE, read_spectrum_table,
                                  write_spectrum_table)

LABELS = dict(E0="E0 (endpoint, keV)", a="a (roll-off exponent)", Ec="Ec (low-energy cutoff, keV)",
              fK="fK (K-line fraction)", r="r (K-beta share)", void_thickness="void thickness",
              dielectric_thickness="dielectric thickness", shield_thickness="shield thickness")


# --------------------------------------------------------------------------- #
# Data                                                                        #
# --------------------------------------------------------------------------- #

def load_data(table_path, inputs="spectrum", allow_failed=False, q_column="q") -> dict:
    """dict(X, y, G, train, test, names, case_ids) of usable cases, as compare_ge_vs_gp.load_study_data."""
    rows = read_spectrum_table(table_path)
    if not rows:
        raise SystemExit(f"{table_path} has no cases")
    candidates = [k for k in SPECTRUM_PARAMS if GRADIENT_COLUMN[k] in rows[0]]
    if inputs == "all":
        candidates = [k for k in GEOMETRY_INPUTS if GRADIENT_COLUMN[k] in rows[0]] + candidates
    names = [k for k in candidates if np.ptp([r[k] for r in rows]) > 0]
    if not names:
        raise SystemExit("no input with a gradient varies in this table")
    bad_grad = [r["case_id"] for r in rows if not all(np.isfinite(r[GRADIENT_COLUMN[k]]) for k in names)]
    bad_status = [r["case_id"] for r in rows if r["status"] == 2 and not allow_failed]
    keep = [r for r in rows if r["case_id"] not in set(bad_grad) | set(bad_status)]
    if bad_grad or bad_status:
        print(f"Dropped {len(bad_grad)} case(s) without gradients and {len(bad_status)} with status 2 "
              "(failed checks; see spectrum_sensitivity.py)")
    roles = np.array([r["role"] for r in keep])
    return dict(X=np.array([[r[k] for k in names] for r in keep]), y=np.array([r[q_column] for r in keep]),
                G=np.array([[r[GRADIENT_COLUMN[k]] for k in names] for r in keep]),
                train=np.where(roles == "train")[0], test=np.where(roles == "test")[0], names=names,
                case_ids=np.array([r["case_id"] for r in keep]))


def hold_out(d: dict, fraction: float, seed: int = 0) -> None:
    """Make a held-out set when the design has none (every role 'train'). With --splits the
    comparison then redraws a test set of this size per split; without it this one is fixed."""
    n = len(d["train"]) + len(d["test"])
    n_test = int(round(fraction * n))
    if not 0 < n_test < n - 1:
        raise SystemExit(f"--test-fraction {fraction} leaves no usable train/test split of {n} cases")
    idx = np.random.default_rng(seed).permutation(n)
    d["test"], d["train"] = np.sort(idx[:n_test]), np.sort(idx[n_test:])
    print(f"No 'test' roles in the table: holding out {n_test} of {n} usable cases "
          f"(--test-fraction {fraction}).")


# --------------------------------------------------------------------------- #
# Gradients of the posterior means                                            #
# --------------------------------------------------------------------------- #

def gp_mean_gradient(gpr, X: np.ndarray) -> np.ndarray:
    """d(mean)/dx of a fitted sklearn GPR with matched_gp_kernel (C * RBF + White), (n, p)."""
    k = gpr.kernel_.k1
    c, ell = float(k.k1.constant_value), np.atleast_1d(k.k2.length_scale)
    R = X[:, None, :] - gpr.X_train_[None, :, :]
    kxx = c * np.exp(-0.5 * np.sum((R / ell) ** 2, axis=2))
    return np.einsum("tj,tjm,j->tm", kxx, -R / ell ** 2, gpr.alpha_)


def physical_gradients(fit, X_t_n) -> dict:
    """dq/dθ at standardized inputs X_t_n for both models, in the table's units."""
    scale = fit["y_sd"] / fit["x_scaler"].scale_
    return {GE: fit["ge"].predict_gradient(X_t_n) * scale, GP: gp_mean_gradient(fit["gp"], X_t_n) * scale}


# --------------------------------------------------------------------------- #
# Comparison                                                                  #
# --------------------------------------------------------------------------- #

def run_one(study, seed, m, d, order, test, n_restarts, ge_noise="shared"):
    """One seed and size: compare_ge_vs_gp.run_one plus per-knob gradient errors."""
    idx = order[:m]
    base = dict(study=study, seed=seed, M=m)
    try:
        fit = fit_pair(d["X"][idx], d["y"][idx], d["G"][idx], seed, n_restarts, ge_noise)
    except np.linalg.LinAlgError as exc:
        return [dict(base, model=model, solves=m * SOLVES_PER_CASE[model], fit_status=f"failed: {exc}")
                for model in (GE, GP)], {}
    X_t = fit["x_scaler"].transform(d["X"][test])
    y_t, G_t = d["y"][test], d["G"][test]
    preds = {GE: predict_ge(fit["ge"], X_t, fit["y_mu"], fit["y_sd"]),
             GP: predict_gp(fit["gp"], X_t, fit["y_mu"], fit["y_sd"])}
    grads = physical_gradients(fit, X_t)
    hypers = {GE: ge_hyperparameters(fit["ge"]), GP: gp_hyperparameters(fit["gp"])}
    rows = []
    for model in (GE, GP):
        row = dict(base, model=model, solves=m * SOLVES_PER_CASE[model], fit_status="ok",
                   **metrics(preds[model], y_t), log_mll=hypers[model]["lml"],
                   fit_seconds=fit["times"][model], hyperparameters=json.dumps(hypers[model]["values"]),
                   at_bound=";".join(hypers[model]["at_bound"]))
        for j, name in enumerate(d["names"]):
            row[f"eps_grad_{name}"] = relative_l2_error(grads[model][:, j], G_t[:, j])
            # Length scale in the knob's own units: the fits work on standardized inputs.
            row[f"length_scale_{name}"] = hypers[model]["values"][f"ell_{j}"] * fit["x_scaler"].scale_[j]
        rows.append(row)
    for model in (GE, GP):
        preds[model]["grad"] = grads[model]
    return rows, {(study, seed, m): preds}


def run_comparison(d, study, sizes, seeds, n_restarts, n_jobs=1, redraw=False, ge_noise="shared"):
    pool = len(d["train"])
    use = sorted({m for m in (sizes or pool_sizes(pool)) if 2 <= m <= pool} | ({pool} if pool >= 2 else set()))
    if not use or len(d["test"]) == 0:
        raise SystemExit(f"need training and held-out cases; have {pool} and {len(d['test'])}")
    d["sizes"], d["split_test"] = use, {}
    tasks = []
    for seed in seeds:
        order, test = split_cases(d, seed, redraw)
        d["split_test"][seed] = test
        tasks += [delayed(run_one)(study, seed, m, d, order, test, n_restarts, ge_noise) for m in use]
    print(f"Fitting {len(tasks)} model pairs on {n_jobs} process(es); inputs: {', '.join(d['names'])}")
    results = Parallel(n_jobs=n_jobs)(tasks)
    rows = [r for res in results for r in res[0]]
    preds = {k: v for res in results for k, v in res[1].items()}
    n_unique = len(set().union(*map(set, d["split_test"].values())))
    for r in rows:
        r["n_unique_test"] = n_unique
    return rows, preds


def summarize_gradients(rows, names) -> list:
    """Median held-out gradient error per knob, M and model."""
    ok = [r for r in rows if r["fit_status"] == "ok"]
    out = []
    for m in sorted({r["M"] for r in ok}):
        row = dict(M=m)
        for model in (GE, GP):
            for name in names:
                vals = [r[f"eps_grad_{name}"] for r in ok if r["M"] == m and r["model"] == model]
                row[f"{model}_eps_grad_{name}_median"] = float(np.median(vals)) if vals else np.nan
        out.append(row)
    return out


# --------------------------------------------------------------------------- #
# Plots                                                                       #
# --------------------------------------------------------------------------- #

def _panel_grid(n):
    cols = 2 if n > 1 else 1
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 3.8 * rows), squeeze=False)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    return fig, axes.flat


def plot_parameter_learning(rows, names, study, out_dir):
    """Held-out gradient error per knob against M, GE-GPR vs GP: how well each knob is learned."""
    fig, axes = _panel_grid(len(names))
    for ax, name in zip(axes, names):
        for model in (GE, GP):
            label, color, style, marker = MODEL_STYLE[model]
            x, med, q1, q3 = _curve(rows, study, model, f"eps_grad_{name}", "M")
            ax.fill_between(x, q1, q3, color=color, alpha=0.18, lw=0)
            ax.plot(x, med, style, color=color, lw=2, marker=marker, ms=5, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"∂q/∂{name}", fontsize=11)
        ax.set_xlabel("training cases M")
        ax.set_ylabel("held-out gradient error")
        _style_axes(ax)
    axes[0].legend(frameon=False)
    what = "spectrum knob" if all(n in SPECTRUM_PARAMS for n in names) else "input"
    fig.suptitle(f"Learning each {what}: relative L2 error of the predicted ∂q/∂θ_k\n"
                 "against the adjoint, on held-out cases (median and quartiles over seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / f"{study}_parameter_learning.png", dpi=150)
    plt.close(fig)


def plot_length_scales(rows, names, study, out_dir):
    """Fitted length scale per knob, in the knob's units: short means q varies fast along it."""
    fig, axes = _panel_grid(len(names))
    for ax, name in zip(axes, names):
        for model in (GE, GP):
            label, color, style, marker = MODEL_STYLE[model]
            x, med, q1, q3 = _curve(rows, study, model, f"length_scale_{name}", "M")
            ax.fill_between(x, q1, q3, color=color, alpha=0.18, lw=0)
            ax.plot(x, med, style, color=color, lw=2, marker=marker, ms=5, label=label)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(LABELS.get(name, name), fontsize=11)
        ax.set_xlabel("training cases M")
        ax.set_ylabel("fitted length scale")
        _style_axes(ax)
    axes[0].legend(frameon=False)
    fig.suptitle("Fitted ARD length scale per knob (median and quartiles over seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / f"{study}_length_scales.png", dpi=150)
    plt.close(fig)


def plot_gradient_parity(preds, G_test, names, study, seed, m, out_dir):
    """Predicted vs adjoint dq/dθ_k on held-out cases at one fit, both models per panel."""
    fig, axes = _panel_grid(len(names))
    pair = preds[(study, seed, m)]
    for j, (ax, name) in enumerate(zip(axes, names)):
        true = G_test[:, j]
        lims = [true.min(), true.max()]
        for model in (GP, GE):
            label, color, _, marker = MODEL_STYLE[model]
            err = relative_l2_error(pair[model]["grad"][:, j], true)
            ax.plot(true, pair[model]["grad"][:, j], marker, ms=4, color=color, alpha=0.75,
                    label=f"{label} ({err:.1e})")
        ax.plot(lims, lims, color="#52514e", lw=1)
        ax.set_title(f"∂q/∂{name}", fontsize=11)
        ax.set_xlabel("adjoint")
        ax.set_ylabel("predicted")
        ax.legend(frameon=False, fontsize=8)
        _style_axes(ax)
    fig.suptitle(f"Held-out gradients, M = {m}, seed {seed} (legend: relative L2 error)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_dir / f"{study}_gradient_parity.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Synthetic response                                                          #
# --------------------------------------------------------------------------- #

def synthetic_importance():
    """Charge per unit group value: rises toward the K-edge region, falls at low energy."""
    from generate_samples import EDGES_MEV
    e = np.sqrt(EDGES_MEV[:-1] * EDGES_MEV[1:]) * 1000.0
    return 1e-8 * (np.exp(-((np.log(e) - np.log(70.0)) / 0.9) ** 2) + 0.3 * (1 - np.exp(-e / 25.0)))


def write_synthetic_table(out_dir, n_train=120, n_test=60, seed=1, gradient_error="none"):
    """Design over the spectrum knobs and q = sum_g I_g s_g(θ), exact gradients, in spectrum_sensitivity's format."""
    out_dir = Path(out_dir)
    bounds = {**{k: (v[0], v[0]) for k, v in GEOMETRY_BOUNDS.items()}, **SPECTRUM_BOUNDS}
    X, roles = build_design(bounds, n_train, n_test, seed=seed, n_candidates=50)
    write_cases(out_dir, X, roles, bounds, {}, "fraction")
    knobs = [k for k in SPECTRUM_PARAMS if SPECTRUM_BOUNDS[k][0] < SPECTRUM_BOUNDS[k][1]]
    I = synthetic_importance()
    rows = []
    for cid, (x, role) in enumerate(zip(X, roles)):
        p = {k: x[list(bounds).index(k)] for k in SPECTRUM_PARAMS}
        s = group_values("fraction", **p)
        g = I @ spectrum_jacobian(knobs, **p)
        rows.append(dict(case_id=cid, role=role, **p, q=float(I @ s), q_boundary=float(I @ s),
                         q_spectrum=float(I @ s), identity_error=0.0, beam_residual=0.0,
                         photon_importance_rel=1.0, status=0, **{GRADIENT_COLUMN[k]: v for k, v in zip(knobs, g)}))
    if gradient_error == "wrong":       # right size, unrelated to the response
        perm = np.random.default_rng(seed).permutation(len(rows))
        grads = [{GRADIENT_COLUMN[k]: rows[i][GRADIENT_COLUMN[k]] for k in knobs} for i in perm]
        for r, gr in zip(rows, grads):
            r.update(gr)
    path = out_dir / SPECTRUM_TABLE
    write_spectrum_table(path, rows, knobs, knobs)
    return path


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #

def main(argv=None):
    ap = argparse.ArgumentParser(description="GE-GPR vs standard GP on the spectrum knobs")
    ap.add_argument("--table", help="qoi_spectrum_adjoint.csv from spectrum_sensitivity.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--inputs", default="spectrum", choices=["spectrum", "all"],
                    help="all: also the sampled thicknesses (table made with --geometry-table)")
    ap.add_argument("--allow-failed", action="store_true", help="keep status-2 cases")
    ap.add_argument("--q-column", default="q", choices=["q", "q_boundary", "q_spectrum"],
                    help="value the surrogates fit: q = <Q+, psi> (default), or the boundary form the "
                    "spectrum gradients differentiate")
    ap.add_argument("--sizes", nargs="+", type=int, help="default: chosen from the training pool")
    ap.add_argument("--seeds", type=int, default=5, help="number of random training orders")
    ap.add_argument("--splits", type=int, help="redraw train and test this many times (replaces --seeds)")
    ap.add_argument("--test-fraction", type=float, default=0.25,
                    help="share of usable cases held out when the table has no 'test' roles (default: %(default)s)")
    ap.add_argument("--ge-noise", default="shared", choices=["shared", "per-dim"])
    ap.add_argument("--restarts", type=int, default=5)
    ap.add_argument("--n-jobs", type=int, default=1)
    ap.add_argument("--synthetic", action="store_true", help="analytic response, no transport data needed")
    ap.add_argument("--synthetic-gradient-error", default="none", choices=["none", "wrong"])
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.synthetic:
        table_path = write_synthetic_table(out_dir, gradient_error=a.synthetic_gradient_error)
    elif a.table:
        table_path = Path(a.table)
    else:
        ap.error("pass --table, or --synthetic")

    study = "spectrum" if a.inputs == "spectrum" else "spectrum_geometry"
    d = load_data(table_path, a.inputs, a.allow_failed, a.q_column)
    if len(d["test"]) == 0:
        hold_out(d, a.test_fraction)
    seeds = list(range(1, (a.splits or a.seeds) + 1))
    rows, preds = run_comparison(d, study, a.sizes, seeds, a.restarts, a.n_jobs, bool(a.splits), a.ge_noise)
    summary = summarize(rows)
    grad_summary = summarize_gradients(rows, d["names"])
    write_csv(out_dir / "comparison_results.csv", rows)
    write_csv(out_dir / "comparison_summary.csv", summary)
    write_csv(out_dir / "gradient_summary.csv", grad_summary)
    arrays = {f"{study}__seed{seed}__M{m}__{model}__{key}": val
              for (_, seed, m), pair in preds.items() for model, pred in pair.items() for key, val in pred.items()}
    for seed, test in d["split_test"].items():
        arrays[f"{study}__seed{seed}__test_case_ids"] = d["case_ids"][test]
    np.savez(out_dir / "predictions.npz", **arrays)
    n_failed = sum(r["fit_status"] != "ok" for r in rows) // 2
    (out_dir / "run_info.json").write_text(json.dumps(dict(
        table=str(table_path), inputs=d["names"], seeds=seeds, restarts=a.restarts,
        splits_redrawn=bool(a.splits), ge_noise=a.ge_noise, q_column=a.q_column, synthetic=a.synthetic,
        failed_fits=n_failed, cases=dict(train=len(d["train"]), test=len(d["test"]))), indent=2))

    print_summary(summary, len(seeds), bool(a.splits))
    print("Held-out gradient error per knob (median over seeds), GE-GPR / GP:")
    print(f"{'M':>5s} " + " ".join(f"{name:>21s}" for name in d["names"]))
    for g in grad_summary:
        print(f"{g['M']:5d} " + " ".join(f"{g[f'{GE}_eps_grad_{n}_median']:10.2e}/{g[f'{GP}_eps_grad_{n}_median']:10.2e}"
                                         for n in d["names"]))

    plot_learning_curves(rows, study, out_dir)
    plot_parameter_learning(rows, d["names"], study, out_dir)
    plot_length_scales(rows, d["names"], study, out_dir)
    plot_calibration(rows, study, out_dir)
    m_max = d["sizes"][-1]
    if (study, seeds[0], m_max) in preds:
        test = d["split_test"][seeds[0]]
        plot_parity(preds, d["y"][test], study, seeds[0], m_max, out_dir)
        plot_gradient_parity(preds, d["G"][test], d["names"], study, seeds[0], m_max, out_dir)
        plot_slices(d, study, seeds[0], m_max, a.restarts, out_dir, a.ge_noise)
    print(f"\nSaved results and plots to {out_dir}")
    return rows, summary


if __name__ == "__main__":
    main()
