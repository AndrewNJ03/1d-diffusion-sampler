"""
verify_spectrum_sensitivity.py: checks spectrum_sensitivity.py against finite
differences on synthetic multigroup S_N problems with a known answer.

Problem: the 7-block slab of verify_void_sensitivity.py, 30 photon groups plus 2
electron groups, 8-point Gauss-Lobatto angles as in the SCEPTRE dumps. Each group is
a one-group diamond-difference solve with energy-dependent cross sections. Photon
group g is driven by a beam on the left face, psi_in = F s_g(theta) B(mu), with
B forward peaked and s_g from generate_samples.py; the right face is vacuum. Q+ is
c_g mu (sign by half) in void and dielectric, on every group. The groups are not
coupled, which the method does not rely on: it uses only that q is linear in the
beam, which holds for any coupling.

Checks, per case and knob: the adjoint dq/dθ against central differences of
q = <Q+, psi> from forward solves at θ ± δ. Because the groups are uncoupled, Q+ sits on
every group here, so these runs pass --first-photon-group 1 explicitly; the automatic
group detection is checked separately on a Q+ shaped like SCEPTRE's (zero on the 30 photon
groups). Then three faults that must be flagged:
a forward dump from another case (beam fit), an adjoint with no photon importance
(electron-only), and the dumps written in descending angle order with the adjoint
relabelled (must give the same gradients).

    python3 verify_spectrum_sensitivity.py [--work-dir DIR] [--end-to-end]

--end-to-end then runs compare_spectrum_ge_vs_gp.py on a 60-case synthetic design.
"""

import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from extract_qoi import gauss_lobatto
from generate_samples import (EDGES_MEV, GEOMETRY_BOUNDS, JACOBIAN_STEPS, SPECTRUM_BOUNDS, SPECTRUM_PARAMS,
                              build_design, group_values, write_cases)
from spectrum_sensitivity import main as sensitivity_main
from spectrum_sensitivity import resolve_first_photon_group
from spectrum_sensitivity import read_spectrum_table
from verify_void_sensitivity import _solve
from void_sensitivity import (ADJOINT_FLUX_PATTERN, ADJOINT_SOURCE_PATTERN, FORWARD_PATTERN, NodalField,
                              charge_functional, photon_group_count, reverse_angles)

SHIELD_L, DIEL_L, VOID_L, CORE, VOID_R, DIEL_R, SHIELD_R = 1, 2, 3, 4, 5, 6, 7
N_PH, N_EL = 30, 2
REGIONS = [(SHIELD_L, "shield", 0.5), (DIEL_L, "dielectric", 0.7), (VOID_L, "void", 0.3),
           (CORE, "core", 1.0), (VOID_R, "void", 0.3), (DIEL_R, "dielectric", 0.7),
           (SHIELD_R, "shield", 0.5)]
DENSITY = {"shield": 0.6, "dielectric": 0.35, "core": 0.5, "void": 0.0}
FLUENCE = 2.5


def group_energy_kev():
    e = EDGES_MEV * 1000.0
    return np.sqrt(e[:-1] * e[1:])


# Joint study: thicknesses from generate_samples.py, core from its case_key.txt, fixed cell
# counts per region (as make_geometry_cases.py does for void and dielectric) so the mesh
# moves smoothly with thickness and finite differences in t have no remeshing noise.
JOINT_CORE = 0.1
JOINT_CELLS = {"shield": 20, "dielectric": 40, "void": 5, "core": 10}


def joint_regions(t_v, t_d, t_s):
    return [(SHIELD_L, "shield", t_s), (DIEL_L, "dielectric", t_d), (VOID_L, "void", t_v),
            (CORE, "core", JOINT_CORE), (VOID_R, "void", t_v), (DIEL_R, "dielectric", t_d),
            (SHIELD_R, "shield", t_s)]


def build_slab(cells_per_cm=40, regions=REGIONS, cells=None):
    faces, block, mat = [0.0], [], []
    for blk, m, t in regions:
        n = cells[m] if cells else max(2, int(round(t * cells_per_cm)))
        faces.extend(faces[-1] + t * np.arange(1, n + 1) / n)
        block += [blk] * n
        mat += [m] * n
    faces = np.asarray(faces)
    return faces[:-1], faces[1:], np.array(block), np.array(mat)


def group_data(mat, block):
    """(sigma_t, sigma_s, Q+ level) per group: photoelectric-like rise at low energy."""
    rho = np.array([DENSITY[m] for m in mat])
    side = np.where(block < CORE, -1.0, 1.0)
    gap = np.isin(block, (DIEL_L, VOID_L, VOID_R, DIEL_R))
    E = group_energy_kev()
    out = []
    for g in range(N_PH + N_EL):
        if g < N_PH:
            st = rho * (0.15 + 2.0 * (30.0 / E[g]) ** 1.5)
            ss = rho * 0.12
            c = 0.05 + 0.4 * np.exp(-((E[g] - 60.0) / 40.0) ** 2)
        else:
            st, ss, c = rho * (3.0 + g - N_PH) + 0.05, rho * 1.0, 1.0
        out.append((st, np.minimum(ss, 0.9 * st), c * side * gap))
    return out


def beam_shape(mu):
    return np.where(mu > 0, 1.0 + 2.0 * mu, 0.0)


class Problem:
    def __init__(self, cells_per_cm=40, thicknesses=None):
        """thicknesses (t_v, t_d, t_s): the joint-study slab; None: the fixed slab of REGIONS."""
        self.mu, self.w = gauss_lobatto(8)
        if thicknesses is None:
            self.xl, self.xr, self.block, mat = build_slab(cells_per_cm)
        else:
            self.xl, self.xr, self.block, mat = build_slab(regions=joint_regions(*thicknesses), cells=JOINT_CELLS)
        self.h = self.xr - self.xl
        self.data = group_data(mat, self.block)
        q_src = [c[:, None] * self.mu[None, :] for _, _, c in self.data]
        self.src = self._field(q_src, q_src)
        adj = [_solve(self.h, st, ss, self.mu, self.w, angular_source=qs[:, ::-1])
               for (st, ss, _), qs in zip(self.data, q_src)]
        adj = self._field([a[0][:, 0] for a in adj], [a[1][:, 0] for a in adj])
        self.adj = reverse_angles(adj, self.mu)     # forward solve with mu -> -mu, relabelled

    def _field(self, left, right):
        return NodalField(self.xl, self.xr, self.block, np.stack(left, axis=1), np.stack(right, axis=1))

    def forward(self, s):
        left, right = [], []
        B = beam_shape(self.mu)
        for g, (st, ss, _) in enumerate(self.data):
            inc = FLUENCE * s[g] * B if g < N_PH else np.zeros_like(B)
            fl, fr = _solve(self.h, st, ss, self.mu, self.w, psi_inc=inc)
            left.append(fl[:, 0])
            right.append(fr[:, 0])
        return self._field(left, right)

    def q(self, s, weight_sum=2.0):
        w = self.w * weight_sum / self.w.sum()
        return charge_functional(self.forward(s), self.src, w)


def write_dump(path, field: NodalField, descending=False):
    """Per-element CSV in the dumps' 11-column layout; descending stores angle index A-1-a."""
    E, G, A = field.left.shape
    e = np.repeat(np.arange(E), G * A)
    g = np.tile(np.repeat(np.arange(G), A), E)
    a = np.tile(np.arange(A), E * G)
    a_src = A - 1 - a if descending else a
    rows = np.zeros((E * G * A, 11))
    rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3] = e + 1, field.block[e], e + 1, 0
    rows[:, 4], rows[:, 5] = field.x_left[e], field.x_right[e]
    rows[:, 6] = 0.5 * (rows[:, 4] + rows[:, 5])
    rows[:, 7], rows[:, 8] = g + 1, a
    rows[:, 9], rows[:, 10] = field.left[e, g, a_src], field.right[e, g, a_src]
    np.savetxt(path, rows, delimiter=",", fmt=["%d"] * 4 + ["%.16e"] * 3 + ["%d", "%d"] + ["%.16e"] * 2,
               header="elem_id,block_id,exodus_elem,time,x_left,x_right,x_center,energy_group,angle_idx,"
                      "left_value,right_value", comments="")


def make_design(design_dir, n_train, n_test, units="fraction", seed=3):
    bounds = {**{k: (v[0], v[0]) for k, v in GEOMETRY_BOUNDS.items()}, **SPECTRUM_BOUNDS}
    X, roles = build_design(bounds, n_train, n_test, seed=seed, n_candidates=20)
    write_cases(design_dir, X, roles, bounds, {}, units)
    return [dict(zip(bounds, x)) for x in X], roles


def write_case_dumps(data_dir, prob, cid, s, descending=False, adjoint_reversed=False, no_photon_adj=False):
    fwd = prob.forward(s)
    adj = prob.adj
    if no_photon_adj:
        left, right = adj.left.copy(), adj.right.copy()
        left[:, :N_PH], right[:, :N_PH] = 0.0, 0.0
        adj = adj.with_values(left, right)
    write_dump(data_dir / FORWARD_PATTERN.format(cid), fwd, descending)
    write_dump(data_dir / ADJOINT_SOURCE_PATTERN.format(cid), prob.src, descending)
    write_dump(data_dir / ADJOINT_FLUX_PATTERN.format(cid), adj, descending != adjoint_reversed)
    return fwd


def fd_gradient(prob, knobs, units, weight_sum):
    """Central differences of q from forward re-solves at θ ± half the Jacobian's own step."""
    out = []
    for k in SPECTRUM_PARAMS:
        if k not in knobs or SPECTRUM_BOUNDS[k][0] == SPECTRUM_BOUNDS[k][1]:
            continue
        d = 0.5 * JACOBIAN_STEPS[k]
        qp = prob.q(group_values(units, **dict(knobs, **{k: knobs[k] + d})), weight_sum)
        qm = prob.q(group_values(units, **dict(knobs, **{k: knobs[k] - d})), weight_sum)
        out.append((k, (qp - qm) / (2 * d)))
    return out


def check_gradients(work, prob, units, weight_sum, label, tol=1e-4, **dump_kw) -> bool:
    data_dir, design_dir = work / f"data_{label}", work / f"design_{label}"
    for d in (data_dir, design_dir):
        d.mkdir(parents=True, exist_ok=True)
    designs, _ = make_design(design_dir, 4, 1, units)
    for cid, x in enumerate(designs):
        write_case_dumps(data_dir, prob, cid, group_values(units, **{k: x[k] for k in SPECTRUM_PARAMS}), **dump_kw)
    rows = sensitivity_main(data_dir, design_dir, work / f"out_{label}", weight_sum=weight_sum,
                            first_photon_group=1, verbose=False)
    worst, ok = 0.0, True
    print(f"\n{label}: units={units}, weight sum {weight_sum:g}, {dump_kw or 'ascending, same order'}")
    print(f"  {'case':>4s} {'status':>6s} {'identity':>9s} {'beam fit':>9s}  "
          + "  ".join(f"{'err d' + k:>10s}" for k in SPECTRUM_PARAMS if SPECTRUM_BOUNDS[k][0] < SPECTRUM_BOUNDS[k][1]))
    for r, x in zip(rows, designs):
        knobs = {k: x[k] for k in SPECTRUM_PARAMS}
        errs = []
        for k, fd in fd_gradient(prob, knobs, units, weight_sum):
            errs.append(abs(r[f"dq_d{k}"] - fd) / abs(fd))
        q_true = prob.q(group_values(units, **knobs), weight_sum)
        ok &= r["status"] == 0 and abs(r["q"] - q_true) <= 1e-10 * abs(q_true)
        worst = max(worst, *errs)
        print(f"  {r['case_id']:4d} {r['status']:6d} {r['identity_error']:9.1e} {r['beam_residual']:9.1e}  "
              + "  ".join(f"{e:10.1e}" for e in errs))
    ok &= worst <= tol
    print(f"  worst relative error {worst:.1e} (tolerance {tol:g}): {'pass' if ok else 'FAIL'}")
    return ok


def check_faults(work, prob) -> bool:
    """A forward dump from another case and an electron-only adjoint must give status 2."""
    data_dir, design_dir = work / "data_faults", work / "design_faults"
    for d in (data_dir, design_dir):
        d.mkdir(parents=True, exist_ok=True)
    designs, _ = make_design(design_dir, 4, 0, seed=5)
    spectra = [group_values("fraction", **{k: x[k] for k in SPECTRUM_PARAMS}) for x in designs]
    write_case_dumps(data_dir, prob, 0, spectra[1])                    # case 0 ran case 1's spectrum
    write_case_dumps(data_dir, prob, 1, spectra[1], no_photon_adj=True)
    write_case_dumps(data_dir, prob, 2, spectra[2])
    write_case_dumps(data_dir, prob, 3, spectra[3])
    rows = {r["case_id"]: r for r in sensitivity_main(data_dir, design_dir, work / "out_faults",
                                                       first_photon_group=1, verbose=False)}
    expect = {0: 2, 1: 2, 2: 0, 3: 0}
    ok = all(rows[c]["status"] == s for c, s in expect.items())
    print("\nFaults: case 0 ran another case's spectrum (beam residual "
          f"{rows[0]['beam_residual']:.1e}), case 1 has an electron-only adjoint (photon importance "
          f"{rows[1]['photon_importance_rel']:.1e})")
    print(f"  statuses {[rows[c]['status'] for c in expect]}, expected {list(expect.values())}: "
          f"{'pass' if ok else 'FAIL'}")
    return ok


def check_group_detection(prob) -> bool:
    """Q+ zero on photon groups, as SCEPTRE writes it: 30 found and accepted; 19 or a gap refused."""
    def sceptre_like(n_ph, n_el, gap=None):
        left = np.zeros((len(prob.h), n_ph + n_el, len(prob.mu)))
        left[:, n_ph:] = prob.src.left[:, :1]          # electron groups only
        if gap is not None:
            left[:, gap] = 0.0
        return NodalField(prob.xl, prob.xr, prob.block, left, left.copy())

    ok = photon_group_count(sceptre_like(30, 19)) == 30 and photon_group_count(sceptre_like(19, 19)) == 19
    ok &= resolve_first_photon_group({0: (None, sceptre_like(30, 19), None)}, log=lambda *a: None) == 1
    for bad in (sceptre_like(19, 19), ):
        try:
            resolve_first_photon_group({0: (None, bad, None)}, log=lambda *a: None)
            ok = False
        except SystemExit:
            pass
    try:
        photon_group_count(sceptre_like(30, 19, gap=40))
        ok = False
    except ValueError:
        pass
    print(f"\nGroup detection from Q+ (30 and 19 photon groups found; a 19-group run refused for the "
          f"30-group spectrum; a zero electron group refused): {'pass' if ok else 'FAIL'}")
    return ok


def joint_end_to_end(work, n_train=60, n_test=30, n_fd=3, tol_spectrum=1e-4, tol_geometry=1e-3) -> bool:
    """
    The 7-input workflow as it runs on real data: generate_samples.py design (3 thicknesses and
    4 spectrum knobs) with its case_key.txt, dumps per case, void_sensitivity.py --parameterization
    independent, spectrum_sensitivity.py --geometry-table, then compare_spectrum_ge_vs_gp.py
    --inputs all. All 7 gradients of the first n_fd cases are checked against central differences
    of forward re-solves.
    """
    from compare_spectrum_ge_vs_gp import main as compare_main
    from void_sensitivity import main as geometry_main
    data_dir, design_dir, out = work / "data_joint", work / "design_joint", work / "out_joint"
    design_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    bounds = {**GEOMETRY_BOUNDS, **SPECTRUM_BOUNDS}
    X, roles = build_design(bounds, n_train, n_test, seed=21, n_candidates=20)
    write_cases(design_dir, X, roles, bounds, {}, "fraction", core_thickness=JOINT_CORE)
    shutil.copy(design_dir / "case_key.txt", data_dir / "case_key.txt")   # what collect_exodus_results.py does
    cases = [dict(zip(bounds, x)) for x in X]
    geo = list(GEOMETRY_BOUNDS)
    print(f"\nJoint end to end: {len(cases)} cases over "
          f"{', '.join(k for k, (lo, hi) in bounds.items() if hi > lo)}")
    probs = {}
    for cid, c in enumerate(cases):
        prob = Problem(thicknesses=[c[k] for k in geo])
        write_case_dumps(data_dir, prob, cid, group_values("fraction", **{k: c[k] for k in SPECTRUM_PARAMS}),
                         descending=True)
        if cid < n_fd:
            probs[cid] = prob
    geometry_main(data_dir=data_dir, out_dir=out, weight_sum=1.0, parameterization="independent",
                  angle_order="descending")
    rows = sensitivity_main(data_dir, design_dir, out, weight_sum=1.0, first_photon_group=1,
                            geometry_table=out / "qoi_geometry_adjoint.csv", verbose=False)

    def q_at(c):
        p = Problem(thicknesses=[c[k] for k in geo])
        return p.q(group_values("fraction", **{k: c[k] for k in SPECTRUM_PARAMS}), 1.0)

    cols = {**{k: f"dq_d{k}" for k in SPECTRUM_PARAMS}, "void_thickness": "dq_dtv",
            "dielectric_thickness": "dq_dtd", "shield_thickness": "dq_dts"}
    ok, worst = all(r["status"] == 0 for r in rows), {}
    print(f"  status 0 in {sum(r['status'] == 0 for r in rows)}/{len(rows)} cases")
    print(f"  {'case':>4s} " + " ".join(f"{'d' + k:>9s}" for k in bounds if bounds[k][0] < bounds[k][1]))
    for cid in probs:
        r, c, errs = rows[cid], cases[cid], []
        for k, (lo, hi) in bounds.items():
            if lo == hi:
                continue
            d = 0.5 * JACOBIAN_STEPS[k] if k in SPECTRUM_PARAMS else 1e-4 * (hi - lo)
            fd = (q_at(dict(c, **{k: c[k] + d})) - q_at(dict(c, **{k: c[k] - d}))) / (2 * d)
            e = abs(r[cols[k]] - fd) / abs(fd)
            errs.append(e)
            worst[k] = max(worst.get(k, 0.0), e)
        print(f"  {cid:4d} " + " ".join(f"{e:9.1e}" for e in errs))
    for k, e in worst.items():
        ok &= e <= (tol_spectrum if k in SPECTRUM_PARAMS else tol_geometry)
    print(f"  worst: spectrum {max(worst[k] for k in worst if k in SPECTRUM_PARAMS):.1e} (tol {tol_spectrum:g}), "
          f"geometry {max(worst[k] for k in worst if k in geo):.1e} (tol {tol_geometry:g}): "
          f"{'pass' if ok else 'FAIL'}")
    compare_main(["--table", str(out / "qoi_spectrum_adjoint.csv"), "--inputs", "all",
                  "--out-dir", str(work / "comparison_joint"), "--seeds", "3", "--restarts", "2", "--n-jobs", "4"])
    return ok


def end_to_end(work, prob, n_train=50, n_test=25) -> bool:
    """Dumps for a full design, then spectrum_sensitivity.py and compare_spectrum_ge_vs_gp.py."""
    from compare_spectrum_ge_vs_gp import main as compare_main
    data_dir, design_dir = work / "data_e2e", work / "design_e2e"
    for d in (data_dir, design_dir):
        d.mkdir(parents=True, exist_ok=True)
    designs, _ = make_design(design_dir, n_train, n_test, seed=11)
    print(f"\nEnd to end: writing dumps for {len(designs)} cases")
    for cid, x in enumerate(designs):
        write_case_dumps(data_dir, prob, cid, group_values("fraction", **{k: x[k] for k in SPECTRUM_PARAMS}),
                         descending=True)
    sensitivity_main(data_dir, design_dir, work / "out_e2e", weight_sum=1.0, first_photon_group=1, verbose=False)
    rows = read_spectrum_table(work / "out_e2e" / "qoi_spectrum_adjoint.csv")
    print(f"  spectrum_sensitivity.py: {sum(r['status'] == 0 for r in rows)}/{len(rows)} cases status 0")
    compare_main(["--table", str(work / "out_e2e" / "qoi_spectrum_adjoint.csv"),
                  "--out-dir", str(work / "comparison_e2e"), "--seeds", "3", "--restarts", "2"])
    return all(r["status"] == 0 for r in rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--work-dir", help="keep the dumps and results here (default: a temporary directory)")
    ap.add_argument("--end-to-end", action="store_true")
    ap.add_argument("--joint", action="store_true",
                    help="7-input workflow: case_key.txt, void_sensitivity.py, spectrum_sensitivity.py, comparison")
    a = ap.parse_args(argv)
    work = Path(a.work_dir) if a.work_dir else Path(tempfile.mkdtemp(prefix="spectrum_verify_"))
    work.mkdir(parents=True, exist_ok=True)
    prob = Problem()
    try:
        ok = check_gradients(work, prob, "fraction", 2.0, "ascending")
        ok &= check_gradients(work, prob, "per_mev", 1.0, "per_mev")
        ok &= check_gradients(work, prob, "fraction", 1.0, "descending_adjoint_reversed",
                              descending=True, adjoint_reversed=True)
        ok &= check_faults(work, prob)
        ok &= check_group_detection(prob)
        if a.end_to_end:
            ok &= end_to_end(work, prob)
        if a.joint:
            ok &= joint_end_to_end(work)
    finally:
        if not a.work_dir:
            shutil.rmtree(work, ignore_errors=True)
    print(f"\n{'ALL CHECKS PASSED' if ok else 'SOME CHECKS FAILED'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
