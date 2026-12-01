"""
spectrum_sensitivity.py: adjoint derivatives of the SGEMP charge functional with
respect to the PITHON spectrum knobs (E0, a, Ec, fK, and r if sampled) of
generate_samples.py, from the same forward and adjoint flux dumps that
void_sensitivity.py reads.

Why one adjoint gives every spectrum derivative
-----------------------------------------------
The spectrum knobs change only the photon beam entering the slab. The geometry,
the materials, the transport operator and Q+ stay the same. With L psi = S and
L+ psi+ = Q+, q = <Q+, psi> is linear in the incident flux, and for a source on the
faces only it equals the boundary term

    q = sum_g q_g,   q_g = sum over incoming (face, a) of w_a |mu_a| psi+_{g,a} psi_in_{g,a} .

The deck sets the photon beam of group g to s_g(theta) times a fixed angular shape,
psi_in_{g,a} = s_g B_a, where s_g is the g-th group value of cases.csv. So

    q        = sum_g I_g s_g,     I_g = sum over incoming (face, a) of w_a |mu_a| psi+_{g,a} B_a
    dq/dθ_k  = sum_g I_g ds_g/dθ_k

I_g, the charge per unit group value, is the adjoint information: it depends on the
geometry but not on the spectrum. ds_g/dθ_k comes from generate_samples.spectrum_jacobian
(the same model that produced s_g, including its renormalisation). No cross section
and no spatial derivative enters, so there is no discretisation error beyond the
transport solve's own: these gradients are exact for the discrete problem as long as
q = sum_g q_g, which the boundary identity checks.

B_a is not assumed. It is fitted from the forward dump's incoming photon flux,
P_{g,(face,a)} ~ s_g B_(face,a), by least squares over the photon groups. The relative
residual of that fit (beam_residual) is a check: it is small only if the dump was
driven by this case's spectrum in these units with an energy-independent angular
shape. A dump paired with another case's spectrum, or a units mismatch
(fraction vs per_mev), shows up there.

Requirements and statuses (column status)
-----------------------------------------
  0  identity holds (|q_boundary - <Q+, psi>| <= 5% of q), the beam fit holds,
     and the adjoint carries photon importance
  1  no Q+ dump, so q is the boundary term and the identity is not checked
  2  failed: identity miss, beam fit residual above --beam-tol, or an electron-only
     adjoint. GE-GPR comparisons drop these cases unless told otherwise.

An electron-only adjoint (no importance in the photon groups, see README section 5)
gives I_g = 0 for every photon group, so it cannot give spectrum derivatives at all.
Spectrum gradients need the coupled adjoint.

Groups: the dump's groups --first-photon-group .. +29 are taken to be the 30 photon
groups of cases.csv, high to low energy (SCEPTRE group 1 is the highest). By default
(auto) the photon groups are found from each case's Q+ dump, which is zero on photon
groups, and there must be exactly 30 of them, starting at group 1; otherwise the run
stops, since the deck's group structure is then not spectrum_edges_MeV.txt. Incoming
flux in the other groups does not depend on the spectrum and is only reported.

Writes, to --out-dir:
  qoi_spectrum_adjoint.csv   case_id, role, inputs, q, dq_d<knob> for the sampled knobs,
                             dq_dtv/dq_dtd/dq_dts if --geometry-table is given, and checks
  spectrum_importance.csv    case_id, I_g1 .. I_g30: dq/d(group value), per unit of cases.csv

Run:
    python3 spectrum_sensitivity.py DATA_DIR --design-dir DESIGN_DIR --out-dir RESULTS --weight-sum 1 \\
        [--geometry-table RESULTS/qoi_geometry_adjoint.csv]

DESIGN_DIR is generate_samples.py's --out-dir (cases.csv, design_bounds.csv).
"""

import argparse
import csv
from pathlib import Path

import numpy as np

from extract_qoi import gauss_lobatto
from generate_samples import (EDGES_MEV, GEOMETRY_BOUNDS, N_GROUPS, SPECTRUM_PARAMS, group_values,
                              read_cases, spectrum_jacobian)
from void_sensitivity import (ADJOINT_FLUX_PATTERN, ADJOINT_SOURCE_PATTERN, CONVENTIONS, FORWARD_PATTERN,
                              IDENTITY_TOL, STATUS_FAILED, STATUS_OK, STATUS_UNCHECKED, NodalField,
                              _forward_vacuum_score, _looks_like_potential, _reverse, _vacuum_leak,
                              boundary_functional, c_label, charge_functional, load_nodal_field,
                              photon_group_count, same_mesh)

SPECTRUM_TABLE = "qoi_spectrum_adjoint.csv"
IMPORTANCE_TABLE = "spectrum_importance.csv"
BEAM_TOL = 1e-3            # relative residual of the fit psi_in = s_g B
PHOTON_IMPORTANCE_TOL = 1e-6
# Gradient column per surrogate input. Geometry columns are void_sensitivity.py's names.
GRADIENT_COLUMN = {**{p: f"dq_d{p}" for p in SPECTRUM_PARAMS},
                   "void_thickness": "dq_dtv", "dielectric_thickness": "dq_dtd",
                   "shield_thickness": "dq_dts"}
GEOMETRY_INPUTS = list(GEOMETRY_BOUNDS)


# --------------------------------------------------------------------------- #
# Design                                                                      #
# --------------------------------------------------------------------------- #

def sampled_inputs(design_dir: Path, rows: list) -> list:
    """Inputs that vary, from design_bounds.csv (sampled == 1), else from the cases themselves."""
    path = Path(design_dir) / "design_bounds.csv"
    if path.exists():
        with open(path, newline="") as f:
            return [r["name"] for r in csv.DictReader(f) if int(r["sampled"]) == 1]
    names = [k for k in (*GEOMETRY_INPUTS, *SPECTRUM_PARAMS) if k in rows[0]]
    return [k for k in names if np.ptp([r[k] for r in rows]) > 0]


def infer_units(rows: list, edges_mev=EDGES_MEV, tol=1e-6) -> str:
    """'fraction' or 'per_mev': the units in which the knobs reproduce cases.csv's group values."""
    for units in ("fraction", "per_mev"):
        ok = True
        for r in rows[:5]:
            s = group_values(units, edges_mev, **{k: r[k] for k in SPECTRUM_PARAMS})
            if np.max(np.abs(s - r["groups"])) > tol * np.max(np.abs(r["groups"])):
                ok = False
                break
        if ok:
            return units
    raise ValueError("cases.csv group values match neither 'fraction' nor 'per_mev' from the knobs; "
                     "the spectrum model changed since the design was written. Pass --units to force.")


# --------------------------------------------------------------------------- #
# The derivative                                                              #
# --------------------------------------------------------------------------- #

def incoming(field: NodalField, mu: np.ndarray, groups: slice) -> np.ndarray:
    """Values on the incoming directions of both faces, (n_groups, n_incoming): left mu>0, right mu<0."""
    return np.concatenate([field.left[0][groups][:, mu > 0], field.right[-1][groups][:, mu < 0]], axis=1)


def spectrum_sensitivity(fwd: NodalField, adj: NodalField, mu: np.ndarray, w: np.ndarray,
                         s: np.ndarray, J: np.ndarray, first_photon_group: int = 1, fit_groups=None) -> dict:
    """
    Per-group importance I_g, dq/dθ = I @ J and the checks, for one case.

    s: (n_s,) group values of this case (cases.csv), J: (n_s, n_knobs) ds/dθ.
    The dump's groups first_photon_group .. first_photon_group + n_s - 1 are the photon groups.
    """
    n_s = len(s)
    g0 = first_photon_group - 1
    if fwd.left.shape[1] < g0 + n_s:
        raise ValueError(f"the dumps have {fwd.left.shape[1]} groups, fewer than photon groups "
                         f"{first_photon_group}..{g0 + n_s} of the spectrum")
    ph = slice(g0, g0 + n_s)
    wk = np.concatenate([w[mu > 0] * mu[mu > 0], w[mu < 0] * -mu[mu < 0]])
    P = incoming(fwd, mu, ph)                         # (n_s, K) beam entering, per group
    A = incoming(adj, mu, ph)                         # (n_s, K) importance on the same directions
    # fit_groups: groups whose dumped boundary values are taken as the inflow. Optically
    # thick first elements (low-energy photons) give a boundary-node value below the inflow,
    # which says nothing about the spectrum, so those groups can be left out of the check.
    m = np.ones(n_s, bool) if fit_groups is None else np.isin(np.arange(n_s), fit_groups)
    sm, Pm = s[m], P[m]
    B = sm @ Pm / (sm @ sm)                           # (K,) angular shape per unit group value
    p_norm = np.linalg.norm(P)
    pm_norm = np.linalg.norm(Pm)
    beam_residual = float(np.linalg.norm(Pm - np.outer(sm, B)) / pm_norm) if pm_norm > 0 else np.inf
    importance = A @ (wk * B)                         # (n_s,) I_g
    q_groups = np.einsum("gk,gk,k->g", A, P, wk)     # per-group boundary terms, as dumped

    others = np.ones(fwd.left.shape[1], bool)
    others[ph] = False
    adj_scale = max(np.abs(adj.left).max(), np.abs(adj.right).max(), 1e-300)
    return dict(
        importance=importance,
        gradient=importance @ J,
        q_spectrum=float(importance @ s),
        q_photon_boundary=float(q_groups.sum()),
        beam_residual=beam_residual,
        photon_importance_rel=float(max(np.abs(adj.left[:, ph]).max(), np.abs(adj.right[:, ph]).max())
                                    / adj_scale),
        other_group_incoming_rel=float(np.linalg.norm(incoming(fwd, mu, others)) / max(p_norm, 1e-300))
        if others.any() else 0.0,
    )


# --------------------------------------------------------------------------- #
# Output                                                                      #
# --------------------------------------------------------------------------- #

def write_spectrum_table(path: Path, rows: list, inputs: list, gradients: list) -> None:
    """The table read by compare_spectrum_ge_vs_gp.py, one row per case (dicts)."""
    checks = ["q_boundary", "q_spectrum", "identity_error", "beam_residual", "photon_importance_rel",
              "status"]
    columns = ["case_id", "role", *inputs, "q", *[GRADIENT_COLUMN[k] for k in gradients], *checks]
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for r in rows:
            out = []
            for c in columns:
                v = r.get(c, np.nan)
                out.append(v if isinstance(v, str) or c in ("case_id", "status") else f"{float(v):.10e}")
            writer.writerow(out)


def read_spectrum_table(path) -> list:
    """Rows of write_spectrum_table, numbers as floats (case_id and status as ints)."""
    out = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            row = {k: (v if k == "role" else float(v)) for k, v in r.items()}
            row["case_id"], row["status"] = int(row["case_id"]), int(row["status"])
            out.append(row)
    return out


# --------------------------------------------------------------------------- #
# Driver                                                                      #
# --------------------------------------------------------------------------- #

def parse_group_map(spec, n=N_GROUPS):
    """
    --deck-groups: which cases.csv group each dump photon group holds, as a 1-based list
    with ranges, e.g. "1-4,9,5-8,10-30" (dump group 5 holds g9, 6..9 hold g5..g8).
    Returns 0-based indices into cases.csv's groups, or None for the identity.
    """
    if not spec:
        return None
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.strip().partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    idx = np.array(out) - 1
    if len(idx) != n or sorted(idx) != list(range(n)):
        raise ValueError(f"--deck-groups must list each of the {n} groups exactly once, got {spec!r}")
    return idx


def parse_group_list(spec, n=N_GROUPS):
    """--beam-fit-groups: 1-based groups with ranges, e.g. "1-25"; returns 0-based indices or None."""
    if not spec:
        return None
    out = []
    for part in str(spec).split(","):
        lo, _, hi = part.strip().partition("-")
        out += list(range(int(lo), int(hi or lo) + 1))
    idx = np.array(sorted(set(out))) - 1
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"--beam-fit-groups must lie in 1..{n}, got {spec!r}")
    return idx


def resolve_first_photon_group(loaded: dict, requested="auto", n_spectrum: int = N_GROUPS, log=print) -> int:
    """
    Dump group holding spectrum group g1. "auto": the Q+ dumps must show exactly n_spectrum
    photon groups (Q+ zero there) in every case, and then it is 1. An int is used as given,
    with a warning if the Q+ dumps disagree.
    """
    counts = {}
    for cid, (_, src, _) in loaded.items():
        if src is not None:
            counts.setdefault(photon_group_count(src), []).append(cid)
    if requested != "auto":
        if counts and set(counts) != {n_spectrum}:
            log(f"WARNING: --first-photon-group {requested}, but the Q+ dumps show "
                  f"{sorted(counts)} photon group(s), not {n_spectrum}.")
        return int(requested)
    if not counts:
        log(f"WARNING: no Q+ dump to check the group structure; assuming dump groups 1..{n_spectrum} "
              "are the spectrum's. The beam-fit residual will flag a shift.")
        return 1
    if set(counts) != {n_spectrum}:
        detail = "; ".join(f"{n} photon groups in case(s) {ids[:5]}{'...' if len(ids) > 5 else ''}"
                           for n, ids in sorted(counts.items()))
        raise SystemExit(f"The Q+ dumps (zero on photon groups) show {detail}, but the spectrum has "
                         f"{n_spectrum} groups. The decks' photon group structure must be "
                         "spectrum_edges_MeV.txt. If it is, and Q+ is zero on some electron groups too, "
                         "pass --first-photon-group explicitly.")
    return 1


def _relabel(fields, conv):
    order, rel_rev = conv
    fwd, src, adj = (None if f is None else (_reverse(f) if order == "descending" else f) for f in fields)
    return fwd, src, (_reverse(adj) if rel_rev else adj)


def main(data_dir, design_dir, out_dir, weight_sum: float = 2.0, angle_order: str = "auto",
         adjoint_angles_reversed=None, first_photon_group="auto", units: str = "auto",
         beam_tol: float = BEAM_TOL, geometry_table=None, deck_groups=None, beam_fit_groups=None,
         identity_abs_tol: float = 0.0, verbose: bool = True) -> list:
    """
    Returns the table rows (dicts) and writes SPECTRUM_TABLE and IMPORTANCE_TABLE.

    weight_sum: angular weight normalisation, as in void_sensitivity.py (1 matches
        SCEPTRE's q_directdrive). Use the same value as for the geometry table.
    angle_order / adjoint_angles_reversed: as in void_sensitivity.py. "auto" picks one
        convention for all cases: the adjoint must vanish where the forward flux
        leaves, then the boundary identity (or a vacuum forward face) decides.
    """
    log = print if verbose else (lambda *a, **k: None)
    data_dir, design_dir, out_dir = Path(data_dir), Path(design_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    edges, cases = read_cases(design_dir)
    if len(edges) - 1 != N_GROUPS:
        raise ValueError(f"spectrum_edges_MeV.txt has {len(edges) - 1} groups, expected {N_GROUPS}")
    units = infer_units(cases, edges) if units == "auto" else units
    group_map = parse_group_map(deck_groups)
    fit_groups = parse_group_list(beam_fit_groups)
    inputs = sampled_inputs(design_dir, cases)
    knobs = [k for k in SPECTRUM_PARAMS if k in inputs]
    if not knobs:
        raise ValueError("no spectrum knob is sampled in this design; nothing to differentiate")
    mu, w = gauss_lobatto(8)
    w = w * (weight_sum / w.sum())

    log("=" * 72)
    log(f"dq/d({', '.join(knobs)}) from forward + adjoint dumps (spectrum units: {units})")
    log("=" * 72)

    def load(cid):
        paths = [data_dir / pat.format(cid) for pat in (FORWARD_PATTERN, ADJOINT_SOURCE_PATTERN,
                                                        ADJOINT_FLUX_PATTERN)]
        if not (paths[0].exists() and paths[2].exists()):
            return None
        fwd, adj = load_nodal_field(paths[0]), load_nodal_field(paths[2])
        src = load_nodal_field(paths[1]) if paths[1].exists() else None
        if src is not None and _looks_like_potential(src):
            raise ValueError(f"case {cid}: {paths[1].name} is SCEPTRE's adjoint-source potential; convert it "
                             "with potential_to_source.py first")
        for other, name in ((adj, "adjoint flux"), (src, "adjoint source")):
            if other is not None and not same_mesh(fwd, other):
                raise ValueError(f"case {cid}: forward and {name} meshes differ")
        return fwd, src, adj

    loaded = {}
    for r in cases:
        got = load(r["case_id"])
        if got is None:
            log(f"Case {r['case_id']:04d}: [skip] forward or adjoint flux dump missing")
        else:
            loaded[r["case_id"]] = got
    if not loaded:
        raise SystemExit(f"no case in {design_dir / 'cases.csv'} has forward and adjoint flux dumps in {data_dir}")

    first_photon_group = resolve_first_photon_group(loaded, first_photon_group, log=log)
    log(f"Spectrum groups g1..g{N_GROUPS} = dump groups {first_photon_group}..{first_photon_group + N_GROUPS - 1}")

    # ---- One angle convention for every case, as in void_sensitivity.py. ----
    convs = [c for c in CONVENTIONS if (angle_order == "auto" or c[0] == angle_order)
             and (adjoint_angles_reversed is None or c[1] == bool(adjoint_angles_reversed))]
    leak, votes, fvac = {}, {}, {}
    for c in convs:
        lk, ok, fv = [], 0, []
        for fwd_raw, src_raw, adj_raw in loaded.values():
            f, sr, a = _relabel((fwd_raw, src_raw, adj_raw), c)
            lk.append(_vacuum_leak(a, mu))
            fv.append(_forward_vacuum_score(f, mu, w))
            if sr is not None:
                qv = charge_functional(f, sr, w)
                ok += bool(qv) and abs(boundary_functional(f, a, mu, w) - qv) <= IDENTITY_TOL * abs(qv)
        leak[c], votes[c], fvac[c] = float(np.median(lk)), ok, float(np.median(fv))
    best = min(leak.values())
    cand = [c for c in convs if leak[c] <= max(10 * best, 1e-6)]
    if max(votes[c] for c in cand) > 0:
        conv = max(cand, key=lambda c: (votes[c], -c[1]))
        how = f"boundary identity holds in {votes[conv]}/{len(loaded)} case(s)"
    else:
        conv = min(cand, key=lambda c: (fvac[c], c[1]))
        how = "forward vacuum face"
    log(f"Angle convention: {c_label(conv)} (chosen by {how}; adjoint vacuum-face leak {leak[conv]:.1e})")

    geometry = {}
    if geometry_table is not None:
        from check_gradients_fd import read_table
        geometry = read_table(geometry_table)

    rows, importance_rows = [], []
    for r in cases:
        cid = r["case_id"]
        if cid not in loaded:
            continue
        fwd, src, adj = _relabel(loaded[cid], conv)
        s = r["groups"]
        J = spectrum_jacobian(knobs, units, edges, **{k: r[k] for k in SPECTRUM_PARAMS})
        if group_map is not None:    # the spectrum the deck actually ran, group by dump group
            s, J = s[group_map], J[group_map]
        res = spectrum_sensitivity(fwd, adj, mu, w, s, J, first_photon_group, fit_groups)
        q_b = boundary_functional(fwd, adj, mu, w)
        q = charge_functional(fwd, src, w) if src is not None else q_b
        id_err = abs(q_b - q) / abs(q) if src is not None and q != 0 else np.nan

        problems = []
        if res["photon_importance_rel"] <= PHOTON_IMPORTANCE_TOL:
            problems.append("electron-only adjoint (no photon importance): spectrum gradients need "
                            "the coupled adjoint")
        if not res["beam_residual"] <= beam_tol:
            problems.append(f"beam is not this case's spectrum x one angular shape "
                            f"(residual {res['beam_residual']:.1e} > {beam_tol:g}): wrong case, units "
                            "or group mapping?")
        # identity_abs_tol: a case also passes when |q_boundary - q| is below this absolute
        # level (units of q), so cases whose q is near zero are not failed by a relative test.
        if src is not None and not (id_err <= IDENTITY_TOL or abs(q_b - q) <= identity_abs_tol):
            problems.append(f"boundary identity misses q by {id_err:.1%}")
        status = STATUS_FAILED if problems else (STATUS_OK if src is not None else STATUS_UNCHECKED)

        row = dict(case_id=cid, role=r["role"], **{k: r[k] for k in inputs if k in r}, q=q,
                   q_boundary=q_b, q_spectrum=res["q_spectrum"], identity_error=id_err,
                   beam_residual=res["beam_residual"],
                   photon_importance_rel=res["photon_importance_rel"], status=status)
        row.update({GRADIENT_COLUMN[k]: g for k, g in zip(knobs, res["gradient"])})
        if geometry:
            g = geometry.get(cid)
            for name in GEOMETRY_INPUTS:
                row[GRADIENT_COLUMN[name]] = g[GRADIENT_COLUMN[name]] if g else np.nan
            if g and not np.isclose(g["q"], q, rtol=1e-6):
                log(f"  WARNING case {cid}: q differs from the geometry table ({g['q']:.6e}); "
                    "use the same --weight-sum and q mesh for both")
        rows.append(row)
        importance_rows.append([cid, *res["importance"]])

        log(f"\nCase {cid:04d}  " + ", ".join(f"{k}={r[k]:.5g}" for k in knobs))
        log(f"  q = {q:.6e} ({'<Q+, psi>' if src is not None else 'boundary term'});  "
            f"sum_g I_g s_g = {res['q_spectrum']:.6e};  photon share of the boundary term "
            f"{res['q_photon_boundary'] / q_b if q_b else np.nan:.4f}")
        log(f"  beam fit residual {res['beam_residual']:.1e};  identity miss "
            f"{id_err:.1e};  incoming flux outside the photon groups {res['other_group_incoming_rel']:.1e}")
        log("  " + "   ".join(f"dq/d{k} = {g:+.6e}" for k, g in zip(knobs, res["gradient"])))
        for p in problems:
            log(f"  STATUS 2: {p}")

    used = [k for k in inputs if k in knobs or (geometry and k in GEOMETRY_INPUTS)]
    write_spectrum_table(out_dir / SPECTRUM_TABLE, rows, inputs, used)
    with open(out_dir / IMPORTANCE_TABLE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["case_id", *[f"I_g{k + 1}" for k in range(N_GROUPS)]])
        for ir in importance_rows:
            writer.writerow([ir[0], *(f"{v:.10e}" for v in ir[1:])])
    counts = np.bincount([r["status"] for r in rows], minlength=3)
    log(f"\nWrote {out_dir / SPECTRUM_TABLE} and {IMPORTANCE_TABLE} ({len(rows)} case(s): {counts[0]} OK, "
        f"{counts[1]} unchecked, {counts[2]} failed)")
    if not geometry and any(k in GEOMETRY_INPUTS for k in inputs):
        log("Geometry thicknesses are sampled too, but no --geometry-table was given, so the table "
            "has spectrum gradients only. GE-GPR over all inputs needs void_sensitivity.py "
            "--parameterization independent first.")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="dq/d(spectrum knobs) from forward + adjoint dumps")
    ap.add_argument("data_dir")
    ap.add_argument("--design-dir", required=True, help="generate_samples.py --out-dir (cases.csv)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--weight-sum", type=float, default=2.0,
                    help="angular weight normalisation; 1 matches SCEPTRE's q_directdrive")
    ap.add_argument("--angle-order", default="auto", choices=["auto", "ascending", "descending"])
    ap.add_argument("--first-photon-group", default="auto",
                    help="dump group (1-based) that holds spectrum group g1 (default: checked from Q+)")
    ap.add_argument("--units", default="auto", choices=["auto", "fraction", "per_mev"])
    ap.add_argument("--beam-tol", type=float, default=BEAM_TOL)
    ap.add_argument("--geometry-table", help="qoi_geometry_adjoint.csv, to add dq/dt_v, dq/dt_d, dq/dt_s")
    ap.add_argument("--deck-groups", help="cases.csv group held by each dump photon group, 1-based with ranges, "
                    "e.g. 1-4,9,5-8,10-30 (default: identity); find it with diagnose_beam.py")
    ap.add_argument("--beam-fit-groups", help="groups (1-based, ranges) used for the beam fit check, e.g. 1-25; "
                    "the gradients always use all groups (default: all)")
    ap.add_argument("--identity-abs-tol", type=float, default=0.0,
                    help="also pass the boundary identity when |q_boundary - q| is below this (units of q); "
                    "use for cases with q near zero, e.g. 5%% of the median |q|")
    a = ap.parse_args()
    main(a.data_dir, a.design_dir, a.out_dir, weight_sum=a.weight_sum, angle_order=a.angle_order,
         first_photon_group=a.first_photon_group, units=a.units, beam_tol=a.beam_tol,
         geometry_table=a.geometry_table, deck_groups=a.deck_groups, beam_fit_groups=a.beam_fit_groups,
         identity_abs_tol=a.identity_abs_tol)
