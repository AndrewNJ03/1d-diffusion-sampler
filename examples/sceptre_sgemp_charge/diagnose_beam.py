"""
diagnose_beam.py: why spectrum_sensitivity.py's beam fit fails.

spectrum_sensitivity.py assumes the incoming photon flux in each forward dump is
this case's cases.csv group values times one angular shape, P[g, k] = s_g B_k, and
fails a case when the relative residual of that fit exceeds 1e-3. This script reads
only the forward dumps and tests the usual reasons for a miss, case by case:

  rank-1      the best possible separable fit (no spectrum assumed). If this residual
              is already large, the incoming flux is not "spectrum x one shape" at all
              (energy-dependent angular shape, or the dump's boundary values are not the
              inflow values), and no relabelling of the spectrum can fix it.
  as is       s_g from cases.csv, as spectrum_sensitivity.py uses it
  reversed    group order reversed (deck low-to-high energy)
  x dE, / dE  fraction vs per-MeV units
  shift +-k   spectrum groups offset from dump groups 1..30
  best case   the cases.csv row whose spectrum fits this dump best: if it is not this
              case, the dumps and the design are paired wrongly

Each is tried with the forward angles read ascending and descending, since "incoming"
depends on which angles have mu > 0.

Run (from this directory):
    python3 diagnose_beam.py DATA_DIR --design-dir DESIGN_DIR [--cases 0-9]
"""

import argparse
from pathlib import Path

import numpy as np

from extract_qoi import gauss_lobatto
from generate_samples import read_cases
from spectrum_sensitivity import parse_group_list, parse_group_map
from void_sensitivity import FORWARD_PATTERN, _reverse, load_nodal_field


def parse_cases(spec, available):
    if not spec:
        return sorted(available)[:10]
    out = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = map(int, part.split("-"))
            out += list(range(lo, hi + 1))
        else:
            out.append(int(part))
    return [c for c in out if c in available]


def incoming_photons(fwd, mu, first_group, n):
    ph = slice(first_group - 1, first_group - 1 + n)
    return np.concatenate([fwd.left[0][ph][:, mu > 0], fwd.right[-1][ph][:, mu < 0]], axis=1)


def residual(P, t):
    """Relative residual of the best fit P ~ outer(t, B) over B."""
    if not np.any(t) or not np.any(P):
        return np.inf
    B = t @ P / (t @ t)
    return float(np.linalg.norm(P - np.outer(t, B)) / np.linalg.norm(P))


def rank1(P):
    sv = np.linalg.svd(P, compute_uv=False)
    return float(np.sqrt(np.sum(sv[1:] ** 2)) / np.linalg.norm(sv)) if sv.size and sv[0] > 0 else np.inf


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data_dir")
    ap.add_argument("--design-dir", required=True)
    ap.add_argument("--cases", help="e.g. '0-9' or '0,5,7' (default: first 10 with dumps)")
    ap.add_argument("--max-shift", type=int, default=3)
    ap.add_argument("--deck-groups", help="also test this group map, as spectrum_sensitivity.py --deck-groups")
    ap.add_argument("--beam-fit-groups", help="with --deck-groups, also test the fit on these groups only, e.g. 1-25")
    a = ap.parse_args(argv)

    data_dir = Path(a.data_dir)
    edges, rows = read_cases(a.design_dir)
    by_id = {r["case_id"]: r for r in rows}
    have = {c for c in by_id if (data_dir / FORWARD_PATTERN.format(c)).exists()}
    if not have:
        raise SystemExit(f"no {FORWARD_PATTERN.format(0)}-style dumps in {data_dir} for the cases in cases.csv")
    ids = parse_cases(a.cases, have)
    mu, _ = gauss_lobatto(8)
    dE = np.abs(np.diff(edges))
    S_all = np.array([r["groups"] for r in rows])
    gmap = parse_group_map(a.deck_groups)
    fit = parse_group_list(a.beam_fit_groups)
    n = S_all.shape[1]
    print(f"{len(have)} of {len(rows)} design cases have forward dumps in {data_dir}; checking {len(ids)}.")

    first = None
    for cid in ids:
        raw = load_nodal_field(data_dir / FORWARD_PATTERN.format(cid))
        G = raw.left.shape[1]
        if first is None:
            print(f"Dumps: {G} groups, {raw.left.shape[2]} angles, {raw.left.shape[0]} elements\n")
            first = True
        s = by_id[cid]["groups"]
        print(f"Case {cid:04d}")
        for order in ("ascending", "descending"):
            fwd = raw if order == "ascending" else _reverse(raw)
            P = incoming_photons(fwd, mu, 1, n)
            mag = [np.linalg.norm(fwd.left[0][:, mu > 0]), np.linalg.norm(fwd.right[-1][:, mu < 0])]
            tests = {"rank-1 (no spectrum)": rank1(P), "as is": residual(P, s),
                     "reversed groups": residual(P, s[::-1]), "x dE": residual(P, s * dE),
                     "/ dE": residual(P, s / dE)}
            if gmap is not None:
                tests[f"--deck-groups {a.deck_groups}"] = residual(P, s[gmap])
                if fit is not None:
                    tests[f"  ... groups {a.beam_fit_groups} only"] = residual(P[fit], s[gmap][fit])
            for k in range(1, a.max_shift + 1):
                for sign in (+1, -1):
                    fg = 1 + sign * k
                    if fg >= 1 and fg - 1 + n <= G:
                        tests[f"dump groups start at {fg}"] = residual(incoming_photons(fwd, mu, fg, n), s)
            fits = np.array([residual(P, t) for t in S_all])
            best = int(np.argmin(fits))
            tests[f"best case = {rows[best]['case_id']:04d}"] = float(fits[best])
            print(f"  angles {order:10s} incoming |left| {mag[0]:.2e}  |right| {mag[1]:.2e}")
            for name, r in sorted(tests.items(), key=lambda kv: kv[1]):
                flag = "  <= passes 1e-3" if r <= 1e-3 else ""
                print(f"    {name:26s} {r:9.2e}{flag}")
        # Implied spectrum from the separable fit, against cases.csv, for the more separable reading.
        Ps = {o: incoming_photons(raw if o == "ascending" else _reverse(raw), mu, 1, n)
              for o in ("ascending", "descending")}
        order = min(Ps, key=lambda o: rank1(Ps[o]))
        U = np.linalg.svd(Ps[order], full_matrices=False)[0]
        u = U[:, 0] * np.sign(U[:, 0].sum() or 1)
        on = s > 1e-12 * s.max()
        ratio = np.full(n, np.nan)
        ratio[on] = (u[on] / u[on].sum()) / (s[on] / s[on].sum())
        print(f"    implied/cases.csv group value ({order} angles), g1..g30; 1 everywhere = match, "
              "'-' = zero in cases.csv:")
        print("     " + " ".join("-" if np.isnan(x) else f"{x:.2g}" for x in ratio))
        off = ~on & (np.abs(u) > 1e-6 * np.abs(u).max())
        if off.any():
            print(f"    flux in groups that cases.csv sets to zero: g{', g'.join(str(i + 1) for i in np.where(off)[0])}")
        print()


if __name__ == "__main__":
    main()
