"""
summarize_spectrum_checks.py: why cases in qoi_spectrum_adjoint.csv failed.

Tallies the status-2 cases of spectrum_sensitivity.py by the check they failed
(beam fit, boundary identity, photon importance), shows how the beam residual
relates to the low-energy cutoff Ec, and compares q rebuilt from the prescribed
spectrum (q_spectrum) with q.

Reading the output:
  mostly beam failures, residual ~1e-3..1e-2, passing cases at high Ec
      the low-energy tail reaches past group 25; rerun spectrum_sensitivity.py with
      --beam-fit-groups 1-20 or --beam-tol 1e-2
  beam failures with residual >= 0.1
      those decks have a different group mapping; run diagnose_beam.py on one
  mostly identity failures
      forward and adjoint disagree; not a spectrum problem (see the geometry columns)
  |q_spectrum/q - 1| at the percent level
      the beam SCEPTRE ran differs from the prescribed one at low energy

Run (from this directory):
    python3 summarize_spectrum_checks.py RESULTS/qoi_spectrum_adjoint.csv --design-dir DESIGN_DIR
"""

import argparse
import csv
from pathlib import Path

import numpy as np

BEAM_TOL = 1e-3
IDENTITY_TOL = 0.05
PHOTON_IMPORTANCE_TOL = 1e-6
GEOMETRY = ["void_thickness", "dielectric_thickness", "shield_thickness"]


def stats(v):
    v = np.asarray(v, float)
    return f"median {np.median(v):.2e}, min {v.min():.2e}, max {v.max():.2e}" if v.size else "none"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("table", help="qoi_spectrum_adjoint.csv from spectrum_sensitivity.py")
    ap.add_argument("--design-dir", required=True, help="generate_samples.py --out-dir (cases.csv)")
    ap.add_argument("--beam-tol", type=float, default=BEAM_TOL, help="the value spectrum_sensitivity.py used")
    a = ap.parse_args(argv)

    rows = list(csv.DictReader(open(a.table, newline="")))
    design = {int(r["case_id"]): r for r in csv.DictReader(open(Path(a.design_dir) / "cases.csv", newline=""))}
    f = lambda r, k: float(r[k]) if r.get(k, "") not in ("", "nan") else np.nan

    fail = [r for r in rows if r["status"] == "2"]
    ok = [r for r in rows if r["status"] == "0"]
    beam = [r for r in fail if f(r, "beam_residual") > a.beam_tol]
    ident = [r for r in fail if f(r, "identity_error") > IDENTITY_TOL]
    phot = [r for r in fail if f(r, "photon_importance_rel") <= PHOTON_IMPORTANCE_TOL]
    only_beam = [r for r in beam if r not in ident and r not in phot]

    print(f"Cases: {len(rows)}   status 0: {len(ok)}   status 1: {sum(r['status'] == '1' for r in rows)}   "
          f"status 2: {len(fail)}")
    print(f"Failed checks: beam fit {len(beam)} ({len(only_beam)} beam only), identity {len(ident)}, "
          f"photon importance {len(phot)}\n")

    print("beam_residual, failed:", stats([f(r, "beam_residual") for r in beam]))
    print("beam_residual, passed:", stats([f(r, "beam_residual") for r in ok]))
    for lo, hi in ((a.beam_tol, 1e-2), (1e-2, 1e-1), (1e-1, np.inf)):
        n = sum(lo < f(r, "beam_residual") <= hi for r in beam)
        print(f"  {lo:.0e} < residual <= {hi:.0e}: {n}")
    print("identity_error, failed:", stats([f(r, "identity_error") for r in ident]))
    print()

    ec = lambda rs: np.array([float(design[int(r["case_id"])]["Ec"]) for r in rs if int(r["case_id"]) in design])
    print("Ec (keV) of passing cases:      ", stats(ec(ok)))
    print("Ec (keV) of beam failures:      ", stats(ec(beam)))
    if beam:
        res = np.array([f(r, "beam_residual") for r in beam])
        e = ec(beam)
        if len(e) == len(res) and len(e) > 2:
            print(f"  correlation of log(beam_residual) with Ec: {np.corrcoef(np.log(res), e)[0, 1]:+.2f} "
                  "(strongly negative = low-energy tail)")
    if ident:
        print("Identity failures, geometry:")
        for r in ident[:15]:
            d = design.get(int(r["case_id"]), {})
            print(f"  case {int(r['case_id']):04d}  identity {f(r, 'identity_error'):.1%}  " +
                  "  ".join(f"{g}={float(d[g]):.4g}" for g in GEOMETRY if g in d))
        if len(ident) > 15:
            print(f"  ... {len(ident) - 15} more")
    print()

    d = np.array([abs(f(r, "q_spectrum") / f(r, "q") - 1) for r in rows if f(r, "q")])
    d = d[np.isfinite(d)]
    print("|q_spectrum/q - 1|, all cases:", stats(d))
    by_ec = sorted((float(design[int(r["case_id"])]["Ec"]), abs(f(r, "q_spectrum") / f(r, "q") - 1))
                   for r in rows if int(r["case_id"]) in design and f(r, "q"))
    if len(by_ec) >= 4:
        half = len(by_ec) // 2
        print(f"  low-Ec half: median {np.median([x for _, x in by_ec[:half]]):.2e}   "
              f"high-Ec half: median {np.median([x for _, x in by_ec[half:]]):.2e}")

    worst = sorted(beam, key=lambda r: -f(r, "beam_residual"))[:5]
    if worst:
        print("\nLargest beam residuals (run diagnose_beam.py --cases on these if >= 0.1):",
              ", ".join(f"{int(r['case_id'])} ({f(r, 'beam_residual'):.1e})" for r in worst))


if __name__ == "__main__":
    main()
