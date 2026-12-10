"""Produce results/g1_fidelity.json: fidelity checks + full case118 outage-order invariance."""
import json
import sys
import time
from pathlib import Path

import numpy as np

from gridscreen.benchmark import canonical_branches, eligible_outages, load_raw
from gridscreen.fidelity import run_checks
from gridscreen.powerflow import BASE_RETRIES, ContingencyRunner, build_net, solve

OUT = Path(__file__).resolve().parents[1] / "results" / "g1_fidelity.json"


def order_invariance(name):
    raw = load_raw(name)
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    assert solve(net, BASE_RETRIES, True)[0]
    run = ContingencyRunner(net, canon, enforce_q_lims=True)
    rows = eligible_outages(canon)
    t0 = time.perf_counter()
    fwd = {r.row: r for r in (run.run(k) for k in rows)}
    t_fwd = time.perf_counter() - t0
    rev = {r.row: r for r in (run.run(k) for k in rows[::-1])}
    shuf = {r.row: r for r in (run.run(k) for k in np.random.default_rng(1).permutation(rows))}
    identical = all(np.array_equal(fwd[k].loading, rev[k].loading, equal_nan=True)
                    and np.array_equal(fwd[k].loading, shuf[k].loading, equal_nan=True)
                    and fwd[k].converged == rev[k].converged == shuf[k].converged for k in rows)
    attempts = {}
    for r in fwd.values():
        attempts[r.attempt] = attempts.get(r.attempt, 0) + 1
    return {"case": name, "n_outages": len(rows), "orders": ["forward", "reverse", "seeded shuffle"],
            "bitwise_identical": bool(identical), "attempt_histogram": attempts,
            "nonconverged_rows": [int(k) for k in rows if not fwd[k].converged],
            "seconds_per_outage_forward": t_fwd / len(rows),
            "note": "operating point = PGLib file placeholders (not a dispatched condition)"}


if __name__ == "__main__":
    report = {"fidelity": [run_checks(c, q) for c in ("case30", "case118") for q in (False, True)],
              "order_invariance": [order_invariance(c) for c in ("case30", "case118")]}
    report["G1_PASS"] = all(r["PASS"] for r in report["fidelity"]) and all(
        r["bitwise_identical"] for r in report["order_invariance"])
    OUT.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"G1_PASS": report["G1_PASS"],
                      "fidelity": [(r["case"], r["base_pf"]["enforce_q_lims"], r["PASS"], r["admittance_max_abs_err_pu"],
                                    r["bus_mismatch_max_mva"], r["branch_flow_max_abs_err_mva"]) for r in report["fidelity"]],
                      "order": report["order_invariance"]}, indent=1, default=str))
    sys.exit(0 if report["G1_PASS"] else 1)
