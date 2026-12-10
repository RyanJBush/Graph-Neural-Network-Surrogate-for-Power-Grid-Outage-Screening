"""Integration tests with the real pandapower simulator on the pinned PGLib cases."""
import numpy as np
import pytest

from gridscreen.benchmark import canonical_branches, eligible_outages, load_raw
from gridscreen.fidelity import TOL_MVA, run_checks, solved_voltage, specified_injection
from gridscreen.powerflow import BASE_RETRIES, ContingencyRunner, build_net, solve
from gridscreen.reference import bus_injections_mva, make_ybus

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("name", ["case30", "case118"])
@pytest.mark.parametrize("qlims", [False, True])
def test_g1_fidelity(name, qlims):
    r = run_checks(name, enforce_q_lims=qlims)
    assert r["base_pf"]["converged"]
    assert r["PASS"], r


def _runner(name, qlims=True):
    raw = load_raw(name)
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    ok, *_ = solve(net, BASE_RETRIES, qlims)
    assert ok
    return raw, net, canon, ContingencyRunner(net, canon, enforce_q_lims=qlims)


def _stack(results):
    return np.vstack([r.loading for r in results])


def test_outage_order_invariance_case30_all():
    raw, net, canon, run = _runner("case30")
    rows = eligible_outages(canon)
    fwd = {r.row: r for r in (run.run(k) for k in rows)}
    rev = {r.row: r for r in (run.run(k) for k in rows[::-1])}
    rng = np.random.default_rng(0)
    shuf = {r.row: r for r in (run.run(k) for k in rng.permutation(rows))}
    for k in rows:
        assert fwd[k].converged == rev[k].converged == shuf[k].converged
        assert np.array_equal(fwd[k].loading, rev[k].loading, equal_nan=True)
        assert np.array_equal(fwd[k].loading, shuf[k].loading, equal_nan=True)


@pytest.mark.slow
def test_outage_order_invariance_case118_subset():
    raw, net, canon, run = _runner("case118")
    rows = eligible_outages(canon)[::6]
    fwd = _stack([run.run(k) for k in rows])
    rev = _stack([run.run(k) for k in rows[::-1]])[::-1]
    assert np.array_equal(fwd, rev, equal_nan=True)


def test_runner_matches_fresh_network():
    """A reused runner gives the same results as a fresh network solved from scratch."""
    raw, net, canon, run = _runner("case30")
    rows = eligible_outages(canon)
    for k in rows[:10]:
        run.run(k)  # pollute history
    for k in (rows[0], rows[len(rows) // 2], rows[-1]):
        reused = run.run(k)
        _, _, _, fresh_run = _runner("case30")
        fresh = fresh_run.run(k)
        assert np.allclose(reused.loading, fresh.loading, atol=1e-9, equal_nan=True)


@pytest.mark.parametrize("name", ["case30", "case118"])
def test_post_outage_solution_satisfies_reference_model(name):
    """Each post-outage pandapower solution satisfies the reference model with that branch removed."""
    raw, net, canon, run = _runner(name)
    rows = eligible_outages(canon)
    picks = list(rows[:5])
    picks += list(canon.loc[(canon.element_type == "trafo") & ~canon.is_bridge, "row"][:2])
    picks += list(canon.loc[(canon.parallel_count > 1) & ~canon.is_bridge, "row"][:2])
    checked = 0
    for k in picks:
        et, idx = canon.element_type.iat[k], int(canon.pp_index.iat[k])
        net[et].at[idx, "in_service"] = False
        try:
            ok, *_ = solve(net, (("dc", 20), ("flat", 50)), True)
            if not ok:  # physical non-convergence at the placeholder file setpoints (case30 row 0)
                continue
            checked += 1
            ybus, _, _ = make_ybus(raw, out_of_service=(k,))
            v = solved_voltage(net, raw)
            mismatch = np.max(np.abs(bus_injections_mva(raw, v, ybus) - specified_injection(net, raw)))
            assert mismatch <= TOL_MVA, (k, mismatch)
        finally:
            net[et].at[idx, "in_service"] = True
    assert checked >= 5


def test_state_fingerprint_detects_contamination():
    raw, net, canon, run = _runner("case30")
    net.line.at[0, "in_service"] = False
    with pytest.raises(RuntimeError):
        run.run(int(eligible_outages(canon)[1]))
    net.line.at[0, "in_service"] = True
