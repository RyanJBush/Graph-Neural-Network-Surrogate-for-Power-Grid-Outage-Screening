"""OPF dispatch fidelity: nominal-load objective equals the PGLib v23.07 BASELINE AC objective."""
import pytest

from gridscreen import dispatch as d
from gridscreen.benchmark import canonical_branches, load_raw
from gridscreen.powerflow import build_net

pytestmark = pytest.mark.integration

PGLIB_AC_BASELINE = {"case30": 8.2085e03, "case118": 9.7214e04}  # BASELINE.md @ dc6be4b, 5 significant digits


@pytest.mark.parametrize("case", sorted(PGLIB_AC_BASELINE))
def test_opf_matches_pglib_baseline_and_audit(case):
    raw = load_raw(case)
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    d.prepare_for_opf(net)
    assert d.run_opf(net)
    a = d.audit_opf(net, raw, canon)
    assert abs(a["cost"] - PGLIB_AC_BASELINE[case]) / PGLIB_AC_BASELINE[case] < 1e-4
    assert d.audit_ok(a), a
    d.apply_opf_setpoints(net)
    ok, reason, _ = d.accept_base(net, canon)
    assert ok, reason


def test_opf_is_order_independent():
    raw = load_raw("case118")
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    d.prepare_for_opf(net)
    reg = d.regions(raw, 3)
    costs = []
    for i in (5, 2, 5):
        c = d.sample_condition(raw, reg, d.PILOT_ROOT_SEED, i, "t")
        d.reset_setpoints(net, raw)
        d.set_loads(net, raw, c)
        assert d.run_opf(net)
        costs.append(d.audit_opf(net, raw, canon)["cost"])
    assert abs(costs[0] - costs[2]) < 1e-6 * costs[0]
