import numpy as np
import pytest

from gridscreen.benchmark import CASES, canonical_branches, case_path, eligible_outages, load_raw, sha256


@pytest.mark.parametrize("name", sorted(CASES))
def test_pinned_hash(name):
    assert sha256(case_path(name)) == CASES[name][1]


@pytest.mark.parametrize("name,n_bus,n_br,types,bridges,parallel", [
    ("case118", 118, 186, {"line": 175, "trafo": 9, "impedance": 2}, 9, 14),
    ("case30", 30, 41, {"line": 34, "trafo": 4, "impedance": 3}, 3, 0),
])
def test_topology_counts(name, n_bus, n_br, types, bridges, parallel):
    raw = load_raw(name)
    canon = canonical_branches(raw)
    assert raw.n_bus == n_bus and raw.n_branch == n_br
    assert canon.element_type.value_counts().to_dict() == types
    assert int(canon.is_bridge.sum()) == bridges
    assert int((canon.parallel_count > 1).sum()) == parallel
    assert len(eligible_outages(canon)) == n_br - bridges


def test_case118_bridges_are_known_rows():
    canon = canonical_branches(load_raw("case118"))
    pairs = {tuple(sorted(p)) for p in canon.loc[canon.is_bridge, ["f_bus", "t_bus"]].to_numpy()}
    assert pairs == {(8, 9), (9, 10), (12, 117), (68, 116), (71, 73), (85, 86), (86, 87), (110, 111), (110, 112)}
    # both impedance-mapped branches are bridges: monitored, never outaged
    assert canon.loc[canon.element_type == "impedance", "is_bridge"].all()


def test_canonical_order_is_file_order():
    raw = load_raw("case118")
    canon = canonical_branches(raw)
    assert np.array_equal(canon.f_bus.to_numpy(), raw.branch[:, 0].astype(int))
    assert np.array_equal(canon.rate_a_mva.to_numpy(), raw.branch[:, 5])
