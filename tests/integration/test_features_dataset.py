"""Features and base-state capture on a dispatched PILOT-seed condition (never a main condition)."""
import ast

import numpy as np
import pytest

from gridscreen import dataset as ds
from gridscreen import dispatch as d
from gridscreen import features as ft
from gridscreen.benchmark import canonical_branches, eligible_outages, load_raw
from gridscreen.generate import max_excluding_self, run_condition
from gridscreen.lodf import lodf
from gridscreen.powerflow import build_net

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pilot_condition():
    raw = load_raw("case118")
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    d.prepare_for_opf(net)
    rows = eligible_outages(canon)
    m, _ = lodf(raw)
    region = d.regions(raw, 3)
    rec = run_condition(raw, net, canon, region, rows, m, d.PILOT_ROOT_SEED, 0, "pilot")
    assert rec.status == "ACCEPTED"
    c = d.sample_condition(raw, region, d.PILOT_ROOT_SEED, 0, "pilot")
    base = ds.capture_base_state(net, raw, canon, c.p_mw, c.q_mvar)
    base["score_dc"], base["score_proxy"] = rec.score_dc, rec.score_proxy
    return raw, rec, base


def test_base_resolve_matches_accepted_state(pilot_condition):
    raw, rec, base = pilot_condition
    assert np.max(np.abs(base["base_loading"] - rec.base_loading)) < 1e-6
    assert all(np.isfinite(base[k]).all() for k in ds.BASE_KEYS)


def test_feature_dimensions_and_scores(pilot_condition):
    raw, rec, base = pilot_condition
    st = ft.Static.build(raw)
    X, kk, ll = ft.gbm_rows(st, base)
    assert X.shape == (177 * 185, len(ft.GBM_FEATURES)) and np.isfinite(X).all()
    assert not np.any(kk == ll) and set(kk) == set(st.rows)
    dcl, prx = ft.physics(st, base)
    assert np.allclose(max_excluding_self(dcl, st.rows), rec.score_dc, atol=1e-12)
    assert np.allclose(max_excluding_self(prx, st.rows), rec.score_proxy, atol=1e-12)


def test_graph_reverse_edges_swap_terminals(pilot_condition):
    raw, rec, base = pilot_condition
    st = ft.Static.build(raw)
    k = int(st.rows[5])
    x, ei, ea, bid = ft.graph(st, base, k)
    n = ei.shape[1] // 2
    assert k not in set(bid) and ei.shape == (2, 2 * 185)
    assert np.array_equal(ei[:, :n], ei[::-1, n:])           # reverse edge = swapped endpoints
    i0 = len(ft.EDGE_STATIC)
    fwd, rev = ea[:n, i0:i0 + 4], ea[n:, i0:i0 + 4]
    assert np.array_equal(rev, fwd[:, [2, 3, 0, 1]])          # terminal P/Q swapped, not negated
    assert not np.allclose(rev, -fwd)
    assert (ea[:n, -1] == 0).all() and (ea[n:, -1] == 1).all()
    # outage injection: P conserved (LODF convention); flags on both endpoints
    assert np.isclose(x[:, len(ft.NODE_STATIC) + len(ft.NODE_BASE) + 2].sum(), 0.0, atol=1e-7)
    assert x[st.f[k], len(ft.NODE_STATIC) + len(ft.NODE_BASE)] == 1


def test_feature_module_firewall():
    src = (ds.ROOT / "src/gridscreen/features.py").read_text()
    code = src.split('"""', 2)[-1]
    for token in ("loading_post", "test_locked", "np.load", "read_parquet", "open(", "LABEL_KEYS"):
        assert token not in code
    mods = {n.module for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom)}
    assert ".dataset" not in mods and "dataset" not in mods
    assert set(ft.BASE_INPUTS) <= set(ds.BASE_KEYS) and not set(ft.BASE_INPUTS) & set(ds.LABEL_KEYS)
