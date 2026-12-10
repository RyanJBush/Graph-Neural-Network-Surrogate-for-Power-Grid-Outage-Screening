"""Milestone 3 model/evaluation tests. Uses a PILOT-seed condition, never main data labels."""
import numpy as np
import pytest
import torch

from gridscreen import dataset as ds
from gridscreen import dispatch as d
from gridscreen import evaluation as ev
from gridscreen import features as ft
from gridscreen import gnn
from gridscreen import modeldata as md
from gridscreen.benchmark import canonical_branches, eligible_outages, load_raw
from gridscreen.generate import run_condition
from gridscreen.lodf import lodf
from gridscreen.powerflow import build_net

pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def pilot():
    raw = load_raw("case118")
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    d.prepare_for_opf(net)
    rows = eligible_outages(canon)
    m, _ = lodf(raw)
    region = d.regions(raw, 3)
    rec = run_condition(raw, net, canon, region, rows, m, d.PILOT_ROOT_SEED, 1, "pilot")
    c = d.sample_condition(raw, region, d.PILOT_ROOT_SEED, 1, "pilot")
    base = ds.capture_base_state(net, raw, canon, c.p_mw, c.q_mvar)
    base["score_dc"], base["score_proxy"] = rec.score_dc, rec.score_proxy
    st = ft.Static.build(raw)
    return st, base, rec


def test_batch_matches_feature_graph(pilot):
    st, base, _ = pilot
    cache = gnn.ConditionCache(st, base)
    ks = np.array([st.rows[0], st.rows[50], st.rows[-1]])
    b = gnn.build_batch([cache], ks, np.zeros(3, int))
    nbus, m = st.raw.n_bus, st.raw.n_branch - 1
    for i, k in enumerate(ks):
        x, ei, ea, bid = ft.graph(st, base, int(k))
        assert np.allclose(b["x"][i * nbus:(i + 1) * nbus], x, atol=1e-6)
        sl = slice(i * 2 * m, (i + 1) * 2 * m)
        assert np.array_equal(b["edge_index"][:, sl] - i * nbus, ei)
        assert np.allclose(b["edge_attr"][sl], ea[:, :-1], atol=1e-6)    # is_reverse dropped
        assert np.array_equal(b["br_id"][i * m:(i + 1) * m], bid[:m])
        assert np.allclose(b["proxy"][i * m:(i + 1) * m], ft.physics(st, base)[1][bid[:m], k])


def test_gnn_reversal_permutes_input_and_keeps_output(pilot):
    """E4: describing a line in reverse swaps its two directed edges; predictions are unchanged."""
    st, base, _ = pilot
    torch.manual_seed(0)
    model = gnn.GNNPhys(hidden=32, layers=3).eval()
    cache = gnn.ConditionCache(st, base)
    k = int(st.rows[10])
    b = gnn.build_batch([cache], np.array([k]), np.zeros(1, int))
    norm = gnn.Normalizer(np.zeros(gnn.N_NODE), np.ones(gnn.N_NODE), np.zeros(gnn.N_EDGE), np.ones(gnn.N_EDGE))
    p0 = model(gnn.to_torch(b, norm)).detach().numpy()
    m = st.raw.n_branch - 1
    j = int(np.flatnonzero((st.edge_static[b["br_id"], 6] == 0))[3])   # a line (not trafo)
    r = {k2: (v.copy() if isinstance(v, np.ndarray) else v) for k2, v in b.items()}
    perm = np.arange(2 * m)
    perm[j], perm[j + m] = j + m, j
    r["edge_index"], r["edge_attr"] = b["edge_index"][:, perm], b["edge_attr"][perm]
    r["br_u"][j], r["br_v"][j] = b["br_v"][j], b["br_u"][j]
    p1 = model(gnn.to_torch(r, norm)).detach().numpy()
    assert np.allclose(p0, p1, atol=1e-5)
    assert sorted(map(tuple, np.round(r["edge_attr"], 6))) == sorted(map(tuple, np.round(b["edge_attr"], 6)))


def test_predict_condition_shape(pilot):
    st, base, _ = pilot
    model = gnn.GNNPhys(hidden=16, layers=2)
    norm = gnn.Normalizer(np.zeros(gnn.N_NODE), np.ones(gnn.N_NODE), np.zeros(gnn.N_EDGE), np.ones(gnn.N_EDGE))
    p = gnn.predict_condition(model, gnn.ConditionCache(st, base), norm, st.rows)
    assert p.shape == (186, 177)
    assert np.isnan(p[st.rows, np.arange(177)]).all() and np.isfinite(p).sum() == 177 * 185


def test_gbm_rows_targets_align(pilot):
    st, base, rec = pilot
    X, proxy, kk, ll, y, mask = md.gbm_condition(st, base, rec.loading_post, rec.converged)
    kp = md.outage_pos(st)[kk]
    j = 1000
    assert y[j] == pytest.approx(float(rec.loading_post[ll[j], kp[j]]))
    assert np.allclose(proxy, ft.physics(st, base)[1][ll, kk])
    assert mask.sum() == rec.converged.sum() * 185


def test_test_split_locked():
    with pytest.raises(PermissionError):
        md.load_split("test")


def test_hgb_uses_fixed_huber_delta():
    from sklearn._loss.loss import HuberLoss
    from sklearn.ensemble import HistGradientBoostingRegressor as H
    rng = np.random.default_rng(0)
    X = rng.normal(size=(3000, 3))
    y = X[:, 0] * 0.1
    y[:30] += 5.0                                    # outliers
    h = H(loss=HuberLoss(delta=md.HUBER_DELTA), max_iter=30, l2_regularization=1.0, early_stopping=False).fit(X, y)
    s = H(max_iter=30, l2_regularization=1.0, early_stopping=False).fit(X, y)
    assert isinstance(h._loss, HuberLoss) and h._loss.closs.delta == md.HUBER_DELTA
    clean = slice(30, None)
    assert np.abs(h.predict(X[clean]) - y[clean]).mean() < np.abs(s.predict(X[clean]) - y[clean]).mean()


def test_evaluation_conventions():
    s = np.array([[0.5, 0.9, 0.9, np.nan, 0.1]])
    assert list(ev.ranking(s[0])) == [1, 2, 0, 4, 3]           # ties -> lower row; NaN last
    pos = np.array([[True, False, True, False, True]])
    assert ev.calls_to_full_recall(s, pos)[0] == 4
    c, t = ev.per_condition_caught(s, pos, 2)
    assert (c[0], t[0]) == (1, 3)
    assert ev.BUDGETS == {"10": 18, "20": 36, "50": 89}
    sc = np.random.default_rng(1).random((5, 177))
    ps = sc > 0.6
    tau = ev.threshold_for_recall(sc, ps)
    assert ev.threshold_mode(sc, ps, tau)["recall"] >= 0.99
    caught = {"a": np.array([3, 4, 5]), "b": np.array([2, 4, 5])}
    b1 = ev.bootstrap(caught, np.array([5, 5, 5]), [("a", "b")], b=200)
    b2 = ev.bootstrap(caught, np.array([5, 5, 5]), [("a", "b")], b=200)
    assert b1 == b2 and b1["diff"]["a-b"]["point"] == pytest.approx(1 / 15)
