"""Feature builder (protocol E3/E4): pre-outage base state + static network data ONLY.

Firewall (protocol C7): this module never reads label artifacts (post-outage loadings, convergence,
violations). Its public functions take a `base` dict with exactly the keys in dataset.BASE_KEYS that are
listed in BASE_INPUTS below; tests assert both the import surface and the input keys.
Written before any main data existed (freeze-1a); feature *selection* may change only before freeze 2
and only on train/validation evidence.
"""
from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np

from .benchmark import RawCase, canonical_branches, eligible_outages
from .lodf import ac_proxy_loading, dc_injections, dc_loading, dc_power_flow, lodf, slack_index

BASE_INPUTS = ("vm", "va_deg", "p_load", "q_load", "p_gen_bus", "q_gen_bus", "gen_p", "gen_q", "sf", "st")

NODE_STATIC = ["is_pq", "is_pv", "is_ref", "gs_pu", "bs_pu", "vmin", "vmax"]
NODE_BASE = ["p_load_pu", "q_load_pu", "p_gen_pu", "q_gen_pu", "vm", "sin_dva", "cos_dva",
             "p_headroom_pu", "q_headroom_up_pu", "q_headroom_dn_pu"]
NODE_OUTAGE = ["is_outage_from", "is_outage_to", "outage_inj_p_pu", "outage_inj_q_pu"]
EDGE_STATIC = ["r", "x", "b", "tap", "shift_deg", "log_rate", "is_trafo", "is_impedance", "parallel_count"]
EDGE_BASE = ["p_a_rel", "q_a_rel", "p_b_rel", "q_b_rel", "base_loading"]  # a = message source terminal
EDGE_PHYS = ["lodf", "dc_loading", "proxy_loading"]
EDGE_DIR = ["is_reverse"]
NODE_FEATURES = NODE_STATIC + NODE_BASE + NODE_OUTAGE
EDGE_FEATURES = EDGE_STATIC + EDGE_BASE + EDGE_PHYS + EDGE_DIR
BRANCH_PART = EDGE_STATIC + EDGE_BASE[:4] + ["base_loading"]
GBM_FEATURES = ([f"l_{c}" for c in BRANCH_PART] + [f"k_{c}" for c in BRANCH_PART]
                + [f"lf_{c}" for c in NODE_STATIC + NODE_BASE] + [f"lt_{c}" for c in NODE_STATIC + NODE_BASE]
                + [f"kf_{c}" for c in NODE_STATIC + NODE_BASE] + [f"kt_{c}" for c in NODE_STATIC + NODE_BASE]
                + ["hop_distance"] + EDGE_PHYS)


@dataclass
class Static:
    raw: RawCase
    f: np.ndarray
    t: np.ndarray
    rate: np.ndarray
    rows: np.ndarray  # eligible outage rows
    lodf: np.ndarray
    node_static: np.ndarray
    edge_static: np.ndarray
    gen_bus: np.ndarray
    hop: np.ndarray  # (n_branch, n_branch) min endpoint bus distance
    slack: int

    @classmethod
    def build(cls, raw: RawCase) -> "Static":
        canon = canonical_branches(raw)
        f = np.array([raw.bus_index[int(b)] for b in raw.branch[:, 0]])
        t = np.array([raw.bus_index[int(b)] for b in raw.branch[:, 1]])
        btype = raw.bus[:, 1].astype(int)
        node_static = np.column_stack([btype == 1, btype == 2, btype == 3, raw.bus[:, 4] / raw.base_mva,
                                       raw.bus[:, 5] / raw.base_mva, raw.bus[:, 12], raw.bus[:, 11]]).astype(float)
        edge_static = np.column_stack([canon.r, canon.x, canon.b, canon.tap, canon.shift_deg,
                                       np.log(canon.rate_a_mva), canon.element_type == "trafo",
                                       canon.element_type == "impedance", canon.parallel_count]).astype(float)
        g = nx.Graph()
        g.add_edges_from(zip(f.tolist(), t.tolist()))
        dist = np.full((raw.n_bus, raw.n_bus), np.inf)
        for s, d in nx.all_pairs_shortest_path_length(g):
            for u, n in d.items():
                dist[s, u] = n
        hop = np.minimum.reduce([dist[np.ix_(f, f)], dist[np.ix_(f, t)], dist[np.ix_(t, f)], dist[np.ix_(t, t)]])
        m, _ = lodf(raw)
        return cls(raw, f, t, canon.rate_a_mva.to_numpy(), eligible_outages(canon), m, node_static, edge_static,
                   np.array([raw.bus_index[int(b)] for b in raw.gen[:, 0]]), hop, slack_index(raw))


def _check(base: dict):
    missing = [k for k in BASE_INPUTS if k not in base]
    if missing:
        raise KeyError(f"base state missing {missing}")


def node_base(st: Static, base: dict) -> np.ndarray:
    _check(base)
    raw, bm = st.raw, st.raw.base_mva
    dva = np.deg2rad(base["va_deg"] - base["va_deg"][st.slack])
    g = raw.gen
    head_p = np.bincount(st.gen_bus, weights=g[:, 8] - base["gen_p"], minlength=raw.n_bus)
    head_qu = np.bincount(st.gen_bus, weights=g[:, 3] - base["gen_q"], minlength=raw.n_bus)
    head_qd = np.bincount(st.gen_bus, weights=base["gen_q"] - g[:, 4], minlength=raw.n_bus)
    return np.column_stack([base["p_load"] / bm, base["q_load"] / bm, base["p_gen_bus"] / bm,
                            base["q_gen_bus"] / bm, base["vm"], np.sin(dva), np.cos(dva),
                            head_p / bm, head_qu / bm, head_qd / bm])


def edge_base(st: Static, base: dict) -> np.ndarray:
    sf, stt, r = base["sf"], base["st"], st.rate
    return np.column_stack([sf.real / r, sf.imag / r, stt.real / r, stt.imag / r,
                            np.maximum(np.abs(sf), np.abs(stt)) / r])


def physics(st: Static, base: dict) -> tuple[np.ndarray, np.ndarray]:
    """(dc_loading, proxy_loading), each (n_branch monitored l, n_branch outage k). Pre-outage only."""
    _check(base)
    p = dc_injections(st.raw, base["p_gen_bus"], base["p_load"])
    f_dc = dc_power_flow(st.raw, p) * st.raw.base_mva
    return dc_loading(f_dc, st.lodf, st.rate), ac_proxy_loading(base["sf"], base["st"], st.lodf, st.rate)


def gbm_rows(st: Static, base: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One row per (eligible outage k, monitored l != k). Returns X (float32), k_idx, l_idx."""
    nodes = np.hstack([st.node_static, node_base(st, base)])
    br = np.hstack([st.edge_static, edge_base(st, base)])
    dcl, prx = physics(st, base)
    nb = st.raw.n_branch
    kk = np.repeat(st.rows, nb)
    ll = np.tile(np.arange(nb), len(st.rows))
    keep = kk != ll
    kk, ll = kk[keep], ll[keep]
    X = np.hstack([br[ll], br[kk], nodes[st.f[ll]], nodes[st.t[ll]], nodes[st.f[kk]], nodes[st.t[kk]],
                   st.hop[kk, ll][:, None], np.column_stack([st.lodf[ll, kk], dcl[ll, kk], prx[ll, kk]])])
    return X.astype(np.float32), kk, ll


def graph(st: Static, base: dict, k: int, cache: dict | None = None):
    """Post-outage-topology graph for outage k: node features, directed edge_index, edge_attr, branch ids.

    Reverse edges carry SWAPPED terminal features (to-terminal P/Q first), not negated ones (correction A).
    """
    if cache is None:
        cache = {}
    if "nodes" not in cache:
        cache["nodes"] = np.hstack([st.node_static, node_base(st, base)])
        cache["edge"] = edge_base(st, base)
        cache["phys"] = physics(st, base)
    raw = st.raw
    out_nodes = np.zeros((raw.n_bus, 4))
    sf_k, st_k = base["sf"][k], base["st"][k]
    out_nodes[st.f[k], 0] = 1.0
    out_nodes[st.t[k], 1] = 1.0
    # Equivalent outage injection. P: LODF convention (+P_k,from at from-bus, -P_k,from at to-bus).
    # Q: the removed branch's actual terminal draws (+Q_k,from at from-bus, +Q_k,to at to-bus).
    out_nodes[st.f[k], 2] += sf_k.real / raw.base_mva
    out_nodes[st.t[k], 2] -= sf_k.real / raw.base_mva
    out_nodes[st.f[k], 3] += sf_k.imag / raw.base_mva
    out_nodes[st.t[k], 3] += st_k.imag / raw.base_mva
    x = np.hstack([cache["nodes"], out_nodes]).astype(np.float32)
    keep = np.flatnonzero(np.arange(raw.n_branch) != k)
    eb = cache["edge"][keep]
    dcl, prx = cache["phys"]
    ph = np.column_stack([st.lodf[keep, k], dcl[keep, k], prx[keep, k]])
    es = st.edge_static[keep]
    fwd = np.hstack([es, eb, ph, np.zeros((len(keep), 1))])
    rev = np.hstack([es, eb[:, [2, 3, 0, 1, 4]], ph, np.ones((len(keep), 1))])
    edge_index = np.vstack([np.r_[st.f[keep], st.t[keep]], np.r_[st.t[keep], st.f[keep]]])
    return x, edge_index.astype(np.int64), np.vstack([fwd, rev]).astype(np.float32), np.r_[keep, keep]
