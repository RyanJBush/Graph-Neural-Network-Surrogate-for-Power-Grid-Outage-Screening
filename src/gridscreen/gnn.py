"""GNN-phys (protocol E4): GINEConv on the post-outage topology, residual target over the D3 proxy.

Design decisions fixed in freeze 2:
* Inputs are exactly features.graph() (tested for equality) minus the `is_reverse` column, so that
  reversing a branch's description only permutes the directed-edge set (E4 unit test).
* Branch head is symmetric in the two endpoints and in the two directed edges:
  MLP([h_u + h_v, |h_u - h_v|, e_fwd + e_rev, g]) -> residual; prediction = proxy_lk + residual.
* Node/edge standardization statistics come from training conditions only (C3).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch_geometric.nn import GINEConv, global_mean_pool

from gridscreen import features as ft

N_NODE = len(ft.NODE_FEATURES)
N_EDGE = len(ft.EDGE_FEATURES) - 1          # is_reverse dropped
PROXY_COL = len(ft.EDGE_FEATURES) - 2       # proxy_loading position in edge features


class ConditionCache:
    """Per-condition arrays shared by its 177 outage graphs (base state + static only)."""

    def __init__(self, st: ft.Static, base: dict):
        self.st = st
        self.nodes = np.hstack([st.node_static, ft.node_base(st, base)])            # (n_bus, 17)
        self.eb = ft.edge_base(st, base)                                               # (n_branch, 5)
        self.dcl, self.prx = ft.physics(st, base)                                      # (l, k)
        self.sf, self.st_ = base["sf"], base["st"]


def build_batch(caches: list[ConditionCache], ks: np.ndarray, cidx: np.ndarray) -> dict:
    """Graphs for (condition cidx[i], outage branch ks[i]). Returns numpy arrays (unnormalized)."""
    st = caches[0].st
    nb, nbus, bm = st.raw.n_branch, st.raw.n_bus, st.raw.base_mva
    B = len(ks)
    ar = np.arange(nb - 1)
    keep = np.where(ar[None, :] < ks[:, None], ar[None, :], ar[None, :] + 1)          # (B, nb-1)
    x = np.zeros((B, nbus, N_NODE))
    fwd = np.zeros((B, nb - 1, N_EDGE))
    rev = np.zeros((B, nb - 1, N_EDGE))
    nE = len(ft.EDGE_STATIC)
    for i, (k, c) in enumerate(zip(ks, cidx)):
        cc = caches[c]
        x[i, :, :17] = cc.nodes
        sf, stt = cc.sf[k], cc.st_[k]
        f, t = st.f[k], st.t[k]
        x[i, f, 17] = 1.0
        x[i, t, 18] = 1.0
        x[i, f, 19] += sf.real / bm
        x[i, t, 19] -= sf.real / bm
        x[i, f, 20] += sf.imag / bm
        x[i, t, 20] += stt.imag / bm
        kp = keep[i]
        ph = np.column_stack([st.lodf[kp, k], cc.dcl[kp, k], cc.prx[kp, k]])
        es, eb = st.edge_static[kp], cc.eb[kp]
        fwd[i] = np.hstack([es, eb, ph])
        rev[i] = np.hstack([es, eb[:, [2, 3, 0, 1, 4]], ph])
    off = (np.arange(B) * nbus)[:, None]
    src = np.concatenate([st.f[keep] + off, st.t[keep] + off], axis=1)                # (B, 2(nb-1))
    dst = np.concatenate([st.t[keep] + off, st.f[keep] + off], axis=1)
    edge_attr = np.concatenate([fwd, rev], axis=1)                                     # (B, 2(nb-1), F)
    m = nb - 1
    eoff = (np.arange(B) * 2 * m)[:, None]
    return {
        "x": x.reshape(-1, N_NODE).astype(np.float32),
        "edge_index": np.vstack([src.ravel(), dst.ravel()]).astype(np.int64),
        "edge_attr": edge_attr.reshape(-1, N_EDGE).astype(np.float32),
        "batch": np.repeat(np.arange(B), nbus),
        "br_u": (st.f[keep] + off).ravel(), "br_v": (st.t[keep] + off).ravel(),
        "br_fwd": (np.arange(m)[None, :] + eoff).ravel(), "br_rev": (np.arange(m)[None, :] + m + eoff).ravel(),
        "br_graph": np.repeat(np.arange(B), m),
        "br_id": keep.ravel(), "proxy": fwd[:, :, PROXY_COL].ravel(), "n_graphs": B,
    }


class Normalizer:
    def __init__(self, node_mean, node_std, edge_mean, edge_std):
        self.node_mean, self.node_std = node_mean, node_std
        self.edge_mean, self.edge_std = edge_mean, edge_std

    @classmethod
    def fit(cls, caches: list[ConditionCache], rows: np.ndarray) -> "Normalizer":
        """Moments over every (condition, outage) graph of the TRAINING caches."""
        sx = sxx = se = see = 0.0
        nx = ne = 0
        for c in range(len(caches)):
            b = build_batch(caches, rows, np.full(len(rows), c))
            x, e = b["x"].astype(np.float64), b["edge_attr"].astype(np.float64)
            sx, sxx, nx = sx + x.sum(0), sxx + (x * x).sum(0), nx + len(x)
            se, see, ne = se + e.sum(0), see + (e * e).sum(0), ne + len(e)
        mk = lambda s, ss, n: (s / n, np.sqrt(np.maximum(ss / n - (s / n) ** 2, 0)))
        nm, ns = mk(sx, sxx, nx)
        em, es = mk(se, see, ne)
        ns[ns < 1e-8] = 1.0
        es[es < 1e-8] = 1.0
        return cls(nm, ns, em, es)

    def to_dict(self):
        return {k: getattr(self, k).tolist() for k in ("node_mean", "node_std", "edge_mean", "edge_std")}

    @classmethod
    def from_dict(cls, d):
        return cls(*(np.array(d[k]) for k in ("node_mean", "node_std", "edge_mean", "edge_std")))


def to_torch(b: dict, norm: Normalizer) -> dict:
    t = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in b.items() if isinstance(v, np.ndarray)}
    t["x"] = ((t["x"] - torch.from_numpy(norm.node_mean).float()) / torch.from_numpy(norm.node_std).float())
    t["edge_attr"] = ((t["edge_attr"] - torch.from_numpy(norm.edge_mean).float())
                      / torch.from_numpy(norm.edge_std).float())
    t["proxy"] = t["proxy"].float()
    t["n_graphs"] = b["n_graphs"]
    return t


class GNNPhys(nn.Module):
    def __init__(self, hidden: int, layers: int, dropout: float = 0.1):
        super().__init__()
        H = hidden
        self.node_enc = nn.Linear(N_NODE, H)
        self.edge_enc = nn.Linear(N_EDGE, H)
        self.convs = nn.ModuleList(
            GINEConv(nn.Sequential(nn.Linear(H, H), nn.ReLU(), nn.Linear(H, H)), edge_dim=H) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(H) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.head = nn.Sequential(nn.Linear(4 * H, H), nn.ReLU(), nn.Linear(H, H), nn.ReLU(), nn.Linear(H, 1))

    def forward(self, t: dict) -> torch.Tensor:
        """Predicted post-outage loading for every monitored branch of every graph (flattened)."""
        h = self.node_enc(t["x"])
        e = self.edge_enc(t["edge_attr"])
        for conv, norm in zip(self.convs, self.norms):
            h = h + self.drop(torch.relu(norm(conv(h, t["edge_index"], e))))
        g = global_mean_pool(h, t["batch"], size=t["n_graphs"])
        hu, hv = h[t["br_u"]], h[t["br_v"]]
        z = torch.cat([hu + hv, (hu - hv).abs(), e[t["br_fwd"]] + e[t["br_rev"]], g[t["br_graph"]]], dim=1)
        return t["proxy"] + self.head(z).squeeze(-1)


def predict_condition(model: GNNPhys, cache: ConditionCache, norm: Normalizer, rows: np.ndarray) -> np.ndarray:
    """(n_branch, n_outage) predicted loading, NaN on each outaged branch."""
    st = cache.st
    model.eval()
    with torch.no_grad():
        b = build_batch([cache], rows, np.zeros(len(rows), int))
        p = model(to_torch(b, norm)).numpy().astype(np.float64)
    out = np.full((st.raw.n_branch, len(rows)), np.nan)
    gi = b["br_graph"]
    out[b["br_id"], gi] = p
    return out
