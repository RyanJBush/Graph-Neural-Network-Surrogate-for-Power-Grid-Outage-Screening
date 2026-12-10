"""Vectorized DC PTDF/LODF screening and the AC-informed LODF proxy (protocol D2, D3, corrected).

DC model (MATPOWER makeBdc convention): b_l = 1 / (x_l * tap_l); flows positive from F_BUS to
T_BUS; phase shifts enter as fixed injections Pfinj_l = -b_l * shift_l.
"""
from __future__ import annotations

import numpy as np

from .benchmark import BUS_TYPE, F_BUS, GS, PD, RawCase, T_BUS

ISLAND_TOL = 1e-8  # |1 - H_kk| below this => outage k islands the network


def dc_matrices(raw: RawCase, out_of_service: tuple[int, ...] = ()):
    """Dense DC matrices (small systems): Bbus (nb x nb), Bf (nl x nb), Pbusinj (nb), Pfinj (nl), p.u."""
    nb, nl = raw.n_bus, raw.n_branch
    br = raw.branch
    f = np.array([raw.bus_index[int(b)] for b in br[:, F_BUS]])
    t = np.array([raw.bus_index[int(b)] for b in br[:, T_BUS]])
    tap = np.where(br[:, 8] == 0, 1.0, br[:, 8])
    status = np.ones(nl)
    status[list(out_of_service)] = 0.0
    b = status / (br[:, 3] * tap)
    cft = np.zeros((nl, nb))
    cft[np.arange(nl), f] = 1.0
    cft[np.arange(nl), t] = -1.0
    bf = b[:, None] * cft
    bbus = cft.T @ bf
    pfinj = b * (-np.deg2rad(br[:, 9]))
    pbusinj = cft.T @ pfinj
    return bbus, bf, pbusinj, pfinj, cft


def slack_index(raw: RawCase) -> int:
    ref = np.flatnonzero(raw.bus[:, BUS_TYPE] == 3)
    assert len(ref) == 1, "single slack bus expected"
    return int(ref[0])


def dc_power_flow(raw: RawCase, p_inj_pu: np.ndarray, out_of_service: tuple[int, ...] = ()):
    """Explicit DC solve. p_inj_pu: net injection per bus (gen - load - GS), p.u. Returns branch flows (p.u.)."""
    bbus, bf, pbusinj, pfinj, _ = dc_matrices(raw, out_of_service)
    s = slack_index(raw)
    keep = np.r_[0:s, s + 1:raw.n_bus]
    theta = np.zeros(raw.n_bus)
    theta[keep] = np.linalg.solve(bbus[np.ix_(keep, keep)], (p_inj_pu - pbusinj)[keep])
    return bf @ theta + pfinj


def ptdf(raw: RawCase) -> np.ndarray:
    bbus, bf, _, _, _ = dc_matrices(raw)
    s = slack_index(raw)
    keep = np.r_[0:s, s + 1:raw.n_bus]
    h = np.zeros((raw.n_branch, raw.n_bus))
    h[:, keep] = bf[:, keep] @ np.linalg.inv(bbus[np.ix_(keep, keep)])
    return h


def lodf(raw: RawCase) -> tuple[np.ndarray, np.ndarray]:
    """Return (LODF, islanding mask). LODF[l, k] = change of flow on l per unit pre-outage flow on k.

    Columns of islanding outages are NaN (never +-inf). Diagonal is -1 by definition.
    """
    h = ptdf(raw)
    _, _, _, _, cft = dc_matrices(raw)
    hk = h @ cft.T  # hk[l, k] = PTDF of l for a transfer from f_k to t_k
    den = 1.0 - np.diag(hk)
    islanding = np.abs(den) < ISLAND_TOL
    with np.errstate(divide="ignore", invalid="ignore"):
        m = hk / den[None, :]
    np.fill_diagonal(m, -1.0)
    m[:, islanding] = np.nan
    return m, islanding


def dc_post_outage_flows(lodf_m: np.ndarray, base_flow: np.ndarray) -> np.ndarray:
    """F[l, k] = f_l + LODF[l, k] * f_k for every monitored l and outage k (vectorized)."""
    return base_flow[:, None] + lodf_m * base_flow[None, :]


def dc_injections(raw: RawCase, pg_mw_by_bus: np.ndarray, pd_mw_by_bus: np.ndarray | None = None) -> np.ndarray:
    pd_mw = raw.bus[:, PD] if pd_mw_by_bus is None else pd_mw_by_bus
    return (pg_mw_by_bus - pd_mw - raw.bus[:, GS]) / raw.base_mva


def ac_proxy_terminal_flows(sf_base: np.ndarray, st_base: np.ndarray, lodf_m: np.ndarray):
    """Corrected AC-informed proxy (protocol D3, correction A).

    delta_P[l, k] = LODF[l, k] * P_k,from
    P_hat_l,from = P_l,from + delta_P[l, k]        (terminal injection convention)
    P_hat_l,to   = P_l,to   - delta_P[l, k]
    Q at both terminals kept at the base AC values.
    Returns complex arrays (n_branch x n_outage) for the from and to terminals, MVA.
    """
    dp = lodf_m * sf_base.real[None, :]
    s_from = (sf_base.real[:, None] + dp) + 1j * sf_base.imag[:, None]
    s_to = (st_base.real[:, None] - dp) + 1j * st_base.imag[:, None]
    return s_from, s_to


def ac_proxy_loading(sf_base, st_base, lodf_m, rate_a):
    s_from, s_to = ac_proxy_terminal_flows(sf_base, st_base, lodf_m)
    return np.maximum(np.abs(s_from), np.abs(s_to)) / rate_a[:, None]


def dc_loading(base_flow_mw: np.ndarray, lodf_m: np.ndarray, rate_a: np.ndarray) -> np.ndarray:
    return np.abs(dc_post_outage_flows(lodf_m, base_flow_mw)) / rate_a[:, None]
