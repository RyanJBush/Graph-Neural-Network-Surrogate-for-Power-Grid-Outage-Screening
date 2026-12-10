"""Independent MATPOWER-convention reference model (numpy/scipy only, no pandapower code).

Implements the MATPOWER branch pi-model with the off-nominal tap and phase shift on the FROM
side (MATPOWER manual, section 3.2):
    Ys = 1/(r + jx),  N = tap * exp(j*shift)
    Yff = (Ys + j b/2) / |N|^2,  Yft = -Ys / conj(N),  Ytf = -Ys / N,  Ytt = Ys + j b/2
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .benchmark import BS, F_BUS, GS, RawCase, T_BUS


def branch_admittances(raw: RawCase):
    br = raw.branch
    ys = 1.0 / (br[:, 2] + 1j * br[:, 3])
    bc = br[:, 4]
    tap = np.where(br[:, 8] == 0, 1.0, br[:, 8]) * np.exp(1j * np.deg2rad(br[:, 9]))
    ytt = ys + 1j * bc / 2
    yff = ytt / (tap * np.conj(tap))
    yft = -ys / np.conj(tap)
    ytf = -ys / tap
    return yff, yft, ytf, ytt


def make_ybus(raw: RawCase, out_of_service: tuple[int, ...] = ()):
    """Return (Ybus, Yf, Yt) in p.u., buses in MATPOWER file order, branches in file order."""
    nb, nl = raw.n_bus, raw.n_branch
    f = np.array([raw.bus_index[int(b)] for b in raw.branch[:, F_BUS]])
    t = np.array([raw.bus_index[int(b)] for b in raw.branch[:, T_BUS]])
    yff, yft, ytf, ytt = branch_admittances(raw)
    status = np.ones(nl)
    status[list(out_of_service)] = 0.0
    yff, yft, ytf, ytt = (y * status for y in (yff, yft, ytf, ytt))
    rows = np.r_[np.arange(nl), np.arange(nl)]
    yf = sp.csr_matrix((np.r_[yff, yft], (rows, np.r_[f, t])), shape=(nl, nb))
    yt = sp.csr_matrix((np.r_[ytf, ytt], (rows, np.r_[f, t])), shape=(nl, nb))
    cf = sp.csr_matrix((np.ones(nl), (np.arange(nl), f)), shape=(nl, nb))
    ct = sp.csr_matrix((np.ones(nl), (np.arange(nl), t)), shape=(nl, nb))
    ysh = (raw.bus[:, GS] + 1j * raw.bus[:, BS]) / raw.base_mva
    ybus = cf.T @ yf + ct.T @ yt + sp.diags(ysh)
    return sp.csr_matrix(ybus), yf, yt


def branch_flows_mva(raw: RawCase, v: np.ndarray, yf, yt):
    """Complex terminal injections (MVA) into each branch at its MATPOWER from and to buses."""
    f = np.array([raw.bus_index[int(b)] for b in raw.branch[:, F_BUS]])
    t = np.array([raw.bus_index[int(b)] for b in raw.branch[:, T_BUS]])
    sf = v[f] * np.conj(yf @ v) * raw.base_mva
    st = v[t] * np.conj(yt @ v) * raw.base_mva
    return sf, st


def bus_injections_mva(raw: RawCase, v: np.ndarray, ybus) -> np.ndarray:
    """Net complex power injected into the network at each bus (generation - load), MVA.

    Bus shunts (GS, BS) are inside Ybus, as in MATPOWER, so they are not part of the injection.
    """
    return v * np.conj(ybus @ v) * raw.base_mva


def mva_loading(sf: np.ndarray, st: np.ndarray, rate_a: np.ndarray) -> np.ndarray:
    """Protocol A5: max terminal apparent power divided by the original rateA."""
    return np.maximum(np.abs(sf), np.abs(st)) / rate_a
