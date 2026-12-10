"""Operating-condition sampling and AC-OPF dispatch (protocol B1, B2, A8; correction B).

Dispatch policy A: pandapower AC-OPF (PIPS) is used as a *dispatch proposal*. Its result is then
re-solved with the reference AC power flow (pi transformer model, Q limits enforced) and accepted
only if the original PGLib MVA ratings, voltage limits and slack limits hold. This wording is
deliberate: pandapower's OPF uses the T transformer model (hard-coded) and, by default, a current
limit (OPF_FLOW_LIM=2). We pass OPF_FLOW_LIM=0 (apparent-power limit |S| <= RATE_A at both
terminals, MATPOWER convention) and audit the OPF solution independently.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandapower as pp

from .benchmark import BUS_I, PD, QD, RawCase
from .powerflow import BASE_RETRIES, mva_loading, solve, violations
from .reference import branch_flows_mva, make_ybus

def _install_scipy_sparse_h_shim() -> None:
    """Compatibility shim for pandapower 3.5.6 (requires scipy>=1.15).

    pandapower/pypower/d2Sbr_dV2.py computes `Ybr.H * diaglam * Cbr`; sparse `.H` was removed in
    SciPy 1.14, so the MVA-limited (OPF_FLOW_LIM=0) Hessian raises AttributeError with every SciPy
    version pandapower allows. `.H` was defined as the conjugate transpose (`getH()`); we restore
    exactly that attribute and nothing else. Verified in tests/unit/test_dispatch.py.
    """
    import scipy.sparse as sp

    if not hasattr(sp.csr_matrix, "H"):
        sp.csr_matrix.H = property(lambda self: self.conj().T)


_install_scipy_sparse_h_shim()

OPF_KW = dict(OPF_FLOW_LIM=0, calculate_voltage_angles=True, init="flat", delta=1e-10, numba=True)

# Load model (protocol B1). Proposed defaults; not data-derived.
LOAD_MODEL = dict(g_low=0.85, g_high=1.10, region_sigma=0.05, bus_sigma=0.05, trunc_sigmas=2.0, n_regions=3)

# Acceptance (protocol A8).
ACCEPT = dict(max_loading=1.001, v_margin=0.005, slack_p_margin_mw=1.0)
PILOT_ROOT_SEED = 2026_12_09_01
MAIN_ROOT_SEED = 2026_12_09_02  # reserved; never used by the pilot


def regions(raw: RawCase, n: int) -> np.ndarray:
    """PGLib case118 has a single area, so spatial regions are deterministic modularity communities."""
    g = nx.Graph()
    g.add_nodes_from(raw.bus[:, BUS_I].astype(int))
    g.add_edges_from(raw.branch[:, :2].astype(int))
    comms = nx.community.greedy_modularity_communities(g, cutoff=n, best_n=n)
    comms = sorted((sorted(c) for c in comms), key=lambda c: c[0])
    lab = np.empty(raw.n_bus, dtype=int)
    for r, c in enumerate(comms):
        for b in c:
            lab[raw.bus_index[b]] = r
    return lab


def _trunc_normal(rng, sigma, size, k):
    out = rng.standard_normal(size)
    bad = np.abs(out) > k
    while bad.any():
        out[bad] = rng.standard_normal(bad.sum())
        bad = np.abs(out) > k
    return out * sigma


@dataclass
class Condition:
    condition_id: str
    seed_entropy: int
    spawn_key: tuple
    g: float
    region_factors: np.ndarray
    p_mw: np.ndarray  # per MATPOWER bus (file order)
    q_mvar: np.ndarray


def sample_condition(raw: RawCase, region_of_bus: np.ndarray, root_seed: int, index: int, tag: str) -> Condition:
    ss = np.random.SeedSequence(root_seed, spawn_key=(index,))
    rng = np.random.default_rng(ss)
    m = LOAD_MODEL
    g = rng.uniform(m["g_low"], m["g_high"])
    rf = 1.0 + _trunc_normal(rng, m["region_sigma"], m["n_regions"], m["trunc_sigmas"])
    eps = np.exp(_trunc_normal(rng, m["bus_sigma"], raw.n_bus, m["trunc_sigmas"]))
    factor = g * rf[region_of_bus] * eps
    return Condition(f"{raw.name}-{tag}-{index:04d}", root_seed, (index,), float(g), rf,
                     raw.bus[:, PD] * factor, raw.bus[:, QD] * factor)


def set_loads(net, raw: RawCase, cond: Condition):
    pos = np.array([raw.bus_index[int(b) + 1] for b in net.load.bus])  # pandapower bus = MATPOWER - 1
    net.load["p_mw"] = cond.p_mw[pos]
    net.load["q_mvar"] = cond.q_mvar[pos]


def reset_setpoints(net, raw: RawCase):
    """Restore file generator setpoints so each OPF starts from the same state (order independence)."""
    glk = net._from_ppc_lookups["gen"]
    for i, (et, el) in enumerate(zip(glk.element_type, glk.element.astype(int))):
        if et == "gen":
            net.gen.at[el, "p_mw"] = raw.gen[i, 1]
            net.gen.at[el, "vm_pu"] = raw.gen[i, 5]
        elif et == "ext_grid":
            net.ext_grid.at[el, "vm_pu"] = raw.gen[i, 5]
            net.ext_grid.at[el, "va_degree"] = 0.0


def prepare_for_opf(net):
    # MATPOWER/PGLib let the reference generator's voltage move within [Vmin, Vmax]; pandapower's
    # converter marks the ext_grid non-controllable, which pins it at the file Vg (1.0 p.u.).
    net.ext_grid["controllable"] = True


def run_opf(net) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pp.runopp(net, **OPF_KW)
    except (pp.OPFNotConverged, Exception):  # noqa: BLE001 - any solver failure is OPF_FAIL
        return False
    return bool(net.OPF_converged)


def audit_opf(net, raw: RawCase, canon) -> dict:
    """Independent check of the OPF solution against original PGLib limits (reference pi model)."""
    pp_bus = raw.bus[:, 0].astype(int) - 1
    v = net.res_bus.vm_pu.loc[pp_bus].to_numpy() * np.exp(1j * np.deg2rad(net.res_bus.va_degree.loc[pp_bus].to_numpy()))
    _, yf, yt = make_ybus(raw)
    sf, st = branch_flows_mva(raw, v, yf, yt)
    load = np.maximum(np.abs(sf), np.abs(st)) / canon.rate_a_mva.to_numpy()
    vm = np.abs(v)
    # PGLib branch angle-difference limits (ANGMIN/ANGMAX, cols 11-12); pandapower's OPF does not model them,
    # so they are audited here.
    f = np.array([raw.bus_index[int(b)] for b in raw.branch[:, 0]])
    t = np.array([raw.bus_index[int(b)] for b in raw.branch[:, 1]])
    dth = np.rad2deg(np.angle(v[f]) - np.angle(v[t]))
    ang_viol = float(max(0.0, np.max(dth - raw.branch[:, 12]), np.max(raw.branch[:, 11] - dth)))
    gen_p = net.res_gen.p_mw.to_numpy()
    gen_q = net.res_gen.q_mvar.to_numpy()
    eg = net.res_ext_grid
    return {
        "max_mva_loading_ref_pi": float(load.max()),
        "n_branches_above_1": int((load > 1 + 1e-6).sum()),
        "max_v_violation": float(max(0, np.max(net.bus.min_vm_pu.loc[pp_bus].to_numpy() - vm),
                                     np.max(vm - net.bus.max_vm_pu.loc[pp_bus].to_numpy()))),
        "max_gen_p_violation_mw": float(max(0, np.max(gen_p - net.gen.max_p_mw), np.max(net.gen.min_p_mw - gen_p))),
        "max_gen_q_violation_mvar": float(max(0, np.max(gen_q - net.gen.max_q_mvar), np.max(net.gen.min_q_mvar - gen_q))),
        "max_slack_violation": float(max(0, (eg.p_mw - net.ext_grid.max_p_mw).max(), (net.ext_grid.min_p_mw - eg.p_mw).max(),
                                         (eg.q_mvar - net.ext_grid.max_q_mvar).max(), (net.ext_grid.min_q_mvar - eg.q_mvar).max())),
        "max_angle_diff_violation_deg": ang_viol,
        "max_abs_angle_diff_deg": float(np.max(np.abs(dth))),
        "cost": float(net.res_cost),
    }


def audit_ok(a: dict) -> bool:
    """OPF proposal must respect original PGLib limits (MVA at both terminals, V, gen P/Q, slack, angle)."""
    return (a["max_mva_loading_ref_pi"] <= ACCEPT["max_loading"] and a["max_v_violation"] <= 1e-6
            and a["max_gen_p_violation_mw"] <= 1e-4 and a["max_gen_q_violation_mvar"] <= 1e-4
            and a["max_slack_violation"] <= 1e-4 and a["max_angle_diff_violation_deg"] <= 1e-6)


def apply_opf_setpoints(net):
    net.gen["p_mw"] = net.res_gen.p_mw.to_numpy()
    net.gen["vm_pu"] = net.res_gen.vm_pu.to_numpy()
    eg_bus = net.ext_grid.bus.to_numpy()
    net.ext_grid["vm_pu"] = net.res_bus.vm_pu.loc[eg_bus].to_numpy()
    net.ext_grid["va_degree"] = 0.0


def accept_base(net, canon) -> tuple[bool, str, dict]:
    """Solve the base AC PF at the OPF setpoints and apply protocol A8 (original MVA ratings)."""
    ok, attempt, its = solve(net, BASE_RETRIES, enforce_q_lims=True)
    if not ok:
        return False, "PF_FAIL", {}
    load = mva_loading(net, canon)
    viol = violations(net)
    info = {"attempt": attempt, "iterations": its, "max_loading": float(load.max()), **viol}
    vm = net.res_bus.vm_pu.to_numpy()
    if load.max() > ACCEPT["max_loading"]:
        return False, "PRE_OVERLOAD", info
    if np.any(vm < net.bus.min_vm_pu.to_numpy() - ACCEPT["v_margin"]) or np.any(vm > net.bus.max_vm_pu.to_numpy() + ACCEPT["v_margin"]):
        return False, "VOLTAGE", info
    eg = net.res_ext_grid.p_mw.to_numpy()
    if np.any(eg > net.ext_grid.max_p_mw.to_numpy() + ACCEPT["slack_p_margin_mw"]) or np.any(eg < net.ext_grid.min_p_mw.to_numpy() - ACCEPT["slack_p_margin_mw"]):
        return False, "SLACK_LIMIT", info
    return True, "ACCEPTED", info
