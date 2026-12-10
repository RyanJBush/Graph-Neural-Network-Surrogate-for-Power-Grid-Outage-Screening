"""pandapower AC power-flow wrapper: fixed settings, retry policy, MVA loading, contingency isolation.

Labels never use pandapower's `loading_percent` (current-based). Terminal P/Q are mapped to the
canonical MATPOWER branch order and orientation and divided by the original rateA.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import pandapower as pp
from pandapower.converter.matpower import from_mpc

from .benchmark import RawCase

# Protocol A7. tolerance_mva is pandapower's default; trafo_model "pi" matches MATPOWER.
PF_SETTINGS = dict(
    algorithm="nr",
    trafo_model="pi",
    calculate_voltage_angles=True,
    tolerance_mva=1e-8,
    check_connectivity=True,
    distributed_slack=False,
    voltage_depend_loads=False,
    numba=True,
)
# Retry policy (protocol A7, revised): Iwamoto removed (see PROTOCOL change log C3).
BASE_RETRIES = (("dc", 20), ("flat", 50))
OUTAGE_RETRIES = (("results", 20), ("dc", 20), ("flat", 50))

BRANCH_TABLES = ("line", "trafo", "impedance")


def build_net(raw: RawCase):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net = from_mpc(str(raw.path), f_hz=60)
    return net


def solve(net, retries, enforce_q_lims: bool) -> tuple[bool, int, int]:
    """Run NR with the retry list. Returns (converged, attempt_used (1-based, 0 = failed), iterations)."""
    for attempt, (init, max_it) in enumerate(retries, start=1):
        try:
            pp.runpp(net, init=init, max_iteration=max_it, enforce_q_lims=enforce_q_lims, **PF_SETTINGS)
        except pp.LoadflowNotConverged:
            continue
        if net.converged:
            its = int(net._ppc.get("iterations", -1)) if net._ppc is not None else -1
            return True, attempt, its
    return False, 0, -1


def terminal_flows(net, canon: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Complex terminal power (MVA) at MATPOWER from/to ends, canonical branch order."""
    n = len(canon)
    sf = np.full(n, np.nan + 1j * np.nan)
    st = np.full(n, np.nan + 1j * np.nan)
    et = canon.element_type.to_numpy()
    idx = canon.pp_index.to_numpy()
    for name, (pa, qa, pb, qb) in {
        "line": ("p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"),
        "trafo": ("p_hv_mw", "q_hv_mvar", "p_lv_mw", "q_lv_mvar"),
        "impedance": ("p_from_mw", "q_from_mvar", "p_to_mw", "q_to_mvar"),
    }.items():
        m = et == name
        if not m.any():
            continue
        res = net[f"res_{name}"].loc[idx[m]]
        a = res[pa].to_numpy() + 1j * res[qa].to_numpy()
        b = res[pb].to_numpy() + 1j * res[qb].to_numpy()
        straight = canon.pp_orientation_matches.to_numpy()[m]
        sf[m] = np.where(straight, a, b)
        st[m] = np.where(straight, b, a)
    return sf, st


def mva_loading(net, canon: pd.DataFrame) -> np.ndarray:
    sf, st = terminal_flows(net, canon)
    return np.maximum(np.abs(sf), np.abs(st)) / canon.rate_a_mva.to_numpy()


def violations(net) -> dict:
    """Converged-state voltage and generator-limit violations (recorded, not labels)."""
    vm = net.res_bus.vm_pu.to_numpy()
    vlo = net.bus.min_vm_pu.to_numpy()
    vhi = net.bus.max_vm_pu.to_numpy()
    gq = net.res_gen.q_mvar.to_numpy()
    eg = net.res_ext_grid
    return {
        "n_v_low": int(np.sum(vm < vlo - 1e-6)),
        "n_v_high": int(np.sum(vm > vhi + 1e-6)),
        "vm_min": float(np.nanmin(vm)),
        "vm_max": float(np.nanmax(vm)),
        "n_gen_q_viol": int(np.sum((gq > net.gen.max_q_mvar.to_numpy() + 1e-6) |
                                   (gq < net.gen.min_q_mvar.to_numpy() - 1e-6))),
        "slack_p_mw": float(eg.p_mw.sum()),
        "slack_q_mvar": float(eg.q_mvar.sum()),
        "slack_p_viol": bool(np.any((eg.p_mw.to_numpy() > net.ext_grid.max_p_mw.to_numpy() + 1e-6) |
                                    (eg.p_mw.to_numpy() < net.ext_grid.min_p_mw.to_numpy() - 1e-6))),
        "slack_q_viol": bool(np.any((eg.q_mvar.to_numpy() > net.ext_grid.max_q_mvar.to_numpy() + 1e-6) |
                                    (eg.q_mvar.to_numpy() < net.ext_grid.min_q_mvar.to_numpy() - 1e-6))),
    }


@dataclass
class OutageResult:
    row: int
    converged: bool
    attempt: int
    iterations: int
    loading: np.ndarray  # canonical order; NaN at the outaged branch or if not converged
    violations: dict | None


class ContingencyRunner:
    """Runs single-branch outages from one accepted, already-solved base state.

    Isolation guarantees (protocol correction C):
      * every outage starts from the same element statuses, setpoints and warm-start voltages
        (the base `res_bus` snapshot is restored before every run, success or failure);
      * the outaged element is restored in a `finally` block;
      * a state fingerprint is checked before every run, so contamination raises instead of
        silently changing reference labels.
    """

    def __init__(self, net, canon: pd.DataFrame, enforce_q_lims: bool = True):
        if not net.converged:
            raise ValueError("base case must be solved before creating a ContingencyRunner")
        self.net, self.canon, self.enforce_q_lims = net, canon, enforce_q_lims
        self._base_res_bus = net.res_bus.copy(deep=True)
        self._fingerprint = self._state_fingerprint()

    def _state_fingerprint(self) -> tuple:
        n = self.net
        parts = [tuple(n[t].in_service.to_numpy()) for t in BRANCH_TABLES]
        parts += [tuple(n.gen.p_mw.to_numpy()), tuple(n.gen.vm_pu.to_numpy()), tuple(n.gen.in_service.to_numpy()),
                  tuple(n.ext_grid.vm_pu.to_numpy()), tuple(n.load.p_mw.to_numpy()), tuple(n.load.q_mvar.to_numpy()),
                  tuple(n.shunt.q_mvar.to_numpy()), tuple(n.bus.in_service.to_numpy())]
        return tuple(parts)

    def run(self, row: int) -> OutageResult:
        if self._state_fingerprint() != self._fingerprint:
            raise RuntimeError("network state differs from the accepted base state")
        et = self.canon.element_type.iat[row]
        idx = int(self.canon.pp_index.iat[row])
        net = self.net
        net.res_bus = self._base_res_bus.copy(deep=True)  # identical warm start for every outage
        net[et].at[idx, "in_service"] = False
        try:
            ok, attempt, its = solve(net, OUTAGE_RETRIES, self.enforce_q_lims)
            if ok:
                if net.res_bus.vm_pu.isna().any():
                    raise RuntimeError(f"outage {row} de-energized buses; islanding check failed")
                loading = mva_loading(net, self.canon)
                loading[row] = np.nan
                viol = violations(net)
            else:
                loading = np.full(len(self.canon), np.nan)
                viol = None
        finally:
            net[et].at[idx, "in_service"] = True
            net.res_bus = self._base_res_bus.copy(deep=True)
        return OutageResult(row, ok, attempt, its, loading, viol)
