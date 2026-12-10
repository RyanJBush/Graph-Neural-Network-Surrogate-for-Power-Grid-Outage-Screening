"""G1 simulator-fidelity checks: pandapower conversion versus the independent MATPOWER reference.

Tolerances (justified in docs/PROTOCOL.md, section A6):
  * admittances: 1e-9 p.u. absolute (pure floating-point round trip through ohm/kV/percent units;
    a modeling error such as a wrong tap side or charging split is >= 1e-3 p.u.)
  * bus mismatch: 1e-6 MVA. pandapower stops NR when ||F||_inf < tolerance_mva with F in p.u.
    (pypower/newtonpf.py `_check_for_convergence`), so tolerance_mva=1e-8 means 1e-8 p.u. =
    1e-6 MVA on the 100 MVA base. The check therefore equals the solver's own criterion.
  * branch flows and shunt consumption: 1e-6 MVA (same V, so only round-off remains)
  * system balance: n_bus * 1e-6 MVA (sum of n_bus per-bus residuals, each < 1e-6 MVA)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from matpowercaseframes import CaseFrames

from .benchmark import (BASE_KV, BS, GEN_BUS, GS, PMAX, PMIN, QMAX, QMIN, RATE_A, RawCase,
                        canonical_branches, load_raw)
from .powerflow import BASE_RETRIES, build_net, solve, terminal_flows
from .reference import branch_flows_mva, bus_injections_mva, make_ybus

TOL_Y = 1e-9
TOL_MVA = 1e-6


def solved_voltage(net, raw: RawCase) -> np.ndarray:
    pp_bus = raw.bus[:, 0].astype(int) - 1  # from_mpc: pandapower index = MATPOWER number - 1
    vm = net.res_bus.vm_pu.loc[pp_bus].to_numpy()
    va = np.deg2rad(net.res_bus.va_degree.loc[pp_bus].to_numpy())
    return vm * np.exp(1j * va)


def specified_injection(net, raw: RawCase) -> np.ndarray:
    """Generation minus load per bus from pandapower element results (MVA), MATPOWER bus order."""
    s = pd.Series(0j, index=net.bus.index)
    for table, sign in (("gen", 1), ("ext_grid", 1), ("sgen", 1), ("load", -1)):
        if len(net[table]):
            r = net[f"res_{table}"]
            val = sign * (r.p_mw + 1j * r.q_mvar)
            s = s.add(val.groupby(net[table].bus).sum(), fill_value=0)
    return s.loc[raw.bus[:, 0].astype(int) - 1].to_numpy()


def internal_branch_rows(net, canon: pd.DataFrame) -> np.ndarray:
    rng = net._pd2ppc_lookups["branch"]
    rows = np.empty(len(canon), dtype=int)
    for et in ("line", "trafo", "impedance"):
        m = canon.element_type.to_numpy() == et
        if m.any():
            pos = net[et].index.get_indexer(canon.pp_index[m])
            rows[m] = rng[et][0] + pos
    return rows


def run_checks(name: str, enforce_q_lims: bool = False) -> dict:
    raw = load_raw(name)
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    out: dict = {"case": name, "tolerances": {"admittance_pu": TOL_Y, "power_mva": TOL_MVA,
                                              "balance_mva": raw.n_bus * TOL_MVA}}

    # 1. Parsing: independent parser vs matpowercaseframes (the parser used by from_mpc).
    cf = CaseFrames(str(raw.path))
    out["parse_max_abs_diff"] = float(max(
        np.max(np.abs(cf.bus.values[:, :13].astype(float) - raw.bus)),
        np.max(np.abs(cf.gen.values[:, :raw.gen.shape[1]].astype(float) - raw.gen)),
        np.max(np.abs(cf.branch.values[:, :raw.branch.shape[1]].astype(float) - raw.branch)),
    ))

    # 2. Element counts and units.
    out["counts"] = {"bus": len(net.bus), "line": len(net.line), "trafo": len(net.trafo),
                     "impedance": len(net.impedance), "gen": len(net.gen), "ext_grid": len(net.ext_grid),
                     "sgen": len(net.sgen), "load": len(net.load), "shunt": len(net.shunt),
                     "eligible_outages": int((~canon.is_bridge).sum()), "bridges": int(canon.is_bridge.sum()),
                     "parallel_branches": int((canon.parallel_count > 1).sum())}
    out["units"] = {"sn_mva": float(net.sn_mva), "base_mva": raw.base_mva, "f_hz": float(net.f_hz),
                    "vn_kv_matches_base_kv": bool(np.allclose(
                        net.bus.vn_kv.loc[raw.bus[:, 0].astype(int) - 1].to_numpy(), raw.bus[:, BASE_KV]))}
    out["orientation"] = {"all_pp_endpoints_match": bool(canon.pp_orientation_matches.all()),
                          "trafo_from_is_hv": bool(canon.loc[canon.element_type == "trafo", "pp_from_is_hv"].all())}

    # 3. Base power flow at the file setpoints (model check only; file Pg/Vg are OPF placeholders).
    ok, attempt, its = solve(net, BASE_RETRIES, enforce_q_lims)
    out["base_pf"] = {"converged": ok, "attempt": attempt, "iterations": its, "enforce_q_lims": enforce_q_lims}
    if not ok:
        return out
    v = solved_voltage(net, raw)

    # 4. Admittance matrices against pandapower's internal matrices.
    ybus_ref, yf_ref, yt_ref = make_ybus(raw)
    internal = net._ppc["internal"]
    bus_lk = net._pd2ppc_lookups["bus"][raw.bus[:, 0].astype(int) - 1]
    yb_int = internal["Ybus"].toarray()[np.ix_(bus_lk, bus_lk)]
    rows = internal_branch_rows(net, canon)
    yf_int = internal["Yf"].toarray()[rows][:, bus_lk]
    yt_int = internal["Yt"].toarray()[rows][:, bus_lk]
    straight = canon.pp_orientation_matches.to_numpy()[:, None]
    yf_int, yt_int = np.where(straight, yf_int, yt_int), np.where(straight, yt_int, yf_int)
    dy = {"Ybus": np.abs(yb_int - ybus_ref.toarray()),
          "Yf": np.abs(yf_int - yf_ref.toarray()),
          "Yt": np.abs(yt_int - yt_ref.toarray())}
    out["admittance_max_abs_err_pu"] = {k: float(d.max()) for k, d in dy.items()}
    out["admittance_scale_pu"] = float(np.abs(ybus_ref.toarray()).max())
    worst = int(np.argmax(dy["Yf"].max(axis=1)))
    out["admittance_worst_branch"] = {"row": worst, "type": canon.element_type.iat[worst],
                                      "err": float(dy["Yf"][worst].max())}

    # 5. Bus power mismatch of pandapower's solution under the reference Ybus.
    s_ref = bus_injections_mva(raw, v, ybus_ref)
    s_spec = specified_injection(net, raw)
    out["bus_mismatch_max_mva"] = float(np.max(np.abs(s_ref - s_spec)))

    # 6. Branch terminal flows: reference (V and Yf/Yt) vs pandapower result tables.
    sf_ref, st_ref = branch_flows_mva(raw, v, yf_ref, yt_ref)
    sf_pp, st_pp = terminal_flows(net, canon)
    df = np.abs(np.r_[sf_ref - sf_pp, st_ref - st_pp])
    out["branch_flow_max_abs_err_mva"] = float(df.max())
    out["branch_flow_scale_mva"] = float(np.abs(np.r_[sf_ref, st_ref]).max())

    # 7. System power balance including shunts.
    vm2 = np.abs(v) ** 2
    s_shunt_ref = (raw.bus[:, GS] - 1j * raw.bus[:, BS]) * vm2  # consumption, MVA
    s_shunt_pp = (net.res_shunt.p_mw + 1j * net.res_shunt.q_mvar).groupby(net.shunt.bus).sum()
    s_shunt_pp = s_shunt_pp.reindex(net.bus.index, fill_value=0).loc[raw.bus[:, 0].astype(int) - 1].to_numpy()
    losses = np.sum(sf_pp + st_pp)
    balance = np.sum(s_spec) - np.sum(s_shunt_pp) - losses
    out["shunt_max_abs_err_mva"] = float(np.max(np.abs(s_shunt_ref - s_shunt_pp)))
    out["power_balance_residual_mva"] = {"p": float(balance.real), "q": float(balance.imag)}
    out["losses_mw"] = float(losses.real)

    # 8. Ratings: canonical rateA is taken from the file; internal ppc RATE_A reported for OPF use.
    out["internal_rate_a_max_abs_diff_mva"] = float(np.max(np.abs(
        net._ppc["branch"][rows, RATE_A].real - raw.branch[:, RATE_A])))

    # 9. Generator limits, slack and controllability.
    glk = net._from_ppc_lookups["gen"]
    lim_err = 0.0
    for i, (et, el) in enumerate(zip(glk.element_type, glk.element.astype(int))):
        tab = net[et]
        lim_err = max(lim_err, abs(tab.at[el, "max_p_mw"] - raw.gen[i, PMAX]), abs(tab.at[el, "min_p_mw"] - raw.gen[i, PMIN]),
                      abs(tab.at[el, "max_q_mvar"] - raw.gen[i, QMAX]), abs(tab.at[el, "min_q_mvar"] - raw.gen[i, QMIN]),
                      abs(tab.at[el, "bus"] - (raw.gen[i, GEN_BUS] - 1)))
    out["gen_limits_max_abs_diff"] = float(lim_err)
    out["gen_mapping"] = glk.element_type.value_counts().to_dict()
    out["controllable"] = {"gen": sorted(set(map(bool, net.gen.controllable))),
                           "ext_grid": sorted(set(map(bool, net.ext_grid.controllable)))}
    out["slack_bus_matpower"] = int(net.ext_grid.bus.iat[0] + 1)

    # 10. Current-based vs MVA loading discrepancy (why labels use MVA).
    mva = np.maximum(np.abs(sf_pp), np.abs(st_pp)) / canon.rate_a_mva.to_numpy()
    cur = np.full(len(canon), np.nan)
    m = canon.element_type.to_numpy() == "line"
    cur[m] = net.res_line.loading_percent.loc[canon.pp_index[m]].to_numpy() / 100
    out["line_current_vs_mva_loading_max_rel_diff"] = float(np.nanmax(np.abs(cur[m] - mva[m]) / mva[m]))

    out["PASS"] = bool(
        out["parse_max_abs_diff"] == 0.0
        and out["units"]["vn_kv_matches_base_kv"] and out["units"]["sn_mva"] == raw.base_mva
        and max(out["admittance_max_abs_err_pu"].values()) <= TOL_Y
        and out["bus_mismatch_max_mva"] <= TOL_MVA
        and out["branch_flow_max_abs_err_mva"] <= TOL_MVA
        and abs(out["power_balance_residual_mva"]["p"]) <= raw.n_bus * TOL_MVA
        and abs(out["power_balance_residual_mva"]["q"]) <= raw.n_bus * TOL_MVA
        and out["shunt_max_abs_err_mva"] <= TOL_MVA
        and out["gen_limits_max_abs_diff"] == 0.0
    )
    return out
