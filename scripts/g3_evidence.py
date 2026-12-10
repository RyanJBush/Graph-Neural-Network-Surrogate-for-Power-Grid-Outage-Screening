"""Produce results/g3_lodf.json: LODF validation on case30/case118 + pandapower cross-check + proxy checks."""
import json
import sys
import time
from pathlib import Path

import numpy as np
from pandapower.pypower.makeLODF import makeLODF
from pandapower.pypower.makePTDF import makePTDF

from gridscreen.benchmark import bridges, canonical_branches, load_raw
from gridscreen.lodf import (ac_proxy_loading, dc_injections, dc_post_outage_flows, dc_power_flow, lodf,
                             slack_index)
from gridscreen.powerflow import BASE_RETRIES, build_net, solve, terminal_flows

OUT = Path(__file__).resolve().parents[1] / "results" / "g3_lodf.json"
TOL = 1e-9


def file_injections(raw):
    pg = np.zeros(raw.n_bus)
    for g in raw.gen:
        pg[raw.bus_index[int(g[0])]] += g[1]
    return dc_injections(raw, pg)


def validate(name):
    raw = load_raw(name)
    t0 = time.perf_counter()
    m, isl = lodf(raw)
    t_lodf = time.perf_counter() - t0
    p = file_injections(raw)
    base = dc_power_flow(raw, p)
    t0 = time.perf_counter()
    post = dc_post_outage_flows(m, base)
    t_screen = time.perf_counter() - t0
    errs = []
    for k in np.flatnonzero(~isl):
        ex = dc_power_flow(raw, p, out_of_service=(k,))
        pred = post[:, k].copy()
        pred[k] = ex[k] = 0.0
        errs.append(float(np.max(np.abs(pred - ex))))
    # Cross-check against pandapower's PYPOWER-derived makePTDF/makeLODF on a 0-indexed copy.
    bus = raw.bus.copy()
    br = raw.branch.copy()
    order = {int(b): i for i, b in enumerate(bus[:, 0])}
    bus[:, 0] = np.arange(raw.n_bus)
    br[:, 0] = [order[int(b)] for b in raw.branch[:, 0]]
    br[:, 1] = [order[int(b)] for b in raw.branch[:, 1]]
    br[br[:, 8] == 0, 8] = 1.0
    h_pp = makePTDF(raw.base_mva, bus, br, slack=slack_index(raw))
    l_pp = np.asarray(makeLODF(br, h_pp), dtype=float)
    ok = ~isl
    pp_diff = float(np.nanmax(np.abs(l_pp[:, ok] - m[:, ok])))
    return {"case": name, "n_branch": raw.n_branch, "eligible": int(ok.sum()),
            "max_abs_err_vs_explicit_dc_pu": max(errs), "tolerance_pu": TOL,
            "n_outages_checked": len(errs),
            "islanding_detected_rows": sorted(int(i) for i in np.flatnonzero(isl)),
            "graph_bridge_rows": sorted(bridges(raw)),
            "islanding_matches_bridges": set(np.flatnonzero(isl).tolist()) == bridges(raw),
            "max_abs_diff_vs_pandapower_makeLODF": pp_diff,
            "nan_inf_in_eligible_columns": bool(~np.isfinite(m[:, ok]).all()),
            "seconds_build_lodf": t_lodf, "seconds_screen_all_outages": t_screen,
            "PASS": max(errs) < TOL and set(np.flatnonzero(isl).tolist()) == bridges(raw) and pp_diff < 1e-8}


def proxy_orientation_sensitivity():
    """Quantify how much the specified proxy depends on the outaged branch's orientation.

    Spec (correction A): delta_P = LODF[l,k] * P_k,from. Reversing branch k's description uses
    P_k,to (= -P_k,from - losses_k) instead, so the proxy changes by LODF * losses_k.
    """
    raw = load_raw("case118")
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    assert solve(net, BASE_RETRIES, True)[0]
    sf, st = terminal_flows(net, canon)
    m, isl = lodf(raw)
    rate = canon.rate_a_mva.to_numpy()
    spec = ac_proxy_loading(sf, st, m, rate)
    alt_sf = -st  # use the to-terminal as the injection reference for the outaged branch
    dp_alt = m * (-st.real)[None, :]
    s_from = (sf.real[:, None] + dp_alt) + 1j * sf.imag[:, None]
    s_to = (st.real[:, None] - dp_alt) + 1j * st.imag[:, None]
    alt = np.maximum(np.abs(s_from), np.abs(s_to)) / rate[:, None]
    mask = ~isl[None, :] & ~np.eye(len(rate), dtype=bool)
    d = np.abs(spec - alt)[mask]
    return {"max_abs_loading_diff": float(np.nanmax(d)), "p99_abs_loading_diff": float(np.nanpercentile(d, 99)),
            "operating_point": "PGLib file placeholders", "note": "difference caused by branch-k losses only"}


if __name__ == "__main__":
    rep = {"validation": [validate("case30"), validate("case118")],
           "proxy_outaged_orientation_sensitivity": proxy_orientation_sensitivity()}
    rep["G3_PASS"] = all(v["PASS"] for v in rep["validation"])
    OUT.write_text(json.dumps(rep, indent=1, default=str))
    print(json.dumps(rep, indent=1, default=str))
    sys.exit(0 if rep["G3_PASS"] else 1)
