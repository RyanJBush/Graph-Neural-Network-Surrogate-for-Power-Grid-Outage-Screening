"""Main-dataset constants, base-state capture, condition-level split, artifact layout (protocol B8, B9, C1).

Written after freeze-1 and before any main data existed; pinned by freeze1a.json / tag freeze-1a.
Frozen parameters (N, split counts, salt, seeds, thresholds) are restated here from PROTOCOL v1.2 and
cross-checked against freeze1.json by tests/unit/test_dataset_split.py.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from .benchmark import RawCase
from .powerflow import BASE_RETRIES, solve, terminal_flows

N_ACCEPTED = 200
SPLIT_COUNTS = {"train": 120, "val": 40, "test": 40}
SPLIT_SALT = "gridscreen-freeze1-split-v1"
MAX_SAMPLED = 400  # stop-and-report cap (2x N); not a protocol knob: hitting it halts generation
DUPLICATE_TOL_MW = 1e-6  # A8

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "generated" / "main"
LOCKED_DIR = DATA_DIR / "test_locked"  # test labels only; read by evaluate --final (freeze 2)


def split_seed(salt: str = SPLIT_SALT) -> int:
    return int.from_bytes(hashlib.sha256(salt.encode()).digest()[:8], "little")


def assign_splits(condition_ids: list[str], salt: str = SPLIT_SALT) -> dict[str, list[str]]:
    """Seeded permutation of accepted condition IDs (sorted first, so input order is irrelevant)."""
    ids = sorted(condition_ids)
    assert len(ids) == sum(SPLIT_COUNTS.values()), "split needs exactly N accepted conditions"
    perm = np.random.default_rng(split_seed(salt)).permutation(len(ids))
    out, start = {}, 0
    for name, n in SPLIT_COUNTS.items():
        out[name] = sorted(ids[i] for i in perm[start:start + n])
        start += n
    return out


def capture_base_state(net, raw: RawCase, canon, p_load_mw: np.ndarray, q_load_mvar: np.ndarray) -> dict:
    """Re-solve the accepted base AC state (same deterministic BASE_RETRIES path as accept_base) and
    return canonical-order arrays. Everything here is pre-outage information."""
    ok, attempt, its = solve(net, BASE_RETRIES, enforce_q_lims=True)
    if not ok:
        raise RuntimeError("base re-solve failed for an accepted condition")
    pp_bus = raw.bus[:, 0].astype(int) - 1
    vm = net.res_bus.vm_pu.loc[pp_bus].to_numpy()
    va = net.res_bus.va_degree.loc[pp_bus].to_numpy()
    sf, st = terminal_flows(net, canon)
    glk = net._from_ppc_lookups["gen"]
    n_gen = raw.gen.shape[0]
    gp, gq, gv = np.zeros(n_gen), np.zeros(n_gen), np.zeros(n_gen)
    for i, (et, el) in enumerate(zip(glk.element_type, glk.element.astype(int))):
        if et == "gen":
            gp[i], gq[i] = net.res_gen.at[el, "p_mw"], net.res_gen.at[el, "q_mvar"]
            gv[i] = net.res_gen.at[el, "vm_pu"]
        else:
            gp[i], gq[i] = net.res_ext_grid.at[el, "p_mw"], net.res_ext_grid.at[el, "q_mvar"]
            gv[i] = net.res_bus.at[net.ext_grid.at[el, "bus"], "vm_pu"]
    gbus = np.array([raw.bus_index[int(b)] for b in raw.gen[:, 0]])
    p_gen_bus = np.bincount(gbus, weights=gp, minlength=raw.n_bus)
    q_gen_bus = np.bincount(gbus, weights=gq, minlength=raw.n_bus)
    rate = canon.rate_a_mva.to_numpy()
    return {"vm": vm, "va_deg": va, "p_load": p_load_mw, "q_load": q_load_mvar,
            "p_gen_bus": p_gen_bus, "q_gen_bus": q_gen_bus, "gen_p": gp, "gen_q": gq, "gen_vm": gv,
            "sf": sf, "st": st, "base_loading": np.maximum(np.abs(sf), np.abs(st)) / rate,
            "base_resolve_attempt": attempt}


BASE_KEYS = ("vm", "va_deg", "p_load", "q_load", "p_gen_bus", "q_gen_bus", "gen_p", "gen_q", "gen_vm",
             "sf", "st", "base_loading", "score_dc", "score_proxy")
LABEL_KEYS = ("loading_post", "converged", "attempts", "post_vm_min", "post_vm_max", "post_n_v_low",
              "post_n_v_high", "post_n_gen_q_viol", "post_slack_q_viol", "post_slack_p_viol")
