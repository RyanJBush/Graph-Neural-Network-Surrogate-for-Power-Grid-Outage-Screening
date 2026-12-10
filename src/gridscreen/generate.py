"""Per-condition pipeline: sample -> OPF proposal -> audit -> AC base acceptance -> all N-1 outages.

Also computes the two physics screening scores (DC/LODF, corrected AC-informed LODF) so the pilot can
report oracle ceilings and sanity recall. Pilot data is never used for training, validation or test.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import dispatch as d
from .benchmark import RawCase
from .lodf import ac_proxy_loading, dc_injections, dc_loading, dc_power_flow
from .powerflow import ContingencyRunner, terminal_flows

LABEL_THRESHOLD = 1.001
SENSITIVITY_THRESHOLD = 1.05


@dataclass
class ConditionRecord:
    condition_id: str
    index: int
    g: float
    status: str
    reason: str
    opf_cost: float = math.nan
    audit: dict = field(default_factory=dict)
    base: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)
    # filled only when accepted
    loading_post: np.ndarray | None = None  # (n_branch, n_outage) float32
    converged: np.ndarray | None = None
    attempts: np.ndarray | None = None
    post_violations: list | None = None
    score_dc: np.ndarray | None = None  # (n_outage,) max post-outage loading, DC
    score_proxy: np.ndarray | None = None  # (n_outage,) max post-outage loading, AC-informed proxy
    base_loading: np.ndarray | None = None


def gen_p_by_bus(net, raw: RawCase) -> np.ndarray:
    pg = np.zeros(raw.n_bus)
    for bus, p in zip(net.gen.bus.to_numpy(), net.res_gen.p_mw.to_numpy()):
        pg[raw.bus_index[int(bus) + 1]] += p
    for bus, p in zip(net.ext_grid.bus.to_numpy(), net.res_ext_grid.p_mw.to_numpy()):
        pg[raw.bus_index[int(bus) + 1]] += p
    return pg


def max_excluding_self(load_matrix: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """load_matrix (n_branch, n_branch) columns = outage k; return max over monitored l != k for k in rows."""
    m = load_matrix[:, rows].copy()
    m[rows, np.arange(len(rows))] = -np.inf
    return np.nanmax(m, axis=0)


def run_condition(raw, net, canon, region_of_bus, rows, lodf_m, root_seed, index, tag) -> ConditionRecord:
    sec = {}
    cond = d.sample_condition(raw, region_of_bus, root_seed, index, tag)
    rec = ConditionRecord(cond.condition_id, index, cond.g, "REJECTED", "")
    d.reset_setpoints(net, raw)
    d.set_loads(net, raw, cond)
    t = time.perf_counter()
    ok = d.run_opf(net)
    sec["opf"] = time.perf_counter() - t
    rec.seconds = sec
    if not ok:
        rec.reason = "OPF_FAIL"
        return rec
    rec.audit = d.audit_opf(net, raw, canon)
    rec.opf_cost = rec.audit["cost"]
    if not d.audit_ok(rec.audit):
        rec.reason = "OPF_AUDIT_FAIL"
        return rec
    d.apply_opf_setpoints(net)
    t = time.perf_counter()
    accepted, reason, info = d.accept_base(net, canon)
    sec["base_pf"] = time.perf_counter() - t
    rec.base = info
    rec.reason = reason
    if not accepted:
        return rec
    rec.status = "ACCEPTED"
    rate = canon.rate_a_mva.to_numpy()
    sf, st = terminal_flows(net, canon)
    rec.base_loading = (np.maximum(np.abs(sf), np.abs(st)) / rate).astype(np.float32)

    # Physics screening (timed separately from the exhaustive AC reference).
    t = time.perf_counter()
    p = dc_injections(raw, gen_p_by_bus(net, raw), cond.p_mw)
    f_dc_mw = dc_power_flow(raw, p) * raw.base_mva
    rec.score_dc = max_excluding_self(dc_loading(f_dc_mw, lodf_m, rate), rows)
    sec["screen_dc"] = time.perf_counter() - t
    t = time.perf_counter()
    rec.score_proxy = max_excluding_self(ac_proxy_loading(sf, st, lodf_m, rate), rows)
    sec["screen_proxy"] = time.perf_counter() - t

    # Exhaustive AC N-1 (reference labels).
    runner = ContingencyRunner(net, canon, enforce_q_lims=True)
    t = time.perf_counter()
    res = [runner.run(int(k)) for k in rows]
    sec["ac_all_outages"] = time.perf_counter() - t
    rec.loading_post = np.stack([r.loading for r in res], axis=1).astype(np.float32)
    rec.converged = np.array([r.converged for r in res])
    rec.attempts = np.array([r.attempt for r in res], dtype=np.int8)
    rec.post_violations = [r.violations for r in res]
    return rec


def ranked_recall(scores: list[np.ndarray], positives: list[np.ndarray], budget: int) -> tuple[int, int]:
    """Micro recall: top-`budget` per condition by score desc, ties broken by lower outage position."""
    caught = total = 0
    for s, pos in zip(scores, positives):
        order = np.lexsort((np.arange(len(s)), -np.nan_to_num(s, nan=-np.inf)))
        top = np.zeros(len(s), dtype=bool)
        top[order[:budget]] = True
        caught += int((top & pos).sum())
        total += int(pos.sum())
    return caught, total
