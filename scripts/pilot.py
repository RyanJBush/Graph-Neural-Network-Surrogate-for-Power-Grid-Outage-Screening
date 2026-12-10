"""Pilot (protocol B6): case30 functional run + case118 pilot from the PILOT seed. Single worker.

Outputs results/pilot/{case}_conditions.json, {case}_summary.json, case118 arrays (.npz).
Pilot data is development-only: never used for training, validation or testing.
"""
import argparse
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import psutil

from gridscreen import dispatch as d
from gridscreen.benchmark import canonical_branches, eligible_outages, load_raw
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD, ranked_recall, run_condition
from gridscreen.lodf import lodf
from gridscreen.powerflow import build_net

OUT = Path(__file__).resolve().parents[1] / "results" / "pilot"


def peak_rss_mb() -> float:
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20


def run(case: str, n: int):
    OUT.mkdir(parents=True, exist_ok=True)
    t_wall = time.perf_counter()
    raw = load_raw(case)
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    d.prepare_for_opf(net)
    rows = eligible_outages(canon)
    t = time.perf_counter()
    lodf_m, _ = lodf(raw)
    t_lodf = time.perf_counter() - t
    region = d.regions(raw, d.LOAD_MODEL["n_regions"])
    recs = []
    for i in range(n):
        r = run_condition(raw, net, canon, region, rows, lodf_m, d.PILOT_ROOT_SEED, i, "pilot")
        recs.append(r)
        print(f"{r.condition_id} g={r.g:.3f} {r.status} {r.reason} "
              f"t={sum(r.seconds.values()):.1f}s rss_peak={peak_rss_mb():.0f}MB", flush=True)
    wall = time.perf_counter() - t_wall
    acc = [r for r in recs if r.status == "ACCEPTED"]
    n_out = len(rows)
    budgets = {f"{p}%": math.ceil(p / 100 * n_out) for p in (10, 20, 50)}

    summary = {"case": case, "root_seed": d.PILOT_ROOT_SEED, "n_sampled": n, "n_accepted": len(acc),
               "acceptance_rate": len(acc) / n,
               "reason_counts": {k: sum(r.reason == k for r in recs) for k in sorted({r.reason for r in recs})},
               "n_eligible_outages": n_out, "budgets": budgets,
               "dispatch_policy": "A: AC-OPF proposal (PIPS, OPF_FLOW_LIM=0 |S|<=rateA both terminals) + audit + AC PF acceptance",
               "load_model": d.LOAD_MODEL, "accept": d.ACCEPT, "label_threshold": LABEL_THRESHOLD,
               "lodf_build_seconds": t_lodf, "wall_seconds": wall, "peak_rss_mb": peak_rss_mb(),
               "workers": 1, "platform": platform.platform(), "cpu_logical": os.cpu_count()}
    sec_keys = sorted({k for r in recs for k in r.seconds})
    summary["seconds_mean"] = {k: float(np.mean([r.seconds[k] for r in recs if k in r.seconds])) for k in sec_keys}
    summary["seconds_per_accepted_condition"] = float(np.mean([sum(r.seconds.values()) for r in acc])) if acc else None

    if acc:
        conv = np.stack([r.converged for r in acc])
        att = np.concatenate([r.attempts for r in acc])
        summary["outage_nonconvergence_rate"] = float(1 - conv.mean())
        summary["outage_attempt_histogram"] = {int(a): int((att == a).sum()) for a in np.unique(att)}
        per = {}
        for thr_name, thr in (("1.001", LABEL_THRESHOLD), ("1.05", SENSITIVITY_THRESHOLD)):
            pos_c, pos_pairs, scores_true = [], 0, []
            for r in acc:
                with np.errstate(all="ignore"):
                    mx = np.where(r.converged, np.nanmax(np.where(np.isnan(r.loading_post), -np.inf, r.loading_post), axis=0), np.nan)
                pos_c.append(r.converged & (mx > thr))
                pos_pairs += int(np.nansum(r.loading_post > thr))
                scores_true.append(mx)
            pcount = np.array([p.sum() for p in pos_c])
            block = {"positive_contingencies": int(pcount.sum()),
                     "contingency_prevalence": float(pcount.sum() / conv.sum()),
                     "positive_branch_pairs": pos_pairs,
                     "branch_pair_prevalence": float(pos_pairs / (conv.sum() * (raw.n_branch - 1))),
                     "conditions_with_positive": int((pcount > 0).sum()),
                     "positives_per_condition": {"min": int(pcount.min()), "median": float(np.median(pcount)),
                                                 "max": int(pcount.max())},
                     "recall": {}}
            for bname, b in budgets.items():
                rr = {}
                for mname, sc in (("oracle", scores_true), ("dc_lodf", [r.score_dc for r in acc]),
                                  ("ac_proxy", [r.score_proxy for r in acc])):
                    c, tot = ranked_recall(sc, pos_c, b)
                    rr[mname] = {"caught": c, "positives": tot, "recall": c / tot if tot else None}
                block["recall"][bname] = rr
            per[thr_name] = block
        summary["labels"] = per
        viol = [v for r in acc for v in r.post_violations if v]
        summary["post_contingency_violations"] = {
            "outages_with_v_low": sum(v["n_v_low"] > 0 for v in viol),
            "outages_with_v_high": sum(v["n_v_high"] > 0 for v in viol),
            "outages_with_gen_q_viol": sum(v["n_gen_q_viol"] > 0 for v in viol),
            "outages_with_slack_p_viol": sum(bool(v["slack_p_viol"]) for v in viol),
            "outages_with_slack_q_viol": sum(bool(v["slack_q_viol"]) for v in viol),
            "n_converged_outages": len(viol)}
        summary["base_max_loading"] = {"min": float(min(r.base["max_loading"] for r in acc)),
                                       "max": float(max(r.base["max_loading"] for r in acc))}
        summary["opf_audit_worst"] = {k: float(max(r.audit[k] for r in acc)) for k in acc[0].audit if k != "cost"}
        np.savez_compressed(OUT / f"{case}_pilot_arrays.npz",
                            loading_post=np.stack([r.loading_post for r in acc]),
                            converged=conv, attempts=np.stack([r.attempts for r in acc]),
                            score_dc=np.stack([r.score_dc for r in acc]),
                            score_proxy=np.stack([r.score_proxy for r in acc]),
                            base_loading=np.stack([r.base_loading for r in acc]), outage_rows=rows)
    (OUT / f"{case}_conditions.json").write_text(json.dumps(
        [{"condition_id": r.condition_id, "g": r.g, "status": r.status, "reason": r.reason, "opf_cost": r.opf_cost,
          "audit": r.audit, "base": r.base, "seconds": r.seconds} for r in recs], indent=1, default=str))
    (OUT / f"{case}_summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["case30", "case118"])
    ap.add_argument("-n", type=int, required=True)
    a = ap.parse_args()
    s = run(a.case, a.n)
    print(json.dumps({k: s[k] for k in s if k not in ("load_model", "accept")}, indent=1, default=str))
    sys.exit(0)
