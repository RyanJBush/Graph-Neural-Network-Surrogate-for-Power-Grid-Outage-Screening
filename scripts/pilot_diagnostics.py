"""Pilot diagnostics (development data only): endpoint headroom, AC calls for full recall, proxy error.

Reads results/pilot/case118_pilot_arrays.npz; writes results/pilot/case118_diagnostics.json.
"""
import json
import math
from pathlib import Path

import numpy as np

from gridscreen.benchmark import canonical_branches, load_raw
from gridscreen.generate import ranked_recall

P = Path(__file__).resolve().parents[1] / "results" / "pilot"
a = np.load(P / "case118_pilot_arrays.npz")
L, conv, sdc, spx, base, rows = (a[k] for k in ("loading_post", "converged", "score_dc", "score_proxy",
                                                  "base_loading", "outage_rows"))
n_cond, n_br, n_out = L.shape
canon = canonical_branches(load_raw("case118"))
with np.errstate(all="ignore"):
    true_max = np.where(conv, np.nanmax(np.where(np.isnan(L), -np.inf, L), axis=1), np.nan)


def calls_for_full_recall(scores, pos):
    """Per condition: rank (1-based) of the last positive under the method's ordering; 0 if none."""
    out = []
    for s, p in zip(scores, pos):
        order = np.lexsort((np.arange(len(s)), -np.nan_to_num(s, nan=-np.inf)))
        rank = np.empty(len(s), int)
        rank[order] = np.arange(1, len(s) + 1)
        out.append(int(rank[p].max()) if p.any() else 0)
    return out


rep = {"n_conditions": n_cond, "n_outages": n_out, "note": "pilot seed; development only"}
for thr in (1.001, 1.05):
    pos = conv & (true_max > thr)
    blk = {}
    for b_pct in (10, 20, 30, 50):
        b = math.ceil(b_pct / 100 * n_out)
        r = {m: ranked_recall(list(s), list(pos), b) for m, s in
             (("oracle", true_max), ("dc_lodf", sdc), ("ac_proxy", spx))}
        blk[f"{b_pct}% (k={b})"] = {
            m: {"caught": c, "positives": t, "recall": round(c / t, 4)} for m, (c, t) in r.items()}
        o = r["oracle"][0]
        blk[f"{b_pct}% (k={b})"]["max_possible_gain_over_proxy_pp"] = round(100 * (o - r["ac_proxy"][0]) / r["oracle"][1], 3)
        blk[f"{b_pct}% (k={b})"]["oracle_normalized_proxy_recall"] = round(r["ac_proxy"][0] / o, 4)
    ac_calls = {m: calls_for_full_recall(s, pos) for m, s in
                (("oracle", true_max), ("dc_lodf", sdc), ("ac_proxy", spx))}
    blk["ac_calls_for_100pct_recall_total"] = {m: int(sum(v)) for m, v in ac_calls.items()}
    blk["ac_calls_for_100pct_recall_median_per_condition"] = {m: float(np.median(v)) for m, v in ac_calls.items()}
    rep[f"threshold_{thr}"] = blk

# Branch-pair level: how wrong is the proxy's loading magnitude? (recomputed from saved arrays is not
# possible for the proxy matrix, so use contingency-level max scores)
ok = conv & np.isfinite(true_max)
err = (spx - true_max)[ok]
rep["contingency_max_loading_error_proxy"] = {"mae": float(np.mean(np.abs(err))),
                                              "p95_abs": float(np.percentile(np.abs(err), 95)),
                                              "max_abs": float(np.max(np.abs(err)))}
err_dc = (sdc - true_max)[ok]
rep["contingency_max_loading_error_dc"] = {"mae": float(np.mean(np.abs(err_dc))),
                                           "p95_abs": float(np.percentile(np.abs(err_dc), 95))}
# Near-threshold label structure: positive pairs on branches already at their limit in the base case
pos_pairs = (L > 1.001)
at_limit = (base >= 0.999)[:, :, None]
rep["positive_pairs_total"] = int(pos_pairs.sum())
rep["positive_pairs_on_base_binding_branches"] = int((pos_pairs & at_limit).sum())
rep["binding_branches_per_condition"] = {"min": int((base >= 0.999).sum(1).min()),
                                         "median": float(np.median((base >= 0.999).sum(1))),
                                         "max": int((base >= 0.999).sum(1).max())}
rep["positive_contingency_max_loading_quantiles"] = {
    q: float(np.nanpercentile(true_max[conv & (true_max > 1.001)], q)) for q in (10, 25, 50, 75, 90)}
# Strata: which element types are outaged in positive contingencies
types = canon.element_type.to_numpy()[rows]
pos1 = conv & (true_max > 1.001)
rep["positive_contingencies_by_outage_type"] = {t: int(pos1[:, types == t].sum()) for t in np.unique(types)}
(P / "case118_diagnostics.json").write_text(json.dumps(rep, indent=1))
print(json.dumps(rep, indent=1))
