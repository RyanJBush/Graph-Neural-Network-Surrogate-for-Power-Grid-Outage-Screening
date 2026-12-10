"""Reproducibility check: regenerate selected conditions in a fresh process and compare bitwise.

Selection is fixed in advance and uses train/validation conditions only (test labels stay locked):
the lowest-index train condition, the lowest-index validation condition, the highest-index train
condition, plus the first rejected condition if any. Writes results/main/repro_check.json.
"""
import json
import sys

import numpy as np
import pandas as pd

from gridscreen import dataset as ds
from gridscreen import dispatch as d
from gridscreen.benchmark import canonical_branches, eligible_outages, load_raw
from gridscreen.generate import run_condition
from gridscreen.lodf import lodf
from gridscreen.powerflow import build_net

OUT = ds.ROOT / "results" / "main" / "repro_check.json"


def main():
    cond = pd.read_parquet(ds.DATA_DIR / "conditions.parquet")
    tr = cond[cond.split == "train"].sort_values("index")
    va = cond[cond.split == "val"].sort_values("index")
    picks = [tr.iloc[0], va.iloc[0], tr.iloc[-1]]
    rej = cond[(cond.status != "ACCEPTED") & (cond.reason != "DUPLICATE")]
    if len(rej):
        picks.append(rej.iloc[0])
    raw = load_raw("case118")
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    d.prepare_for_opf(net)
    rows = eligible_outages(canon)
    lodf_m, _ = lodf(raw)
    region = d.regions(raw, 3)
    stored = {s: (dict(np.load(ds.DATA_DIR / s / "base_state.npz")), dict(np.load(ds.DATA_DIR / s / "labels.npz")))
              for s in ("train", "val")}
    results = []
    # run in reverse index order to also exercise order independence
    for p in sorted(picks, key=lambda r: -int(r["index"])):
        rec = run_condition(raw, net, canon, region, rows, lodf_m, d.MAIN_ROOT_SEED, int(p["index"]), "main")
        r = {"condition_id": rec.condition_id, "split": p["split"], "status_match": rec.status == p["status"]
             and rec.reason == p["reason"]}
        if rec.status == "ACCEPTED":
            b, l = stored[p["split"]]
            j = list(b["condition_ids"]).index(rec.condition_id)
            base = ds.capture_base_state(net, raw, canon, d.sample_condition(raw, region, d.MAIN_ROOT_SEED,
                                         int(p["index"]), "main").p_mw,
                                         d.sample_condition(raw, region, d.MAIN_ROOT_SEED, int(p["index"]), "main").q_mvar)
            r["loading_post_bitwise"] = bool(np.array_equal(rec.loading_post, l["loading_post"][j], equal_nan=True))
            r["converged_equal"] = bool(np.array_equal(rec.converged, l["converged"][j]))
            r["scores_bitwise"] = bool(np.array_equal(rec.score_dc, b["score_dc"][j])
                                       and np.array_equal(rec.score_proxy, b["score_proxy"][j]))
            r["base_state_bitwise"] = all(np.array_equal(base[k], b[k][j]) for k in ds.BASE_KEYS
                                          if k not in ("score_dc", "score_proxy"))
            r["opf_cost_equal"] = bool(rec.opf_cost == p["opf_cost"])
        results.append(r)
        print(r, flush=True)
    ok = all(all(v for k, v in r.items() if isinstance(v, bool)) for r in results)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"REPRO_PASS": ok, "conditions": results,
                               "note": "fresh process, reverse index order, same machine"}, indent=1))
    print("REPRO", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
