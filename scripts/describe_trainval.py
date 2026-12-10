"""Training and validation descriptive statistics (no test data, no method comparisons).

Writes results/main/trainval_descriptives.json.
"""
import json

import numpy as np
import pandas as pd

from gridscreen import dataset as ds
from gridscreen.benchmark import canonical_branches, load_raw
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD

OUT = ds.ROOT / "results" / "main" / "trainval_descriptives.json"


def q(a, qs=(0, 10, 50, 90, 100)):
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return {f"p{x}": round(float(np.percentile(a, x)), 6) for x in qs}


def describe(split: str, cond: pd.DataFrame, types: np.ndarray) -> dict:
    b = dict(np.load(ds.DATA_DIR / split / "base_state.npz"))
    l = dict(np.load(ds.DATA_DIR / split / "labels.npz"))
    L, conv = l["loading_post"], l["converged"]
    with np.errstate(all="ignore"):
        mx = np.where(conv, np.nanmax(np.where(np.isnan(L), -np.inf, L), axis=1), np.nan)
    c = cond.set_index("condition_id").loc[list(b["condition_ids"])]
    out = {"n_conditions": len(c), "g": q(c.g), "opf_cost": q(c.opf_cost),
           "base_max_loading": q(b["base_loading"].max(axis=1)),
           "binding_branches_per_condition(>=0.999)": q((b["base_loading"] >= 0.999).sum(axis=1)),
           "n_outages": int(conv.size), "n_nonconverged_outages": int((~conv).sum())}
    for name, thr in (("1.001", LABEL_THRESHOLD), ("1.05", SENSITIVITY_THRESHOLD)):
        pos = conv & (mx > thr)
        per = pos.sum(axis=1)
        out[f"label_{name}"] = {
            "positive_contingencies": int(pos.sum()), "prevalence": round(float(pos.sum() / conv.sum()), 4),
            "conditions_with_positive": int((per > 0).sum()),
            "positives_per_condition": {"min": int(per.min()), "median": float(np.median(per)), "max": int(per.max())},
            "positive_branch_pairs": int(np.nansum(L > thr)),
            "positives_by_outage_type": {t: int(pos[:, types == t].sum()) for t in np.unique(types)},
        }
    out["post_outage_max_loading_converged"] = q(mx[conv], (1, 10, 25, 50, 75, 90, 99))
    out["post_violations_outages"] = {
        "v_high": int((l["post_n_v_high"] > 0).sum()), "v_low": int((l["post_n_v_low"] > 0).sum()),
        "gen_q": int((l["post_n_gen_q_viol"] > 0).sum()), "slack_q": int((l["post_slack_q_viol"] > 0).sum()),
        "slack_p": int((l["post_slack_p_viol"] > 0).sum())}
    return out


if __name__ == "__main__":
    cond = pd.read_parquet(ds.DATA_DIR / "conditions.parquet")
    canon = canonical_branches(load_raw("case118"))
    rows = np.load(ds.DATA_DIR / "outage_rows.npy")
    types = canon.element_type.to_numpy()[rows]
    rep = {"note": "train and validation only; test labels not opened", **{s: describe(s, cond, types) for s in ("train", "val")}}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))
