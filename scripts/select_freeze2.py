"""Validation-only selection and freeze 2 manifest (protocol C, E5, E6, F1).

Decisions (all on validation, recorded in freeze2.json):
  * GBM-phys and GNN-phys config: highest validation recall@50% (ties: lower validation loss).
  * Comparator: better of DC/LODF and corrected proxy on validation recall@50% (tie: proxy).
  * Threshold mode: per method and label threshold, largest tau with validation recall >= 99%.
  * Load-level strata: training-set g tertiles.
Then freeze2.json hashes code, configs, models and these decisions.

  uv run python scripts/select_freeze2.py            # write freeze2.json
  uv run python scripts/select_freeze2.py --check    # verify hashes (used by evaluate.py --final)
"""
import hashlib
import json
import sys

import numpy as np

from gridscreen import evaluation as ev
from gridscreen import modeldata as md
from gridscreen.dataset import ROOT
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD

F2 = ROOT / "freeze2.json"
M3 = ROOT / "results" / "m3"
CODE = ["pyproject.toml", "uv.lock", "freeze1.json", "freeze1a.json",
        *[f"src/gridscreen/{p.name}" for p in sorted((ROOT / "src/gridscreen").glob("*.py"))],
        "scripts/train_gbm.py", "scripts/train_gnn.py", "scripts/select_freeze2.py", "scripts/evaluate.py",
        "scripts/timing.py", "scripts/make_freeze.py"]


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def pick(prefix, pos):
    """Validation recall@50% recomputed from each config's stored validation scores with the frozen ranking."""
    recs = [json.loads(p.read_text()) for p in sorted(M3.glob(f"{prefix}_cfg*.json"))]
    assert len(recs) == 4, f"expected 4 {prefix} configs, found {len(recs)}"
    for r in recs:
        r["val_recall@50_at_training"] = r["val_recall@50"]
        c, t = ev.per_condition_caught(np.array(r["val_scores"]), pos, ev.BUDGETS[ev.PRIMARY])
        r["val_recall@50"] = float(c.sum() / t.sum())
    best = sorted(recs, key=lambda r: (-r["val_recall@50"], r["val_loss"]))[0]
    return best, [{k: r[k] for k in ("config_id", "val_recall@50", "val_recall@50_at_training", "val_loss")} for r in recs]


def check() -> int:
    m = json.loads(F2.read_text())
    bad = sorted(f for f, h in m["sha256"].items() if not (ROOT / f).exists() or sha(f) != h)
    print("FREEZE2 OK" if not bad else f"FREEZE2 CHANGED: {bad}")
    return 0 if not bad else 1


def main():
    if F2.exists():
        sys.exit("freeze2.json exists; freeze 2 is never rewritten")
    val, train = md.load_split("val"), md.load_split("train")
    cmax = np.stack([md.contingency_max(val.loading[j], val.converged[j]) for j in range(len(val.ids))])
    pos = {str(t): val.converged & (cmax > t) for t in (LABEL_THRESHOLD, SENSITIVITY_THRESHOLD)}
    gbm, gbm_all = pick("gbm", pos["1.001"])
    gnn, gnn_all = pick("gnn", pos["1.001"])
    scores = {"dc": val.base["score_dc"], "proxy": val.base["score_proxy"],
              "gbm": np.array(gbm["val_scores"]), "gnn": np.array(gnn["val_scores"])}
    b = ev.BUDGETS[ev.PRIMARY]
    vrec = {m: {t: float(ev.per_condition_caught(s, p, b)[0].sum() / p.sum()) for t, p in pos.items()}
            for m, s in scores.items()}
    comp = "dc" if vrec["dc"]["1.001"] > vrec["proxy"]["1.001"] else "proxy"
    thr = {m: {t: ev.threshold_for_recall(s, p) for t, p in pos.items()} for m, s in scores.items()}
    tert = np.quantile(train.g, [1 / 3, 2 / 3]).tolist()
    files = [*CODE, gbm["model_file"], gnn["model_file"], "results/models/gnn_normalizer.json",
             "results/m3/alpha.json", *[f"results/m3/{p.name}" for p in sorted(M3.glob("g*_cfg*.json"))]]
    m = {"freeze": 2, "scope": "model/evaluation freeze before the locked test evaluation",
         "selected": {"gbm": {k: gbm[k] for k in ("config_id", "config", "n_iter", "val_recall@50", "val_loss",
                                                  "model_file", "model_sha256")},
                      "gnn": {k: gnn[k] for k in ("config_id", "config", "best_epoch", "epochs_run",
                                                  "val_recall@50", "val_loss", "model_file", "model_sha256")}},
         "grid_results": {"gbm": gbm_all, "gnn": gnn_all},
         "comparator": {"method": comp, "rule": "higher validation recall@50% at label 1.001; tie -> proxy",
                        "val_recall@50": {"dc": vrec["dc"]["1.001"], "proxy": vrec["proxy"]["1.001"]}},
         "val_recall@50_all_methods": vrec,
         "threshold_mode_tau": thr, "g_tertile_bounds_train": tert,
         "constants": {"budgets": ev.BUDGETS, "primary_budget": ev.PRIMARY, "label_threshold": LABEL_THRESHOLD,
                       "sensitivity_threshold": SENSITIVITY_THRESHOLD, "bootstrap_B": ev.BOOTSTRAP_B,
                       "bootstrap_seed": ev.BOOTSTRAP_SEED, "decision_margin_pp": 2.0,
                       "target_recall_threshold_mode": ev.TARGET_RECALL,
                       "b7_support": {"min_positive_contingencies": 50, "min_conditions": 15,
                                      "min_positive_pairs": 100}},
         "sha256": {f: sha(f) for f in files}}
    F2.write_text(json.dumps(m, indent=1) + "\n")
    print(json.dumps({k: m[k] for k in ("selected", "grid_results", "comparator", "val_recall@50_all_methods")},
                     indent=1))


if __name__ == "__main__":
    sys.exit(check() if "--check" in sys.argv else main())
