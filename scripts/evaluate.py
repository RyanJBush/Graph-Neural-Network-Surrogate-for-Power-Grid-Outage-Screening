"""Locked final evaluation on the test split (protocol C, F1-F6, F10). Runs once.

Opens test labels only with --final, only when freeze2.json hashes match, the tree is clean, and HEAD is
tagged freeze-2. Order: B7 support gate -> primary endpoint -> secondaries -> bootstrap -> F6 decision.
Writes results/final/final_evaluation.json, per-contingency scores (JSON) and per-branch predictions
(npz, SHA-256 recorded).
"""
import hashlib
import json
import pickle
import subprocess
import sys

import numpy as np
import torch

from gridscreen import evaluation as ev
from gridscreen import features as ft
from gridscreen import gnn
from gridscreen import modeldata as md
from gridscreen.benchmark import canonical_branches, load_raw
from gridscreen.dataset import ROOT
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD

OUT = ROOT / "results" / "final"
METHODS = ("dc", "proxy", "gbm", "gnn")


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


DRY = "--dry-run-val" in sys.argv   # same pipeline on validation, to test the code before freeze 2


def preflight():
    if DRY:
        return json.loads((ROOT / "freeze2.json").read_text())
    if "--final" not in sys.argv:
        sys.exit("refusing: test labels open only with --final")
    if (OUT / "final_evaluation.json").exists():
        sys.exit("refusing: the locked evaluation has already run")
    if git("status", "--porcelain"):
        sys.exit("refusing: working tree not clean")
    if git("rev-parse", "HEAD") != git("rev-parse", "freeze-2^{commit}"):
        sys.exit("refusing: HEAD is not the freeze-2 commit")
    r = subprocess.run([sys.executable, "scripts/select_freeze2.py", "--check"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode:
        sys.exit(f"refusing: {r.stdout}{r.stderr}")
    return json.loads((ROOT / "freeze2.json").read_text())


def predictions(split, st, fz):
    """Per-branch predicted loading (n, n_branch, n_outage) and contingency scores (n, n_outage) per method."""
    # Self-produced model file; preflight verified its SHA-256 against freeze2.json before this load.
    gbm_model = pickle.loads((ROOT / fz["selected"]["gbm"]["model_file"]).read_bytes())
    sel = fz["selected"]["gnn"]
    model = gnn.GNNPhys(sel["config"]["hidden"], sel["config"]["layers"], sel["config"]["dropout"])
    model.load_state_dict(torch.load(ROOT / sel["model_file"], weights_only=True))
    norm = gnn.Normalizer.from_dict(json.loads((ROOT / "results/models/gnn_normalizer.json").read_text()))
    n, nb, no = len(split.ids), st.raw.n_branch, len(st.rows)
    pred = {m: np.full((n, nb, no), np.nan) for m in METHODS}
    for j in range(n):
        base = split.base_of(j)
        dcl, prx = ft.physics(st, base)
        pred["dc"][j], pred["proxy"][j] = dcl[:, st.rows], prx[:, st.rows]
        X, proxy, kk, ll, _, _ = md.gbm_condition(st, base, None, None)
        p = proxy + gbm_model.predict(X)
        pred["gbm"][j][ll, md.outage_pos(st)[kk]] = p
        pred["gnn"][j] = gnn.predict_condition(model, gnn.ConditionCache(st, base), norm, st.rows)
    for m in ("dc", "proxy"):
        pred[m][:, st.rows, np.arange(no)] = np.nan
    scores = {m: np.nanmax(pred[m], axis=1) for m in METHODS}
    # stored baseline scores must agree with the recomputation (sanity, not a decision)
    assert np.allclose(scores["dc"], split.base["score_dc"], atol=1e-9)
    assert np.allclose(scores["proxy"], split.base["score_proxy"], atol=1e-9)
    return pred, scores


def support(split, thr):
    cmax = np.stack([md.contingency_max(split.loading[j], split.converged[j]) for j in range(len(split.ids))])
    pos = split.converged & (cmax > thr)
    pairs = int(np.nansum(split.loading > thr))
    return pos, {"positive_contingencies": int(pos.sum()), "negative_contingencies": int((split.converged & ~pos).sum()),
                 "conditions_with_positive": int((pos.sum(axis=1) > 0).sum()), "positive_pairs": pairs,
                 "nonconverged": int((~split.converged).sum()),
                 "nonconverged_rate": float((~split.converged).mean())}


def main():
    fz = preflight()
    raw = load_raw("case118")
    st = ft.Static.build(raw)
    canon = canonical_branches(raw)
    otype = canon.element_type.to_numpy()[st.rows]
    comp = fz["comparator"]["method"]
    report = {"freeze2_sha256": hashlib.sha256((ROOT / "freeze2.json").read_bytes()).hexdigest(),
              "commit": git("rev-parse", "HEAD"), "comparator": comp, "raw_support": {}}
    for name in ("train", "val"):
        sp = md.load_split(name)
        report["raw_support"][name] = {str(t): support(sp, t)[1] for t in (LABEL_THRESHOLD, SENSITIVITY_THRESHOLD)}
    test = md.load_split("val") if DRY else md.load_split("test", final=True)
    pos = {}
    for t in (LABEL_THRESHOLD, SENSITIVITY_THRESHOLD):
        pos[str(t)], report["raw_support"].setdefault("test", {})[str(t)] = support(test, t)
    s = report["raw_support"]["test"]["1.001"]
    b7 = fz["constants"]["b7_support"]
    report["B7"] = {"pass": bool(s["positive_contingencies"] >= b7["min_positive_contingencies"]
                                 and s["conditions_with_positive"] >= b7["min_conditions"]
                                 and s["positive_pairs"] >= b7["min_positive_pairs"]), **b7}
    pred, scores = predictions(test, st, fz)
    conv = test.converged
    tert = np.digitize(test.g, fz["g_tertile_bounds_train"])
    B = ev.BUDGETS[ev.PRIMARY]
    for t, p in pos.items():
        r = {"oracle": ev.oracle(p), "methods": {}}
        for m in METHODS:
            mm = ev.contingency_metrics(scores[m], p, conv)
            mm["threshold_mode"] = ev.threshold_mode(scores[m], p, fz["threshold_mode_tau"][m][t])
            mm["branch"] = ev.branch_metrics(pred[m], test.loading, conv, st.rows, float(t), scores[m])
            caught, tot = ev.per_condition_caught(scores[m], p, B)
            mm["strata_recall@50"] = {
                **{f"type_{ty}": float(((np.stack([ev.rank_of(x) for x in scores[m]]) <= B) & p)[:, otype == ty].sum()
                                       / p[:, otype == ty].sum()) for ty in np.unique(otype)},
                **{f"g_tertile_{i}": float(caught[tert == i].sum() / tot[tert == i].sum()) for i in range(3)}}
            r["methods"][m] = mm
        cg = {m: ev.per_condition_caught(scores[m], p, B)[0] for m in METHODS}
        tot = p.sum(axis=1)
        r["bootstrap"] = ev.bootstrap(cg, tot, [("gnn", comp), ("gbm", comp), ("gnn", "gbm"), ("dc", "proxy")])
        report[f"label_{t}"] = r
    prim = report["label_1.001"]["bootstrap"]["diff"][f"gnn-{comp}"]
    report["F6_primary"] = {**ev.f6_decision(prim), "comparison": f"gnn - {comp}",
                            "conclusive": report["B7"]["pass"]}
    report["F6_secondary"] = {
        "residual_correction_gbm_vs_comparator": ev.f6_decision(report["label_1.001"]["bootstrap"]["diff"][f"gbm-{comp}"]),
        "graph_specific_gnn_vs_gbm": ev.f6_decision(report["label_1.001"]["bootstrap"]["diff"]["gnn-gbm"])}
    if DRY:
        report["NOTE"] = "DRY RUN ON VALIDATION (code test only); not a test result"
        md.save_json(ROOT / "results" / "m3" / "dryrun_val_evaluation.json", report)
        print("DRY RUN OK", json.dumps(report["F6_primary"]))
        return
    OUT.mkdir(parents=True, exist_ok=True)
    md.save_json(OUT / "test_scores.json", {"condition_ids": test.ids, "outage_rows": st.rows.tolist(),
                                             **{m: scores[m].round(8).tolist() for m in METHODS}})
    np.savez_compressed(OUT / "test_branch_predictions.npz", condition_ids=np.array(test.ids),
                        **{m: pred[m].astype(np.float32) for m in METHODS})
    report["test_branch_predictions_sha256"] = hashlib.sha256((OUT / "test_branch_predictions.npz").read_bytes()).hexdigest()
    md.save_json(OUT / "final_evaluation.json", report)
    out = {"B7": report["B7"], "F6_primary": report["F6_primary"], "F6_secondary": report["F6_secondary"],
           "recall@50": {m: report["label_1.001"]["methods"][m]["recall@50"] for m in METHODS},
           "oracle": report["label_1.001"]["oracle"]}
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
