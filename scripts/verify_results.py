"""Re-derive the headline test numbers from committed artifacts and compare with final_evaluation.json.

  uv run python scripts/verify_results.py

Inputs (all committed): results/final/test_scores.json (rounded contingency scores),
data/generated/main/test_locked/labels_test.npz (AC reference), freeze2.json (thresholds tau).
Uses the frozen metric functions in gridscreen.evaluation; no model inference, no new settings.
Exit code 0 only if every checked number matches.
"""
import hashlib
import json
import sys

import numpy as np

from gridscreen import evaluation as ev
from gridscreen import modeldata as md
from gridscreen.dataset import ROOT
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD

FINAL = ROOT / "results" / "final"
METHODS = ("dc", "proxy", "gbm", "gnn")


def check(name, got, want, tol=1e-12, bad=[]):
    ok = abs(got - want) <= tol
    if not ok:
        bad.append(name)
    print(f"{'OK  ' if ok else 'FAIL'} {name}: {got:.6g} (reported {want:.6g})")
    return bad


def main():
    fe = json.loads((FINAL / "final_evaluation.json").read_text())
    fz = json.loads((ROOT / "freeze2.json").read_text())
    sc = json.loads((FINAL / "test_scores.json").read_text())
    test = md.load_split("test", final=True)
    assert sc["condition_ids"] == test.ids
    scores = {m: np.array(sc[m], float) for m in METHODS}
    bad = []
    npz = FINAL / "test_branch_predictions.npz"
    if npz.exists():
        h = hashlib.sha256(npz.read_bytes()).hexdigest()
        print(f"{'OK  ' if h == fe['test_branch_predictions_sha256'] else 'FAIL'} predictions npz SHA-256")
        if h != fe["test_branch_predictions_sha256"]:
            bad.append("npz sha256")
    h2 = hashlib.sha256((ROOT / "freeze2.json").read_bytes()).hexdigest()
    print(f"{'OK  ' if h2 == fe['freeze2_sha256'] else 'FAIL'} freeze2.json SHA-256 recorded at evaluation")
    if h2 != fe["freeze2_sha256"]:
        bad.append("freeze2 sha256")
    cmax = np.stack([md.contingency_max(test.loading[j], test.converged[j]) for j in range(len(test.ids))])
    for t in (LABEL_THRESHOLD, SENSITIVITY_THRESHOLD):
        lab = f"label_{t}"
        pos = test.converged & (cmax > t)
        check(f"{t} positives", pos.sum(), fe["raw_support"]["test"][str(t)]["positive_contingencies"], 0, bad)
        for b, v in ev.oracle(pos).items():
            check(f"{t} oracle {b}", v, fe[lab]["oracle"][b], bad=bad)
        caught = {}
        for m in METHODS:
            rep = fe[lab]["methods"][m]
            ranks = np.stack([ev.rank_of(s) for s in scores[m]])
            for name, b in ev.BUDGETS.items():
                tp = ((ranks <= b) & pos).sum()
                check(f"{t} {m} recall@{name}", tp / pos.sum(), rep[f"recall@{name}"], bad=bad)
                check(f"{t} {m} missed@{name}", pos.sum() - tp, rep[f"missed@{name}"], 0, bad)
            check(f"{t} {m} AC calls to full recall", ev.calls_to_full_recall(scores[m], pos).sum(),
                  rep["ac_calls_full_recall_sum"], 0, bad)
            tm = ev.threshold_mode(scores[m], pos, fz["threshold_mode_tau"][m][str(t)])
            check(f"{t} {m} threshold-mode calls", tm["ac_calls_total"], rep["threshold_mode"]["ac_calls_total"], 0, bad)
            check(f"{t} {m} threshold-mode recall", tm["recall"], rep["threshold_mode"]["recall"], bad=bad)
            caught[m] = ev.per_condition_caught(scores[m], pos, ev.BUDGETS[ev.PRIMARY])[0]
        comp = fe["comparator"]
        boot = ev.bootstrap(caught, pos.sum(axis=1), [("gnn", comp), ("gbm", comp), ("gnn", "gbm"), ("dc", "proxy")])
        for k, d in boot["diff"].items():
            rep = fe[lab]["bootstrap"]["diff"][k]
            check(f"{t} diff {k} point", d["point"], rep["point"], bad=bad)
            check(f"{t} diff {k} CI low", d["ci"][0], rep["ci"][0], bad=bad)
            check(f"{t} diff {k} CI high", d["ci"][1], rep["ci"][1], bad=bad)
        if t == LABEL_THRESHOLD:
            primary = boot["diff"][f"gnn-{comp}"]
    f6 = ev.f6_decision(primary)
    print(f"F6 primary: difference {f6['difference_pp']:+.2f} pp, CI [{f6['ci_pp'][0]:+.2f}, {f6['ci_pp'][1]:+.2f}], "
          f"SUCCESS={f6['SUCCESS']} (reported {fe['F6_primary']['SUCCESS']})")
    if f6["SUCCESS"] != fe["F6_primary"]["SUCCESS"]:
        bad.append("F6 decision")
    print(f"\n{'ALL CHECKS PASS' if not bad else 'MISMATCH: ' + ', '.join(bad)}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
