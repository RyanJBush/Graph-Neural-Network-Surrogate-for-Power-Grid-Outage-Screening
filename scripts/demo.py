"""CLI demo: screen one held-out test condition with the frozen models and compare with the AC reference.

Runs after the locked evaluation (it refuses otherwise). It never writes results; it re-runs inference with
the freeze-2 models and checks the scores against results/final/test_scores.json.

  uv run python scripts/demo.py                       # default example: first test condition by ID
  uv run python scripts/demo.py --condition case118-main-0016 --top 15 --method gbm
  uv run python scripts/demo.py --list                 # list test condition IDs

The default example is chosen by position (first test condition in sorted ID order), not by result.
"""
import argparse
import hashlib
import json
import pickle

import numpy as np
import torch

from gridscreen import evaluation as ev
from gridscreen import features as ft
from gridscreen import gnn
from gridscreen import modeldata as md
from gridscreen.benchmark import canonical_branches, load_raw
from gridscreen.dataset import ROOT
from gridscreen.generate import LABEL_THRESHOLD

FINAL = ROOT / "results" / "final"
METHODS = ("dc", "proxy", "gbm", "gnn")


def condition_scores(st, base, fz):
    """Contingency scores (max predicted post-outage loading over monitored branches) for one condition."""
    # Self-produced model files; refuse to load any whose SHA-256 differs from freeze2.json.
    for f in (fz["selected"]["gbm"]["model_file"], fz["selected"]["gnn"]["model_file"], "results/models/gnn_normalizer.json"):
        if hashlib.sha256((ROOT / f).read_bytes()).hexdigest() != fz["sha256"][f]:
            raise SystemExit(f"refusing: {f} does not match its freeze-2 SHA-256")
    gbm_model = pickle.loads((ROOT / fz["selected"]["gbm"]["model_file"]).read_bytes())
    sel = fz["selected"]["gnn"]
    model = gnn.GNNPhys(sel["config"]["hidden"], sel["config"]["layers"], sel["config"]["dropout"])
    model.load_state_dict(torch.load(ROOT / sel["model_file"], weights_only=True))
    norm = gnn.Normalizer.from_dict(json.loads((ROOT / "results/models/gnn_normalizer.json").read_text()))
    nb, no = st.raw.n_branch, len(st.rows)
    pred = {m: np.full((nb, no), np.nan) for m in METHODS}
    dcl, prx = ft.physics(st, base)
    pred["dc"], pred["proxy"] = dcl[:, st.rows], prx[:, st.rows]
    pred["dc"][st.rows, np.arange(no)] = np.nan
    pred["proxy"][st.rows, np.arange(no)] = np.nan
    X, proxy, kk, ll, _, _ = md.gbm_condition(st, base, None, None)
    pred["gbm"][ll, md.outage_pos(st)[kk]] = proxy + gbm_model.predict(X)
    pred["gnn"] = gnn.predict_condition(model, gnn.ConditionCache(st, base), norm, st.rows)
    return {m: np.nanmax(pred[m], axis=0) for m in METHODS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--condition", help="test condition ID (default: first test condition by ID)")
    ap.add_argument("--method", default="gnn", choices=METHODS, help="method whose ranking is printed")
    ap.add_argument("--top", type=int, default=12, help="rows of the ranking to print")
    ap.add_argument("--list", action="store_true", help="list test condition IDs and exit")
    a = ap.parse_args()
    if not (FINAL / "final_evaluation.json").exists():
        raise SystemExit("refusing: the locked test evaluation has not run yet (test labels stay locked)")
    test = md.load_split("test", final=True)
    if a.list:
        print("\n".join(test.ids))
        return
    cid = a.condition or sorted(test.ids)[0]
    j = test.ids.index(cid)
    fz = json.loads((ROOT / "freeze2.json").read_text())
    raw = load_raw("case118")
    st = ft.Static.build(raw)
    canon = canonical_branches(raw).set_index("row").loc[st.rows]
    scores = condition_scores(st, test.base_of(j), fz)

    stored = json.loads((FINAL / "test_scores.json").read_text())
    js = stored["condition_ids"].index(cid)
    for m in METHODS:
        d = np.nanmax(np.abs(np.round(scores[m], 8) - np.array(stored[m][js], float)))
        print(f"check {m:5s}: max |recomputed - stored score| = {d:.1e}")

    conv = test.converged[j]
    ref = md.contingency_max(test.loading[j], conv)
    pos = conv & (ref > LABEL_THRESHOLD)
    B = ev.BUDGETS[ev.PRIMARY]
    print(f"\ncondition {cid}: load scaling g = {test.g[j]:.3f}, {len(st.rows)} outages, "
          f"{int(pos.sum())} overloading (AC max loading > {LABEL_THRESHOLD}), {int((~conv).sum())} non-converged")
    print(f"budget = top {B} of {len(st.rows)} outages per method (primary, 50%)")
    for m in METHODS:
        caught = int(((ev.rank_of(scores[m]) <= B) & pos).sum())
        print(f"  {m:5s}: caught {caught}/{int(pos.sum())}, missed {int(pos.sum()) - caught}")

    order = ev.ranking(scores[a.method])[: a.top]
    print(f"\n{a.method} ranking (top {a.top}): predicted vs AC reference max post-outage loading (p.u. of rating)")
    print(" rank  outage  type    from-to    predicted  AC ref   overload?")
    for r, k in enumerate(order, 1):
        c = canon.iloc[k]
        acs = "non-conv" if not conv[k] else f"{ref[k]:7.3f}"
        flag = "-" if not conv[k] else ("YES" if pos[k] else "no")
        print(f" {r:4d}  {st.rows[k]:6d}  {c.element_type:6s}  {c.f_bus:3d}-{c.t_bus:<4d}  "
              f"{scores[a.method][k]:9.3f}  {acs:>8s}   {flag}")


if __name__ == "__main__":
    main()
