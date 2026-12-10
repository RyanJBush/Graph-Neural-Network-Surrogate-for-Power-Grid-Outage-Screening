"""Timing protocol F4 on the test conditions (laptop CPU, single-threaded). Reads no labels.

Run with OMP_NUM_THREADS=MKL_NUM_THREADS=OPENBLAS_NUM_THREADS=1 (checked). Each test condition's operating
point is rebuilt by the frozen dispatch (untimed) and checked against the stored base state. Then, per
method: feature construction, screening (scoring), AC verification of the top 89, end-to-end; plus the
exhaustive AC reference (177 outages). 3 untimed warm-up conditions, then all 40 timed. Reusable
preprocessing (Static/LODF build, model load) is timed separately.
"""
import json
import os
import pickle
import platform
import sys
import time

import numpy as np
import torch

from gridscreen import dataset as ds
from gridscreen import dispatch as d
from gridscreen import evaluation as ev
from gridscreen import features as ft
from gridscreen import gnn
from gridscreen import modeldata as md
from gridscreen.benchmark import canonical_branches, eligible_outages, load_raw
from gridscreen.dataset import ROOT
from gridscreen.generate import max_excluding_self
from gridscreen.lodf import ac_proxy_loading, dc_injections, dc_loading, dc_power_flow, lodf
from gridscreen.powerflow import ContingencyRunner, build_net

OUT = ROOT / "results" / "final" / "timing.json"
pc = time.perf_counter


def screen(method, st, base, models):
    """Returns (features_s, screening_s, scores)."""
    t0 = pc()
    if method == "dc":
        p = dc_injections(st.raw, base["p_gen_bus"], base["p_load"])
        f = dc_power_flow(st.raw, p) * st.raw.base_mva
        t1 = pc()
        s = max_excluding_self(dc_loading(f, st.lodf, st.rate), st.rows)
    elif method == "proxy":
        t1 = pc()
        s = max_excluding_self(ac_proxy_loading(base["sf"], base["st"], st.lodf, st.rate), st.rows)
    elif method == "gbm":
        X, proxy, kk, ll, _, _ = md.gbm_condition(st, base, None, None)
        t1 = pc()
        s = (proxy + models["gbm"].predict(X)).reshape(len(st.rows), -1).max(axis=1)
    else:
        cache = gnn.ConditionCache(st, base)
        b = gnn.to_torch(gnn.build_batch([cache], st.rows, np.zeros(len(st.rows), int)), models["norm"])
        t1 = pc()
        with torch.no_grad():
            p = models["gnn"](b).numpy()
        s = p.reshape(len(st.rows), -1).max(axis=1)
    return t1 - t0, pc() - t1, s


def main():
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        if os.environ.get(v) != "1":
            sys.exit(f"refusing: {v} must be 1")
    torch.set_num_threads(1)
    fz = json.loads((ROOT / "freeze2.json").read_text())
    raw = load_raw("case118")
    pre = {}
    t = pc(); st = ft.Static.build(raw); pre["static_build_incl_lodf_hops_s"] = pc() - t
    t = pc(); lodf(raw); pre["lodf_only_s"] = pc() - t
    t = pc()
    gbm_model = pickle.loads((ROOT / fz["selected"]["gbm"]["model_file"]).read_bytes())  # self-produced, hashed in freeze2
    pre["gbm_load_s"] = pc() - t
    t = pc()
    sel = fz["selected"]["gnn"]
    model = gnn.GNNPhys(sel["config"]["hidden"], sel["config"]["layers"], sel["config"]["dropout"])
    model.load_state_dict(torch.load(ROOT / sel["model_file"], weights_only=True))
    model.eval()
    norm = gnn.Normalizer.from_dict(json.loads((ROOT / "results/models/gnn_normalizer.json").read_text()))
    pre["gnn_load_s"] = pc() - t
    models = {"gbm": gbm_model, "gnn": model, "norm": norm}
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    d.prepare_for_opf(net)
    rows = eligible_outages(canon)
    region = d.regions(raw, 3)
    split = "val" if "--dry-run-val" in sys.argv else "test"   # dry run: code test on 5 val conditions
    with np.load(ds.DATA_DIR / split / "base_state.npz") as z:
        stored = {k: z[k] for k in z.files}
    ids = [str(x) for x in stored["condition_ids"]][: (5 if split == "val" else None)]
    order = list(range(3)) + list(range(len(ids)))       # 3 warm-ups, then all timed
    rec = {m: {k: [] for k in ("features", "screening", "ac_verify", "end_to_end")} for m in ("dc", "proxy", "gbm", "gnn")}
    rec["exhaustive_ac"] = []
    worst_base = 0.0
    for n_run, j in enumerate(order):
        timed = n_run >= 3
        idx = int(ids[j].rsplit("-", 1)[1])
        c = d.sample_condition(raw, region, d.MAIN_ROOT_SEED, idx, "main")
        d.reset_setpoints(net, raw)
        d.set_loads(net, raw, c)
        assert d.run_opf(net)
        d.apply_opf_setpoints(net)
        ok, _, _ = d.accept_base(net, canon)
        assert ok
        base = ds.capture_base_state(net, raw, canon, c.p_mw, c.q_mvar)
        worst_base = max(worst_base, float(np.max(np.abs(base["base_loading"] - stored["base_loading"][j]))))
        runner = ContingencyRunner(net, canon, enforce_q_lims=True)
        for m in ("dc", "proxy", "gbm", "gnn"):
            f_s, s_s, s = screen(m, st, base, models)
            top = rows[ev.ranking(s)[:ev.BUDGETS[ev.PRIMARY]]]
            t = pc()
            for k in top:
                runner.run(int(k))
            a_s = pc() - t
            if timed:
                for key, v in (("features", f_s), ("screening", s_s), ("ac_verify", a_s), ("end_to_end", f_s + s_s + a_s)):
                    rec[m][key].append(v)
        t = pc()
        for k in rows:
            runner.run(int(k))
        if timed:
            rec["exhaustive_ac"].append(pc() - t)
    summ = lambda a: {"median_s": float(np.median(a)), "p95_s": float(np.percentile(a, 95)), "n": len(a)}
    out = {"hardware": {"platform": platform.platform(), "processor": platform.processor(),
                        "logical_cpus": os.cpu_count(), "note": "laptop; single-threaded; no GPU"},
           "threads": {"torch": torch.get_num_threads(), **{v: os.environ[v] for v in
                                                            ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}},
           "warmup_conditions": 3, "timed_conditions": len(ids), "budget": ev.BUDGETS[ev.PRIMARY],
           "rebuilt_base_max_abs_loading_diff": worst_base, "reusable_preprocessing": pre,
           "per_condition": {m: {k: summ(v) for k, v in rec[m].items()} for m in ("dc", "proxy", "gbm", "gnn")},
           "exhaustive_ac": summ(rec["exhaustive_ac"])}
    out["split"] = split
    md.save_json(OUT if split == "test" else ROOT / "results" / "m3" / "dryrun_val_timing.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
