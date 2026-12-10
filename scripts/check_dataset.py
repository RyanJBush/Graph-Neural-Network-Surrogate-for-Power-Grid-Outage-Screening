"""Dataset integrity gate (milestone 2, step 3). Writes results/main/dataset_integrity.json.

Test-split policy: test labels are opened only for validity checks (shape, NaN/inf pattern, masking,
convergence consistency) and contribute only pass/fail flags and counts to the report. No test label
distributions, prevalences or method scores are computed or printed. The B7 support check is deferred to
the final locked evaluation (PROTOCOL B7).
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from gridscreen import dataset as ds
from gridscreen import dispatch as d
from gridscreen import features as ft
from gridscreen.benchmark import canonical_branches, eligible_outages, load_raw, sha256
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD, max_excluding_self
from gridscreen.reference import branch_flows_mva, bus_injections_mva, make_ybus

OUT = ds.ROOT / "results" / "main" / "dataset_integrity.json"
REASONS = {"ACCEPTED", "OPF_FAIL", "OPF_AUDIT_FAIL", "PF_FAIL", "PRE_OVERLOAD", "VOLTAGE", "SLACK_LIMIT", "DUPLICATE"}
checks: dict[str, dict] = {}


def record(name, ok, **info):
    checks[name] = {"pass": bool(ok), **info}
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {info if info else ''}", flush=True)


def load_split(s):
    b = dict(np.load(ds.DATA_DIR / s / "base_state.npz"))
    lp = (ds.LOCKED_DIR / "labels_test.npz") if s == "test" else (ds.DATA_DIR / s / "labels.npz")
    return b, dict(np.load(lp))


def main():
    man = json.loads((ds.DATA_DIR / "manifest.json").read_text())
    raw = load_raw("case118")
    canon = canonical_branches(raw)
    rows = eligible_outages(canon)

    # 1. artifact hashes
    bad = [f for f, h in man["artifacts_sha256"].items() if not (ds.ROOT / f).exists() or sha256(ds.ROOT / f) != h]
    extra = [str(p.relative_to(ds.ROOT)).replace("\\", "/") for p in ds.DATA_DIR.rglob("*") if p.is_file()
             and p.name != "manifest.json"
             and str(p.relative_to(ds.ROOT)).replace("\\", "/") not in man["artifacts_sha256"]]
    record("artifact_hashes", not bad and not extra, n_files=len(man["artifacts_sha256"]), mismatched=bad,
           unlisted=extra)

    # 2. protocol compliance of provenance/config
    fz = json.loads((ds.ROOT / "freeze1a.json").read_text())["config"]
    ok = (man["main_root_seed"] == fz["main_root_seed"] == 2026120902 and man["label_threshold"] == 1.001
          and man["sensitivity_threshold"] == 1.05 and man["acceptance"] == fz["acceptance"]
          and man["load_model"] == fz["load_model"] and man["opf_kwargs"] == fz["opf_kwargs"]
          and not man["provenance"]["dirty"] and man["workers"] == 1)
    record("protocol_config_compliance", ok, commit=man["provenance"]["commit"],
           describe=man["provenance"]["describe"])

    # 3. counts and splits
    cond = pd.read_parquet(ds.DATA_DIR / "conditions.parquet")
    sp = json.loads((ds.DATA_DIR / "splits.json").read_text())
    acc = cond[cond.status == "ACCEPTED"]
    sets = {s: set(sp[s]) for s in ds.SPLIT_COUNTS}
    record("accepted_count", len(acc) == ds.N_ACCEPTED, accepted=len(acc), sampled=len(cond))
    record("split_counts", {s: len(v) for s, v in sets.items()} == ds.SPLIT_COUNTS,
           counts={s: len(v) for s, v in sets.items()})
    disjoint = all(not (sets[a] & sets[b]) for a in sets for b in sets if a < b)
    union_ok = set().union(*sets.values()) == set(acc.condition_id)
    record("split_disjoint_and_complete", disjoint and union_ok)
    record("split_reproducible_from_salt", ds.assign_splits(list(acc.condition_id)) == {s: sp[s] for s in sets},
           salt=sp["salt"])
    record("split_column_matches", all(acc.set_index("condition_id").split[c] == s for s, ids in sets.items()
                                           for c in ids) and cond[cond.status != "ACCEPTED"].split.isna().all())
    record("reason_codes_valid", set(cond.reason) <= REASONS, counts=cond.reason.value_counts().to_dict())
    record("indices_contiguous", list(cond["index"]) == list(range(len(cond))))
    record("condition_ids_main_only", cond.condition_id.str.startswith("case118-main-").all())

    data = {s: load_split(s) for s in ds.SPLIT_COUNTS}
    for s, (b, l) in data.items():
        same = list(b["condition_ids"]) == sp[s] == list(l["condition_ids"])
        record(f"{s}_file_ids_match_split", same)

    # 4. duplicates / near-duplicates and pilot isolation
    loads = np.concatenate([data[s][0]["p_load"] for s in ds.SPLIT_COUNTS])
    dmat = np.max(np.abs(loads[:, None, :] - loads[None, :, :]), axis=2)
    np.fill_diagonal(dmat, np.inf)
    record("no_duplicate_conditions", dmat.min() > ds.DUPLICATE_TOL_MW, min_pairwise_maxabs_mw=float(dmat.min()))
    region = d.regions(raw, 3)
    pilot = np.stack([d.sample_condition(raw, region, d.PILOT_ROOT_SEED, i, "pilot").p_mw for i in range(20)])
    pd_min = float(np.max(np.abs(loads[:, None, :] - pilot[None]), axis=2).min())
    record("pilot_conditions_absent", pd_min > ds.DUPLICATE_TOL_MW, min_maxabs_mw_to_20_pilot=pd_min,
           seeds={"main": man["main_root_seed"], "pilot": d.PILOT_ROOT_SEED})
    ntr = len(sp["train"])
    tr = loads[:ntr]
    within = dmat[:ntr, :ntr].min(axis=1)
    test_nn = np.max(np.abs(data["test"][0]["p_load"][:, None, :] - tr[None]), axis=2).min(axis=1)
    record("nearest_neighbour_diagnostic", True, train_within_median_mw=float(np.median(within)),
           test_to_train_median_mw=float(np.median(test_nn)), note="load-space only; diagnostic, not a decision")

    # 5. eligibility, masking, convergence, finiteness (all splits; test -> flags only)
    record("outage_rows_eligible", np.array_equal(np.load(ds.DATA_DIR / "outage_rows.npy"), rows)
           and len(rows) == 177 and not canon.is_bridge.to_numpy()[rows].any())
    for s, (b, l) in data.items():
        L, conv, att = l["loading_post"], l["converged"], l["attempts"]
        n = len(b["condition_ids"])
        shape_ok = (L.shape == (n, raw.n_branch, len(rows)) and conv.shape == (n, len(rows)) and L.dtype == np.float32)
        diag = L[:, rows, np.arange(len(rows))]
        mask_ok = np.isnan(diag).all()
        nc = ~conv
        nc_ok = np.isnan(L.transpose(0, 2, 1)[nc]).all()
        Lc = L.transpose(0, 2, 1)[conv].copy()          # (n_conv, n_branch)
        kk = np.broadcast_to(rows, conv.shape)[conv]
        Lc[np.arange(len(kk)), kk] = 0.0
        fin_ok = np.isfinite(Lc).all() and (Lc >= 0).all() and not np.isinf(L).any()
        att_ok = np.array_equal(conv, att > 0)
        viol_ok = (np.isnan(l["post_vm_min"][nc]).all() and np.isfinite(l["post_vm_min"][conv]).all()
                   and (l["post_n_v_high"][nc] == -1).all() and (l["post_n_v_high"][conv] >= 0).all())
        base_ok = all(np.isfinite(b[k]).all() for k in ds.BASE_KEYS)
        info = {"n_conditions": n, "n_nonconverged_outages": int(nc.sum())}
        record(f"{s}_labels_shape_mask_finite", shape_ok and mask_ok and nc_ok and fin_ok and att_ok and viol_ok, **info)
        record(f"{s}_base_state_finite", base_ok and np.all(b["base_loading"] <= 1.001 + 1e-9))

    # 6. features: dimensions, firewall, baseline scores are pure functions of base state
    st = ft.Static.build(raw)
    src = (ds.ROOT / "src/gridscreen/features.py").read_text()
    tree = ast.parse(src)
    imports = sorted({n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
                     | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names})
    banned = [w for w in ("loading_post", "labels", "test_locked", "converged", "np.load", "read_parquet", "open(")
              if w in src.split('"""', 2)[-1]]
    keys_ok = set(ft.BASE_INPUTS) <= set(ds.BASE_KEYS) and not set(ft.BASE_INPUTS) & set(ds.LABEL_KEYS)
    no_labels_in_base = all(not set(data[s][0]) & set(ds.LABEL_KEYS) for s in data)
    record("feature_firewall", not banned and keys_ok and no_labels_in_base and ".dataset" not in imports,
           imports=imports, banned_tokens_found=banned)
    dims_ok, score_ok, worst = True, True, 0.0
    for s, (b, _) in data.items():
        for j in (0, len(b["condition_ids"]) - 1):
            base = {k: b[k][j] for k in ds.BASE_KEYS}
            X, kk, ll = ft.gbm_rows(st, base)
            dims_ok &= X.shape == (177 * 185, len(ft.GBM_FEATURES)) and np.isfinite(X).all()
            for k in (int(rows[0]), int(rows[-1])):
                x, ei, ea, bid = ft.graph(st, base, k)
                dims_ok &= (x.shape == (raw.n_bus, len(ft.NODE_FEATURES)) and ei.shape == (2, 2 * 185)
                            and ea.shape == (2 * 185, len(ft.EDGE_FEATURES)) and np.isfinite(ea).all()
                            and k not in set(bid))
            dcl, prx = ft.physics(st, base)
            e1 = np.max(np.abs(max_excluding_self(dcl, rows) - base["score_dc"]))
            e2 = np.max(np.abs(max_excluding_self(prx, rows) - base["score_proxy"]))
            worst = max(worst, float(e1), float(e2))
    record("feature_dimensions", dims_ok, gbm_features=len(ft.GBM_FEATURES), node_features=len(ft.NODE_FEATURES),
           edge_features=len(ft.EDGE_FEATURES), gbm_rows_per_condition=177 * 185)
    record("baseline_scores_reproduce_from_base_state", worst < 1e-9, max_abs_diff=worst)

    # 7. independent dispatch feasibility (reference pi model, all accepted conditions)
    ybus, yf, yt = make_ybus(raw)
    g = raw.gen
    gbus = np.array([raw.bus_index[int(x)] for x in g[:, 0]])
    ref_gen = int(np.flatnonzero(gbus == ft.slack_index(raw))[0])
    pv = np.ones(len(g), bool)
    pv[ref_gen] = False
    worst_f = {"flow_vs_ref_mva": 0.0, "bus_mismatch_mva": 0.0, "loading_max": 0.0, "v_violation": 0.0,
               "gen_p_violation_mw": 0.0, "pv_gen_q_violation_mvar": 0.0, "slack_p_violation_mw": 0.0,
               "angle_violation_deg": 0.0}
    for s, (b, _) in data.items():
        for j in range(len(b["condition_ids"])):
            v = b["vm"][j] * np.exp(1j * np.deg2rad(b["va_deg"][j]))
            sf, stt = branch_flows_mva(raw, v, yf, yt)
            worst_f["flow_vs_ref_mva"] = max(worst_f["flow_vs_ref_mva"], float(np.max(np.abs(sf - b["sf"][j]))),
                                             float(np.max(np.abs(stt - b["st"][j]))))
            spec = (b["p_gen_bus"][j] - b["p_load"][j]) + 1j * (b["q_gen_bus"][j] - b["q_load"][j])
            worst_f["bus_mismatch_mva"] = max(worst_f["bus_mismatch_mva"],
                                              float(np.max(np.abs(bus_injections_mva(raw, v, ybus) - spec))))
            ld = np.maximum(np.abs(sf), np.abs(stt)) / canon.rate_a_mva.to_numpy()
            worst_f["loading_max"] = max(worst_f["loading_max"], float(ld.max()))
            vm = b["vm"][j]
            worst_f["v_violation"] = max(worst_f["v_violation"], float(np.max(raw.bus[:, 12] - vm)),
                                         float(np.max(vm - raw.bus[:, 11])))
            gp, gq = b["gen_p"][j], b["gen_q"][j]
            worst_f["gen_p_violation_mw"] = max(worst_f["gen_p_violation_mw"], float(np.max(g[:, 9] - gp)),
                                                float(np.max(gp - g[:, 8])))
            worst_f["pv_gen_q_violation_mvar"] = max(worst_f["pv_gen_q_violation_mvar"],
                                                     float(np.max((gq - g[:, 3])[pv])), float(np.max((g[:, 4] - gq)[pv])))
            worst_f["slack_p_violation_mw"] = max(worst_f["slack_p_violation_mw"],
                                                  float(gp[ref_gen] - g[ref_gen, 8]), float(g[ref_gen, 9] - gp[ref_gen]))
            dth = np.rad2deg(np.angle(v[st.f]) - np.angle(v[st.t]))
            worst_f["angle_violation_deg"] = max(worst_f["angle_violation_deg"],
                                                 float(np.max(dth - raw.branch[:, 12])), float(np.max(raw.branch[:, 11] - dth)))
    feas = (worst_f["flow_vs_ref_mva"] < 1e-6 and worst_f["bus_mismatch_mva"] < 1e-6 and worst_f["loading_max"] <= 1.001
            and worst_f["v_violation"] <= 0.005 and worst_f["gen_p_violation_mw"] <= 1e-4
            and worst_f["pv_gen_q_violation_mvar"] <= 1e-4 and worst_f["slack_p_violation_mw"] <= 1.0
            and worst_f["angle_violation_deg"] <= 1e-6)
    record("independent_dispatch_feasibility", feas, worst=worst_f,
           note="slack Q is unlimited in AC PF (pandapower enforce_q_lims excludes ref gen); reported in A8 stats")

    # 8. test support: deferred by protocol
    checks["test_support_B7"] = {"pass": None, "status": "DEFERRED to final locked evaluation (PROTOCOL B7)"}

    OUT.parent.mkdir(parents=True, exist_ok=True)
    gate = all(c["pass"] for c in checks.values() if c["pass"] is not None)
    OUT.write_text(json.dumps({"GATE_PASS": gate, "checks": checks}, indent=1, default=str))
    print("INTEGRITY GATE", "PASS" if gate else "FAIL")
    sys.exit(0 if gate else 1)


if __name__ == "__main__":
    main()
