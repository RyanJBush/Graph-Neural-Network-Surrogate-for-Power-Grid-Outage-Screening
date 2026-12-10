"""Main dataset generation (protocol B, frozen at freeze-1 + freeze-1a). Single worker.

Refuses to run if the working tree is dirty or the freeze checks fail, and never overwrites an existing
dataset. Samples condition indices 0, 1, 2, ... with the MAIN seed until N_ACCEPTED are accepted;
every sampled condition (accepted or rejected) is recorded with its reason code. Test-split labels are
written only to data/generated/main/test_locked/. The console log carries status lines, not label
statistics.
"""
import argparse
import json
import platform
import shutil
import subprocess
import sys
import time
from importlib import metadata

import numpy as np
import pandas as pd
import psutil

from gridscreen import dispatch as d
from gridscreen import dataset as ds
from gridscreen.benchmark import CASES, PGLIB_COMMIT, canonical_branches, eligible_outages, load_raw, sha256
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD, run_condition
from gridscreen.lodf import lodf
from gridscreen.powerflow import build_net

STAGING = ds.DATA_DIR / "_staging"


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ds.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def peak_mb() -> float:
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20


def preflight(allow_dirty: bool) -> dict:
    dirty = git("status", "--porcelain")
    if dirty and not allow_dirty:
        sys.exit(f"refusing: working tree not clean\n{dirty}")
    for script in (["scripts/make_freeze.py", "--check"], ["scripts/make_freeze.py", "--check", "--generation"]):
        r = subprocess.run([sys.executable, *script], cwd=ds.ROOT, capture_output=True, text=True)
        if r.returncode:
            sys.exit(f"refusing: {' '.join(script)} failed: {r.stdout}{r.stderr}")
    return {"commit": git("rev-parse", "HEAD"), "describe": git("describe", "--tags", "--always"),
            "dirty": bool(dirty)}


def post_arrays(res_violations):
    keys = [("post_vm_min", "vm_min", np.float32), ("post_vm_max", "vm_max", np.float32),
            ("post_n_v_low", "n_v_low", np.int16), ("post_n_v_high", "n_v_high", np.int16),
            ("post_n_gen_q_viol", "n_gen_q_viol", np.int16), ("post_slack_q_viol", "slack_q_viol", np.int8),
            ("post_slack_p_viol", "slack_p_viol", np.int8)]
    out = {}
    for name, key, dt in keys:
        fill = np.nan if dt == np.float32 else -1
        out[name] = np.array([fill if v is None else v[key] for v in res_violations]).astype(dt)
    return out


def main(allow_dirty: bool):
    if ds.DATA_DIR.exists() and any(p.name != "_staging" for p in ds.DATA_DIR.iterdir()):
        sys.exit(f"refusing: {ds.DATA_DIR} already holds a dataset (no regeneration)")
    prov = preflight(allow_dirty)
    STAGING.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    raw = load_raw("case118")
    net = build_net(raw)
    canon = canonical_branches(raw, net)
    d.prepare_for_opf(net)
    rows = eligible_outages(canon)
    assert len(rows) == 177
    lodf_m, _ = lodf(raw)
    region = d.regions(raw, d.LOAD_MODEL["n_regions"])
    records, accepted_loads, accepted_ids = [], [], []
    i = 0
    while len(accepted_ids) < ds.N_ACCEPTED:
        if i >= ds.MAX_SAMPLED:
            sys.exit(f"STOP: {ds.MAX_SAMPLED} sampled, only {len(accepted_ids)} accepted; report, do not change rules")
        cond = d.sample_condition(raw, region, d.MAIN_ROOT_SEED, i, "main")
        row = {"condition_id": cond.condition_id, "index": i, "g": cond.g,
               **{f"region_factor_{j}": float(v) for j, v in enumerate(cond.region_factors)}}
        dup = any(np.max(np.abs(cond.p_mw - p)) < ds.DUPLICATE_TOL_MW for p in accepted_loads)
        if dup:
            row.update(status="REJECTED", reason="DUPLICATE")
            records.append(row)
            i += 1
            continue
        t0 = time.perf_counter()
        rec = run_condition(raw, net, canon, region, rows, lodf_m, d.MAIN_ROOT_SEED, i, "main")
        assert rec.condition_id == cond.condition_id and rec.g == cond.g
        row.update(status=rec.status, reason=rec.reason, opf_cost=rec.opf_cost,
                   **{f"audit_{k}": v for k, v in rec.audit.items()},
                   **{f"base_{k}": v for k, v in rec.base.items()},
                   **{f"sec_{k}": v for k, v in rec.seconds.items()})
        if rec.status == "ACCEPTED":
            t1 = time.perf_counter()
            base = ds.capture_base_state(net, raw, canon, cond.p_mw, cond.q_mvar)
            row["sec_capture_base"] = time.perf_counter() - t1
            diff = float(np.max(np.abs(base["base_loading"] - rec.base_loading.astype(float))))
            row["base_resolve_max_abs_diff"] = diff
            if diff > 1e-6:
                sys.exit(f"STOP: base re-solve differs from accepted base for {rec.condition_id}: {diff}")
            labels = {"loading_post": rec.loading_post, "converged": rec.converged, "attempts": rec.attempts,
                      **post_arrays(rec.post_violations)}
            np.savez(STAGING / f"{rec.condition_id}.npz", score_dc=rec.score_dc, score_proxy=rec.score_proxy,
                     **{k: v for k, v in base.items() if k != "base_resolve_attempt"}, **labels)
            accepted_loads.append(cond.p_mw)
            accepted_ids.append(rec.condition_id)
            row["n_nonconverged_outages"] = int((~rec.converged).sum())
        row["sec_total"] = time.perf_counter() - t0
        row["peak_rss_mb"] = peak_mb()
        records.append(row)
        print(f"{row['condition_id']} {row['status']} {row['reason']} accepted={len(accepted_ids)} "
              f"t={row['sec_total']:.1f}s rss_peak={row['peak_rss_mb']:.0f}MB", flush=True)
        i += 1
    gen_seconds = time.perf_counter() - t_start

    # ---- splits and assembly (test labels -> locked dir only) ----
    splits = ds.assign_splits(accepted_ids)
    split_of = {cid: s for s, ids in splits.items() for cid in ids}
    cond_df = pd.DataFrame(records)
    cond_df["split"] = cond_df.condition_id.map(split_of)
    ds.LOCKED_DIR.mkdir(parents=True, exist_ok=True)
    artifacts = {}
    for s, ids in splits.items():
        shards = [np.load(STAGING / f"{cid}.npz") for cid in ids]
        base = {k: np.stack([sh[k] for sh in shards]) for k in ds.BASE_KEYS}
        lab = {k: np.stack([sh[k] for sh in shards]) for k in ds.LABEL_KEYS}
        (ds.DATA_DIR / s).mkdir(exist_ok=True)
        bpath = ds.DATA_DIR / s / "base_state.npz"
        np.savez_compressed(bpath, condition_ids=np.array(ids), **base)
        lpath = (ds.LOCKED_DIR / "labels_test.npz") if s == "test" else (ds.DATA_DIR / s / "labels.npz")
        np.savez_compressed(lpath, condition_ids=np.array(ids), **lab)
        # verify assembly against shards before deleting staging
        chk_b, chk_l = np.load(bpath), np.load(lpath)
        for j, sh in enumerate(shards):
            for k in ds.BASE_KEYS:
                assert np.array_equal(chk_b[k][j], sh[k], equal_nan=True), (s, k)
            for k in ds.LABEL_KEYS:
                assert np.array_equal(chk_l[k][j], sh[k], equal_nan=True), (s, k)
    cond_path = ds.DATA_DIR / "conditions.parquet"
    cond_df.to_parquet(cond_path, index=False)
    canon.to_parquet(ds.DATA_DIR / "canonical_branches.parquet", index=False)
    np.save(ds.DATA_DIR / "outage_rows.npy", rows)
    split_doc = {"salt": ds.SPLIT_SALT, "seed_from_salt": ds.split_seed(), "counts": ds.SPLIT_COUNTS,
                 "unit": "operating condition", **splits}
    (ds.DATA_DIR / "splits.json").write_text(json.dumps(split_doc, indent=1))
    shutil.rmtree(STAGING)
    for p in sorted(ds.DATA_DIR.rglob("*")):
        if p.is_file():
            artifacts[str(p.relative_to(ds.ROOT)).replace("\\", "/")] = sha256(p)
    manifest = {
        "dataset": "case118 main", "protocol_version": "1.2", "provenance": prov,
        "pglib_commit": PGLIB_COMMIT, "benchmark_sha256": {k: v[1] for k, v in CASES.items()},
        "main_root_seed": d.MAIN_ROOT_SEED, "pilot_root_seed_not_used": d.PILOT_ROOT_SEED,
        "label_threshold": LABEL_THRESHOLD, "sensitivity_threshold": SENSITIVITY_THRESHOLD,
        "load_model": d.LOAD_MODEL, "acceptance": d.ACCEPT, "opf_kwargs": d.OPF_KW,
        "n_sampled": len(records), "n_accepted": len(accepted_ids),
        "reason_counts": cond_df.reason.value_counts().to_dict(),
        "split_counts": {s: len(v) for s, v in splits.items()},
        "shapes": {"loading_post": [None, raw.n_branch, len(rows)], "base_state_sf": [None, raw.n_branch],
                   "outage_rows": len(rows)},
        "generation_seconds": gen_seconds, "peak_rss_mb": peak_mb(), "workers": 1,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: metadata.version(p) for p in ("pandapower", "numpy", "scipy", "pandas", "networkx",
                                                      "numba", "matpowercaseframes", "pyarrow")},
        "artifacts_sha256": artifacts,
    }
    (ds.DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(json.dumps({k: manifest[k] for k in ("n_sampled", "n_accepted", "reason_counts", "split_counts",
                                               "generation_seconds", "peak_rss_mb")}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-dirty", action="store_true", help="development only; recorded in provenance")
    main(ap.parse_args().allow_dirty)
