"""Finalize the main dataset after generate_main.py (freeze-1a) failed in its last step.

What happened: generate_main.py generated and accepted all 200 conditions, wrote the split files and
verified them element-wise against the per-condition staging shards, then crashed in
shutil.rmtree(_staging) with a Windows PermissionError (np.load kept .npz handles open). The manifest
was not written. This script performs only the remaining steps, without regenerating anything:
  1. re-verify every split file against every staging shard still present (handles closed);
  2. delete _staging (it holds test labels outside test_locked/);
  3. write manifest.json with the artifact SHA-256s and provenance, recording this recovery.
"""
import json
import platform
import shutil
import subprocess
import sys
from importlib import metadata

import numpy as np
import pandas as pd

from gridscreen import dataset as ds
from gridscreen import dispatch as d
from gridscreen.benchmark import CASES, PGLIB_COMMIT, sha256
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD

STAGING = ds.DATA_DIR / "_staging"
GENERATION_COMMIT = "b86afa4"  # HEAD (tag freeze-1a) when generate_main.py passed its clean-tree preflight


def git(*a):
    return subprocess.run(["git", *a], cwd=ds.ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    if (ds.DATA_DIR / "manifest.json").exists():
        sys.exit("manifest already exists; nothing to finalize")
    splits = json.loads((ds.DATA_DIR / "splits.json").read_text())
    cond = pd.read_parquet(ds.DATA_DIR / "conditions.parquet")
    present = {p.stem for p in STAGING.glob("*.npz")} if STAGING.exists() else set()
    checked = 0
    for s in ds.SPLIT_COUNTS:
        lp = (ds.LOCKED_DIR / "labels_test.npz") if s == "test" else (ds.DATA_DIR / s / "labels.npz")
        with np.load(ds.DATA_DIR / s / "base_state.npz") as zb, np.load(lp) as zl:
            b = {k: zb[k] for k in zb.files}
            l = {k: zl[k] for k in zl.files}
        ids = list(b["condition_ids"])
        assert ids == splits[s] == list(l["condition_ids"])
        for j, cid in enumerate(ids):
            if cid not in present:
                continue
            with np.load(STAGING / f"{cid}.npz") as z:
                for k in ds.BASE_KEYS:
                    assert np.array_equal(b[k][j], z[k], equal_nan=True), (cid, k)
                for k in ds.LABEL_KEYS:
                    assert np.array_equal(l[k][j], z[k], equal_nan=True), (cid, k)
            checked += 1
    missing = sorted(set(cond.loc[cond.status == "ACCEPTED", "condition_id"]) - present)
    shutil.rmtree(STAGING, ignore_errors=False) if STAGING.exists() else None
    artifacts = {str(p.relative_to(ds.ROOT)).replace("\\", "/"): sha256(p)
                 for p in sorted(ds.DATA_DIR.rglob("*")) if p.is_file()}
    acc = cond[cond.status == "ACCEPTED"]
    manifest = {
        "dataset": "case118 main", "protocol_version": "1.2",
        "provenance": {"commit": git("rev-parse", GENERATION_COMMIT), "describe": git("describe", "--tags", GENERATION_COMMIT),
                       "dirty": False, "generated_by": "scripts/generate_main.py @ freeze-1a",
                       "finalized_by": "scripts/finalize_main.py", "finalize_commit": git("rev-parse", "HEAD"),
                       "recovery": {"error": "PermissionError (WinError 32) in shutil.rmtree(_staging) after split "
                                             "files were written and verified",
                                    "shards_reverified_by_finalize": checked,
                                    "shards_already_deleted_before_crash": missing}},
        "pglib_commit": PGLIB_COMMIT, "benchmark_sha256": {k: v[1] for k, v in CASES.items()},
        "main_root_seed": d.MAIN_ROOT_SEED, "pilot_root_seed_not_used": d.PILOT_ROOT_SEED,
        "label_threshold": LABEL_THRESHOLD, "sensitivity_threshold": SENSITIVITY_THRESHOLD,
        "load_model": d.LOAD_MODEL, "acceptance": d.ACCEPT, "opf_kwargs": d.OPF_KW,
        "n_sampled": len(cond), "n_accepted": len(acc), "reason_counts": cond.reason.value_counts().to_dict(),
        "split_counts": {s: len(splits[s]) for s in ds.SPLIT_COUNTS},
        "shapes": {"loading_post": [None, 186, 177], "base_state_sf": [None, 186], "outage_rows": 177},
        "generation_seconds_sum_of_conditions": float(cond.sec_total.sum()),
        "peak_rss_mb": float(cond.peak_rss_mb.max()), "workers": 1,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: metadata.version(p) for p in ("pandapower", "numpy", "scipy", "pandas", "networkx",
                                                      "numba", "matpowercaseframes", "pyarrow")},
        "artifacts_sha256": artifacts,
    }
    (ds.DATA_DIR / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    print(json.dumps({"reverified_shards": checked, "already_deleted": missing, "n_artifacts": len(artifacts),
                      "staging_removed": not STAGING.exists()}, indent=1))


if __name__ == "__main__":
    main()
