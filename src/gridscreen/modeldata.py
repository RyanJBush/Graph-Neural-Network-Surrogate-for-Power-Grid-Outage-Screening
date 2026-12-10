"""Model inputs and targets (protocol E1, E3, E5). Milestone 3.

Labels are read here (not in features.py). Test labels are read only through `load_split("test", final=True)`,
which evaluate.py calls after verifying freeze 2.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from gridscreen import dataset as ds
from gridscreen import features as ft

CACHE = ds.ROOT / "data" / "generated" / "model_cache"
WEIGHT_THRESHOLD = 0.9      # E1 near-critical weighting threshold (not the label threshold)
ALPHA_CAP = 50.0
HUBER_DELTA = 0.05
SUBSAMPLE_RAM_LIMIT_BYTES = 4 * 10**9   # E5: subsample only if training RAM > 4 GB


@dataclass
class Split:
    name: str
    ids: list[str]
    base: dict          # key -> stacked array (n, ...)
    loading: np.ndarray  # (n, n_branch, n_outage) float32, NaN at outaged branch / non-converged
    converged: np.ndarray  # (n, n_outage) bool
    g: np.ndarray        # load scaling factor per condition

    def base_of(self, j: int) -> dict:
        return {k: self.base[k][j] for k in ds.BASE_KEYS}


def load_split(name: str, final: bool = False) -> Split:
    if name == "test" and not final:
        raise PermissionError("test labels are locked; use evaluate.py --final after freeze 2")
    with np.load(ds.DATA_DIR / name / "base_state.npz") as z:
        base = {k: z[k] for k in z.files}
    lp = (ds.LOCKED_DIR / "labels_test.npz") if name == "test" else (ds.DATA_DIR / name / "labels.npz")
    with np.load(lp) as z:
        lab = {k: z[k] for k in ("condition_ids", "loading_post", "converged")}
    ids = [str(x) for x in base.pop("condition_ids")]
    assert ids == [str(x) for x in lab["condition_ids"]]
    cond = pd.read_parquet(ds.DATA_DIR / "conditions.parquet").set_index("condition_id")
    return Split(name, ids, base, lab["loading_post"], lab["converged"], cond.loc[ids, "g"].to_numpy())


def outage_pos(st: ft.Static) -> np.ndarray:
    pos = np.full(st.raw.n_branch, -1)
    pos[st.rows] = np.arange(len(st.rows))
    return pos


def contingency_max(y: np.ndarray, conv: np.ndarray) -> np.ndarray:
    """(n_branch, n_outage) post loading -> per-outage max over monitored branches; NaN if non-converged."""
    with np.errstate(all="ignore"):
        m = np.nanmax(np.where(np.isnan(y), -np.inf, y), axis=0)
    return np.where(conv, m, np.nan)


def alpha_from_training(train: Split, st: ft.Static) -> dict:
    """E1: alpha = min(50, n_neg / n_pos) with positives y >= 0.9, over training rows (converged k, l != k)."""
    n_pos = n_all = 0
    for j in range(len(train.ids)):
        y = train.loading[j][:, train.converged[j]]
        v = y[~np.isnan(y)]
        n_pos += int((v >= WEIGHT_THRESHOLD).sum())
        n_all += v.size
    n_neg = n_all - n_pos
    return {"alpha": float(min(ALPHA_CAP, n_neg / n_pos)), "n_pos_0p9": n_pos, "n_neg_0p9": n_neg, "n_rows": n_all}


def weights(y: np.ndarray, alpha: float) -> np.ndarray:
    return 1.0 + alpha * (y >= WEIGHT_THRESHOLD)


# ------------------------------- GBM matrices (float64 memmaps) -------------------------------

def gbm_condition(st: ft.Static, base: dict, y_l_k: np.ndarray | None, conv: np.ndarray | None):
    """Rows for one condition. Returns X (float32, all 177*185 rows), proxy, kk, ll, y (or None), row mask."""
    X, kk, ll = ft.gbm_rows(st, base)
    proxy = X[:, -1].astype(np.float64)
    if y_l_k is None:
        return X, proxy, kk, ll, None, None
    kp = outage_pos(st)[kk]
    y = y_l_k[ll, kp].astype(np.float64)
    mask = conv[kp] & ~np.isnan(y)
    return X, proxy, kk, ll, y, mask


def build_gbm_cache(split: Split, st: ft.Static, alpha: float) -> dict:
    """Write X (float64 memmap, converged rows only), residual target, weights, proxy. Returns paths and shapes."""
    CACHE.mkdir(parents=True, exist_ok=True)
    n_rows = int(split.converged.sum()) * (st.raw.n_branch - 1)
    n_feat = len(ft.GBM_FEATURES)
    xp = CACHE / f"gbm_X_{split.name}.f64"
    X = np.lib.format.open_memmap(xp.with_suffix(".npy"), mode="w+", dtype=np.float64, shape=(n_rows, n_feat))
    y_all, p_all, cond_idx = (np.empty(n_rows), np.empty(n_rows), np.empty(n_rows, np.int32))
    i = 0
    for j in range(len(split.ids)):
        Xc, proxy, kk, ll, y, mask = gbm_condition(st, split.base_of(j), split.loading[j], split.converged[j])
        n = int(mask.sum())
        X[i:i + n] = Xc[mask]
        y_all[i:i + n], p_all[i:i + n], cond_idx[i:i + n] = y[mask], proxy[mask], j
        i += n
    assert i == n_rows
    X.flush()
    del X
    np.savez(CACHE / f"gbm_meta_{split.name}.npz", y=y_all, proxy=p_all, cond=cond_idx,
             w=weights(y_all, alpha))
    return {"X": str(xp.with_suffix(".npy")), "rows": n_rows, "features": n_feat}


def gbm_ram_estimate(n_train_rows: int, n_val_rows: int, n_feat: int, memmap: bool) -> int:
    """Bytes held in RAM by the GBM fit: binned uint8 train+val, gradients/hessians/raw predictions;
    plus the float64 matrices themselves unless they are file-backed memmaps."""
    binned = (n_train_rows + n_val_rows) * n_feat
    vectors = n_train_rows * (4 + 4 + 8 + 8 + 8) + n_val_rows * (8 + 8 + 8)
    dense = 0 if memmap else (n_train_rows + n_val_rows) * n_feat * 8
    return binned + vectors + dense


def save_json(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float))
