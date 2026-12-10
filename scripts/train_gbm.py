"""GBM-phys training and validation selection (protocol E1, E5). Train/val only.

Grid (4 configs): max_leaf_nodes {31, 63} x learning_rate {0.05, 0.1}; l2 = 1; Huber delta 0.05 on the
residual y - proxy; weights w = 1 + alpha * 1[y >= 0.9]; early stopping on the grouped validation split
(X_val, y_val, sample_weight_val), never a random internal split. Design matrices are float64 memmaps.

  uv run python scripts/train_gbm.py [--configs 0,1,2,3]
"""
import argparse
import hashlib
import json
import pickle
import time

import numpy as np
import psutil
from sklearn._loss.loss import HuberLoss
from sklearn.ensemble import HistGradientBoostingRegressor

from gridscreen import evaluation as ev
from gridscreen import features as ft
from gridscreen import modeldata as md
from gridscreen.benchmark import load_raw
from gridscreen.dataset import ROOT

OUT = ROOT / "results" / "m3"
MODELS = ROOT / "results" / "models"
GRID = [{"max_leaf_nodes": a, "learning_rate": b} for a in (31, 63) for b in (0.05, 0.1)]
FIXED = {"l2_regularization": 1.0, "max_iter": 1000, "early_stopping": True, "n_iter_no_change": 10,
         "scoring": "loss", "tol": 1e-7, "random_state": 0}


def val_scores(model, st, split):
    """Contingency scores and predicted loading for every val outage (all 177, no convergence oracle)."""
    scores = np.empty((len(split.ids), len(st.rows)))
    for j in range(len(split.ids)):
        X, proxy, kk, ll, _, _ = md.gbm_condition(st, split.base_of(j), None, None)
        pred = proxy + model.predict(X)
        scores[j] = pred.reshape(len(st.rows), st.raw.n_branch - 1).max(axis=1)
    return scores


def main(cfg_ids, max_iter=None):
    st = ft.Static.build(load_raw("case118"))
    train, val = md.load_split("train"), md.load_split("val")
    a = md.alpha_from_training(train, st)
    md.save_json(OUT / "alpha.json", a)
    t0 = time.perf_counter()
    info = {}
    for sp in (train, val):
        p = md.CACHE / f"gbm_X_{sp.name}.npy"
        info[sp.name] = md.build_gbm_cache(sp, st, a["alpha"]) if not p.exists() else {"X": str(p)}
    cache_s = time.perf_counter() - t0
    Xt = np.load(md.CACHE / "gbm_X_train.npy", mmap_mode="r")
    Xv = np.load(md.CACHE / "gbm_X_val.npy", mmap_mode="r")
    mt, mv = np.load(md.CACHE / "gbm_meta_train.npz"), np.load(md.CACHE / "gbm_meta_val.npz")
    est = md.gbm_ram_estimate(len(Xt), len(Xv), Xt.shape[1], memmap=True)
    subsample = est > md.SUBSAMPLE_RAM_LIMIT_BYTES
    assert not subsample, "E5 subsampling would be required; stop and report"
    yt, yv = mt["y"] - mt["proxy"], mv["y"] - mv["proxy"]
    pos = {"1.001": (val.converged & (np.stack([md.contingency_max(val.loading[j], val.converged[j])
                                                 for j in range(len(val.ids))]) > 1.001))}
    for i in cfg_ids:
        cfg = {**GRID[i], **FIXED, **({"max_iter": max_iter} if max_iter else {})}
        model = HistGradientBoostingRegressor(loss=HuberLoss(delta=md.HUBER_DELTA), **cfg)
        t = time.perf_counter()
        model.fit(Xt, yt, sample_weight=mt["w"], X_val=Xv, y_val=yv, sample_weight_val=mv["w"])
        fit_s = time.perf_counter() - t
        s = val_scores(model, st, val)
        c, tot = ev.per_condition_caught(s, pos["1.001"], ev.BUDGETS[ev.PRIMARY])
        pred_v = mv["proxy"] + model.predict(Xv)
        err = pred_v - mv["y"]
        hub = np.where(np.abs(err) <= md.HUBER_DELTA, 0.5 * err ** 2, md.HUBER_DELTA * (np.abs(err) - md.HUBER_DELTA / 2))
        vloss = float((mv["w"] * hub).sum() / mv["w"].sum())
        MODELS.mkdir(parents=True, exist_ok=True)
        mp = MODELS / f"gbm_cfg{i}.pkl"
        mp.write_bytes(pickle.dumps(model))
        rec = {"config_id": i, "config": {**cfg, "loss": f"HuberLoss(delta={md.HUBER_DELTA})"},
               "n_iter": int(model.n_iter_), "val_recall@50": float(c.sum() / tot.sum()), "val_loss": vloss,
               "fit_seconds": fit_s, "cache_seconds": cache_s, "train_rows": len(Xt), "val_rows": len(Xv),
               "ram_estimate_bytes": est, "subsampled": subsample,
               "peak_wset_mb": psutil.Process().memory_info().peak_wset / 2**20, "peak_private_mb": psutil.Process().memory_info().peak_pagefile / 2**20,
               "model_file": str(mp.relative_to(ROOT)).replace("\\", "/"),
               "model_sha256": hashlib.sha256(mp.read_bytes()).hexdigest(),
               "val_scores": s.round(8).tolist()}
        md.save_json(OUT / f"gbm_cfg{i}.json", rec)
        print(json.dumps({k: v for k, v in rec.items() if k != "val_scores"}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="0,1,2,3")
    ap.add_argument("--max-iter", type=int, default=None, help="smoke tests only")
    a = ap.parse_args()
    main([int(x) for x in a.configs.split(",")], a.max_iter)
