"""GNN-phys training and validation selection (protocol E1, E4, E5). Train/val only.

Grid (4 configs): layers {3, 5} x hidden {64, 128}; AdamW lr 1e-3, weight decay 1e-4; batch 32 graphs;
<= 150 epochs; early stopping patience 15 on validation loss (weighted Huber, delta 0.05, training alpha).
One deterministic seed per config. Best-validation-loss checkpoint is the config's model; configs are
compared on validation recall@50% (ties: validation loss).

  uv run python scripts/train_gnn.py --config 0 [--threads 6] [--max-epochs 150]
"""
import argparse
import hashlib
import io
import json
import time

import numpy as np
import psutil
import torch
import torch.nn.functional as F

from gridscreen import evaluation as ev
from gridscreen import features as ft
from gridscreen import gnn
from gridscreen import modeldata as md
from gridscreen.benchmark import load_raw
from gridscreen.dataset import ROOT

OUT = ROOT / "results" / "m3"
MODELS = ROOT / "results" / "models"
GRID = [{"layers": L, "hidden": H} for L in (3, 5) for H in (64, 128)]
FIXED = {"lr": 1e-3, "weight_decay": 1e-4, "batch_graphs": 32, "max_epochs": 150, "patience": 15,
         "dropout": 0.1, "seed": 2026120906}


def samples(split):
    c, kp = np.nonzero(split.converged)
    return c, kp


def batch_tensors(split, caches, st, norm, cs, kps, alpha):
    ks = st.rows[kps]
    b = gnn.build_batch(caches, ks, cs)
    keep = b["br_id"].reshape(len(ks), -1)
    y = split.loading[cs[:, None], keep, kps[:, None]].ravel().astype(np.float64)
    t = gnn.to_torch(b, norm)
    w = md.weights(y, alpha)
    return t, torch.from_numpy(y).float(), torch.from_numpy(w).float()


def weighted_huber(pred, y, w):
    return (w * F.huber_loss(pred, y, delta=md.HUBER_DELTA, reduction="none")).sum(), w.sum()


def evaluate_loss(model, split, caches, st, norm, alpha, bs=256):
    model.eval()
    cs, kps = samples(split)
    num = den = 0.0
    with torch.no_grad():
        for i in range(0, len(cs), bs):
            t, y, w = batch_tensors(split, caches, st, norm, cs[i:i + bs], kps[i:i + bs], alpha)
            n, d = weighted_huber(model(t), y, w)
            num, den = num + float(n), den + float(d)
    return num / den


def main(cfg_id, threads, max_epochs):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    cfg = {**GRID[cfg_id], **FIXED, "max_epochs": max_epochs}
    torch.manual_seed(cfg["seed"])
    st = ft.Static.build(load_raw("case118"))
    train, val = md.load_split("train"), md.load_split("val")
    alpha = md.alpha_from_training(train, st)["alpha"]
    tc = [gnn.ConditionCache(st, train.base_of(j)) for j in range(len(train.ids))]
    vc = [gnn.ConditionCache(st, val.base_of(j)) for j in range(len(val.ids))]
    norm = gnn.Normalizer.fit(tc, st.rows)
    model = gnn.GNNPhys(cfg["hidden"], cfg["layers"], cfg["dropout"])
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    rng = np.random.default_rng(cfg["seed"])
    cs_all, kp_all = samples(train)
    best, best_state, bad, hist = np.inf, None, 0, []
    t_start = time.perf_counter()
    for ep in range(cfg["max_epochs"]):
        model.train()
        perm = rng.permutation(len(cs_all))
        t0, tl, tw = time.perf_counter(), 0.0, 0.0
        for i in range(0, len(perm), cfg["batch_graphs"]):
            idx = perm[i:i + cfg["batch_graphs"]]
            t, y, w = batch_tensors(train, tc, st, norm, cs_all[idx], kp_all[idx], alpha)
            n, d = weighted_huber(model(t), y, w)
            loss = n / d
            opt.zero_grad()
            loss.backward()
            opt.step()
            tl, tw = tl + float(n), tw + float(d)
        vl = evaluate_loss(model, val, vc, st, norm, alpha)
        hist.append({"epoch": ep, "train_loss": tl / tw, "val_loss": vl, "seconds": time.perf_counter() - t0})
        print(json.dumps(hist[-1]), flush=True)
        if vl < best:
            best, bad = vl, 0
            buf = io.BytesIO()
            torch.save(model.state_dict(), buf)
            best_state = buf.getvalue()
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    train_s = time.perf_counter() - t_start
    model.load_state_dict(torch.load(io.BytesIO(best_state), weights_only=True))
    scores = np.stack([np.nanmax(gnn.predict_condition(model, c, norm, st.rows), axis=0) for c in vc])
    pos = val.converged & (np.stack([md.contingency_max(val.loading[j], val.converged[j])
                                     for j in range(len(val.ids))]) > 1.001)
    c, tot = ev.per_condition_caught(scores, pos, ev.BUDGETS[ev.PRIMARY])
    MODELS.mkdir(parents=True, exist_ok=True)
    mp = MODELS / f"gnn_cfg{cfg_id}.pt"
    mp.write_bytes(best_state)
    md.save_json(MODELS / "gnn_normalizer.json", norm.to_dict())
    rec = {"config_id": cfg_id, "config": cfg, "threads": threads, "epochs_run": len(hist),
           "best_epoch": int(np.argmin([h["val_loss"] for h in hist])), "val_loss": best,
           "val_recall@50": float(c.sum() / tot.sum()), "train_seconds": train_s, "alpha": alpha,
           "peak_wset_mb": psutil.Process().memory_info().peak_wset / 2**20, "peak_private_mb": psutil.Process().memory_info().peak_pagefile / 2**20,
           "model_file": str(mp.relative_to(ROOT)).replace("\\", "/"),
           "model_sha256": hashlib.sha256(best_state).hexdigest(), "history": hist,
           "val_scores": scores.round(8).tolist()}
    md.save_json(OUT / f"gnn_cfg{cfg_id}.json", rec)
    print(json.dumps({k: v for k, v in rec.items() if k not in ("history", "val_scores")}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=int, required=True)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--max-epochs", type=int, default=150)
    a = ap.parse_args()
    main(a.config, a.threads, a.max_epochs)
