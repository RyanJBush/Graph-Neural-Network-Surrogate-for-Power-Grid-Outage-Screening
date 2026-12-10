"""Evaluation metrics (protocol E6, F1-F5). Pure functions of scores, predictions and labels.

Conventions (fixed in freeze 2):
* Ranking per condition: score descending, ties by lower canonical outage row (change 21); NaN scores last.
  Scores are rounded to SCORE_DECIMALS (1e-8 loading units) before ranking and thresholding, so that
  floating-point noise (~1e-14, e.g. BLAS threading or an equivalent recomputation) cannot decide near-ties;
  exact ties are then resolved by change 21. Fixed before freeze 2 after the validation dry run showed
  stored vs recomputed proxy scores ranking near-ties differently.
* Budgets: ceil(b * 177): 10% -> 18, 20% -> 36, 50% -> 89 (primary).
* Positives: converged contingencies whose max post-outage loading over monitored branches > threshold.
  Non-converged contingencies are excluded from primary metrics but still occupy ranks (no oracle).
* Contingency precision at a budget = true positives / converged contingencies inside the budget.
* AP (contingency and branch level) is pooled over all test pairs (scores are in loading units).
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import average_precision_score

N_OUTAGE = 177
BUDGETS = {f"{int(b * 100)}": math.ceil(b * N_OUTAGE) for b in (0.10, 0.20, 0.50)}
PRIMARY = "50"
BOOTSTRAP_B = 2000
BOOTSTRAP_SEED = 2026120905
TARGET_RECALL = 0.99
SCORE_DECIMALS = 8


def canon_scores(s: np.ndarray) -> np.ndarray:
    return np.round(np.nan_to_num(np.asarray(s, float), nan=-np.inf), SCORE_DECIMALS)


def ranking(s: np.ndarray) -> np.ndarray:
    """Indices of outages in screening order."""
    return np.lexsort((np.arange(len(s)), -canon_scores(s)))


def rank_of(s: np.ndarray) -> np.ndarray:
    """1-based rank of every outage."""
    r = np.empty(len(s), int)
    r[ranking(s)] = np.arange(1, len(s) + 1)
    return r


def per_condition_caught(scores: np.ndarray, pos: np.ndarray, budget: int) -> tuple[np.ndarray, np.ndarray]:
    ranks = np.stack([rank_of(s) for s in scores])
    return ((ranks <= budget) & pos).sum(axis=1), pos.sum(axis=1)


def calls_to_full_recall(scores: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Per condition: AC calls (rank of the lowest-ranked positive) needed to reach 100% recall; 0 if none."""
    ranks = np.stack([rank_of(s) for s in scores])
    return np.where(pos.any(axis=1), np.where(pos, ranks, 0).max(axis=1), 0)


def threshold_for_recall(scores: np.ndarray, pos: np.ndarray, target: float = TARGET_RECALL) -> float:
    """Largest score threshold tau with recall(score >= tau) >= target (validation only)."""
    ps = np.sort(canon_scores(scores)[pos])[::-1]
    return float(ps[math.ceil(target * len(ps)) - 1])


def threshold_mode(scores: np.ndarray, pos: np.ndarray, tau: float) -> dict:
    flag = canon_scores(scores) >= tau
    return {"tau": tau, "recall": float((flag & pos).sum() / pos.sum()), "ac_calls_total": int(flag.sum()),
            "ac_calls_per_condition_median": float(np.median(flag.sum(axis=1)))}


def contingency_metrics(scores: np.ndarray, pos: np.ndarray, conv: np.ndarray) -> dict:
    out = {}
    ranks = np.stack([rank_of(s) for s in scores])
    for name, b in BUDGETS.items():
        top = ranks <= b
        tp = int((top & pos).sum())
        flagged_conv = int((top & conv).sum())
        rec = tp / pos.sum()
        prec = tp / flagged_conv if flagged_conv else float("nan")
        out[f"recall@{name}"] = rec
        out[f"missed@{name}"] = int(pos.sum() - tp)
        out[f"fnr@{name}"] = 1 - rec
        out[f"precision@{name}"] = prec
        out[f"f1@{name}"] = 2 * prec * rec / (prec + rec) if tp else 0.0
        out[f"nonconverged_inside@{name}"] = int((top & ~conv).sum())
        out[f"recall_nonconv_as_positive@{name}"] = float((top & (pos | ~conv)).sum() / (pos | ~conv).sum())
    out["ap"] = float(average_precision_score(pos[conv], np.nan_to_num(scores[conv], nan=-1e9)))
    calls = calls_to_full_recall(scores, pos)
    out["ac_calls_full_recall_sum"] = int(calls.sum())
    out["ac_calls_full_recall_median"] = float(np.median(calls))
    out["nonconverged_ranks"] = ranks[~conv].tolist()
    return out


def oracle(pos: np.ndarray) -> dict:
    p = pos.sum(axis=1)
    return {f"recall@{n}": float(np.minimum(p, b).sum() / p.sum()) for n, b in BUDGETS.items()}


def branch_metrics(pred: np.ndarray, true: np.ndarray, conv: np.ndarray, rows: np.ndarray, thr: float,
                   scores: np.ndarray) -> dict:
    """(k, l) pairs, l != k, converged k. pred/true: (n, n_branch, n_outage). Diagnostic only."""
    n, nb, no = true.shape
    valid = np.broadcast_to(conv[:, None, :], true.shape).copy()
    valid[:, rows, np.arange(no)] = False
    t = true[valid] > thr
    p = pred[valid]
    hit = p > thr
    tp = int((hit & t).sum())
    out = {"pairs": int(valid.sum()), "positives": int(t.sum()), "recall": tp / t.sum(),
           "precision": tp / hit.sum() if hit.sum() else float("nan"),
           "ap": float(average_precision_score(t, np.nan_to_num(p, nan=-1e9)))}
    out["f1"] = 2 * out["precision"] * out["recall"] / (out["precision"] + out["recall"]) if tp else 0.0
    ranks = np.stack([rank_of(s) for s in scores])
    pos_pairs = (true > thr) & valid
    for name, b in BUDGETS.items():
        covered = pos_pairs & (ranks <= b)[:, None, :]
        out[f"system_branch_recall@{name}"] = float(covered.sum() / pos_pairs.sum())
    return out


def bootstrap(caught: dict[str, np.ndarray], total: np.ndarray, pairs: list[tuple[str, str]],
              b: int = BOOTSTRAP_B, seed: int = BOOTSTRAP_SEED) -> dict:
    """Grouped (condition) bootstrap, paired percentile 95% CIs of micro recall and differences."""
    rng = np.random.default_rng(seed)
    n = len(total)
    idx = rng.integers(0, n, size=(b, n))
    tot = total[idx].sum(axis=1)
    rec = {m: c[idx].sum(axis=1) / tot for m, c in caught.items()}
    ci = lambda a: [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]
    out = {"B": b, "seed": seed, "recall_ci": {m: ci(r) for m, r in rec.items()}, "diff": {}}
    for a, c in pairs:
        d = rec[a] - rec[c]
        point = float(caught[a].sum() / total.sum() - caught[c].sum() / total.sum())
        out["diff"][f"{a}-{c}"] = {"point": point, "ci": ci(d), "ci_excludes_0_above": bool(ci(d)[0] > 0)}
    return out


def f6_decision(diff: dict, margin: float = 0.02) -> dict:
    ok_margin = diff["point"] >= margin
    ok_ci = diff["ci"][0] > 0
    return {"difference_pp": 100 * diff["point"], "ci_pp": [100 * x for x in diff["ci"]], "margin_ok": ok_margin,
            "ci_ok": ok_ci, "SUCCESS": bool(ok_margin and ok_ci)}
