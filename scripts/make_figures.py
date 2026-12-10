"""Figures for the README from the frozen final results (no model inference, no new analysis settings).

  uv run python scripts/make_figures.py      # writes docs/figures/*.png

Inputs: results/final/{final_evaluation.json, test_scores.json, timing.json} and the test reference labels.
Runs only after the locked evaluation.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from gridscreen import evaluation as ev  # noqa: E402
from gridscreen import modeldata as md  # noqa: E402
from gridscreen.dataset import ROOT  # noqa: E402
from gridscreen.generate import LABEL_THRESHOLD  # noqa: E402

FINAL = ROOT / "results" / "final"
OUT = ROOT / "docs" / "figures"
METHODS = ("dc", "proxy", "gbm", "gnn")
NAMES = {"dc": "DC / LODF", "proxy": "AC-informed proxy (comparator)", "gbm": "GBM-phys", "gnn": "GNN-phys"}
SHORT = {"dc": "DC/LODF", "proxy": "Proxy", "gbm": "GBM-phys", "gnn": "GNN-phys"}
COLORS = {"dc": "#9aa0a6", "proxy": "#1a73e8", "gbm": "#e8710a", "gnn": "#188038", "oracle": "#202124"}


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e0e0e0", linewidth=0.8)
    ax.set_axisbelow(True)


def recall_vs_budget(fe, scores, pos):
    n_out = pos.shape[1]
    budgets = np.arange(1, n_out + 1)
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    p = pos.sum(axis=1)
    ax.plot(budgets, [np.minimum(p, b).sum() / p.sum() for b in budgets], color=COLORS["oracle"], ls="--",
            lw=1.4, label="Oracle (perfect ranking)")
    for m in METHODS:
        ranks = np.stack([ev.rank_of(s) for s in scores[m]])
        rec = [((ranks <= b) & pos).sum() / pos.sum() for b in budgets]
        ax.plot(budgets, rec, color=COLORS[m], lw=1.8, label=NAMES[m])
    b = ev.BUDGETS[ev.PRIMARY]
    ax.axvline(b, color="#5f6368", lw=0.8, ls=":")
    ax.text(b + 2, 0.05, f"primary budget\n{b}/{n_out} (50%)", fontsize=8, color="#5f6368")
    ax.set_xlabel("AC verifications per operating condition (outages checked, in screening order)")
    ax.set_ylabel(f"Contingency recall (label > {LABEL_THRESHOLD})")
    ax.set_title("Test recall vs AC verification budget (40 conditions)", fontsize=11, loc="left")
    ax.set_xlim(0, n_out)
    ax.set_ylim(0, 1.01)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ins = ax.inset_axes([0.66, 0.12, 0.3, 0.3])
    for i, m in enumerate(METHODS[1:]):
        ins.plot(i, fe["label_1.001"]["methods"][m]["recall@50"] * 100, "o", color=COLORS[m])
    ins.set_xticks(range(3), [SHORT[m] for m in METHODS[1:]])
    ins.axhline(fe["label_1.001"]["oracle"]["recall@50"] * 100, color=COLORS["oracle"], ls="--", lw=1)
    ins.set_ylim(85, 92)
    ins.set_title("recall@89 (%), axis starts at 85; dashed = oracle", fontsize=6)
    ins.set_xlim(-0.5, 2.5)
    ins.tick_params(labelsize=6)
    fig.tight_layout()
    fig.savefig(OUT / "recall_vs_budget.png", dpi=160)
    plt.close(fig)


def differences(fe):
    boot = fe["label_1.001"]["bootstrap"]["diff"]
    comp = fe["comparator"]
    rows = [(f"gnn-{comp}", "GNN-phys − comparator\n(primary)"), (f"gbm-{comp}", "GBM-phys − comparator"),
            ("gnn-gbm", "GNN-phys − GBM-phys")]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    for i, (k, lab) in enumerate(rows):
        d = boot[k]
        lo, hi = (100 * x for x in d["ci"])
        ax.errorbar(100 * d["point"], i, xerr=[[100 * d["point"] - lo], [hi - 100 * d["point"]]], fmt="o",
                    color="#202124", capsize=4)
        ax.text(hi + 0.08, i, f"{100 * d['point']:+.2f} pp  [{lo:+.2f}, {hi:+.2f}]", va="center", fontsize=8)
    ax.axvline(0, color="#5f6368", lw=0.8)
    ax.axvline(2, color="#d93025", lw=1, ls="--")
    ax.text(2.05, -0.45, "pre-registered 2 pp margin", color="#d93025", fontsize=7, va="center")
    ax.set_yticks(range(len(rows)), [r[1] for r in rows], fontsize=8)
    ax.set_ylim(len(rows) - 0.5, -0.7)
    ax.set_xlim(-1, 4.6)
    ax.set_xlabel("Test recall@50% difference (pp), paired grouped-bootstrap 95% CI")
    ax.set_title("Primary and secondary comparisons", fontsize=11, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "recall_differences.png", dpi=160)
    plt.close(fig)


def latency(tm):
    pc = tm["per_condition"]
    labels = [SHORT[m] for m in METHODS] + ["Exhaustive AC\n(all 177)"]
    screen = [pc[m]["features"]["median_s"] + pc[m]["screening"]["median_s"] for m in METHODS] + [0.0]
    verify = [pc[m]["ac_verify"]["median_s"] for m in METHODS] + [tm["exhaustive_ac"]["median_s"]]
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    x = np.arange(len(labels))
    ax.bar(x, verify, color="#c6dafc", label="AC verification (top 89, or all 177)")
    ax.bar(x, screen, bottom=verify, color="#e8710a", label="features + screening")
    for i, (v, s) in enumerate(zip(verify, screen)):
        ax.text(i, v + s + 0.04, f"{v + s:.2f} s", ha="center", fontsize=8)
    ax.set_xticks(x, labels, fontsize=8)
    ax.set_ylabel("Median seconds per condition")
    ax.set_title("End-to-end latency, single-threaded CPU laptop (40 test conditions)", fontsize=11, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "latency.png", dpi=160)
    plt.close(fig)


def threshold_mode(fe, n_total):
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    for m in METHODS:
        t = fe["label_1.001"]["methods"][m]["threshold_mode"]
        ax.scatter(t["ac_calls_total"], 100 * t["recall"], color=COLORS[m], s=50, zorder=3)
        off = {"dc": (-8, 6), "proxy": (-8, 8), "gbm": (-8, 8), "gnn": (8, -14)}[m]
        ax.annotate(f"{SHORT[m]}: {t['ac_calls_total']:,} calls, {100 * t['recall']:.2f}%",
                    (t["ac_calls_total"], 100 * t["recall"]), textcoords="offset points", xytext=off,
                    ha="right" if off[0] < 0 else "left", fontsize=8)
    ax.axvline(n_total, color="#5f6368", lw=0.8, ls=":")
    ax.text(n_total + 60, 96.5, f"exhaustive\n= {n_total:,}", ha="left", fontsize=8, color="#5f6368")
    ax.axhline(99, color="#d93025", lw=0.8, ls="--")
    ax.set_xlim(0, n_total * 1.13)
    ax.set_ylim(93.5, 100.3)
    ax.set_xlabel("Total AC verifications over 40 test conditions")
    ax.set_ylabel("Achieved test recall (%)")
    ax.set_title("Threshold mode: score threshold fixed on validation for 99% recall", fontsize=11, loc="left")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_mode.png", dpi=160)
    plt.close(fig)


def main():
    if not (FINAL / "final_evaluation.json").exists():
        raise SystemExit("refusing: the locked test evaluation has not run yet")
    OUT.mkdir(parents=True, exist_ok=True)
    fe = json.loads((FINAL / "final_evaluation.json").read_text())
    tm = json.loads((FINAL / "timing.json").read_text())
    sc = json.loads((FINAL / "test_scores.json").read_text())
    test = md.load_split("test", final=True)
    assert sc["condition_ids"] == test.ids
    scores = {m: np.array(sc[m], float) for m in METHODS}
    cmax = np.stack([md.contingency_max(test.loading[j], test.converged[j]) for j in range(len(test.ids))])
    pos = test.converged & (cmax > LABEL_THRESHOLD)
    # consistency with the frozen evaluation before plotting
    for m in METHODS:
        c, t = ev.per_condition_caught(scores[m], pos, ev.BUDGETS[ev.PRIMARY])
        assert abs(c.sum() / t.sum() - fe["label_1.001"]["methods"][m]["recall@50"]) < 1e-12, m
    recall_vs_budget(fe, scores, pos)
    differences(fe)
    latency(tm)
    threshold_mode(fe, pos.size)
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
