# Graph Neural Network Surrogate for Power-Grid Outage Screening

A pre-registered experiment. The question is whether a physics-assisted graph neural network (GNN) can rank
N-1 branch outages on the IEEE 118-bus system better than conventional screening. "Better" means catching
more of the outages that truly overload a branch, under a fixed budget of full AC power-flow checks.

> **Main result: negative on the primary endpoint.**
> - The GNN caught **89.24%** of overloading outages within the budget. The pre-selected comparator (an AC-informed LODF proxy) caught **87.65%**.
> - The difference is **+1.59 percentage points**, 95% CI **[+0.85, +2.39]** (paired, grouped bootstrap over test conditions).
> - The pre-registered success rule required a gain of **at least 2 pp** *and* a CI above zero. The CI is above zero, but the gain is below 2 pp, so **the success criterion was missed**.
> - A simpler physics-assisted gradient-boosting model (**GBM-phys, 89.51%**) did **slightly better than the GNN**: −0.27 pp, CI [−0.57, −0.03].
> - The evidence supports a benefit from *learned residual correction* of a physics proxy. It does **not** show any added value from the *graph* structure.

| | |
|---|---|
| Benchmark | PGLib-OPF v23.07 `pglib_opf_case118_ieee` (118 buses, 186 branches, 177 non-bridge outages) |
| Reference | Full AC power flow (pandapower Newton–Raphson) per outage |
| Data | 200 sampled operating conditions → 35,400 contingencies; split by condition 120 / 40 / 40 |
| Status | Complete. Protocol frozen before data generation (`freeze-1`, `freeze-1a`) and before the test set was opened (`freeze-2`) |

All numbers below come from a single CPU-only laptop and a simulated benchmark. They say nothing about
real-grid reliability or deployment readiness (see [Limitations](#limitations)).

---

## 1. The problem

After any single branch outage (N-1), operators must know which remaining branches would be overloaded.
Exact AC power flow for every outage is the reference, but each solve costs time. Screening ranks the
outages so that AC verification can start with the most dangerous ones. The question is therefore a
**ranking** one: with a budget of *b* AC checks per operating condition, what fraction of truly overloading
outages is caught?

- **Label.** An outage is a positive when its AC solution converges and some monitored branch exceeds
  **1.001 × its MVA rating** (A5). The sensitivity analysis uses 1.05.
- **Overload measure.** MVA loading is max(|S_from|, |S_to|) / rateA at both terminals. pandapower's
  current-based `loading_percent` is not used.
- **Primary budget.** 89 of 177 outages per condition (50%).

## 2. Methods

| Method | What it is |
|---|---|
| **Exhaustive AC** | Solve all 177 outages: the reference, and the timing ceiling |
| **DC / LODF** | Own dense LODF on raw MATPOWER data, cross-checked against pandapower (≤ 7e-14). Score = max over monitored branches of \|f_l + LODF_lk · f_k\| / rateA_l, using DC base flows |
| **AC-informed proxy** | LODF applied to the *pre-outage AC* terminal flows. This conventional screen is much stronger than pure DC |
| **GBM-phys** | `HistGradientBoostingRegressor` predicting the residual *(post-outage loading − proxy)* for every (branch, outage) pair from pre-outage and static features (Huber loss δ = 0.05, overload-weighted) |
| **GNN-phys** | Residual GINEConv message-passing network on the grid graph. Each branch is two directed edges carrying swapped terminal features. Its edge head is symmetric in the two terminals, which makes it invariant to branch reversal (unit-tested). Predicts the same residual as GBM-phys |

Contingency score = maximum predicted post-outage loading over monitored branches. Ranking breaks exact
ties by the lower canonical outage index. Scores are rounded to 1e-8 before ranking, so floating-point noise
cannot decide near-ties (see the freeze 2 notes in
[docs/MILESTONE3_HANDOFF.md](docs/MILESTONE3_HANDOFF.md)).

**Comparator.** The better of DC/LODF and the proxy on *validation* recall@50%. The proxy won, 89.87% against
71.22%, so every "comparator" below means the AC-informed proxy.

## 3. Data generation and splits

The full specification is in [docs/PROTOCOL.md](docs/PROTOCOL.md).

1. **Load.** Each condition scales load by P_b = P_b⁰ · g · r_region · ε_b. The scale g ~ U[0.85, 1.10]; regional and per-bus factors are lognormal/normal (σ = 0.05), with constant power factor.
2. **Dispatch.** AC-OPF with PGLib costs and limits (pandapower/PIPS). An independent π-model audit follows, then an AC power flow with reactive limits. Base states that are overloaded, out of voltage limits or duplicates are rejected.
3. **Contingencies.** 177 non-bridge outages per condition; the 9 bridge branches are monitored but never outaged. Each outage is solved by Newton–Raphson with a warm-start → DC → flat retry chain.
   - Outages that never converge are recorded as `NONCONVERGED`: 19 of 7,080 test outages. They are never positives, but they still occupy ranking slots.
   - Islanding is avoided by construction: bridges are excluded, and a check asserts that no bus loses supply.
4. **Splits.** 200 accepted conditions (0 rejected) are split **by condition**, so no condition contributes to two splits: train 120, validation 40, test 40.
   - The split is reproducible from a hashed salt.
   - Test labels sit in a separate `test_locked/` file that the code refuses to read except in the final evaluation.

Training uses 3.92 M (branch, outage) rows. All normalisation statistics and the overload weight
(α = 43.79) come from training data only.

## 4. Protocol and leakage controls

| Stage | Commit / tag | What was frozen |
|---|---|---|
| Freeze 1 | `efc9c26` / `freeze-1` | Protocol v1.2, simulator, load model, dispatch, seeds, N, split salt, endpoint (recall@50%, label 1.001, 2 pp + CI rule) |
| Freeze 1a | `b86afa4` / `freeze-1a` | Generation driver, split and feature code, pinned **before** any main data existed |
| Dataset | `6f90cde` | 200 conditions generated at `freeze-1a`; integrity gate passed 27/27 |
| Pre-training | `41b669e` / `m3-pretrain` | Model and training code, before any validation result |
| Freeze 2 | `6487bb7` / `freeze-2` | Selected models (SHA-256), comparator, validation thresholds, evaluation code |
| Final | `b51179e` | Test set opened **once**, by `evaluate.py --final`. Its preflight requires a clean tree, HEAD = `freeze-2` and matching hashes |

Further controls:
- **Model selection, on validation only.** Four configs per model, chosen in advance, were all trained and reported (item 6). The selected models are GBM config 3 (63 leaves, learning rate 0.1) and GNN config 1 (3 layers, 128 hidden).
- **How the 50% budget was chosen.** On separate *pilot* data (different seed, never used for training or testing), the original 20% budget left a perfect ranker only 1.16 pp above the proxy. Under that budget the 2 pp rule could never pass. The budget was moved to 50% *before* freeze 1, and the change is logged in the protocol.

## 5. Results (test set: 40 conditions, 2,956 overloading outages)

![Recall vs budget](docs/figures/recall_vs_budget.png)

**Contingency recall and absolute misses** (label 1.001):

| Method | Recall@10% (18) | Recall@20% (36) | **Recall@50% (89)** | Missed @50% | Precision @50% | AP |
|---|---|---|---|---|---|---|
| Oracle (perfect ranking) | 24.36% | 46.62% | **90.90%** | 269 | — | — |
| DC / LODF | 23.71% | 41.14% | 69.22% | 910 | 57.8% | 0.703 |
| Proxy (comparator) | 23.71% | 45.74% | 87.65% | 365 | 73.2% | 0.980 |
| GBM-phys | 23.71% | 45.94% | **89.51%** | **310** | 74.7% | 0.996 |
| GNN-phys | 23.71% | 45.94% | 89.24% | 318 | 74.5% | 0.995 |

Reading the table:
- **Oracle ceiling.** Many conditions have more than 89 overloading outages, so even a perfect ranking reaches only 90.90%. The proxy was 3.25 pp below that ceiling.
  - GNN-phys closed 1.59 pp of the gap (49%), and GBM-phys closed 1.86 pp (57%).
  - The oracle ignores the slots taken by non-converged outages, so it is slightly optimistic.
- **Recall@10% is identical** for all methods. All 19 non-converged outages rank in the top 3 for every method and take up slots, and every remaining slot holds a true positive. So the 10% budget does not separate the methods.

![Paired differences](docs/figures/recall_differences.png)

**Paired comparisons at recall@50%** (B = 2000 grouped bootstrap resamples, seed 2026120905):

| Comparison | Difference | 95% CI | Meets 2 pp + CI rule? |
|---|---|---|---|
| **GNN-phys − comparator (primary)** | **+1.59 pp** | [+0.85, +2.39] | **No** (margin missed) |
| GBM-phys − comparator (residual correction) | +1.86 pp | [+0.96, +2.85] | No (margin missed) |
| GNN-phys − GBM-phys (graph-specific value) | −0.27 pp | [−0.57, −0.03] | No (GBM is better) |

A CI entirely above zero means the improvement is unlikely to be zero. It does *not* mean the improvement
reached the 2 pp that was pre-registered as practically meaningful; that would need a point estimate ≥ 2 pp.

**Sensitivity, label 1.05:**
- Recall@50%: GNN 100%, GBM 100%, proxy 99.66%, DC 86.47%.
- AP: GNN 0.9998, GBM 0.9993, proxy 0.9938.

**Branch level** (pairs predicted above 1.001 vs AC):

| Method | Recall | Precision |
|---|---|---|
| GBM | 97.9% | 97.5% |
| GNN | 96.8% | 96.4% |
| Proxy | 84.2% | 99.4% |

**Strata:** the GNN's gain over the proxy is smallest in the most stressed load tertile: 85.0% against 84.0%.

### AC-call efficiency (secondary)

![Threshold mode](docs/figures/threshold_mode.png)

**Threshold mode** is pre-specified in protocol E6. For each method, a score threshold τ was fixed on
*validation* as the largest τ giving at least 99% validation recall. On test, every outage scoring at least τ
is sent to AC. Test labels play no part in choosing τ; this is a prospective stopping rule calibrated on
held-out validation data.

| Method | AC calls (40 conditions) | Achieved test recall |
|---|---|---|
| Exhaustive | 7,080 | 100% |
| Proxy | 6,500 | 99.12% |
| GNN-phys | 3,312 | 98.78% |
| GBM-phys | **3,112** | 98.88% |

Read this carefully:
- **The learned models are not at an identical recall to the proxy.** They roughly halve the AC calls but land 0.24–0.34 pp *lower* in recall, slightly under the 99% target. The proxy lands slightly over it.
- **Calls are counted per flagged outage and summed over conditions**, including any non-converged outages that score above τ.
- **There is no recall guarantee.** A validation-calibrated threshold gives no guarantee of 99% on new conditions, and none is claimed.
- **The retrospective version is a different metric.** It counts the AC calls needed to reach *100%* recall given the labels (the rank of the last positive): proxy 4,908, GNN 4,158, GBM 3,778. That is a ranking-efficiency analysis, not a stopping policy.

### Runtime

![Latency](docs/figures/latency.png)

Setup: single-threaded CPU (i7-14650HX laptop, all BLAS and torch threads = 1), 3 warm-up conditions,
40 timed test conditions.

| Method | Median seconds per condition, end to end | p95 |
|---|---|---|
| DC / LODF | 1.68 | 5.16 |
| Proxy | 1.66 | 4.96 |
| GBM-phys | 1.82 | 6.37 |
| GNN-phys | 1.96 | 5.90 |
| Exhaustive AC | 3.09 | 9.52 |

At the fixed 89-outage budget, AC verification dominates. The learned screens add 0.15–0.30 s per
condition, so they are *slower* end to end than the proxy. A reduction in AC calls (threshold mode) would
turn into wall-clock savings only in proportion to the AC time saved; threshold mode was not timed
separately. Absolute times vary with laptop power state, so compare methods within one run.

## 6. Training and selection (validation only)

| Model | Configs (all trained) | Validation recall@50% | Selected |
|---|---|---|---|
| GBM-phys | max_leaf_nodes {31, 63} × lr {0.05, 0.1} | 92.68 / 92.95 / 93.06 / 93.06% | 63 leaves, lr 0.1 (tie broken by lower validation loss) |
| GNN-phys | layers {3, 5} × hidden {64, 128} | 90.18 / 92.72 / 90.56 / 90.82% | 3 layers, 128 hidden |

On validation, GNN − proxy was +2.84 pp. That validation set also drove early stopping and selection, so
it overstates the effect. The test result is the one that counts.

## 7. Reproduce

Requirements: [uv](https://docs.astral.sh/uv/), Python 3.12, CPU only. The lock file pins CPU PyTorch.

```powershell
uv sync --locked
```

**Audit the reported results (minutes, no training).** The dataset (21 MB), frozen models, test scores and
per-branch test predictions are committed.

```powershell
uv run python scripts/make_freeze.py --check
uv run python scripts/make_freeze.py --check --generation
uv run python scripts/select_freeze2.py --check
uv run python scripts/verify_results.py
uv run python scripts/demo.py
uv run python scripts/make_figures.py
uv run pytest -q
```

- `verify_results.py` re-derives 106 reported numbers from committed artifacts: recalls, misses, oracle, AC calls, threshold mode and bootstrap CIs. It exits non-zero on any mismatch.
- `demo.py` re-runs the frozen models on one test condition and prints the ranking next to the AC reference. By default it uses the first test condition by ID, chosen by position, not by result. Use `--condition <id>`, `--method {dc,proxy,gbm,gnn}` or `--list` to change it.

**Full re-run from scratch.** Times measured on the laptop above.

| Step | Command | Time |
|---|---|---|
| Generate the dataset | `uv run python scripts/generate_main.py`, with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` set, in a clean checkout of `freeze-1a` with no `data/generated/main` | ≈ 13 min. The generator refuses to overwrite an existing dataset. `scripts/repro_check.py` showed bitwise-identical regeneration of sampled conditions with single-thread BLAS |
| Train GBM-phys | `uv run python scripts/train_gbm.py --configs 0,1,2,3` | ≈ 14 min fit time. Writes a 4.1 GB float64 feature cache in `data/generated/model_cache/` (git-ignored) |
| Train GNN-phys | `uv run python scripts/train_gnn.py --config i --threads 4` for i = 0..3 | ≈ 7.7 CPU-hours in total; two configs were run in parallel |
| Select and freeze | `uv run python scripts/select_freeze2.py` | — |
| Evaluate once | `uv run python scripts/evaluate.py --final` | ≈ 1 min. Refuses unless HEAD is `freeze-2`, the tree is clean and no final results exist |
| Timing | `uv run python scripts/timing.py`, with the three thread variables set to 1 | ≈ 11 min |

Retraining on other hardware or with other thread counts may change model weights at floating-point level. The
committed weights are the ones the results refer to.

## 8. Repository layout

| Path | Contents |
|---|---|
| `src/gridscreen/` | Benchmark parsing, power flow, LODF, dispatch, dataset, features, GBM data, GNN, evaluation |
| `scripts/` | Generation, training, selection, evaluation, timing, verification, demo, figures |
| `data/benchmarks/pglib-v23.07/` | Unmodified PGLib-OPF files (CC BY 4.0) |
| `data/generated/main/` | Generated dataset: base states, AC labels, splits, manifest with SHA-256 hashes |
| `results/models/` | All 8 trained configs and the GNN normalizer |
| `results/m3/` | Training logs, grid results, validation dry runs |
| `results/final/` | `final_evaluation.json`, `test_scores.json`, `test_branch_predictions.npz` (per-branch predictions, float32, shape 40 × 186 × 177 per method, SHA-256 recorded), `timing.json` |
| `docs/` | Protocol, figures and milestone handoffs, including deviations and the evidence audit |

## 9. Limitations

- **One synthetic benchmark.** IEEE 118-bus, 200 sampled operating conditions, N-1 branch outages only. No real operating data, no topology changes beyond single outages, no N-k.
- **Small test set.** 40 test conditions; the CIs are condition-level and about 1.5 pp wide.
- **Little headroom.** The comparator is strong, and the oracle ceiling at the primary budget is 90.90%.
- **Simplified study design.** One seed per configuration and small, pre-specified grids. Ablations were deferred.
- **No mechanism claim.** The GNN's slightly lower recall than GBM-phys is measured, not explained. This study does not establish why; no mechanism such as oversmoothing has been tested.
- **No deployment guarantee.** Threshold mode is calibrated on 40 validation conditions and missed its 99% target slightly on test. Nothing here is a reliability guarantee.
- **Hardware-specific timing.** All timings are from one laptop.
- **Small reporting quirks** (found by the independent audit; neither changes a conclusion):
  - AP is computed on unrounded scores, while ranking uses rounded ones. This changes AP by ≤ 1.6e-4.
  - One branch pair sits at exactly 1.001 in float32, which shifts branch-level recall by about 2e-4.

## 10. Attribution and licence

- **Code:** MIT ([LICENSE](LICENSE)).
- **Benchmark data:** IEEE PES Power Grid Library – OPF (PGLib-OPF) v23.07, CC BY 4.0, derived from the IEEE 118-bus test case (University of Washington Power Systems Test Case Archive). See [NOTICE.md](NOTICE.md).
- **Generated dataset:** `data/generated/main` is derived from that benchmark and carries the same attribution.
- **Tools:** built with pandapower, PyTorch, PyTorch Geometric and scikit-learn. Implementation was assisted by Claude Code; experimental design was reviewed independently.
