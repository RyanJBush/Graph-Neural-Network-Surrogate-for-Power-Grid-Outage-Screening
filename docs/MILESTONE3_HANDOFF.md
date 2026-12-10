# Milestone 3 handoff: models, freeze 2 and the locked test evaluation

Prepared for ChatGPT's independent review. Each result is tagged **[V]** or **[A]**:
- **[V]** verified by a check that was actually run; the command or artifact is named.
- **[A]** an assumption, estimate or judgement.

Commitments kept:
- Test labels were opened exactly once, after `freeze-2` was tagged.
- The endpoint (recall@50%, label 1.001) was not changed.
- Nothing was published or pushed.
- The Early Exit repository was not accessed.

## 1. Result

**The primary result is NEGATIVE under the pre-registered F6 rule.**

| Primary endpoint: test recall@50%, label 1.001 | Value |
|---|---|
| GNN-phys | [V] **89.24%** |
| Comparator (proxy, selected on validation) | [V] 87.65% |
| Difference, GNN − comparator | [V] **+1.59 pp**, 95% paired bootstrap CI **[+0.85, +2.39] pp** |
| F6 rule | difference ≥ 2.0 pp **and** CI lower bound > 0 |
| Margin met? | [V] **No** (1.59 < 2.0) |
| CI excludes 0? | [V] Yes |
| `SUCCESS` | [V] **false** (`results/final/final_evaluation.json → F6_primary`) |

What this means:
- [V] The GNN's improvement over the comparator is statistically real but smaller than the 2 pp that was pre-registered as practically meaningful.
- [V] The plain gradient-boosted residual model (GBM-phys) did slightly *better* than the GNN on test: 89.51% vs 89.24%. The GNN − GBM difference is −0.27 pp, CI [−0.57, −0.03]. The graph structure added no recall at this budget.
- [V] Headroom was small. The oracle recall@50% is **90.90%**, because some conditions have more than 89 overloading outages, so no ranking can catch them all. The comparator was 3.25 pp below the oracle. The GNN closed 1.59 pp of that gap (49%), and GBM closed 1.86 pp (57%).
- [A] A 2 pp margin required closing about 62% of the available headroom on test. This is context for the reviewer. It is **not** an argument to re-score the result: the margin was frozen and stays as frozen.

Engineering versus experimental success:
- **Engineering: success.** [V] The full pipeline ran end to end under its gates: freeze checks, B7, hash-verified models, and the one-shot test lock.
- **Experimental: negative on the primary hypothesis.** The secondary results (item 6) show where the learned models do help: AP, and AC calls needed in threshold mode.

## 2. Freeze 2 audit

| Check | Result |
|---|---|
| Tag `freeze-2` | [V] annotated, points to **6487bb7** (`git rev-parse freeze-2^{commit}`) |
| `select_freeze2.py --check` | [V] `FREEZE2 OK`; it hashes code, `uv.lock`, both earlier freeze manifests, 8 model files, normalizer, α and all grid JSONs |
| Earlier freezes | [V] `FREEZE1 OK`, `FREEZE1A OK`; tags `freeze-1` and `freeze-1a` not moved |
| Tests at freeze 2 | [V] 51 passed (`uv run pytest -q`) |
| `evaluate.py --final` preflight | [V] clean tree, HEAD == `freeze-2`, FREEZE2 OK, no prior final output; `final_evaluation.json` records commit 6487bb7 and the freeze2.json sha256 |
| Test labels before the tag | [V] Not read. `load_split("test")` raises `PermissionError` unless `final=True`, which only `evaluate.py --final` and `timing.py` pass. This is tested in `test_models.py::test_test_split_locked` |

**Pre-freeze fix found by the validation dry run** (deviation 1). The dry run on validation reported a proxy recall of 0.89837. Selection had computed 0.89647 from the stored scores. Cause:
- The recomputed proxy scores differ from the stored ones by about 1e-14 (BLAS noise, already seen in M2).
- That noise flipped the order of near-tied outages.

Fix:
- Scores are rounded to 1e-8 before ranking and thresholding (`evaluation.canon_scores`). Exact ties still go to the lower canonical row (change 21).
- freeze2.json was deleted and regenerated. Selection now recomputes each config's validation recall with the fixed ranking.

Effect:
- [V] Selected GBM and GNN configs are unchanged.
- [V] The comparator's validation recall moved from 0.8965 to 0.8987. The comparator choice is unchanged: proxy still beats DC (0.7122).
- [V] After the fix, the dry-run recalls equal the selection recalls exactly for all four methods.
- The fix was made before freeze 2 and before any test access.

## 3. Training and selection (train/val only)

α = 43.7949 [V] (`results/m3/alpha.json`; 87,538 positives / 3,833,722 negatives among 3,921,260 training rows).

| Model | Config | Val recall@50% | Val loss | Notes |
|---|---|---|---|---|
| GBM | 0: 31 leaves, lr 0.05 | 92.68% | 9.93e-6 | 353 iterations, 274 s |
| GBM | 1: 31 leaves, lr 0.10 | 92.95% | 8.37e-6 | 256 iterations, 197 s |
| GBM | 2: 63 leaves, lr 0.05 | 93.06% | 8.46e-6 | 251 iterations, 201 s |
| **GBM** | **3: 63 leaves, lr 0.10** | **93.06%** | **7.84e-6** | 190 iterations, 158 s. **Selected** (tie with config 2, lower val loss) |
| GNN | 0: 3 layers, 64 hidden | 90.18% | 1.49e-5 | 34 epochs, best epoch 18 |
| **GNN** | **1: 3 layers, 128 hidden** | **92.72%** | 1.10e-5 | 66 epochs, best epoch 50. **Selected** |
| GNN | 2: 5 layers, 64 hidden | 90.56% | 1.14e-5 | 53 epochs, best epoch 37 |
| GNN | 3: 5 layers, 128 hidden | 90.82% | 1.04e-5 | 66 epochs, best epoch 50 |
| Comparator | DC vs proxy | DC 71.22%, proxy **89.87%** | — | **proxy** selected |

All values [V], from `results/m3/*_cfg*.json` and `freeze2.json`.

Observations:
- [V] The GNN with the lowest validation loss (config 3) was not the one with the best validation recall (config 1). Selection used recall, as frozen.
- [V] On validation, GNN − proxy was **+2.84 pp**, CI [+1.90, +3.78], which would have passed F6. On test it was +1.59 pp. Validation was used for selection and early stopping, so it overstates the effect. The test drop is consistent with that, plus condition-to-condition variance over only 40 conditions [A].
- [V] GBM did not need E5 subsampling: the RAM estimate was 0.68 GB, under the 4 GB limit. Peak private memory was 1.74 GB.

## 4. Test unlock: B7 support

[V] B7 **passes** (`final_evaluation.json → B7`). Raw test support at label 1.001:

| Quantity | Test | Required |
|---|---|---|
| Positive contingencies | 2,956 | ≥ 50 |
| Conditions with a positive | 40 / 40 | ≥ 15 |
| Positive (branch, outage) pairs | 4,890 | ≥ 100 |
| Non-converged outages | 19 (0.27%) | — |

## 5. Primary endpoint

See item 1. Full block: `final_evaluation.json → F6_primary`. B = 2000 paired condition-level bootstrap resamples, seed 2026120905.

## 6. Secondary results (test, label 1.001 unless stated)

**Contingency ranking**, all [V]:

| Method | Recall@10% | Recall@20% | Recall@50% | Missed@50% | Precision@50% | AP |
|---|---|---|---|---|---|---|
| Oracle | 24.36% | 46.62% | 90.90% | — | — | — |
| DC | 23.71% | 41.14% | 69.22% | 910 | 57.78% | 0.703 |
| Proxy (comparator) | 23.71% | 45.74% | 87.65% | 365 | 73.17% | 0.980 |
| GBM-phys | 23.71% | 45.94% | **89.51%** | **310** | **74.72%** | **0.996** |
| GNN-phys | 23.71% | 45.94% | 89.24% | 318 | 74.50% | 0.995 |

Recall@10% is identical for every method. At 18 calls per condition, every method fills its budget with true positives, and the oracle is only 0.65 pp higher.

**F6 secondaries**, both [V]:
- GBM − comparator: **+1.86 pp**, CI [+0.96, +2.85]. Margin not met. `SUCCESS` false.
- GNN − GBM: **−0.27 pp**, CI [−0.57, −0.03]. GBM is slightly better. `SUCCESS` false.

**AC calls to reach full recall**, summed over 40 conditions out of 7,080 outages, all [V]:

| Method | AC calls |
|---|---|
| DC | 6,407 |
| Proxy | 4,908 |
| GNN | 4,158 |
| GBM | **3,778** (−23% vs proxy) |

**Threshold mode** (τ fixed on validation for 99% recall), all [V]:

| Method | Test recall | AC calls |
|---|---|---|
| Proxy | 99.12% | 6,500 |
| GNN | 98.78% | 3,312 |
| GBM | 98.88% | **3,112** |

The learned models need about **half** the AC verifications at about the same recall. That is the most practically useful finding here. They land slightly below the 99% target on test (98.8–98.9%), and the proxy lands slightly above it.

**Sensitivity label 1.05**, all [V]:
- Recall@50%: GBM 100%, GNN 100%, proxy 99.66%, DC 86.47%.
- AP: GNN 0.9998, GBM 0.9993, proxy 0.9938.

**Strata, recall@50%, GNN vs proxy**, all [V]. g tertiles come from training data.

| Stratum | GNN | Proxy |
|---|---|---|
| Line outages | 88.05% | 86.43% |
| Transformer outages | 100% | 98.64% |
| g tertile 0 | 98.31% | 97.13% |
| g tertile 1 | 91.41% | 88.09% |
| g tertile 2 (most stressed) | 85.02% | 84.04% |

The gain is smallest in the most stressed conditions.

**Non-converged outages:** [V] all 19 rank inside the 50% budget for every method. Precision counts only converged outages, as frozen.

## 7. Timing (F4)

[V] Source: `results/final/timing.json`. Setup:
- Single-threaded: OMP, MKL and OPENBLAS at 1, torch at 1 thread.
- 3 warm-up conditions, then 40 timed test conditions.
- Each base state was rebuilt via OPF and matches the stored one (max difference 0.0).

Seconds per condition:

| Method | Features (median) | Screening (median) | AC verify top 89 (median) | End to end, median | End to end, p95 |
|---|---|---|---|---|---|
| DC | 0.0003 | 0.0001 | 1.68 | 1.68 | 5.16 |
| Proxy | <0.0001 | 0.0004 | 1.66 | 1.66 | 4.96 |
| GBM-phys | 0.017 | 0.148 | 1.66 | 1.82 | 6.37 |
| GNN-phys | 0.016 | 0.304 | 1.64 | 1.96 | 5.90 |
| Exhaustive AC (177 outages) | — | — | — | **3.09** | 9.52 |

Reusable preprocessing, done once:
- Static build including LODF and hops: 0.010 s.
- Model load: GBM 0.24 s, GNN 0.05 s.

Reading [A]:
- Every top-89 screen is about 1.6–1.9× faster than exhaustive AC.
- AC verification dominates. The learned screening step adds 0.15–0.30 s per condition, so GBM and GNN are about 0.16–0.30 s slower end to end than the proxy at the same budget.
- Their speed advantage only appears in threshold mode, where they need about half the AC calls (item 6). Threshold mode was not timed separately.
- Absolute times vary run to run with laptop power state. For example, the validation dry run measured about 5 s for AC verification. Ratios within one run are more reliable than absolute values.

## 8. Runtime, memory and time accounting

All on the laptop (i7-14650HX, 15.7 GB RAM, Windows 11, CPU only). No remote hardware.

| Stage | Measured |
|---|---|
| GBM fits (4 configs, 8 threads) | [V] 830 s total (158–274 s each) |
| GNN training, compute time excluding sleep and stalls | [V] 27,571 s summed over 4 configs: 3,603 / 8,162 / 2,884 / 13,922 s. Two lanes ran in parallel at 4 threads each |
| GNN peak working set | [V] 830–1,132 MB per process |
| GBM peak | [V] 5.0 GB working set, including memory-mapped pages; 1.74 GB private |
| Test evaluation (`--final`) | [V] about 1 min (16:35:20 → 16:36:16 EST) |

**Interruptions** [V]:
- The laptop slept from about 20:23 to 11:10 EST. One epoch per running config logged about 54,400 s.
- It ran on battery twice. Throttling to the efficiency cores slowed epochs 3–5×.
- A 48-minute stall before 16:20 logged one epoch at 2,949 s.

These change wall time, not results. [A] Arithmetic does not depend on CPU frequency. Every model is hash-pinned at freeze 2.

**Time accounting**:
- [V] Milestone 3 began at 19:35 EST on 9 December (transcript timestamp). The test evaluation finished at 16:36 EST on 10 December, so about 21 h of wall clock, of which about 15 h was the laptop asleep.
- [A] Machine execution was about 5 h of wall time, nearly all of it training.
- [A] Active development was about 1.5–2 h of agent time: code, launch, selection, dry runs, freeze, evaluation and this handoff.
- [A] Cumulative project time is about 3.5 h active plus about 5.5 h execution, against the 30 h cap. Counted as wall clock, Milestones 0–3 come to about 23 h, because of the overnight sleep. The reviewer should decide which measure the cap means.

## 9. Deviations and limitations

1. **Ranking fix before freeze 2** (item 2): scores rounded to 1e-8. It was found on validation, applied before the tag and before test access, and selection was recomputed.
2. **GNN input drops the `is_reverse` column** of `features.graph()`, so the E4 reversal-invariance test holds by construction. Tested in `test_models.py`.
3. **HGB Huber loss uses a `HuberLoss(delta=0.05)` instance.** This is private sklearn API; sklearn has no `'huber'` string loss. A unit test confirms HGB uses the instance unchanged.
4. **GBM features are float64 memory maps, with no E5 subsampling.** The estimate was under the limit; the code asserts it.
5. **Extra tag `m3-pretrain`** (41b669e) pins the training code before any validation result. It is not a protocol freeze.
6. **Training thread counts** (GBM 8, GNN 4) differ from the single-thread timing setting. [A] This may change training at floating-point level between machines. Results here are tied to the hashed model files.
7. **Validation optimism:** validation drove both early stopping and selection (item 3).
8. **Only 40 test conditions.** CIs are condition-level, and the primary CI is about 1.5 pp wide.

## 10. Git status

| Ref | Commit |
|---|---|
| `freeze-1` | efc9c26 (unchanged) |
| `freeze-1a` | b86afa4 (unchanged) |
| `m3-pretrain` | 41b669e |
| `freeze-2` | **6487bb7**: selection, models, scripts, dry runs |
| branch `milestone-3` HEAD | the commit adding `results/final/` and this file (`git log -1 milestone-3`) |

- No remote. Nothing pushed.
- `data/generated/` (dataset and model cache) is git-ignored and identified by manifest hashes.

## 11. Decisions for the reviewer

1. Accept the pre-freeze ranking fix (deviation 1) as legitimate. It was found and fixed on validation only.
2. Accept the result classification: **negative on the primary endpoint**. The improvement is real but below the margin.
3. Choose the write-up framing:
   - Option (a): report it as a negative result with useful secondaries, namely about 50% fewer AC calls in threshold mode, and GBM ≥ GNN.
   - Option (b): stop here.
   - Any re-run with a new margin, endpoint or test set would be a new, separately pre-registered experiment. It cannot be a revision of this one.
