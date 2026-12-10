# Milestone 2 handoff — main dataset (case118, protocol v1.2)

Prepared for ChatGPT's independent review. Every result is tagged **[V]** (verified by a check that was
actually run, with command or artifact named) or **[A]** (assumption, estimate or judgement). No models were
trained, no method was scored on any split, the test labels were never summarized, the endpoint was not
changed, nothing was published, and the Early Exit repository was not accessed.

## 1. Executive summary and GO/NO-GO

**Recommendation: GO for Milestone 3**, which covers freeze 2, then training, then the locked evaluation.
Two process deviations are disclosed below. Neither changes the protocol, the sampled conditions or any label.

- [V] 200 of 200 sampled conditions accepted (0 rejected). Split 120/40/40 is condition-level, disjoint and reproducible from salt `gridscreen-freeze1-split-v1`.
- [V] Integrity gate `scripts/check_dataset.py`: **27/27 checks pass**, 0 fail. The B7 test-support check is deferred by protocol (`results/main/dataset_integrity.json`).
- [V] Independent π-model feasibility on all 200 base states: worst loading 1.0000009 (limit 1.001), voltage, generator P and angle violations 0.
- [V] Reproducibility: 3 train/val conditions regenerated in a fresh process, in reverse order, are **bitwise identical** when run with the same single-thread BLAS setting as generation.
- [V] 44 tests pass. `FREEZE1 OK` and `FREEZE1A OK`.
- Deviation 1, a gap in the freeze-1 code. The main driver, split, feature builder, A8 `DUPLICATE` check and B9 base-state capture were not yet written. They were written **before any main data existed**, committed and tagged `freeze-1a` (b86afa4). `freeze-1` was neither moved nor amended.
- Deviation 2, a crash after the data was written. Generation completed all 200 conditions, then crashed while deleting staging files (Windows file lock). `scripts/finalize_main.py` completed only the cleanup and the manifest, and regenerated nothing (item 5).

## 2. Freeze audit (step 1)

| Check | Result |
|---|---|
| HEAD / tag `freeze-1` | [V] efc9c261c89af272644ceecc7b92bb30ec0bc039; annotated tag points to it; tree was clean |
| `make_freeze.py --check` | [V] `FREEZE1 OK` (15 files + config) |
| Tests at freeze-1 | [V] 36 passed |
| Clean clone at `freeze-1` | [V] `sha256sum -c` OK for the 3 benchmark files; `--check` in the clone gives FREEZE1 OK (line endings preserved by `.gitattributes * -text`) |
| Recall@50% consistency | [V] F1, F6, E5, E6 and B8 all use recall at 89/177; change-log rows 20 and 22 (20%) are explicitly superseded by row 31 |
| Constants vs protocol | [V] seed 2026120902, salt, thresholds 1.001/1.05, ACCEPT (1.001, 0.005 pu, 1 MW), policy A, 120/40/40; now also unit-tested (`tests/unit/test_dataset_split.py::test_constants_match_freeze1`) |
| Pilot isolation | [V] different root seed, `-main-` ids, separate directories; main load vectors are ≥ 6.26 MW (max-abs) from all 20 pilot vectors |
| sklearn random validation split | [V] `test_sklearn_grouped_validation_disables_random_split`: passing `X_val/y_val` makes `n_iter_`, `validation_score_` and predictions independent of `random_state`; the default `early_stopping='auto'` on > 10k rows does vary with the seed |
| Generation code pinned | **Gap found.** Fixed via `freeze-1a` before generation (below) |

**Gap and handling.** At freeze-1 the committed code implemented protocol components A–B6, but not the
driver, split, features or two A8/B9 details. I judged this an implementation gap, not a defect in the frozen
protocol: none of the missing items changes the protocol text, a constant or a threshold. They were written to
the frozen specification and pinned before any main condition was sampled:

- `freeze-1a` = commit **b86afa4** (parent efc9c26). `freeze1a.json` hashes the 7 new files and re-hashes all
  15 freeze-1 files (22 total). `freeze1.json` is byte-identical to the tagged version.
- `make_freeze.py --check` now verifies the files recorded in each manifest and lists later additions
  (`dataset.py` and `features.py`) separately. Previously it would have reported any new `src/` file as CHANGED.
- One design choice was made before the tag: the outage-injection Q convention in `features.py`. P follows
  the LODF convention (+P_k,from at the from-bus, −P_k,from at the to-bus). Q uses the removed branch's actual
  terminal draws (+Q_k,from, +Q_k,to). It is unit-tested.
- [V] `generate_main.py` preflight requires a clean tree and both freeze checks to pass. It refused once, so
  the guard works (deviation 3, item 14).

**Reviewer decision requested:** accept `freeze-1a` as a legitimate pre-generation pin. The alternative is to
treat it as a protocol deviation that needs a different remedy.

## 3. Generation results

Command: `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 uv run python scripts/generate_main.py`
at clean `freeze-1a` (b86afa4). Single worker. Log: `results/main/generation_log.txt` (status lines only).

- [V] Indices 0–199 sampled with `SeedSequence(2026120902, spawn_key=(i,))`. Each was accepted on first
  sampling; the 400-condition stop-and-report cap was not reached.
- [V] For every accepted condition the base state was re-solved and compared with the accepted base. Worst
  max-abs loading difference: 5.9e-8, against a stop threshold of 1e-6.
- [V] Non-converged single-outage AC solutions: **73 of 35,400 (0.21%)**. Each is stored as NaN loading,
  `converged=False`, `attempts=0`, never dropped. Train 44, val 10, test 19 (test: count only, from the gate).
- [V] Retry stage reached in train+val among converged outages: first try 28,264; flat start (3rd) 2.

## 4. Accepted and rejected counts

| Reason | Count |
|---|---|
| ACCEPTED | 200 |
| OPF_FAIL / OPF_AUDIT_FAIL / PF_FAIL / PRE_OVERLOAD / VOLTAGE / SLACK_LIMIT / DUPLICATE | 0 each |

- [V] Every sampled condition has a row in `conditions.parquet`: id, index, g, region factors, status, reason,
  OPF cost, audit fields, base fields, timings and peak RSS.
- [V] Acceptance is 100%, well above the 70% B8 trigger, so the g range was not adjusted.

## 5. Simulator failures and handling

- [V] **Outage non-convergence:** 73 cases, handled as in item 3. They are excluded from labels by protocol
  (no convergence oracle) and kept as records.
- [V] **Generation crash (deviation 2).** The run wrote all split files and verified them element-wise
  against all 200 staging shards. It then failed in `shutil.rmtree(_staging)` with `PermissionError
  [WinError 32]`: `np.load` handles were still open, which Windows does not allow to be deleted.
  - Shards 0000–0005 had already been deleted. The manifest was not written.
  - `scripts/finalize_main.py` (no simulation code) then:
    1. re-verified the split files against the 194 remaining shards (all equal);
    2. deleted `_staging`, which held test labels outside `test_locked/`;
    3. wrote the manifest, recording the error and the recovery in `provenance.recovery`.
  - Nothing was regenerated, resampled or dropped.
- [A] Limitation: `finalize_main.py` was run before it was committed. It is committed now, unchanged since
  it ran. Its manifest records `finalize_commit` = b86afa4, the HEAD at that time.

## 6. Schemas and dimensions

Layout (`data/generated/main/`, git-ignored, 21 MB):

| File | Content |
|---|---|
| `{train,val,test}/base_state.npz` | `condition_ids` plus 14 BASE_KEYS: vm, va_deg (118), p/q_load, p/q_gen_bus (118), gen_p, gen_q, gen_vm (54), sf, st (186 complex MVA), base_loading (186), score_dc, score_proxy (177) |
| `{train,val}/labels.npz`, `test_locked/labels_test.npz` | `loading_post` float32 (n, 186, 177), NaN on the outaged branch and on non-converged outages; `converged`, `attempts` (n, 177); post-outage voltage, generator-Q and slack summaries (n, 177) |
| `conditions.parquet` | all sampled conditions, including rejects (none occurred) |
| `splits.json` | salt, derived seed, counts, sorted ids per split |
| `canonical_branches.parquet`, `outage_rows.npy` | branch order (186); 177 eligible outage rows (9 bridges excluded) |
| `manifest.json` | provenance, config, package versions, SHA-256 of all 10 other files |

Feature builder (`src/gridscreen/features.py`), checked on 2 conditions per split:
- [V] GBM: 177 × 185 = 32,745 rows per condition, 100 features, all finite.
- [V] GNN: 118 nodes × 21 features; 370 directed edges × 18 features. The outaged branch is excluded.
  Reverse edges swap terminal P/Q (tested; not negated).

## 7. Split integrity

- [V] Counts are exactly 120/40/40. Splits are pairwise disjoint, their union equals the accepted set, and
  `assign_splits` recomputed from the salt reproduces `splits.json` exactly.
- [V] The ids inside each npz file match `splits.json` in order. Test labels exist only in
  `test_locked/labels_test.npz`; no test label is in `test/` or `_staging/`.
- [V] No duplicates: the minimum pairwise max-abs load difference is 6.16 MW, against a duplicate tolerance
  of 1e-6 MW.
- Diagnostic only, not a decision rule: the median nearest-neighbour distance in load space is
  train-to-train 10.40 MW and test-to-train 10.05 MW. Test is therefore not closer to train than train is to
  itself.

## 8. Leakage verification

- [V] **Firewall test.** `features.py` imports only numpy, networkx, dataclasses, `benchmark` and `lodf`.
  - It contains no file I/O and does not reference `loading_post`, `converged`, `test_locked` or LABEL_KEYS
    (AST and token checks in both the gate and the tests).
  - BASE_INPUTS ⊆ BASE_KEYS, and BASE_KEYS ∩ LABEL_KEYS = ∅. No base_state file contains a label key.
- [V] Baseline scores (DC, proxy) are pure functions of the stored base state. Recomputing them from the
  features module matches the stored values to 2.7e-14.
- [V] Post-contingency quantities appear only in label files. The feature path never sees convergence
  outcomes, so there is no convergence oracle.
- [V] Test policy: test labels were opened only by the gate's validity checks (shape, NaN mask, finiteness,
  convergence consistency), which emit pass/fail and counts. No test prevalence, distribution or score was
  computed. B7 support is **deferred** to the final locked evaluation, as PROTOCOL B7 requires.

## 9. Reproducibility

`scripts/repro_check.py` regenerates fixed picks in a fresh process, in reverse index order, and compares them
with the stored data. The picks are the lowest-index train condition, the lowest-index val condition and the
highest-index train condition (0000, 0007, 0199). There was no rejected condition to include.

| Setting | loading_post, converged, base state, OPF cost, status | DC/proxy scores |
|---|---|---|
| Single-thread BLAS, as in generation | [V] bitwise equal | [V] bitwise equal → **REPRO PASS** |
| Default multi-thread BLAS | [V] bitwise equal | differ by ≤ 9.5e-15 (`results/main/repro_check_default_threads.json`) |

- [V] Cause: the DC/proxy scores go through dense LODF matrix products, and the BLAS thread count changes
  their rounding. The AC labels use sparse NR and are unaffected.
- [A] The rounding differences are ~10⁻¹⁴, so they cannot change a ranking at practical tolerance.
- **Recommendation:** run all later stages with the three thread variables set to 1, and record them in each
  manifest. The dataset manifest does not record them; this handoff and the log command do.
- [V] Clean-clone hash check at `freeze-1`: see item 2.

Independent verification: see item 12.

## 10. Manifest and SHA-256

The manifest is `data/generated/main/manifest.json`, with a byte-identical copy at
`results/main/dataset_manifest.json` (committed). Hashes:

| File | SHA-256 |
|---|---|
| see `results/main/dataset_manifest.json` → `artifacts_sha256` | 10 files, [V] all match on disk (`artifact_hashes` check, no unlisted files) |

Provenance recorded:
- generating commit b86afa4 (`freeze-1a`), clean tree;
- PGLib commit and benchmark hashes; seeds; thresholds; load model; acceptance; OPF kwargs;
- package versions: pandapower 3.5.6, numpy 2.4.6, scipy 1.18.1, pandas 2.3.3, networkx 3.7, numba 0.66.0,
  matpowercaseframes 2.1.1, pyarrow 26.0.1; Python 3.12.5;
- the recovery record (item 5).

## 11. Train/val descriptive statistics (no test, no methods)

Source: `results/main/trainval_descriptives.json`.

| | Train (120) | Val (40) |
|---|---|---|
| g p10 / p50 / p90 | 0.879 / 0.976 / 1.063 | 0.873 / 0.958 / 1.067 |
| Base max loading | 1.000 (OPF binds every condition) | 1.000 |
| Binding branches (≥ 0.999) per condition, median (max) | 2 (3) | 1 (3) |
| Converged outages | 21,196 | 7,070 |
| **Positives at 1.001** | 8,533 (**40.3%**) | 2,637 (**37.3%**) |
| Positives per condition, min / median / max | 26 / 90 / 111 | 28 / 54 / 109 |
| Conditions with ≥ 1 positive | 120 | 40 |
| Positives at 1.05 (sensitivity) | 3,428 (16.2%) | 1,081 (15.3%) |
| Positives by outage type (line / trafo), 1.001 | 7,647 / 886 | 2,353 / 284 |
| Post-outage max loading, p10 / p50 / p90 / p99 | 1.000 / 1.0001 / 1.112 / 1.794 | 1.000 / 1.0000 / 1.108 / 1.763 |

Observations for the reviewer:
- [V] **Near-threshold mass.** 58% (train) and 60% (val) of contingencies have a post-outage maximum in
  (0.999, 1.001]. The OPF-binding branch stays near 1.0, so these are labelled negative.
  - 5.6% (train) and 5.2% (val) lie within ±0.0005 of 1.001.
  - Labels are numerically stable (bitwise repro, NR tolerance 1e-8 MVA), but positives near 1.001 are
    physically marginal. This is why the 1.05 sensitivity label matters.
- [V] **Budget headroom.** Prevalence (40.3%) is below the 50.28% budget, so the B8 budget rule needs no
  action. Some conditions have more positives (up to 111) than the 89-call budget, so oracle micro recall
  will be below 100%, as in the pilot (94.9%).
- [V] **Voltage violations.** In about 49% (train) and 51% (val) of converged outages at least one bus
  exceeds Vmax. The labels are MVA loading only, per protocol. Stored as `post_n_v_high`, not used.
- [V] Slack Q violations after the outage: 655 (train) and 115 (val) outages. The slack has unlimited Q in
  the AC PF (pandapower `enforce_q_lims` excludes the ref gen). Recorded, not used.

## 12. Updated tests and independent verification

- [V] **44 passed** (`uv run pytest -q`, 22 s), up from 36. New tests:
  - `tests/unit/test_dataset_split.py`: constants vs `freeze1.json`; deterministic, disjoint,
    order-free split; salt sensitivity; key disjointness; sklearn validation behaviour.
  - `tests/integration/test_features_dataset.py`: uses a pilot-seed condition, never a main one. Covers the
    base re-solve, feature dimensions, scores, reverse-edge swap, injection conservation and the firewall.
- [V] Gate (`check_dataset.py`) and repro (`repro_check.py`) are scripts with JSON outputs under `results/main/`.
- Independent check by a separate read-only verifier agent: **9/9 claims PASS** [V]. A separate read-only verifier agent independently re-ran the tag/commit checks, both freeze checks, the 44 tests, the gate (27 PASS, 0 FAIL) and the single-thread repro (PASS). It recomputed all 10 artifact SHA-256s with `sha256sum` (0 mismatches, none unlisted), confirmed that the committed manifest copy is byte-identical, and checked split isolation (no test labels outside `test_locked/`, no `_staging/`), the firewall (no label keys in any base_state file) and pilot isolation. It did not load the test labels; it only hashed them. Its caveat: the repro comparison logic is the repo's own script and was rerun, not re-audited.

## 13. Runtime and memory

All measurements are on the laptop (i7-14650HX, 16 GB RAM, Windows 11); no remote hardware was used.

| Stage | Measured |
|---|---|
| Generation, sum of per-condition time | [V] 725 s (mean 3.63 s, min 2.87, max 5.69): OPF 73 s, base PF 5 s, 177 AC outages 643 s, DC/proxy screening 0.2 s, base capture 3 s |
| Generation wall clock | [V] ≈ 12.5 min (log) |
| Peak RSS (generation) | [V] 303 MB |
| Integrity gate | [V] 6.1 s |
| Repro check | [V] ≈ 30 s per run (2 runs) |
| Dataset on disk | [V] 21 MB compressed (train labels 11.3 MB) |

Time accounting:
- [V] Milestone 2 ran from 00:04 to about 00:40 UTC (transcript timestamps), roughly 0.6 h wall clock.
- [V] Machine execution was about 15 min of that.
- [A] Active development was about 0.35 h, all agent time, overlapping the runs.
- [A] Cumulative project time is below 2 h of the 30 h cap.

**Next-milestone memory risk** [A, arithmetic]:
- The full GBM training matrix is 120 × 32,745 rows × 100 float32, about **1.57 GB**. Validation adds 0.52 GB.
- RAM available now is 2.7 GB of 15.7 GB.
- Mitigation, to be fixed in freeze 2:
  - build features per condition into a float32 memmap;
  - close other applications or use a deterministic row subsample of the training set, fixed before training;
  - set HGB `max_bins` default and use `X_val` as above.

## 14. Deviations and limitations

1. **`freeze-1a`** (item 2). Pre-generation code was pinned in a second tag; `freeze-1` is untouched.
   Reviewer decision requested.
2. **Generation crash and finalize step** (item 5). No data regenerated. `finalize_main.py` ran before it was
   committed.
3. **First launch refused.** The preflight found untracked `results/main/` and refused; no condition was
   sampled. The relaunch wrote its log outside the repo. Only one data-producing run exists.
4. **BLAS thread dependence of baseline scores** at 1e-14 (item 9). The thread setting is not in the
   dataset manifest.
5. **B7 test support not evaluated** (deferred by protocol). The pilot and train/val support suggest it is
   very unlikely to fail [A].
6. **Test counts reported.** The gate shows the number of non-converged test outages (19). This is a
   simulator-failure count, not a label statistic. The reviewer may judge whether even this should be
   suppressed in future.
7. Features are validated for dimensions, firewall and score equivalence only. Their predictive value is
   untested by design.
8. `MAX_SAMPLED = 400` is a stop-and-report cap; it does not change N. Not reached.
9. Protocol wording: "B2 Policy A (selected for pilot)" should read "(selected)". Not edited, because the
   protocol is frozen.

## 15. Git status and commit IDs

| Ref | Commit |
|---|---|
| `master`, tag `freeze-1` | efc9c261c89af272644ceecc7b92bb30ec0bc039 (unchanged) |
| branch `milestone-2`, tag `freeze-1a` | b86afa439393cc634c1005ab078cde56eda31770 (generation code) |
| branch `milestone-2` HEAD | the commit that adds this handoff (`git log -1 milestone-2`): finalize/descriptives scripts, `results/main/`, this file |

- No remote. Nothing pushed or published.
- `data/generated/` is git-ignored; it is identified by its manifest hashes, and the manifest is committed.

## 16. Recommended next milestone (Milestone 3)

1. Write the model and evaluation code: GBM-phys, GNN-phys, the comparator selection rule and the statistics
   (F6, grouped bootstrap). Fix the hyperparameter grids and the memory plan.
   - Validation-only selection on recall@50%.
   - Thread variables pinned to 1.
2. **Freeze 2**: hash that code and configuration in `freeze2.json`, commit and tag, before any model sees
   validation labels.
3. Train and select on train/val only.
4. Open `test_locked/` once: run B7 support, then the primary endpoint and secondaries.
5. Report the result as positive, negative or inconclusive.

Estimate [A]: 6–9 active hours, plus about 1–2 h of CPU and GPU training time on the laptop.
