# Final evidence audit and closeout (after Milestone 3)

Every statement is tagged:
- **[V]** verified by a check that was run in this closeout; the command or artifact is named.
- **[A]** an assumption, estimate or judgement.

Constraints kept: no retraining, no tuning, no data regeneration, no endpoint or threshold change, no change to
the success criteria, nothing pushed.

## 1. Freezes, commits and chronology

| Ref | Commit | Time (EST) | Check |
|---|---|---|---|
| `freeze-1` | efc9c26 | 12-09 19:01 | [V] tag → commit; `make_freeze.py --check` → `FREEZE1 OK` (15 files) |
| `freeze-1a` | b86afa4 | 12-09 19:12 | [V] `--check --generation` → `FREEZE1A OK` (22 files) |
| Milestone 2 (dataset) | 6f90cde | 12-09 19:31 | [V] manifest provenance = b86afa4, not dirty |
| `m3-pretrain` | 41b669e | 12-09 19:47 | training code, before any validation result |
| `freeze-2` | 6487bb7 | 12-10 16:35:15 | [V] `select_freeze2.py --check` → `FREEZE2 OK` (35 files) |
| Milestone 3 (test) | b51179e | 12-10 16:48 | [V] `final_evaluation.json` records commit 6487bb7 and the freeze2.json SHA-256 |

- [V] Every commit above is an ancestor of b51179e (`git merge-base --is-ancestor`).
- [V] `results/final/final_evaluation.json` was written at 16:36, after the `freeze-2` commit at 16:35:15. `evaluate.py` is byte-identical to its `freeze-2` version.
- [V] The independent auditor (item 3) recomputed SHA-256 for every file in `freeze1.json` (15), `freeze1a.json` (22) and `freeze2.json` (35): all match.

Sequence: generation (12-09 19:12–19:31) → training (19:47 → 12-10 16:24) → validation selection (about 16:25) → validation dry run, rounding fix, reselection (about 16:25–16:33) → `freeze-2` (16:35) → one test evaluation (16:35–16:36) → test timing (16:36–16:47).

## 2. Selection rules and the rounding refinement

**All 8 configurations were trained and evaluated.** [V] `results/m3/gbm_cfg{0..3}.json`, `results/m3/gnn_cfg{0..3}.json` and `freeze2.json → grid_results`.

**Selection used only train and validation data.** [V]
- `select_freeze2.py`, `train_gbm.py` and `train_gnn.py` call `load_split` only for "train" and "val" (grep).
- `load_split("test")` raises `PermissionError` without `final=True`, and only `evaluate.py --final`, `timing.py` and the post-evaluation scripts pass it.
- The comparator is the method with higher validation recall@50%: proxy 89.87% against DC 71.22%.
- The ML configs are chosen by validation recall@50%, with ties broken by validation loss (GBM configs 2 and 3 tie at 93.06%; config 3 has the lower loss).

**The validation dry run never read test labels.** [V]
- In `--dry-run-val` mode, `evaluate.py` loads `md.load_split("val")` in place of test. `preflight()` returns before any test access.
- The dry-run output's `raw_support.test` (2,637 positives) equals the validation count, not the test count (2,956).

**The rounding refinement** (`git diff --ignore-cr-at-eol 41b669e 6487bb7 -- src/gridscreen/evaluation.py`). [V]
- The diff contains exactly these changes:
  - a new `SCORE_DECIMALS = 8` constant;
  - a new `canon_scores()` function;
  - three call sites switched to it: `ranking` (and so `rank_of`, `per_condition_caught`, `calls_to_full_recall` and `contingency_metrics`), `threshold_for_recall` and `threshold_mode`.
  - The rest of the file diff is a CRLF → LF line-ending change.
- **Consistency.** Every method goes through the same `ranking()` and `threshold_mode()`, so the rounding applies identically to DC, proxy, GBM and GNN.
- **Tie-break.** `np.lexsort((arange, -canon_scores))` orders by score descending, then by lower canonical outage index (change 21); NaN is mapped to −inf, so it sorts last. This matches protocol E6.
- **Chronology.** The fix was made after the validation dry run and before `freeze-2`. No test label existed in memory or on screen at that point.
- **Effect.** It did not change either selected ML config: every config's recomputed validation recall equals its training-time value. It moved the comparator's validation recall from 0.8965 to 0.8987, and did not change the comparator choice.
- **Inconsistency found** [V, auditor]. AP (`contingency_metrics`) is computed on *unrounded* scores, while ranking and thresholds use rounded ones. This changes reported AP by at most 1.6e-4 for DC, proxy and GBM, and changes no decision. It is left as frozen.

## 3. Independent recomputation of the test statistics

A separate read-only subagent reimplemented the metrics **without importing** `gridscreen.evaluation`, `dataset` or `modeldata`. It loaded the test labels, `test_scores.json`, the per-branch npz and `freeze2.json` directly. Its scripts were kept outside the repo. [V]

| Quantity | Auditor | Reported | Match |
|---|---|---|---|
| Recall@89: DC / proxy / GBM / GNN | 0.69215 / 0.87652 / 0.89513 / 0.89242 | same | yes |
| Missed@89 | 910 / 365 / 310 / 318 | same | yes |
| Oracle recall@18 / @36 / @89 | 0.24357 / 0.46617 / 0.90900 | same | yes |
| GNN − proxy | +1.5900 pp [0.8522, 2.3890] | same | yes |
| GBM − proxy | +1.8606 pp [0.9561, 2.8487] | same | yes |
| GNN − GBM | −0.2706 pp [−0.5727, −0.0310] | same | yes |
| AC calls to full recall, sum | 6407 / 4908 / 3778 / 4158 | same | yes |
| Threshold mode, calls / recall | 6592/0.9432, 6500/0.9912, 3112/0.9888, 3312/0.9878 | same | yes |
| Label 1.05: recall@89 / AP | 0.8647/0.8054, 0.9966/0.9938, 1.0/0.9993, 1.0/0.9998 | same | yes |
| Branch recall / precision at 1.001 | 0.500/0.367, 0.842/0.994, 0.979/0.975, 0.968/0.964 | same, to ±2e-4 | see note 2 |
| Raw support | 2956 positive, 4105 converged negative, 40/40 conditions, 19 non-converged | same | yes |

Notes:
1. AP differs by up to 1.6e-4 because of the rounding inconsistency described in item 2.
2. Branch positive pairs: 4,891 (auditor, float64 comparison) against 4,890 (repo, float32). One pair is stored as exactly float32(1.001).

A second, committed check, `scripts/verify_results.py`, uses the frozen metric functions on committed artifacts. [V] All **106** checked values match, and the F6 decision is re-derived as `SUCCESS=False`.

**Non-converged and islanding.** [V]
- There are 19 non-converged test outages, from two outage rows (canonical 7 and 103), in 15 conditions.
- Every method ranks all 19 inside the top 3, with predicted loading 1.8–4.3.
- They are never positives, but they occupy slots and count as AC calls in threshold mode.
- Islanding: the 9 bridge branches are excluded from the outage set (186 − 9 = 177). At run time, an outage that de-energises a bus raises an error rather than being labelled, so no islanding outage is in the data.

**Timing.** [V]
- End-to-end time is computed per condition as features + screening + AC verify.
- The sum of medians is within 0.3% of the median end-to-end.
- Medians: DC 1.68 s, proxy 1.66 s, GBM 1.82 s, GNN 1.96 s, exhaustive 3.09 s.

## 4. The "about 99% recall" finding

| Question | Answer |
|---|---|
| Where it comes from | **Threshold mode**, pre-specified in protocol E6 ("validation threshold for ≥ 99% recall, applied unchanged") |
| How τ is chosen | On **validation**, per method: the largest score τ with validation recall ≥ 99% (`threshold_for_recall`, called only in `select_freeze2.py` on val). Frozen in `freeze2.json` |
| Test labels in the stopping rule? | **No.** On test, outages with rounded score ≥ τ are sent to AC. Labels are used only to *measure* the recall achieved afterwards. It is a prospective rule calibrated on validation, not a retrospective analysis |
| Exact achieved test recall | Proxy 99.120%, GBM 98.884%, GNN 98.782%, DC 94.317% |
| Same recall target? | Same *validation* target (99%). Achieved test recall is **not** identical: the learned models land 0.24–0.34 pp below the proxy and slightly under 99% |
| How calls are aggregated | The number of flagged outages, summed over 40 test conditions (out of 7,080). Medians per condition: proxy 172, GBM 96, GNN 97 |
| Non-converged outages | Included in the call counts when flagged; excluded from positives |
| Pre-specified or exploratory? | Pre-specified secondary (E6). The **retrospective** metric "AC calls to reach 100% recall" (rank of the last positive; uses labels) is also pre-specified (change 32): proxy 4,908, GBM 3,778, GNN 4,158 |
| Calls versus runtime | Threshold mode reduces **AC calls**. End-to-end runtime in threshold mode was not timed. At the fixed 89-outage budget the learned methods are 0.16–0.30 s *slower* per condition than the proxy |

**Wording to use.** "At a score threshold calibrated on validation for 99% recall, GBM-phys and GNN-phys sent
about half as many outages to AC as the proxy (3,112 and 3,312 against 6,500), with test recall 98.9% and 98.8%
against 99.1%." **Do not** claim a 99% recall guarantee, a matched-recall comparison, or a runtime saving.

## 5. Artifact reproducibility

- [V] `results/final/test_branch_predictions.npz` (15 MB) is now committed through a `.gitignore` exception.
  - Schema: `condition_ids` (40) plus `dc`, `proxy`, `gbm` and `gnn`, each float32 of shape (40, 186, 177), holding predicted post-outage loading with NaN where undefined.
  - Its SHA-256 matches `final_evaluation.json → test_branch_predictions_sha256`.
- [V] `data/generated/main/` (21 MB: base states, AC labels, splits, manifest) is now committed, so the headline claims can be audited without regenerating data. The manifest holds per-file hashes. It is licensed under CC BY 4.0 as a derivative of PGLib (`NOTICE.md`).
- **Not committed:**
  - `data/generated/model_cache/` (4.1 GB float64 GBM feature matrices). Regenerated by `train_gbm.py`.
  - `results/pilot/*.npz` (pilot development arrays; not part of any claim).
- **Regenerating the dataset** takes about 13 min single-threaded; see the README. [A] It is expected to be bitwise-identical with single-thread BLAS, based on M2 `repro_check.py` on 3 conditions.

## 6. Verification run in this closeout

| Check | Result |
|---|---|
| `make_freeze.py --check`, `--check --generation`, `select_freeze2.py --check` | [V] FREEZE1 OK, FREEZE1A OK, FREEZE2 OK |
| `smoke_g0.py` | [V] all PASS |
| `uv lock --check` | [V] lock up to date (69 packages) |
| `pytest -q` (thread variables = 1) | [V] **53 passed**: 51 existing plus 2 new (`test_final_artifacts.py`: `verify_results.py` exit 0 and demo score consistency) |
| `verify_results.py` | [V] 106/106 values match |
| `demo.py` (default example `case118-main-0006`, first test ID) | [V] recomputed scores equal stored scores (DC, proxy and GBM exactly; GNN to 1.2e-7) |
| `make_figures.py` | [V] 4 figures; asserts recall@50 equals the frozen values before plotting |
| Hosted CI (Windows plus Ubuntu matrix in `.github/workflows/ci.yml`) | **Configured, NOT run.** No remote exists |

Covered by the existing suite: reference-simulator fidelity (`test_simulator`), LODF and analytic baselines (`test_lodf`), dispatch, feature firewall and leakage (`test_features_dataset`), model inference and the E4 reversal test (`test_models`), deterministic metric conventions and ranking (`test_evaluation_conventions`). A minor wording issue in a frozen script: `make_freeze.py --check` labels the M3 source files as "pinned by freeze1a". They are actually pinned by freeze 2. It was not edited, because the script is hashed in freeze 2.

## 7. Hygiene and licensing

- [V] No credentials, tokens or keys in tracked files (`git grep`).
- [V] The local Windows account name appears in absolute paths in some committed logs and handoffs, for example `results/m3/logs/*.log` and `docs/MILESTONE1_HANDOFF.md`. These are already in history.
- [V] **All 6 commits carry the author e-mail configured in local git.** Publishing the history makes that e-mail public. Changing it means rewriting history, which changes every commit ID and the freeze tags. This needs a decision before publication.
- [V] Licences: code MIT; PGLib-OPF data CC BY 4.0 with its upstream LICENSE included unchanged; the derived dataset attributes it in `NOTICE.md`.

## 8. Time accounting

| Category | Amount |
|---|---|
| Total elapsed, from this session's start (12-09 18:11 EST) to closeout (12-10 about 17:15) | [V] about 23 h |
| Laptop asleep (12-09 20:23 → 12-10 11:10) plus a stall (about 0.8 h) | [V] about 15.6 h (one logged epoch of 54,392 s) |
| Unattended machine runtime (generation about 0.25 h, training about 4.8 h wall, evaluation plus timing about 0.2 h) | [A] about 5.3 h |
| Active engineering, review, documentation and publication prep (agent time: Milestones 0–2 under 2 h, M3 about 1.5–2 h, closeout about 0.5–1 h) | [A] about 4–5 h. **This is the figure that counts toward the 30 h cap.** The user's own review time is not included |
