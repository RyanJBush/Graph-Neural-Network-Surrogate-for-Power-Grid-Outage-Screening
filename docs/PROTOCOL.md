# Experimental protocol — GNN surrogate for N-1 outage screening (v1.1)

Status: **draft v1.2, after independent review and pilot; not yet frozen.**
Freeze 1 (dataset/protocol) happens before main-dataset generation, freeze 2 (model/evaluation) before
the held-out test set is opened. Each freeze is a git tag plus a `freeze*.json` with SHA-256 hashes.

v1.0 was section 4 of the Phase 0 report (2026-12-09). Section numbers (A1…F10) are kept so the change log
can point at them. Anything not restated here is unchanged from v1.0.

---

## Change log (v1.0 → v1.1)

| # | Section | Change | Source |
|---|---|---|---|
| 1 | Global | Python 3.12 in an isolated uv environment; exact pins in `pyproject.toml` + `uv.lock` | Decision 1 |
| 2 | B2 | Dispatch: AC-OPF is a **dispatch proposal**, then an independent audit and an AC power-flow acceptance check against the original PGLib MVA ratings. DC-OPF remains the fallback. The policy is chosen before main generation and never switched after held-out results | Decision 2, correction B |
| 3 | B2 | `runopp` defaults to `OPF_FLOW_LIM=2` (current limit). v1.1 passes `OPF_FLOW_LIM=0` (\|S\| ≤ rateA at both terminals). OPF hard-codes the T transformer model; verified to give the same Ybus as the π model for these cases (≤ 6e-14 p.u.) | Correction B (verified in source) |
| 4 | B2 | pandapower 3.5.6 S-limit Hessian calls sparse `.H`, removed in SciPy 1.14 (pandapower requires SciPy ≥ 1.15). A one-attribute shim restores `.H` = conjugate transpose (`gridscreen.dispatch`) | Found in pilot |
| 5 | B2 | ext_grid set `controllable=True` for OPF (from_mpc sets False, which pins the reference voltage at the placeholder 1.0 p.u.; MATPOWER/PGLib let it move within Vmin/Vmax) | Correction B |
| 6 | B2 | Angle-difference limits (±30°) are not modelled by pandapower's OPF; they are audited after every OPF | Correction B |
| 7 | A3/B3 | All eligible non-islanding passive branches are outage candidates, including transformers. Impedance-mapped branches are always monitored; they are candidates only if not bridges (both are bridges in case118) | Decision 3 |
| 8 | D3 | **Sign fix.** v1.0 used P̂ = P + LODF·P_k,from at both terminals. Corrected: ΔP_lk = LODF_lk · P_k,from; P̂_l,from = P_l,from + ΔP_lk; P̂_l,to = P_l,to − ΔP_lk; base Q unchanged; loading = max terminal \|Ŝ\| / rateA | Correction A |
| 9 | E4 | **GNN reverse edges swap the actual terminal features** (from-terminal P/Q ↔ to-terminal P/Q), not negate them. AC terminal flows are not negatives of each other (losses, charging) | Correction A |
| 10 | E1 | Primary ML approach: physics-assisted residual regression of loading | Decision 4 |
| 11 | E1 | Weight rule made explicit: w = 1 + α·1[y ≥ 0.9]; 0.9 is the *near-critical weighting threshold*, distinct from the label threshold 1.001; α = min(50, n_neg/n_pos) using the 0.9 threshold on training rows only | Correction E |
| 12 | E2 | Reduced MVP: exhaustive AC, DC/LODF, corrected AC-informed LODF, GBM-phys, GNN-phys. Pure-model ablations deferred | Decision 7 |
| 13 | E5 | ≤ 4 hyperparameter configs per ML model, one deterministic seed each; no seed ensemble | Decision 7 |
| 14 | E5 | GBM: no random internal early-stopping split. `fit(X_train, y_train, X_val=, y_val=)` with the grouped validation split (supported in scikit-learn 1.9.1) or `early_stopping=False`; config chosen on validation recall@20% (now @50%, change 31) | Correction E |
| 15 | E5 | GBM row subsampling only within training, by the rule fixed in E5, with inverse-sampling weights | Correction F |
| 16 | A6 | Extended G1 checks (Ybus, Yf, Yt; indexing; canonical orientation; independent branch P/Q; transformer/impedance conversion; balance incl. shunts; generator limits and slack) with justified tolerances | Correction C |
| 17 | A7 | **Iwamoto removed** from the retry list (debug `print` and an arbitrary `roots(...)[2]` root choice in pandapower 3.5.6). Retry list: warm `results` (20 it) → `dc` (20) → `flat` (50) | Correction C |
| 18 | A7 | Isolation: every outage starts from the same base state and warm start; reusable network allowed only with a state fingerprint check and restore-in-`finally`; outage-order invariance is tested | Correction C |
| 19 | F3 | Post-contingency voltage, generator Q, slack P/Q violations recorded separately from overload labels | Correction C |
| 20 | E6/F1 | Budget = ceil(0.20 · 177) = **36 outages = 20.34%** per condition (10%: 18; 50%: 89). The actual budget is reported | Correction D |
| 21 | E6 | Deterministic tie-break: score descending, then canonical outage row ascending | Correction D |
| 22 | F1 | Comparator = the better of DC/LODF and corrected proxy on validation recall@20%, then frozen | Correction D |
| 23 | F6 | Success: GNN-phys − comparator ≥ 2 pp **and** paired grouped-bootstrap 95% CI entirely above 0. Absolute missed counts reported. The v1.0 third condition and all v1.0 claims of expected success are removed | Decision 6, correction D |
| 24 | F6 | GNN vs GBM assessed separately; graph value is claimed only with an advantage over GBM-phys. Residual-correction benefit (GBM-phys vs proxy) is distinguished from graph-specific benefit (GNN-phys vs GBM-phys) | Correction D |
| 25 | F4 | Timing: single-threaded CPU is primary. Reported separately: reusable preprocessing, feature construction, screening, AC verification, end-to-end. GPU and threading experiments deferred | Correction D |
| 26 | C | Two freezes (dataset/protocol; model/evaluation). Test support check runs only at final locked evaluation; failure ⇒ "inconclusive" | Correction E |
| 27 | B8/F | One worker first; peak RAM and throughput measured before adding workers; compact arrays (float32), memory mapping for `loading_post` | Correction F |
| 28 | B1 | case118 has a **single** PGLib area. The regional factor uses 3 deterministic graph communities (networkx greedy modularity, sorted by smallest bus number) | Found in G1 |
| 29 | A6 | Tolerances (see A6) replace the v1.0 "≤ 1e-6 MW" balance check, which ignored that balance sums n_bus solver residuals | Correction C |
| 30 | Budget | Reduced MVP 12–14 active hours; 30-hour absolute cap including review, publication and closure. Active development time and execution time are reported separately | Decision 7, correction F |

### v1.1 → v1.2 (pilot-informed endpoint change, decided 2026-12-09 by the project owner)

| # | Section | Change | Source |
|---|---|---|---|
| 31 | F1/F6/E5/E6 | **Primary budget changed from 20% to 50%: ceil(0.50 · 177) = 89 outages = 50.28%** per condition, label threshold 1.001 unchanged, 2 pp + CI rule unchanged. Comparator choice and ML config selection use validation recall@50%. Recall@20% (36/177) becomes a secondary metric | Pilot headroom check |
| 32 | F2 | Key secondary metric: AC verification calls needed to reach 100% contingency recall, summed and median per condition | Pilot headroom check |

Reason (pilot seed `2026120901`, 20 case118 conditions, development data only; no main or test data
existed): at 20%, contingency prevalence (36.5%, median 52 positives per condition) exceeds the budget,
so recall@20% is capped at 53.8% (perfect ranking) and the corrected proxy reached 52.6%: maximum
possible gain 1.16 pp < 2 pp, i.e. F6 could not pass for any model. At 50%: perfect ranking 94.9%,
proxy 90.1%, DC/LODF 73.3%; headroom 4.8 pp. Evidence: `results/pilot/case118_diagnostics.json`.
Changes 20 and 22 below are superseded by change 31 where they name the 20% budget.

---

## A. Physical modelling

**A1–A2.** Unchanged. Canonical branch table = MATPOWER row order (0–185 for case118), with
`f_bus`, `t_bus`, r, x, b, tap (0→1), shift, rateA, element type, parallel group, bridge flag, and the
pandapower element index plus orientation (`pp_orientation_matches`, `pp_from_is_hv`).
All case118 branches map straight (transformer from-bus = HV side). The mapping replicates
`_branch_to_which` and is asserted equal to pandapower's lookup.

**A3. Outage population.** 186 branches − 9 bridges = **177 eligible outages** (case118). Bridges include
both impedance-mapped branches (86–87, 68–116): they are monitored, never outaged.

**A4. Ratings.** Original MATPOWER rateA (MVA). rateA = rateB = rateC in case118.

**A5. Overload.** loading_l = max(\|S_from,l\|, \|S_to,l\|) / rateA_l (MVA, both terminals, canonical
orientation). Label threshold **1.001**; sensitivity **1.05**. pandapower `loading_percent` is never used
(current-based; differs from MVA loading by up to 4.8% on case118 lines at the placeholder operating point).

**A6. Fidelity (gate G1). Tolerances and why.**

| Check | Tolerance | Justification |
|---|---|---|
| Ybus, Yf, Yt vs independent MATPOWER π model | 1e-9 p.u. | Same arithmetic; modelling errors are ≥ 1e-3 |
| Bus mismatch under reference Ybus | 1e-6 MVA | NR stops at ‖F‖∞ < `tolerance_mva` = 1e-8 with F in p.u. (`newtonpf._check_for_convergence`), i.e. 1e-6 MVA at 100 MVA base. The check equals the solver criterion |
| Branch flows, shunt consumption | 1e-6 MVA | Same voltages ⇒ only round-off remains |
| System balance (gen − load − losses − shunts) | n_bus · 1e-6 MVA | Sum of n_bus per-bus residuals |
| Internal RATE_A | 1e-9 MVA | Copy of input |

**A7. Power flow.** NR, π transformer model, `tolerance_mva=1e-8`, `enforce_q_lims=True` (pandapower's outer
PV→PQ loop excludes the reference generator, so slack Q is unlimited and its limit violation is recorded),
single slack (bus 69), connectivity check plus an assertion that no bus loses supply.
Retry list (base and post-outage): `results` warm start (20) → `dc` (20) → `flat` (50). Status
`NONCONVERGED` after all fail.
Isolation: `ContingencyRunner` restores the base `res_bus` snapshot before every outage, checks a state
fingerprint (element statuses, setpoints, loads, shunts), and restores status in `finally`.

**A8. Base acceptance.** Reason codes: `OPF_FAIL`, `OPF_AUDIT_FAIL`, `PF_FAIL`, `PRE_OVERLOAD`
(loading > 1.001), `VOLTAGE` (outside [Vmin − 0.005, Vmax + 0.005]), `SLACK_LIMIT` (> 1 MW outside),
`DUPLICATE` (max-abs load difference < 1e-6 MW).

## B. Dataset generation

**B1. Load model.** P_b = P_b⁰ · g · r_region(b) · ε_b, Q likewise (constant power factor).
g ~ U[0.85, 1.10]; r ~ 1 + N(0, 0.05) truncated ±2σ over 3 regions (change 28); ε ~ exp(N(0, 0.05))
truncated ±2σ. `SeedSequence(root, spawn_key=(i,))`; pilot root `2026120901`, main root `2026120902`.

**B2. Dispatch policy A (selected for pilot).**
1. Reset generator setpoints to the file values (order independence); set loads.
2. `runopp(OPF_FLOW_LIM=0, init="flat")`, PIPS, PGLib quadratic costs, generator P/Q limits, bus voltage
   limits, |S| ≤ rateA at both terminals, ext_grid controllable.
3. **Audit** (independent π model): max MVA loading ≤ 1.001, voltage, generator P/Q, slack and angle-difference
   limits; failure ⇒ `OPF_AUDIT_FAIL`.
4. Apply OPF P and V setpoints, AC power flow with Q limits, A8 acceptance.

Fidelity evidence: at nominal load the OPF objective matches the PGLib v23.07 BASELINE AC objective
(case30 8208.5 vs 8208.5, case118 97213.6 vs 97214.0; relative difference ≤ 4.1e-6).
Policy B (DC-OPF) remains the fallback under the v1.0 switching rule (OPF failure > 20% or > 10 s per
condition in the pilot), decided before main generation.

**B3–B5.** Unchanged. **B6 pilot.** Pilot seed only; pilot data never used for training, validation or test.

**B7. Support (test split, checked only at final evaluation).** ≥ 50 positive contingencies over ≥ 15 test
conditions and ≥ 100 positive (contingency, branch) pairs. Failure ⇒ "inconclusive: insufficient support".

**B8. Sizing.** Default 200 accepted conditions (120/40/40). Raise to ≤ 400 only if pilot support projects a
B7 failure. Lower the upper bound of g (steps of 0.05, minimum 1.00) only if acceptance < 70%. If
contingency prevalence exceeds the primary budget (50%, change 31), the budget is kept and
oracle-normalized recall is reported. N never changes after main generation.

## C. Leakage prevention

Unchanged from v1.0 (condition-level split, hashed manifest, training-only statistics, validation-only
decisions, feature firewall, no convergence oracle) plus **two freezes**:
1. **Freeze 1 — dataset/protocol** (before main generation): this document, generator code, load model,
   dispatch policy, seeds, N, split salt (`gridscreen-freeze1-split-v1`). Manifest: `freeze1.json`
   (SHA-256 of protocol, lock, source and benchmark files; check with `scripts/make_freeze.py --check`),
   git tag `freeze-1`.
2. **Freeze 2 — model/evaluation** (before test): ML configs, weights, comparator choice, thresholds,
   evaluation code. Test labels are read only by `evaluate --final` when hashes match.

## D. Conventional baselines

**D1.** Exhaustive AC as in A7 (reference and timing).
**D2. DC/LODF.** Own dense implementation on raw MATPOWER arrays (b = 1/(x·tap), phase-shift injections,
slack 69), cross-checked against `pandapower.pypower.makePTDF/makeLODF` (≤ 7e-14). LODF is built once per
topology (reusable preprocessing). Score = max over monitored l ≠ k of |f_l + LODF_lk f_k| / rateA_l, with
DC base flows from the dispatched injections.
**D3. Corrected AC-informed proxy** (change 8). Uses base AC terminal flows (pre-outage information).
Known property: ΔP uses the outaged branch's *from* terminal, so the proxy depends on that branch's
orientation through its losses (case118 placeholder point: max 0.089, p99 0.004 loading units). Canonical
MATPOWER orientation is fixed and recorded.
**D4. LODF validation (G3).** Every eligible outage vs explicit post-outage DC solve (tolerance 1e-9 p.u.);
islanding detection (|1 − H_kk| < 1e-8) must equal the graph bridges; NaN columns for bridges; synthetic
fixture with parallel pair, off-nominal tap, phase shifter, radial branch and orientation reversal
(reversal = swap ends **and negate shift**).

## E. Machine-learning models (reduced MVP)

**E1. Target.** y_lk = post-outage MVA loading; models predict the residual y − proxy_lk (D3). Huber
(δ = 0.05), weights per change 11, all statistics from training only.
**E2. Models.** GBM-phys and GNN-phys only (ablations deferred).
**E3. Features.** Pre-outage and static only (unchanged list). Terminal-specific features keep canonical
from/to identity.
**E4. GNN.** GINEConv, as v1.0, except: each branch becomes two directed edges; the reverse edge carries
the **swapped** terminal features (to-terminal P/Q first), not negated values. Unit test: reversing a
branch's description permutes, and does not change, the GNN's input.
**E5. Tuning.** ≤ 4 configs per model, 1 seed each, selection on validation recall@50% (ties: validation
loss). Proposed GNN grid: L ∈ {3, 5} × H ∈ {64, 128}, lr 1e-3, AdamW (wd 1e-4), ≤ 150 epochs, patience 15 on
validation loss. GBM grid: max_leaf_nodes ∈ {31, 63} × learning_rate ∈ {0.05, 0.1}, l2 = 1,
`fit(..., X_val, y_val)` on the grouped validation split. Subsampling (only if training RAM > 4 GB):
all rows with y ≥ 0.5 or proxy ≥ 0.5, plus a seeded 20% sample of the rest with weight 5.
**E6.** Contingency score = max predicted loading over monitored branches; budgets 18/36/89 of 177 (89 = primary);
tie-break per change 21. Threshold mode: validation threshold for ≥ 99% recall, applied unchanged.

## F. Evaluation

**F1. Primary endpoint (change 31).** Micro-averaged contingency recall at **89/177 (50.28%)** on test
conditions over converged positive contingencies (label 1.001). Comparison: GNN-phys vs the frozen
comparator, i.e. the better of DC/LODF and corrected proxy on **validation recall@50%**.
Key secondary (change 32): AC calls to reach 100% contingency recall. Recall@20% (36/177) and @10% (18/177)
are secondary.
**F2–F3.** Unchanged (secondary metrics, oracle recall, strata, 1.05 sensitivity; non-converged excluded
from primary, reported separately with their ranks; post-contingency violations recorded separately).
**F4. Timing.** Single-threaded CPU (`*_NUM_THREADS=1`, `torch.set_num_threads(1)`), 3 warm-up conditions,
median and p95 per condition of: features, screening, AC verification of the budget, end-to-end; reusable
preprocessing (LODF build, model load) separately. Laptop hardware only.
**F5.** Grouped bootstrap over test conditions, B = 2000, paired percentile 95% CIs.
**F6. Decision rule.** Success iff GNN-phys recall@50% − comparator recall@50% ≥ 2 pp **and** the paired
95% CI lies entirely above 0. Always reported: absolute missed counts per method. Separately:
GBM-phys vs comparator (residual-correction benefit), GNN-phys vs GBM-phys (graph-specific benefit). No
graph-value claim without a GNN-phys advantage over GBM-phys.
**F8–F10.** Unchanged (negative results reported as measured; engineering completion vs experimental
success reported separately; saved evidence).
