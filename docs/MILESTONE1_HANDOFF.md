# Milestone 1 handoff — environment, fidelity, baselines, pilot

Date: 2026-12-09 (America/New_York). Implementation partner: Claude Code (Opus 5.5). Codex not used.
Project root: `C:\Users\Ryano\Projects\gnn-outage-screening`.

## Addendum — decision taken (2026-12-09)

The project owner chose **option 1: primary endpoint = contingency recall at 89/177 (50.28%), label
threshold 1.001**, with the 2 pp + paired-CI rule unchanged. Recorded in `docs/PROTOCOL.md` v1.2 as
pilot-informed changes 31–32 (comparator and ML config selection on validation recall@50%; AC calls to
reach 100% recall as key secondary; recall@20% secondary). Freeze 1 has not happened yet: no commit, no tag.

## Decision needed before freeze 1 (original text; resolved by the addendum)

**The pre-registered primary endpoint cannot show the required advantage, even for a perfect model.**
On 20 pilot conditions (pilot seed; development data only), contingency recall at 36/177 with label
threshold 1.001:

| Method | Caught / positives | Recall@20% |
|---|---|---|
| Oracle (perfect ranking) | 693 / 1288 | 53.8% |
| Corrected AC-informed LODF proxy | 678 / 1288 | 52.6% |
| DC/LODF | 599 / 1288 | 46.5% |

The maximum possible gain over the proxy is **1.16 pp**, below the 2 pp success threshold (F6).
Cause: contingency prevalence is 36.5% (median 52 positives per condition, above the budget of 36), and the
proxy already ranks 97.9% of the catchable positives inside the budget. At threshold 1.05 the headroom is
0.55 pp (proxy recall 99.45%). Running the experiment unchanged would give a predetermined negative.

Headroom under alternatives (same pilot data, `results/pilot/case118_diagnostics.json`):

| Candidate primary endpoint (label 1.001) | Oracle | Proxy | Headroom |
|---|---|---|---|
| Recall@20% (36) — current | 53.8% | 52.6% | 1.16 pp |
| Recall@50% (89) | 94.9% | 90.1% | 4.8 pp |
| AC calls to reach 100% recall, summed over 20 conditions | 1288 | 2378 | 1090 calls (46%) |
| Same at label 1.05 | 545 | 599 | 54 calls (9%) |

Options, recommendation first:
1. **Recall@50% (89/177) at label 1.001, keep the 2 pp + CI rule** (recommended). Smallest change to the
   pre-registration; stable micro-average; headroom 4.8 pp (a model must close ≥ 42% of the oracle gap).
   Cost: the practical story weakens (AC work halved, not cut by 80%).
2. AC verification calls to reach 100% contingency recall (v1.0 F7 already proposed it). Largest headroom
   and operationally meaningful, but driven by the worst-ranked positive per condition, and 25% of positive
   contingencies have max loading < 1.0064 (near-threshold, fragile labels). Better as the key secondary.
3. Make the task harder (heavier stress, voltage-violation labels). Scope increase beyond the reduced MVP.
4. Keep the endpoint and accept a predetermined negative. Not recommended: uninformative.

Whatever is chosen is pilot-informed and must be recorded as such in the change log before freeze 1.
No main data has been generated, and no test data exists, so this choice cannot leak test information.

## Gate summary (item 15)

| Gate | Status | Evidence |
|---|---|---|
| G0 environment and smoke tests | **PASS** (local Windows) | `results/g0_smoke_output.txt` |
| G0 hosted CI (Windows/Ubuntu) | **NOT RUN** — workflow prepared, no remote | `.github/workflows/ci.yml` |
| G1 simulator fidelity, isolation, order invariance | **PASS** | `results/g1_fidelity.json`, tests |
| G3 DC/LODF and corrected proxy | **PASS** | `results/g3_lodf.json`, tests |
| OPF verification (dispatch policy A) | **PASS** | baseline match, audit, tests |
| Pilot execution (case30 functional, case118 ×20) | **PASS** (ran, all metrics measured) | `results/pilot/` |
| Pilot endpoint-headroom check | **FAIL — blocking for freeze 1** | section above |

---

## 1. Revised protocol and change log
`docs/PROTOCOL.md` (v1.1, not frozen): corrections A–F, decisions 1–7, 30-entry change log. Removed:
the v1.0 D3 equation (same sign at both terminals), the GNN "negate on reverse edge" rule, Iwamoto retry,
3-seed ensembles, 8-config grids, ablations, the v1.0 third success condition. Added: budget 36/177 =
20.34%, deterministic tie-break, two freezes, explicit weighting threshold (0.9), GBM external validation.

## 2. Directory and environment
- Hardware: physical laptop (MSI Sword 16 HX, i7-14650HX, 15.7 GB RAM visible, RTX 4060 Laptop — unused).
  At report time: 2.0 GB RAM free (other apps; nothing was closed), 330 GB free on C:.
- Windows 11 Home 10.0.26100; native Windows, no WSL used. CPython 3.12.5 in `.venv` (uv).

## 3. Dependencies and lock
Exact pins in `pyproject.toml`; `uv.lock` universal lock (win32/AMD64, linux/x86_64), 69 packages,
torch from the explicit CPU index. Installed: pandapower 3.5.6, numpy 2.4.6, pandas 2.3.3, scipy 1.18.1,
networkx 3.7, numba 0.66.0, matpowercaseframes 2.1.1, scikit-learn 1.9.1, torch 2.12.1+cpu,
torch-geometric 2.8.1, matplotlib 3.11.2, pyarrow 26.0.1, psutil 7.2.2, pytest 9.2.0.
**Known incompatibility found:** pandapower 3.5.6 requires scipy ≥ 1.15, but its MVA-limited OPF Hessian
(`pypower/d2Sbr_dV2.py`) calls sparse `.H`, removed in SciPy 1.14. Fixed by a one-attribute shim
(`.H` = conjugate transpose) in `gridscreen.dispatch`, unit-tested.

## 4. Commands and smoke outputs
```
uv sync                          # 56 s
uv run python scripts/smoke_g0.py
uv run pytest -q                 # 36 passed in 17.25 s
uv run python scripts/g1_evidence.py
uv run python scripts/g3_evidence.py
uv run python scripts/pilot.py case30 -n 10
uv run python scripts/pilot.py case118 -n 20
uv run python scripts/pilot_diagnostics.py
```
Smoke (6/6 PASS): imports 11.8 s warm (126.5 s first cold run); dense vs sparse solve residual 5.6e-16;
GINEConv forward/backward on a 4-graph batch (output 16×8, finite gradients); pandapower case30 PF
converged; HistGradientBoostingRegressor fit R² 0.991 (synthetic); Parquet round trip identical.

## 5. Benchmark: hashes, attribution, mapping, topology
PGLib-OPF v23.07, commit `dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3`, CC BY 4.0 (`NOTICE.md`).
- `pglib_opf_case118_ieee.m` b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78
- `pglib_opf_case30_ieee.m` cae3290639d989731d32428aacf30c0b918bc91db73bc54791f3aa62d3f76c70
- `LICENSE` 95b1cd9fee1676221d74f7c0cbba622d98ac098e9b317b3848113ef4356ab4fd

case118: 118 buses (1 area), 186 branches = 175 lines + 9 transformers + 2 impedance elements; 53 gen +
1 ext_grid (bus 69); 99 loads; 14 shunts; 9 bridges (incl. both impedance branches) ⇒ **177 eligible
outages**; 7 parallel pairs; all branches map straight; transformer from-bus = HV. 19 generators carry
cost; 35 have zero cost and Pmax = 0 (synchronous condensers). Cost coefficients equal raw gencost exactly.
case30: 41 branches (34/4/3), 3 bridges ⇒ 38 eligible.

## 6. Fidelity results (G1)

| Check (tolerance) | case30 | case118 |
|---|---|---|
| Parse diff vs CaseFrames (exact) | 0 | 0 |
| Ybus / Yf / Yt vs independent π model (1e-9 p.u.) | 7.1e-15 / 9.2e-16 / 9.2e-16 | 5.7e-14 / 7.3e-15 / 7.3e-15 |
| Bus mismatch, reference Ybus (1e-6 MVA) | 1.7e-8 | 5.6e-7 (9.3e-7 with Q limits) |
| Branch flows recomputed independently (1e-6 MVA) | 8.6e-13 | 4.9e-12 |
| Shunt consumption (1e-6 MVA) | 8.9e-16 | 7.1e-15 |
| Balance incl. shunts, P / Q (n_bus·1e-6 MVA) | −1.6e-8 / −4.9e-8 | −1.6e-7 / −7.1e-7 |
| Internal RATE_A vs file | 2.8e-14 | 1.1e-13 |
| Generator limits, mapping, slack | exact, bus 1 | exact, bus 69 |
| Line current- vs MVA-loading max relative difference | 3.5% | 4.8% |

Tolerance justification: NR stops at ‖F‖∞ < 1e-8 p.u. = 1e-6 MVA (pandapower `newtonpf`), so 1e-6 MVA
equals the solver's own criterion. Per-outage check: post-outage solutions satisfy the reference model with
that branch removed (lines, transformers, parallel members; case30 and case118) within 1e-6 MVA.

## 7. OPF verification and dispatch behaviour
Source inspection (pandapower 3.5.6): `runopp` defaults to `OPF_FLOW_LIM=2` (current limit);
line RATE_A comes from `max_i_ka·vn·√3` (current-based); OPF hard-codes `trafo_model="t"`; ext_grid
from `from_mpc` is non-controllable (pins V at the 1.0 placeholder); angle-difference limits are not modelled.
Policy A as implemented: `OPF_FLOW_LIM=0` (|S| ≤ RATE_A at both terminals), ext_grid controllable,
then an **independent audit** on the MATPOWER π model with original MVA ratings, voltage, generator P/Q,
slack and ±30° angle limits, then AC PF with Q limits and A8 acceptance.
- T-model Ybus vs π reference: 7.1e-15 (case30), 5.7e-14 (case118) — no model difference for these cases.
- Nominal-load OPF objective vs PGLib BASELINE AC: case30 8208.5 vs 8208.5; case118 **97213.6 vs 97214.0**
  (relative difference ≤ 4.1e-6).
- Pilot: 20/20 OPF converged; audit worst-case: loading 1.00000003, voltage 0, gen P 2.1e-9 MW, gen Q 0,
  slack 0, angle 0 (max |Δθ| 16.3°). Base max loading 0.9999998–1.0000003 (OPF binds lines at the limit).
- So this is an MVA-constrained AC-OPF whose solution is independently verified, not a current-constrained
  OPF. Wording in reports: "AC-OPF dispatch proposal, verified against original PGLib MVA ratings".

## 8. Isolation and order invariance
`ContingencyRunner`: state fingerprint, base warm-start restore before every outage, restore in `finally`.
- Forward, reverse and seeded-shuffle orders give **bitwise-identical** loading for all 38 (case30) and all
  177 (case118) outages (`results/g1_fidelity.json`).
- Reused runner equals a fresh network (≤ 1e-9); fingerprint test detects a contaminated network.
- OPF: same condition solved before and after another gives the same cost (≤ 1e-6 relative).
- Iwamoto: removed (debug print, arbitrary root choice). Q-limit enforcement is the same outer loop for all
  retries. Placeholder-setpoint non-convergence: case30 row 0; case118 rows 95, 103, 106.

## 9. Corrected LODF equations and validation (G3)
LODF_lk = H_l(f_k, t_k) / (1 − H_k(f_k, t_k)); bridges ⇒ NaN columns. DC post-outage
f_l + LODF_lk f_k. Corrected proxy: ΔP_lk = LODF_lk·P_k,from; P̂_l,from = P_l,from + ΔP_lk;
P̂_l,to = P_l,to − ΔP_lk; Q unchanged; loading = max terminal |Ŝ| / rateA.
- Every eligible outage vs explicit post-outage DC solve: max error 1.5e-14 (case30, 38) and
  **8.5e-14 p.u. (case118, 177)**; tolerance 1e-9.
- Islanding set (|1 − H_kk| < 1e-8) equals the graph bridges in both cases. No NaN/inf in eligible columns.
- Cross-check vs `pandapower.pypower.makeLODF`: ≤ 6.7e-14.
- Hand test 90/−88, Δ = 20 ⇒ 110/−108 (Q kept) passes. Monitored-branch reversal leaves proxy loading
  unchanged. Synthetic 5-bus fixture: parallel pair, off-nominal tap, phase shifter, radial branch,
  orientation reversal (reversal must also negate the phase shift).
- Property found: the proxy depends on the *outaged* branch's orientation through its losses
  (max 0.089, p99 0.004 loading units at the placeholder point). Canonical orientation is fixed.
- GNN reverse-edge rule (swap terminal features) is specified in PROTOCOL E4; no GNN code exists yet.

## 10. Tests
36 passed (`uv run pytest -q`, 17.25 s): 23 unit (hashes, topology, reference model, LODF/proxy,
shim, tie-break, seeding) and 13 integration (G1 fidelity ×4, order invariance ×2, fresh-net equality,
per-outage reference model ×2, fingerprint, OPF baseline ×2, OPF order independence).
Peak memory is the Windows peak working set (`psutil` `peak_wset`).
One test failed during development (case30 sample too small: no parallel branches and one
non-converged outage); the sample was widened, not the tolerance.

## 11. Pilot results (raw support, runtime, memory)
Single worker, one process, laptop CPU. Pilot root seed 2026120901 (main seed 2026120902 untouched).

| Metric | case30 (functional, 10) | case118 (pilot, 20) |
|---|---|---|
| Accepted / sampled | 8 / 10 (2 OPF_FAIL) | **20 / 20** |
| Mean seconds: OPF / base PF / all AC outages | 0.33 / 0.30 / 0.55 | 0.37 / 0.08 / 2.98 |
| Mean seconds: DC screen / proxy screen | 0.0003 / 0.00005 | 0.10 / 0.0006 |
| LODF build (reusable) | — | 0.12 s |
| Seconds per accepted condition | 1.2 | **3.5** |
| Outage non-convergence | 0 / 304 | 8 / 3540 (0.23%) |
| Retry used beyond attempt 1 | 0 | 0 |
| Peak RSS | 300 MB | **312 MB** |
| Positive contingencies @1.001 (prevalence) | 146 (48%) | **1288 (36.5%)**, all 20 conditions, 28–107 per condition (median 52) |
| Positive (k, l) pairs @1.001 | 154 | 2037 (0.31%) |
| Positive contingencies @1.05 | 40 (13%) | 545 (15.4%), 20–35 per condition |
| Positives by outage type @1.001 | — | lines 1148, transformers 140 |

Oracle recall ceilings (case118): @1.001 — 10%: 27.9%, 20%: 53.8%, 50%: 94.9%; @1.05 — 10%: 66.1%,
20%: 100%, 50%: 100%.
Label structure: 54% of positive pairs are on branches already at their limit in the base case (median 1
binding branch per condition); positive-contingency max loading quantiles p10 1.0022, p25 1.0064,
p50 1.030, p75 1.118, p90 1.428. Proxy max-loading error MAE 0.0057 (p95 0.021); DC MAE 0.037.
Post-contingency violations (recorded separately, not labels): high voltage in 1842 of 3532 converged
outages, low voltage 41, generator Q 0, slack Q outside limits 93, slack P 0.

## 12. Recommended dataset configuration (pending the endpoint decision)
- Dispatch policy A (0% OPF failure, 0.37 s per OPF; the DC-OPF switch rule is not triggered).
- Load model unchanged (acceptance 100% ≥ 70%); 3 graph-community regions.
- **N = 200** (120/40/40). Projected test support at N = 200: ~2,600 positive contingencies over 40
  conditions at 1.001 (~1,100 at 1.05) vs B7 minimum 50 over 15 — no need to raise N.
- One worker: 200 × 3.5 s ≈ **12 min** compute, ~0.3 GB RAM; extra workers not needed.
- Storage: `loading_post` float32 200 × 186 × 177 ≈ 26 MB.
- Primary endpoint: reviewer decision (section at top); recommendation option 1.

## 13. Files created and git status
`pyproject.toml`, `uv.lock`, `README.md`, `LICENSE` (MIT), `NOTICE.md`, `.gitignore`,
`.github/workflows/ci.yml`, `docs/PROTOCOL.md`, `docs/MILESTONE1_HANDOFF.md`,
`src/gridscreen/{__init__,benchmark,reference,powerflow,fidelity,lodf,dispatch,generate}.py`,
`scripts/{smoke_g0,g1_evidence,g3_evidence,pilot,pilot_diagnostics}.py`,
`tests/unit/{test_benchmark,test_reference_model,test_lodf,test_dispatch_unit}.py`,
`tests/integration/{test_simulator,test_dispatch}.py`, `data/benchmarks/pglib-v23.07/` (3 files + SHA256SUMS),
`results/` (g0, g1, g3 JSON/text; pilot JSON, log and npz; 1.9 MB).
Git: `git init` run locally; **no commits, no remote**; everything untracked.

## 14. Time
Milestone start 18:29:41 EST; report written ~18:58 EST (system clock and file timestamps): about 0.5 h
elapsed wall-clock, all of it agent-active. Measured execution inside it: uv sync 56 s, cold import 126 s,
pilots 81 s, evidence scripts and tests under 2 min each.
Remaining reduced MVP (estimate, not measured): main generation 15 min compute; feature builder,
GBM-phys, GNN-phys, evaluation with freezes, timing and README ≈ 6–9 active hours; well inside the
30-hour cap.

## 15. Gates — see the table at the top.

## 16. Limitations and blockers
- **Blocker:** primary endpoint headroom (top section). Freeze 1 should not happen until it is resolved.
- Hosted CI not run (no remote). Workflow untested.
- pandapower OPF needs the SciPy `.H` shim; angle limits are audited, not optimized (never active in the
  pilot). The OPF uses the T transformer model, verified identical to π here; this is case-specific.
- Labels at 1.001 are near-threshold for a quarter of positives; the 1.05 sensitivity analysis matters.
- High-voltage post-contingency violations are common (52% of outages); they are recorded, not labelled,
  and the proxy cannot see them.
- 20 pilot conditions: headroom figures carry sampling uncertainty (not bootstrapped).
- Free RAM was 2.0 GB at report time because of other applications; GBM training may need the E5
  subsampling rule. Nothing was closed.

## 17. Confirmation of what did not occur
- No main dataset generated (only pilot seed data, 30 conditions in total).
- No model trained (only the G0 smoke: one GINEConv forward/backward on random tensors and one HGB fit on
  synthetic data).
- No test results exist or were inspected; no split exists.
- No repository published, no remote created, no commits made, nothing pushed.
- Portfolio Studio not modified. The Early-Exit project repository was not accessed.
- Codex not used. No system settings changed, no applications terminated, no GPU drivers touched, no
  spending.
