# Phase 0 Report — GNN Surrogate for Power-Grid Outage Screening

**Date:** 2026-12-09  **Author:** Claude Code (implementation partner)  **For:** independent protocol review (ChatGPT)
**Status:** Planning only. No implementation code, no installs, no repository, no dataset, nothing published.

---

## 0. Executive summary (read this first)

**Recommendation: CONDITIONAL GO.** The experiment is feasible on this laptop inside the 30-hour cap. Five findings change the preliminary design:

1. **Use Python 3.12, not 3.11.** Python 3.11 is not installed, and the current NumPy (2.5), SciPy (1.18), scikit-learn (1.9+) and NetworkX (3.7) releases require Python ≥ 3.12. Python 3.12 is installed natively and in WSL.
2. **The PGLib case file is not an operating point.** In `pglib_opf_case118_ieee.m`, total generator `Pg` = 3,257.5 MW (exactly 50% of total `Pmax`) against 4,242 MW of load, and every voltage setpoint is 1.0 p.u. These are OPF placeholders. A generation-dispatch policy is therefore mandatory, not optional. Recommended: per-condition AC-OPF with the PGLib costs and limits.
3. **pandapower's built-in loading is current-based.** The MATPOWER converter sets `max_i_ka = rateA / (√3 · baseKV_to)` for lines (verified in pandapower 3.5.6 source). `res_line.loading_percent` therefore differs from MVA loading by the factor |V| (±6% across the 0.94–1.06 p.u. voltage band). Overload labels must be computed from terminal P/Q, not from pandapower's `loading_percent`.
4. **The speed and AC-call targets are satisfied by construction.** Any screening method that verifies ≤ 50% of contingencies uses ≥ 50% fewer AC calls and runs ≥ 2× faster than exhaustive AC. DC/LODF achieves both at lower cost than a GNN. These targets cannot show GNN value. The real test is **recall at a fixed AC-verification budget versus an AC-informed LODF baseline**.
5. **A pure local GNN is structurally handicapped.** The IEEE-118 graph has diameter 14 hops and mean shortest path 6.3 hops; a 3–4-layer GNN cannot see most of the network, while LODF redistribution is global. The defensible primary model is a **physics-assisted residual GNN** that learns a correction to the LODF proxy. A pure GNN stays as an ablation.

Conditions for GO are listed in §11.

---

## 1. Environment inspection

### 1.1 Where execution happens
- **Native Windows 11 on the physical laptop.** Claude Code runs in the Claude desktop app on the user's machine (PowerShell and Git Bash). Not a remote machine, not a Linux sandbox.
- Evidence: computer model `Sword 16 HX B14VFKG`; WSL hostname `MSI`; `nvidia-smi` reports the physical RTX 4060 Laptop GPU.

### 1.2 Hardware and OS (verified by command output)

| Item | Value |
|---|---|
| OS | Microsoft Windows 11 Home 10.0.26100 (build 26100), 64-bit, hypervisor present |
| CPU | Intel Core i7-14650HX, 16 cores / 24 threads |
| RAM | 15.7 GB total; **1.4 GB free at inspection** (ChatGPT 825 MB, three Claude processes ~1.4 GB, Defender 467 MB, Chrome); commit space 22.7 GB free of 46.7 GB |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB VRAM, 0 MiB used, WDDM mode |
| NVIDIA driver | 572.60 (Windows driver 32.0.15.7260); **max CUDA runtime supported by driver: 12.8** |
| Second GPU | Intel UHD Graphics (driver 32.0.101.7085) |
| Disk | C: 331.4 GB free |
| CUDA toolkit | `nvcc` not found; `CUDA_PATH` unset (not needed for pip wheels) |

### 1.3 Python interpreters

| Version | Path | Notes |
|---|---|---|
| 3.14.3 | `C:\Users\Ryano\AppData\Local\Python\pythoncore-3.14-64\python.exe` | default `py` launcher target; 32 packages, none relevant |
| 3.13.7 | `C:\Python313\python.exe` | first `python` on PATH; 124 packages (see below) |
| 3.12.5 | `C:\Program Files\Python312\python.exe` | 25 packages |
| 3.10.11 | `C:\Users\Ryano\AppData\Local\Programs\Python\Python310\python.exe` | 2 packages |
| 3.14.7, 3.13.5 | uv-managed under `AppData\Roaming\uv\python\` | |
| **3.11** | **not installed** | |

Tooling: `uv 0.12.17`; conda not installed.

### 1.4 Relevant installed packages (read with `pip list`, nothing changed)

| Interpreter | Relevant packages |
|---|---|
| 3.13.7 | torch **2.14.1+cpu** (`torch.cuda.is_available()` = False), numpy 2.5.4, pandas 3.1.0, scipy 1.18.1, networkx 3.7, matplotlib 3.11.2, pytest 9.2.0 |
| 3.12.5 | numpy 2.3.2, pandas 2.3.2, scipy 1.16.1, scikit-learn 1.7.1, matplotlib 3.10.5, pytest 8.4.1 |
| 3.14.3, 3.10.11 | none relevant |

**Not installed anywhere at system level:** pandapower, torch-geometric, CUDA-enabled PyTorch, numba, matpowercaseframes.

The global 3.13 environment **conflicts** with pandapower 3.5.6 (it has pandas 3.1 and numpy 2.5; pandapower requires pandas < 3 and numpy < 2.5). The project needs its own virtual environment.

Existing virtual environments found by a depth-limited search of the home folder (`Documents`, `AppData`, `OneDrive` excluded; none opened or inspected): `~\.venv`, `~\env`, `~\venv`, `~\ai-agent-course\.venv`, `~\Downloads\finance_tracker_project\.venv`, five under `~\Projects\` (including one inside the completed early-exit project folder, which appeared in the directory listing only and was not opened), `~\.claude\security\agent-sdk-venv`, `~\.codex\tools\skill-python`. None is suitable for reuse; a fresh project venv is recommended.

### 1.5 Other tooling

| Tool | Result |
|---|---|
| Git | 2.55.0.windows.5 |
| GitHub CLI | 2.103.3 (2026-10-26); authenticated read access works (used for public repo metadata) |
| Docker | 29.10.1 |
| WSL | WSL 2, default distro `Ubuntu-24.04` (kernel 6.18.58.1-microsoft-standard-WSL2), plus `docker-desktop`. Both were stopped before inspection. |
| WSL resources | 7 GB RAM visible (WSL default ≈ 50% of host), 954 GB free on `/`, Python 3.12.3, no `nvcc` |
| WSL GPU | `/usr/lib/wsl/lib/nvidia-smi -L` → `GPU 0: NVIDIA GeForce RTX 4060 Laptop GPU` (passthrough works) |
| WSL warning | `Failed to configure network (networkingMode Nat), falling back to networkingMode Consomme` — may affect package downloads inside WSL |

### 1.6 Is the physical GPU usable?
- **Driver level: yes**, from native Windows and from WSL2.
- **PyTorch level: not yet.** The only installed PyTorch is a CPU build. CUDA PyTorch has **not been tested locally**.
- Driver 572.60 supports CUDA ≤ 12.8, so the **cu126** PyTorch wheels are compatible; **cu130 wheels need a driver that supports CUDA 13**, which 572.60 does not report (exact minimum driver version not verified this session).

### 1.7 Compatibility risks

| Risk | Severity | Mitigation |
|---|---|---|
| Only 1.4 GB RAM free with current apps open | High for dataset generation and GBM training | Close ChatGPT desktop/Chrome tabs during heavy runs; cap parallel workers at 4; measure peak RSS in pilot |
| No Python 3.11; modern stack needs ≥ 3.12 | Medium | Use Python 3.12 |
| pandapower caps pandas < 3 and numpy < 2.5 | Medium | Pin numpy 2.4.6, pandas 2.3.3 |
| PyG docs list PyTorch only up to 2.12.* | Medium | Pin torch 2.12.1 |
| PyTorch 2.15.0 has CPU wheels but no cu126/cu128 wheels; 2.13–2.14 have cu126 and cu130 only | Low | torch 2.12.1 has cpu and cu126 wheels for Windows and Linux (verified on download.pytorch.org) |
| Default Linux PyPI torch wheel bundles CUDA libraries (multi-GB) | Low (CI time) | Install from the CPU index in CI |
| Windows `multiprocessing` uses spawn | Low | Top-level worker functions; `if __name__ == "__main__"` guard |
| WSL NAT networking fallback | Low | Prefer native Windows; WSL only as fallback |

---

## 2. Dependency compatibility

### 2.1 Verified facts (PyPI JSON API and download.pytorch.org indexes, queried 2026-12-09)

| Package | Latest | Requires-Python | Key constraints found |
|---|---|---|---|
| pandapower | 3.5.6 (2026-10-07), pure Python | ≥ 3.10 | `pandas~=2.3`, `numpy>=1.26,<2.5`, `scipy>=1.15`, `networkx~=3.6`; `performance` extra pins `numba~=0.66`, `lightsim2grid~=0.13.0` |
| torch | 2.15.0 (2026-10-28) | ≥ 3.11 | CPU wheels for 2.15.0; CUDA wheels for cp312 win/linux exist only up to 2.14.1 (cu126, cu130) |
| torch-geometric | 2.8.1 (2026-10-12), pure Python | ≥ 3.10 | no torch pin in metadata; docs: works without compiled extensions since 2.3 |
| numpy | 2.5.5 | **≥ 3.12** | 2.4.6 is the latest release < 2.5 |
| scipy | 1.18.1 | **≥ 3.12** | `numpy>=2.0,<2.8` |
| scikit-learn | 1.10.0 (**released today**) | **≥ 3.12** | 1.9.1: `numpy>=1.26.3`, `scipy>=1.12` |
| pandas | 3.1.2 | ≥ 3.11 | pandapower needs 2.3.x; 2.3.3 has cp312 wheels |
| networkx | 3.7 | **≥ 3.12** (≠ 3.14.1) | satisfies `~=3.6` |
| matplotlib | 3.11.2 | ≥ 3.11 | `numpy>=1.25` |
| numba | 0.68.1 | ≥ 3.10 | 0.66.0 requires `numpy<2.5` and matches pandapower's extra |
| matpowercaseframes | 2.1.1 | ≥ 3.7.1 | used by `from_mpc` to parse `.m` files |
| pytest | 9.2.0 | ≥ 3.10 | |
| streamlit | 1.68.0 (2026-12-01) | ≥ 3.11 | optional only |
| pyarrow | 26.0.1 | ≥ 3.11 | for Parquet |

**PyTorch wheels for cp312 (download.pytorch.org):**

| Version | cpu | cu126 | cu128 | cu130 |
|---|---|---|---|---|
| 2.12.1 | win + linux | win + linux | — | not checked |
| 2.13.0 | win + linux | win + linux | — | win + linux |
| 2.14.1 | win + linux | win + linux | — | win + linux |
| 2.15.0 | win + linux | — | — | — |

**PyG documentation** (installation page, read 2026-12-09): "PyG is available for Python 3.10 to Python 3.14"; extension wheels and the quick-start selector cover PyTorch up to 2.12.*; `pyg-lib`, `torch-scatter`, `torch-sparse` are "fully optional" for basic usage. `GINEConv` is expected to need none of them (to be confirmed by the G0 smoke test).

### 2.2 Proposed pins (for approval; not installed)

| Package | Pin | Reason |
|---|---|---|
| Python | 3.12.x | required by current numpy/scipy/sklearn/networkx; installed natively (3.12.5) and in WSL (3.12.3) |
| pandapower | 3.5.6 | latest; AC PF, OPF, PTDF/LODF, MATPOWER converter |
| numpy | 2.4.6 | pandapower and numba cap < 2.5 |
| pandas | 2.3.3 | pandapower `~=2.3` |
| scipy | 1.18.1 | latest; numpy range compatible |
| networkx | 3.7 | satisfies pandapower `~=3.6` |
| numba | 0.66.0 | speeds pandapower; matches its tested extra; numpy < 2.5 |
| matpowercaseframes | 2.1.1 | `.m` parsing for `from_mpc` |
| scikit-learn | 1.9.1 | avoid a same-day release (1.10.0) |
| torch | 2.12.1 (+cpu default; +cu126 optional) | newest version both documented by PyG and available as cu126 for driver 572.60 |
| torch-geometric | 2.8.1 | pure Python, no compiled extensions |
| matplotlib | 3.11.2 | figures |
| pyarrow | 26.0.1 | Parquet outputs |
| pytest | 9.2.0 | tests |
| streamlit | not in MVP | static figures plus CLI demo are enough |
| PyYAML | not needed | configs in TOML, read with stdlib `tomllib` |

Excluded on purpose: `pyg-lib`, `torch-scatter`, `torch-sparse` (compiled; not needed); `lightsim2grid` (pandapower's extra pins 0.13.0 while the latest is 1.3.2: version conflict risk); PYPOWER from PyPI (pandapower ships its own PYPOWER-derived modules).

### 2.3 Documented versus locally tested

| Claim | Status |
|---|---|
| Each package's own version constraints (table 2.1) | **Documented** (PyPI metadata) |
| Wheel availability for torch builds | **Documented** (index listing) |
| The full pinned set resolves together | **Not tested.** Pairwise constraints are consistent on paper. Transitive dependencies of pandapower (pandera, deepdiff, geojson, packaging ~=26) are unchecked. |
| pandas 2.3.3 runs correctly with numpy 2.4.6 | **Not tested** (pandas 2.3.3 predates numpy 2.4; ABI forward-compatible in principle) |
| PyG 2.8.1 with torch 2.12.1 | **Documented** (PyG docs list 2.12.*); not tested locally |
| CUDA torch on this GPU | **Not tested** |
| Anything on Ubuntu CI | **Not tested** |

**First implementation step (gate G0):** resolve a universal lock file for Windows and Linux, install into a fresh venv, run an import smoke test. If resolution fails, the fallback is to relax the patch versions only.

### 2.4 Installation commands (for later approval — NOT executed)

CPU environment (default, used for all primary results):

```powershell
uv venv --python 3.12 .venv
```
```powershell
.\.venv\Scripts\Activate.ps1
```
```powershell
uv pip install --index-url https://download.pytorch.org/whl/cpu torch==2.12.1
```
```powershell
uv pip install pandapower==3.5.6 numpy==2.4.6 pandas==2.3.3 scipy==1.18.1 networkx==3.7 numba==0.66.0 matpowercaseframes==2.1.1 scikit-learn==1.9.1 torch-geometric==2.8.1 matplotlib==3.11.2 pyarrow==26.0.1 pytest==9.2.0
```

Optional separate GPU environment (secondary timings only):

```powershell
uv venv --python 3.12 .venv-gpu
```
```powershell
uv pip install --python .venv-gpu --index-url https://download.pytorch.org/whl/cu126 torch==2.12.1
```

In the repository these become a `pyproject.toml` plus a `uv.lock` (or `uv pip compile --universal` output), with the PyTorch CPU index pinned for CI.

### 2.5 Licensing and redistribution

| Component | License | Verified how | Obligation |
|---|---|---|---|
| PGLib-OPF data (`.m` files) | **CC BY 4.0** | LICENSE file at tag v23.07 | Attribution; state changes. Redistribution allowed. |
| PGLib-OPF software | MIT | same file | n/a (we use data only) |
| pandapower | BSD-3-Clause | repo LICENSE text | keep notice if code is copied (we only import) |
| PYPOWER-derived code inside pandapower | BSD-style (PSERC) | file headers (`makeLODF.py`) | same |
| PyTorch | Apache-2.0 AND others (BSD, MIT, …) | PyPI `license_expression` | none for use |
| PyG | MIT | GitHub license API | none for use |
| numpy, pandas, scipy, scikit-learn, networkx | BSD-3-Clause family | PyPI metadata | none for use |
| matpowercaseframes | MIT | PyPI metadata | none for use |
| IEEE test systems | original public test cases; PGLib file headers name sources | to read during M1 | reproduce the header attribution in `NOTICE.md` |

Recommended: **vendor** the two `.m` files (98 KB total) with PGLib's LICENSE, a `NOTICE.md` (citation and statement "unmodified; operating conditions derived programmatically"), and `SHA256SUMS`. Project code under MIT.

---

## 3. Benchmark selection

### 3.1 Pinned source
- Repository: `power-grid-lib/pglib-opf`, release **v23.07** (2023-07-24, the latest release; no commits since).
- Tag commit: **`dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3`**.

| File | Size | SHA-256 |
|---|---|---|
| `pglib_opf_case118_ieee.m` (primary) | 80,336 B | `b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78` |
| `pglib_opf_case30_ieee.m` (development fixture) | 18,119 B | `cae3290639d989731d32428aacf30c0b918bc91db73bc54791f3aa62d3f76c70` |

Citation: Babaeinejadsarookolaee et al., "The Power Grid Library for Benchmarking AC Optimal Power Flow Algorithms," arXiv:1908.02788.

### 3.2 Measured case structure (read-only parse of the pinned files)

| Property | case118 | case30 |
|---|---|---|
| Buses / generators / branches | 118 / 54 / 186 (all in service) | 30 / 6 / 41 |
| Slack bus | 69 | 1 |
| Base kV levels | 138 (106 buses), 161 (1), 345 (11) | 1, 11, 33, 132 |
| pandapower mapping: line / trafo / impedance | **175 / 9 / 2** | 34 / 4 / 3 |
| Phase shifters | 0 | 0 |
| Transformers with positive B | 0 | 0 |
| Transformers with tap on low-voltage side | 0 | 0 |
| Parallel branch pairs | **7 pairs (14 branches)** | 0 |
| Islanding (bridge) branches | **9** | 3 |
| **Eligible non-islanding N-1 outages** | **177** | 38 |
| Graph diameter / mean shortest path (hops) | **14 / 6.31** | 6 / 3.31 |
| rateA range (median) | 72–7,218 MVA (153) | 20–267 MVA (33) |
| rateA = 0 | none | none |
| rateA = rateB = rateC | yes, all | yes, all |
| Total load | 4,242 MW / 1,438 Mvar | 283.4 MW / 126.2 Mvar |
| Sum of file Pg / sum of Pmax | 3,257.5 / 6,515 MW (**exactly 50%**) | 181.5 / 363 MW (50%) |
| Generator Vm setpoints | all 1.0 | all 1.0 |
| Cost model | polynomial, quadratic | same |

Impedance-mapped branches in case118 (different kV, tap 0 or 1): 86–87 (138→161 kV, 141 MVA) and 68–116 (345→138 kV, 7,218 MVA). **Both are bridges**, so neither is an eligible outage, but both are monitored.

case57 was also checked and rejected as a fixture: all buses have base kV 1.0, and pandapower would treat its 15 tap-changing branches as same-voltage transformers (warning path).

### 3.3 Implications
- The file `Pg`/`Vg` values are placeholders. Base operating points must come from a dispatch policy (§4.2).
- Because rateA = rateB = rateC, post-contingency overloads are judged against rateA (no separate emergency rating exists).
- The 9 bridge outages are excluded from screening by topology alone (deterministic, known before any simulation, identical across conditions). They are counted and reported separately.

---

## 4. Proposed experimental protocol

### 4.A Physical modeling

**A1. Branch mapping.** `pandapower.converter.from_mpc(file, f_hz=60)` parses the `.m` file with matpowercaseframes and calls `from_ppc`. Its rule (read from v3.5.6 source, `_branch_to_which`):
- **line** if both ends have equal base kV, TAP ∈ {0, 1}, SHIFT = 0;
- **transformer** if TAP ∉ {0, 1} or SHIFT ≠ 0; the HV side is the higher-kV bus and the ratio is placed on the HV side (`tap_side="hv"`);
- **impedance** element otherwise.

The converter returns a branch lookup (MATPOWER row → element type and index). The project keeps its **own canonical branch table** keyed by the MATPOWER row index (0–185), with from/to bus, element type, element index, original rateA and a parallel-group ID. Every result is stored in this canonical order.

**A2. Parallel lines and transformers.** Parallel branches remain separate elements with separate identities, ratings and labels. In the graph they are separate edges in a multigraph (PyG supports multi-edges natively). Outage of one member of a pair is an ordinary eligible contingency.

**A3. Outage population.** All in-service passive branches whose removal does not island the network: lines, transformers and impedance elements (177 in case118). Lines-only results are reported as a subset (stratified table). Rationale: transformer outages are standard N-1 events; excluding them would make the population smaller without simplifying anything.

**A4. Ratings.** The original MATPOWER rateA (MVA) for each canonical branch is stored at load time, independent of the pandapower element. pandapower's derived `max_i_ka` and `sn_mva` are never used for labels.

**A5. Overload definition (apparent power).**

  loading_l = max(|S_from,l|, |S_to,l|) / rateA_l, with |S| = √(P² + Q²) in MVA at each terminal,

taken from `res_line` (`p_from_mw`, `q_from_mvar`, `p_to_mw`, `q_to_mvar`), `res_trafo` (`p_hv_mw`, `q_hv_mvar`, `p_lv_mw`, `q_lv_mvar`) and `res_impedance` (`p_from_mw` …). Column names to be confirmed against v3.5.6 in M1 by a unit test.

**Not used:** `res_line.loading_percent` and `res_trafo.loading_percent`. These are current-based (`i_ka / max_i_ka`; `trafo_loading="current"` by default) and differ from MVA loading by |V|.

Label: **overloaded** if loading > **1.001** (0.1% tolerance absorbs OPF and solver tolerance at binding limits). Pre-registered sensitivity analysis at threshold 1.05.

**A6. Model fidelity verification (gate G1, before any data generation).**
1. Element counts match §3.2 (175/9/2 for case118; 34/4/3 for case30).
2. After `runpp`, pandapower's internal admittance matrix equals a reference `Ybus` built with `pandapower.pypower.makeYbus` directly from the raw MATPOWER arrays (bus order mapped through pandapower's lookup): max |ΔY| ≤ 1e-9 p.u. This checks taps, shifts, charging and impedance-element conversion in one test.
3. Internal branch `RATE_A` equals the original rateA for every branch (matters for OPF limits).
4. Total power balance: Σ generation − Σ load − Σ branch losses ≤ 1e-6 MW.
5. Unit checks: `net.sn_mva == 100`, bus `vn_kv` equals MATPOWER BASE_KV, f_hz = 60.

Fallback if (2) fails: solve AC power flow directly on the MATPOWER arrays with pandapower's bundled PYPOWER routines (`makeYbus`, `newtonpf`, `pfsoln`). This preserves MATPOWER's exact π-model with from-side tap. Cost: reactive-limit enforcement must then be hand-coded (PV→PQ switching), estimated +2 hours.

**A7. Power-flow settings (base and post-outage).**

| Setting | Value | Reason |
|---|---|---|
| Algorithm | Newton–Raphson (`algorithm="nr"`) | standard |
| `trafo_model` | `"pi"` | MATPOWER uses the π model; pandapower default is `"t"` |
| `calculate_voltage_angles` | True | transmission level |
| `tolerance_mva` | 1e-8 | pandapower default |
| `max_iteration` | 20 (first attempt) | |
| `enforce_q_lims` | True | post-contingency realism; same in base case |
| `check_connectivity` | True, **plus an assertion** that no bus became unsupplied | pandapower silently de-energizes isolated buses; any unexpected island is a bug |
| `distributed_slack` | False | single slack bus 69 (ext_grid); with fixed load, only loss changes reach the slack |
| `voltage_depend_loads` | no effect (constant-power loads) | |
| Generator setpoints | P and V from the dispatch policy | |

**Retry policy (post-outage; base uses the same list):**
1. `init="results"` warm start from the base-case solution, 20 iterations;
2. `init="dc"`, 20 iterations;
3. `init="flat"`, 50 iterations;
4. `algorithm="iwamoto_nr"`, `init="dc"`, 50 iterations.

If all fail → status `NONCONVERGED`. The attempt number used is stored for every case. Retrying changes only the numerical starting point, never the physics.

**A8. Base-case rejection.** A sampled condition is rejected (and logged with a reason code) if any of these hold: OPF fails; base AC PF fails all retries; any branch loading > 1.001; any bus voltage outside [Vmin − 0.005, Vmax + 0.005]; slack P outside its [Pmin, Pmax] by > 1 MW; duplicate of an accepted condition. Reason codes: `OPF_FAIL`, `PF_FAIL`, `PRE_OVERLOAD`, `VOLTAGE`, `SLACK_LIMIT`, `DUPLICATE`.

### 4.B Dataset generation

**B1. Load perturbation (seeded).** For condition i with loads indexed by bus b in PGLib area a(b):

  P_b = P_b⁰ · g · r_a(b) · ε_b,  Q_b = Q_b⁰ · g · r_a(b) · ε_b (constant power factor)

| Factor | Distribution | Proposed range |
|---|---|---|
| Global level g | Uniform | [0.85, 1.10] (upper bound may be reduced by the pilot rule only) |
| Area factor r_a (case118 has 3 areas) | Normal(1, 0.05), truncated to ±2σ | |
| Bus factor ε_b | LogNormal(0, 0.05), truncated to ±2σ | |

Zero loads stay zero. These ranges are proposed defaults, not data-derived; they represent moderate daily variation. The configuration is frozen after the pilot.

Random numbers: `numpy.random.Generator(PCG64)` from `SeedSequence(root_seed, spawn_key=(i,))`. Separate root seeds for **pilot** and **main** datasets so pilot draws can never reappear in the main set.

**B2. Dispatch policy (required; PGLib Pg/Vg are placeholders).**
- **Policy A (recommended): AC-OPF per condition** (`pandapower.runopp`, PIPS solver) with PGLib quadratic costs, generator P/Q limits, bus voltage limits and branch MVA limits (rateA). Output: generator P and V setpoints, then AC PF as in A7. Produces economically dispatched, N-0-secure, congested operating points, which is how real systems are operated.
- **Policy B (fallback): DC-OPF** (`rundcopp`) with rateA limits for P; V setpoints 1.0 p.u.; then AC PF and A8 acceptance.
- Switch to B only if the pilot shows AC-OPF failure > 20% of samples or > 10 s per condition. The switch is decided before main generation and recorded.

**B3. Contingency population.** 177 eligible outages per condition (case118). Monitored branches: all 185 other branches, including bridges and the two impedance elements. The outaged branch is masked from labels and metrics.

**B4. Pre-existing overloads.** Excluded by construction (A8 rejects base conditions with loading > 1.001). Therefore every post-contingency overload is new.

**B5. Special outcomes.**

| Outcome | Handling |
|---|---|
| Islanding outage | Excluded from the eligible set a priori (9 bridges); counted |
| Unexpected island during PF | Assertion failure → bug, not data |
| AC non-convergence after retries | Status `NONCONVERGED`; branch labels undefined; kept in the dataset; reported separately (§4.F) |
| rateA = 0 / invalid | None in case118; loader asserts rateA > 0 |
| Disconnected components in base | None (verified connected); loader asserts single component |

**B6. Pilot (development only).**
1. case30: functional run (end-to-end pipeline, ~10 conditions).
2. case118 pilot: 20 conditions from the **pilot seed**. Measure base acceptance rate, positive-contingency prevalence, positive branch prevalence, non-convergence rate, OPF and PF runtime, peak memory.
3. Pilot data is never used for training, validation or testing.

**B7. Minimum support requirements (on the test split).**
- ≥ 50 positive (overloading) contingency instances,
- spread over ≥ 15 distinct test conditions,
- ≥ 100 positive (contingency, branch) pairs.

**B8. Sizing rules (applied only from pilot statistics, before main generation).**
- Default N = **200 accepted conditions** (split 120 / 40 / 40). Reason: 120 conditions gives only 18 test conditions, which makes grouped confidence intervals very wide.
- If pilot prevalence projects test support below B7 at N = 200: raise N up to a hard maximum of **400**.
- If base acceptance < 70%: lower the upper bound of g in steps of 0.05 (minimum 1.00).
- If positive-contingency prevalence per condition exceeds 20% (the primary budget): keep the budget, but report **oracle-normalized recall** (recall ÷ best achievable recall at that budget).
- After main generation, N is never changed. There is no regeneration after test results are seen.

**B9. Format and provenance.**

| Artifact | Format | Content |
|---|---|---|
| `conditions.parquet` | Parquet | condition_id, seed path, g, area factors, status, reason code, OPF cost, runtimes |
| `base_state/` | Parquet | per-condition bus (P, Q, Vm, Va) and branch (P/Q both terminals, loading) base results |
| `contingency_status.parquet` | Parquet | condition_id, outage branch, status, retry attempt, iterations, runtime |
| `loading_post.npy` | float32 [N, 177, 186] | post-outage MVA loading; NaN for outaged branch or non-converged case |
| `splits.json` | JSON | condition IDs per split, salt, SHA-256 of the file |
| `manifest.json` | JSON | git commit, config hash, package versions, PGLib commit and file hashes, SHA-256 of every artifact |

Condition ID: `c118-main-{index:04d}`. Contingency ID: `{condition_id}/k{branch_row:03d}`.

Storage estimate: labels 200 × 177 × 186 × 4 B ≈ 26 MB; everything < 200 MB.

**B10. Simulation count and runtime (estimates; to be measured in the pilot).**
- AC power flows: 200 × (1 base + 177) ≈ **35,600** plus retries.
- OPF runs: ≈ 200–260 (including rejected samples).
- Per-call time for a 118-bus pandapower NR with numba: **estimated 10–40 ms** (pandas overhead dominates; not measured here).
- Serial total: about **6–24 minutes of PF + 4–20 minutes of OPF**. With 4 worker processes: **~5–15 minutes wall-clock**.

### 4.C Leakage prevention

1. **Split unit = operating condition.** A seeded permutation of accepted condition IDs (fixed salt) assigns 60/20/20. All 177 contingencies and all branch records of a condition stay in one split. The split file is hashed and committed before any model is fit.
2. **Duplicates.** Any two conditions whose load vectors differ by < 1e-6 MW in max-abs norm are duplicates; the later one is rejected at generation time. Diagnostic: nearest-neighbor distance from each test condition to the training set, compared with within-training distances (reported, not used for decisions).
3. **Training-only statistics.** Feature scalers, residual-target statistics and sample weights are fit on the training split only and saved.
4. **Validation-only decisions.** Hyperparameters, early stopping, decision thresholds and choice of conventional comparator use the validation split only.
5. **Locked test set.** Test labels live in a separate file. The evaluation script reads them only with `--final` and only when the hashes of the frozen configs, model weights and thresholds match a committed `freeze.json` (git tag `protocol-freeze`). The automatic support check (B7) on test reports pass/fail only.
6. **Support failure on test.** If B7 fails on test, results are reported as "inconclusive: insufficient support". No regeneration, no re-splitting.
7. **Feature firewall.** A schema test asserts that the feature builder's inputs come only from base-state tables and static network data. Post-outage AC results (`loading_post.npy`, `contingency_status.parquet`) are not importable by the feature module.
8. **No oracle on non-convergence.** No method sees convergence status at screening time.

### 4.D Conventional baselines

**D1. Exhaustive AC (reference).** For each of the 177 eligible outages: set the branch out of service, run A7 with warm start, restore. One reusable network object per worker (no deep copies), numba enabled. This is both the label generator and the timing reference. It is not slowed down artificially.

**D2. DC/LODF screening (vectorized).**
- Build the DC model from the raw MATPOWER arrays: `pandapower.pypower.makeBdc` (b = 1/(x·tap), shift injections), `makePTDF` with slack 69, `makeLODF` (verified to exist in v3.5.6).
- PTDF and LODF depend on topology only. They are computed **once** for case118 (186 × 186) and reused for every condition (reusable preprocessing, timed separately).
- Per condition: base DC flows f; post-outage flows for all outages at once, F_post = f·1ᵀ + LODF ⊙ (1·fᵀ) (a 186 × 186 matrix operation); loading = |F_post| / rateA; contingency score = max loading over monitored branches.

**D3. AC-informed LODF proxy (stronger conventional variant).**
- Uses the base **AC** solution, which is pre-outage information available to every method.
- For each terminal t of monitored branch l and outage k: P̂_l,t = P_l,t + LODF_lk · P_k,from; Q̂_l,t = Q_l,t (base reactive flow kept); Ŝ_l = maxₜ √(P̂_l,t² + Q̂_l,t²); loading = Ŝ_l / rateA_l.
- This corrects the two largest DC errors (base-case AC active flow and reactive loading).

**D4. LODF validation (gate G3).**
- For every eligible k: rebuild B without k, solve the DC power flow explicitly, compare with LODF-predicted flows. Tolerance: max |Δf| ≤ 1e-6 p.u.
- Orientation: flows positive from F_BUS to T_BUS. Test with a synthetic 4-bus case that includes a reversed branch, a parallel pair, an off-nominal tap and a phase shifter.
- Islanding detection: 1 − H_kk < 1e-8 (the LODF denominator) must flag exactly the 9 graph bridges.
- Numerical: float64 throughout; bridge columns masked to NaN, not left as ±inf.

### 4.E Machine-learning models

**E1. Target (recommended change).** Regress the post-outage MVA loading ratio y_lk for every monitored branch, instead of only training a weighted-BCE classifier.
- Dense supervision: every branch contributes signal, not just the rare positives.
- Same units as D2/D3, so ranking and thresholding are identical for all methods.
- The threshold sensitivity analysis comes for free.

Loss: Huber (δ = 0.05) on y, with weight w = 1 + α · 1[y ≥ 0.9], α = min(50, train negatives/positives) computed on training data only. Physics variants predict the **residual** y − loading_proxy (D3), so the model learns a correction to LODF.

**E2. 2 × 2 model grid (comparable information).**

| | Pure (no LODF features) | Physics (LODF features + residual target) |
|---|---|---|
| Gradient boosting | GBM-pure (ablation) | **GBM-phys** |
| GNN | GNN-pure (ablation) | **GNN-phys** (primary ML model) |

Both families receive the same raw inputs: static branch parameters, base AC state and outage identity. Physics variants additionally receive LODF_lk, D2 loading and D3 proxy loading.

**E3. Features (pre-outage and static only).**
- **Node (bus):** P_load, Q_load, P_gen, Q_gen (base AC, p.u.); Vm; sin and cos of (Va − Va_slack); bus type one-hot; P headroom (Pmax − Pg); Q headroom up and down; outage-endpoint flags; equivalent outage injection (+P_k at the from endpoint, −P_k at the to endpoint, same for Q). The injection encodes the outage the way LODF does.
- **Edge (branch):** r, x, b, tap, shift; log rateA; is_trafo; is_impedance; base P and Q at both terminals ÷ rateA; base loading; parallel-group size. Physics variant adds LODF_lk, DC loading_lk, proxy loading_lk.
- **GBM row = (condition, outage k, monitored l):** edge features of l and of k; node features at the endpoints of l and of k; hop distance between k and l. Physics variant adds the three LODF features.

**E4. GNN architecture.**
- Graph: post-outage topology (outaged edge removed from message passing; its identity is still encoded through the endpoint features). Each branch becomes two directed edges; flow features flip sign on the reverse edge.
- Encoder: linear node and edge embeddings to hidden size H.
- Message passing: L × `GINEConv` (MLP: Linear–ReLU–Linear, `edge_dim=H`), residual connections, LayerNorm, dropout 0.1.
- Global context: mean-pooled graph vector g concatenated into the head (cheap long-range information, since diameter 14 > L).
- Branch head: MLP on [h_u + h_v, |h_u − h_v|, e_l, g] (symmetric in u and v) → ŷ_l (pure) or Δ̂_l added to proxy loading (physics).
- Why GINEConv: native edge features, sum aggregation (more expressive than mean), simple, no compiled extensions. Alternatives considered: GATv2 with `edge_dim` (attention adds tuning cost without a clear advantage here), NNConv (heavier).

**E5. Bounded tuning (validation only).**
- GNN grid (8 configs): L ∈ {3, 5}, H ∈ {64, 128}, lr ∈ {1e-3, 3e-3}; AdamW, weight decay 1e-4, batch 32 graphs, ≤ 150 epochs, early stopping patience 15 on validation loss. Select by validation recall@20%, ties broken by validation loss. Final model: the selected config trained with 3 seeds; predictions averaged (seed ensemble).
- GBM grid (≤ 8 configs): `HistGradientBoostingRegressor`; max_leaf_nodes ∈ {31, 63}, learning_rate ∈ {0.05, 0.1}, l2 ∈ {0, 1}; early stopping on validation. Training rows ≈ 120 × 177 × 185 ≈ 3.9M (≈ 0.6 GB as float32 with ~40 features). If memory fails: keep all rows with y ≥ 0.5 or proxy ≥ 0.5 plus a fixed-seed 20% sample of the rest, with inverse-sampling weights (documented).

**E6. Thresholds and aggregation.**
- Contingency score = max predicted loading over monitored branches (same for every method).
- Fixed-budget mode: verify the top ⌈b · 177⌉ contingencies per condition, b ∈ {10%, 20%, 50%}.
- Threshold mode: per method, the score threshold that reaches ≥ 99% contingency recall on **validation**; applied unchanged to test.

**E7. Batched inference.** All 177 contingency graphs of one condition form one PyG batch. CPU, fixed thread count. Feature construction from the base state is inside the timed region.

### 4.F Evaluation and acceptance criteria

**F1. Primary endpoint (one, pre-registered).**
Contingency-level recall at the **20% AC-verification budget** on test conditions, micro-averaged over all converged positive contingencies:

  recall@20% = (# overloading contingencies ranked in the top 20% of their condition) / (# overloading contingencies).

Primary comparison: **GNN-phys versus the conventional comparator**, where the comparator is whichever of D2/D3 has higher validation recall@20% (fixed before the test set is opened).

**F2. Secondary metrics (all methods, test split).**
- Contingency level: recall, false-negative rate, precision, F1, average precision; recall at 10% and 50%; missed overloading contingencies (count, list).
- Branch level (diagnostic): recall, precision, F1, AP on (k, l) pairs at threshold 1.001; missed overloaded branches.
- System view: under AC verification, every overload inside a verified contingency is found exactly, so branch recall at budget b = share of overloaded (k, l) pairs whose k was verified.
- Threshold mode: test recall and AC calls used at the validation threshold.
- Raw support: positive and negative counts at contingency and branch level per split.
- Oracle recall at each budget (prevalence ceiling).
- Stratified tables: lines vs transformers; load level tertiles.
- Sensitivity: everything at threshold 1.05.

**F3. Islanding and non-convergence.**
- Islanding outages: excluded; count reported (9 per condition, constant).
- Non-converged contingencies: excluded from primary metrics; reported as count and rate per split. Secondary metric: recall if non-converged cases are counted as positives (an operator would study them). Also reported: the rank each method gave them (were they inside the budget?).

**F4. Timing protocol.**
- Hardware: this laptop, AC power, high-performance mode, other heavy apps closed; logged CPU frequency governor state where available.
- Threads: all methods run single-threaded (`OMP/MKL/OPENBLAS_NUM_THREADS=1`, `torch.set_num_threads(1)`). A secondary run uses 8 threads for every method.
- Warm-up: 3 untimed conditions; then all test conditions timed with `time.perf_counter_ns`.
- Reported per condition: screening time (features + scoring), AC verification time, end-to-end time; **median and p95**.
- Reusable preprocessing reported separately: PTDF/LODF construction, model loading.
- Batch size: one condition (177 contingencies) per batch.
- GPU timing: optional, separate table, CUDA synchronized, never mixed with CPU results.

**F5. Statistics.**
- Grouped bootstrap over test conditions, B = 2,000, percentile 95% CIs for each metric.
- Paired differences (method A − method B) computed on the same resamples.
- No significance testing beyond the one primary comparison; secondary comparisons are descriptive.

**F6. What counts as a meaningful GNN advantage (pre-registered decision rule).**
All three must hold on test:
1. GNN-phys recall@20% − comparator recall@20% ≥ **2 percentage points** (judgment threshold, not derived from data);
2. the 95% bootstrap CI of that difference excludes 0;
3. GNN-phys misses fewer overloading contingencies in total than the comparator.

Secondary questions: Does GNN-phys beat GBM-phys (is the graph needed)? Does GNN-phys beat GNN-pure (is physics needed)?

**F7. Challenge to the preliminary targets.**

| Target | Problem | Proposed replacement |
|---|---|---|
| Contingency recall ≥ 95% | Absolute number; depends on budget and prevalence; for security screening 95% is low | Report recall at fixed budgets and at the validation-chosen 99% threshold; success is relative to the comparator (F6) |
| Branch recall ≥ 90% | Threshold-dependent; under AC verification branch recall equals contingency coverage | Diagnostic only |
| ≥ 50% fewer AC calls | True for any budget ≤ 50% by construction | AC calls needed to reach 99% validation recall, compared across methods |
| ≥ 2× end-to-end speedup vs exhaustive AC | Follows from the budget; LODF gets it too at lower cost | Report screening overhead vs LODF and end-to-end time at matched recall |
| Competitive vs LODF and GBM | **This is the real test** | Kept as primary (F1, F6) |

**F8. Negative results.** The README headline reports the primary endpoint as measured, whatever the sign, e.g. "GNN-phys did not outperform the AC-informed LODF proxy at the 20% budget (difference X pp, 95% CI [a, b])." All pre-registered tables are published regardless of outcome. Results that contradict the hypothesis are not moved to an appendix.

**F9. Engineering completion versus experimental success.**
- **Engineering complete:** pipeline reproduces from a clean clone, CI green on Windows and Ubuntu, frozen evidence committed, README and reproduction guide done.
- **Experimental success:** F6 holds.
- One can be achieved without the other. Both are reported separately.

**F10. Saved evidence.** Raw per-contingency scores for every method, per-branch predictions for test, timing logs, split manifest, all configs, model weights with SHA-256, the `freeze.json`, bootstrap outputs, figures, and the generation manifest.

### 4.G Repository plan

```
gnn-outage-screening/
├─ pyproject.toml, uv.lock
├─ README.md, REPRODUCE.md, LICENSE (MIT), NOTICE.md (PGLib CC BY 4.0 attribution)
├─ data/benchmarks/pglib-v23.07/   (2 vendored .m files, PGLib LICENSE, SHA256SUMS)
├─ configs/                        (dataset.toml, models.toml, eval.toml, freeze.json)
├─ src/gridscreen/
│  ├─ benchmark.py   (load, hash check, convert, fidelity checks)
│  ├─ powerflow.py   (AC PF, retries, MVA loading)
│  ├─ dispatch.py    (AC-OPF / DC-OPF policy)
│  ├─ generate.py    (conditions, contingencies, manifests)
│  ├─ lodf.py        (PTDF/LODF, DC validation, AC proxy)
│  ├─ features.py, split.py
│  ├─ models/gbm.py, models/gnn.py, train.py
│  ├─ evaluate.py, timing.py, stats.py
│  └─ demo.py        (CLI: rank contingencies for one condition, verify top-k with AC)
├─ tests/
│  ├─ unit/          (MVA formula, split disjointness, feature firewall, seed determinism,
│  │                  LODF vs explicit DC on synthetic 4-bus, bridge detection)
│  └─ integration/   (case30 real pandapower conversion + AC PF + one contingency;
│                     Ybus fidelity; 2-epoch GNN smoke test)
├─ results/          (frozen evidence: metrics, predictions, timings, figures, manifests)
└─ .github/workflows/ci.yml   (windows-latest + ubuntu-latest, Python 3.12, CPU torch, < 10 min)
```

No services, no database, no dashboard. Streamlit is out of the MVP.

---

## 5. Architecture summary

| Method | Inputs | Output | Cost per condition |
|---|---|---|---|
| Exhaustive AC | full model | exact loading | 177 NR solves |
| DC/LODF | base injections + precomputed LODF | loading estimate | one 186×186 matrix op |
| AC-proxy LODF | base AC flows + LODF | MVA loading estimate | one 186×186 matrix op |
| GBM-phys / pure | per-(k, l) tabular rows | loading (residual) | ≈ 33k rows predicted |
| GNN-phys / pure | 177 graphs, 118 nodes, 370 directed edges | loading per branch (residual) | one batched forward pass |

---

## 6. Leakage strategy
See §4.C. Summary: condition-level split before fitting; hashed split manifest; training-only statistics; validation-only decisions; test labels gated by a hash-checked freeze; feature firewall test; no convergence oracle.

---

## 7. Acceptance criteria and statistics
See §4.F. Summary: one primary endpoint (recall@20% vs the validation-chosen conventional comparator), grouped bootstrap CIs, pre-registered decision rule (≥ 2 pp, CI excludes 0, fewer misses), mandatory reporting of negative results.

---

## 8. Runtime, memory and effort estimates

All runtime numbers are **estimates** from problem size; none were measured. The pilot (B6) measures them.

| Item | Estimate |
|---|---|
| Dataset generation (200 conditions, 4 workers) | 10–35 min wall-clock (PF + OPF) |
| LODF screening, all test conditions | < 1 s total |
| GBM tuning (8 configs, ~3.9M rows) | 10–40 min CPU |
| GNN tuning (8 configs) + final 3 seeds × 2 variants | 1.5–3 h CPU (~5–8 s/epoch, ≤ 50 epochs typical with early stopping); roughly 3–5× faster if the cu126 GPU build works |
| Final evaluation + bootstrap + timing | 10–20 min |
| Peak RAM | generation 1–2 GB (4 workers); GBM 1–2 GB; GNN < 1 GB |
| VRAM (optional) | < 1 GB |
| Disk | < 200 MB data + < 50 MB models |

**Active development effort (honest estimate):**

| Milestone | Hours |
|---|---|
| M0 Environment lock, CI skeleton, gate G0 | 1–1.5 |
| M1 Benchmark loading, converter fidelity, gate G1 | 2–3 |
| M2 AC PF, MVA loading, retries, integration test | 1–1.5 |
| M3 LODF, DC validation, AC proxy, gate G3 | 1.5–2 |
| M4 Dispatch, generator, pilot, gate G2, main generation | 2–3 |
| M5 Features, split, GBM | 1.5–2 |
| M6 GNN and training | 2–3 |
| M7 Freeze, final evaluation, bootstrap, timing | 2–2.5 |
| M8 README, figures, CLI demo | 1.5–2 |
| **Total** | **15–20.5 h** |

The 8–12-hour MVP target is **not realistic for the full protocol**. A 12–14-hour MVP is realistic with the fallback scope below. Both fit the 30-hour cap with margin for one failed gate.

**Fallback scope (keeps experimental validity):** drop GNN-pure and GBM-pure ablations; GNN grid 4 configs; 1 seed for tuning, 3 seeds only for the final model; skip the 8-thread timing run and GPU timing. Keep: D1, D2, D3, GBM-phys, GNN-phys, primary endpoint, bootstrap, frozen evaluation.

---

## 9. Implementation milestones and gates

| Gate | Pass condition | If it fails |
|---|---|---|
| G0 (M0) | Universal lock resolves; imports and a tiny PyG forward pass work on Windows and Ubuntu CI | Relax patch versions only; report |
| G1 (M1) | Ybus match ≤ 1e-9; rateA preserved; element counts; power balance | Fallback to PYPOWER-array AC solver (A6) |
| G3 (M3) | LODF vs explicit DC ≤ 1e-6 p.u. for all 177 outages; bridges = 9 | Fix before any data generation |
| G2 (M4 pilot) | Base acceptance ≥ 70%; non-convergence ≤ 5%; projected test support meets B7 at N ≤ 400 | Apply B8 rules once; if still failing → stop and report (NO-GO for case118 as configured) |
| Freeze (M7) | All configs, weights, thresholds hashed into `freeze.json` and tagged | Test set stays locked |

---

## 10. Risks, assumptions, open questions

### 10.1 Strongest reasons the experiment could fail or mislead (Task 4)

1. **Ceiling effect from LODF (most likely).** For single outages on a 118-bus system at moderate loading, the AC-informed proxy probably ranks most overloading contingencies correctly. Remaining errors should concentrate in heavily reactive branches, transformers and near-threshold cases. A GNN can gain only there. Expected outcome: a small or zero advantage. Mitigation: physics-residual design (learn only what LODF misses), budgets of 10% where differences are larger, and honest reporting.
2. **Label prevalence depends on the dispatch policy.** AC-OPF makes many lines bind at 100% in the base case, which could make overloads very common (recall capped by the budget) or, if PGLib ratings are loose, rare. Unknown until the pilot; B8 rules handle both directions before the test set is touched.
3. **Small test set.** 40 test conditions are still few. Mitigation: grouped bootstrap; report CIs prominently; N up to 400 allowed.
4. **Locality of message passing.** Diameter 14 hops, mean path 6.3 hops versus 3–5 layers. A pure GNN cannot represent global redistribution. Mitigation: global pooling in the head, LODF features in the physics variant; the pure GNN is kept as an ablation that is expected to underperform.
5. **Near-threshold label noise.** OPF pushes lines to exactly 100%; tiny numerical differences flip labels. Mitigation: 1.001 tolerance and the 1.05 sensitivity analysis.
6. **Converter fidelity.** Current-based loading, default T-model transformers, impedance elements. Mitigation: gate G1 and own MVA computation.
7. **OPF convergence and runtime.** PIPS can fail on stressed samples. Mitigation: rejection with reason codes, Policy B fallback decided in the pilot.
8. **Memory.** 1.4 GB free at inspection. Mitigation: close apps, 4 workers, row sampling fallback for GBM.
9. **Dependency risk to schedule.** Low to moderate: all pins are pure Python or have cp312 wheels for both OSes; the untested parts are transitive resolution and pandas 2.3.3 with numpy 2.4.6 (gate G0, ~1 hour worst case).
10. **Generalization claim is narrow.** Test conditions come from the same load distribution and topology. The claim must be limited to "unseen operating conditions of the same network and sampling distribution".

**Is a physics-assisted GNN more defensible? Yes.** It answers a sharper question ("Can a GNN learn the AC correction to LODF?"), it is less handicapped by locality, and it is what a power-systems interviewer will expect. The pure GNN remains as an ablation, so the interview story can show *why* physics helps.

### 10.2 Smallest technically meaningful experiment
IEEE-118 (PGLib v23.07) · AC-OPF dispatch · 200 conditions · 177 non-islanding N-1 outages · methods: exhaustive AC, DC/LODF, AC-proxy LODF, GBM-phys, GNN-phys · primary endpoint recall@20% vs the validation-chosen conventional comparator · grouped bootstrap · frozen evaluation. Optional stretch: GNN-pure ablation, a distribution-shift test set (g ∈ [1.10, 1.20], generated with the same frozen generator before training), GPU timing.

### 10.3 Assumptions
- PGLib "typical" case ratings are meaningful post-contingency limits (rateA = rateB = rateC).
- Constant-power loads with constant power factor.
- Generators hold P after an outage; the single slack absorbs loss changes. No AGC, no corrective actions.
- pandapower AC-OPF (PIPS) is an acceptable stand-in for economic dispatch.

### 10.4 Open questions for the reviewer and Ryan
1. Approve Python 3.12 instead of 3.11?
2. Approve AC-OPF dispatch (Policy A) with DC-OPF fallback?
3. Include transformer and impedance outages (recommended), or lines only?
4. Approve the regression target with physics residual instead of weighted BCE?
5. Approve N = 200 (60/20/20) instead of ~120 (70/15/15)?
6. Approve the primary endpoint and the 2-percentage-point decision threshold?
7. Is the 15–20-hour full scope acceptable, or should the fallback scope be the plan?

### 10.5 Literature context (located by search; abstracts only, not reviewed in full)
- Donnot et al., "Anticipating contingencies in power grids using fast neural net screening," arXiv:1805.02608 — neural ranking of N-1/N-2 contingencies.
- "Graph Neural Networks for Fast Contingency Analysis of Power Systems," arXiv:2310.04213 — GNN with physics-informed training for contingency analysis.
- Narimani et al., "Generalized Contingency Analysis Based on Graph Theory and Line Outage Distribution Factor," arXiv:2007.07009 — LODF-based screening baseline.

No source found in this bounded search settles whether GNNs beat AC-informed LODF ranking on IEEE-118; a literature check is recommended during M0 if the reviewer wants one.

---

## 11. Recommendation: **CONDITIONAL GO**

Conditions:
1. Reviewer approves the changes in §0 (Python 3.12, dispatch policy, MVA computation, reframed targets, physics-residual primary model).
2. Gate G0 passes (dependency lock on Windows and Ubuntu).
3. Gate G1 passes (converter fidelity) before any data is generated.
4. Gate G3 passes (LODF validation).
5. Gate G2 passes in the pilot; otherwise stop and report rather than tune the benchmark toward a result.

---

## 12. What was and was not executed

**Executed (read-only or scratch-only):**
- System queries: `Get-CimInstance` (OS, CPU, RAM, GPU, computer model), `Get-PSDrive`, `Get-Process` (memory), `nvidia-smi`, `nvcc --version` (not found), `py -0p`, `where.exe python`, `git --version`, `gh --version`, `docker --version`, `conda --version` (not found), `uv --version`, `uv python list --only-installed`, `pip list` per interpreter, `python -c "import torch …"` and `import sklearn` version checks.
- `wsl -l -v`, `wsl --status`, and one read-only command inside Ubuntu-24.04 (uname, free, df, python3 version, nvidia-smi -L). **Side effect:** this started the stopped WSL VM; it shuts down on its own when idle.
- Depth-limited listing of `pyvenv.cfg` locations under the home folder (excluding Documents, AppData, OneDrive). No venv was opened.
- Network reads: PyPI JSON API, download.pytorch.org wheel indexes, PyG installation docs, Context7 pandapower docs, GitHub API metadata (PGLib releases, tag, license; pandapower and PyG licenses), one bounded literature search.
- Downloaded for reading into the session scratchpad (outside any project): 4 pandapower v3.5.6 source files and 3 PGLib v23.07 `.m` files (case118, case30, case57).
- Two throwaway inspection scripts in the scratchpad that parse the `.m` files and compute counts, bridges and diameter (no project code).
- This report written to the session folder.

**Not executed or modified:**
- No package installs, upgrades or uninstalls; no virtual environment created.
- No repository created or initialized; no git commits; nothing pushed or published.
- No power-flow simulation, OPF, dataset generation or model training.
- No changes to Portfolio Studio, existing projects, system settings or WSL configuration.
- The completed early-exit project was not opened or read (its `.venv` path appeared once in a directory listing).
- Codex was not used.
