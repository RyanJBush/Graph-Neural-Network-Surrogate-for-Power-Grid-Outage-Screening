# GNN surrogate for power-grid N-1 outage screening (work in progress)

Status: milestone 1 (environment, simulator fidelity, DC/LODF baselines, pilot). No model has been
trained; no main dataset exists. Protocol: [docs/PROTOCOL.md](docs/PROTOCOL.md).

```powershell
uv sync --locked
uv run python scripts/smoke_g0.py
uv run pytest -q
```

Benchmark data: PGLib-OPF v23.07 (CC BY 4.0), see [NOTICE.md](NOTICE.md). Code: MIT.
