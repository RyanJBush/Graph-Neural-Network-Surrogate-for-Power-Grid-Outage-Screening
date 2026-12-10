"""Write freeze1.json: dataset/protocol freeze (PROTOCOL.md, section C, freeze 1).

Hashes every file that defines the dataset and protocol, plus the frozen generation config.
Verify later with: uv run python scripts/make_freeze.py --check
"""
import hashlib
import json
import sys
from pathlib import Path

from gridscreen import dispatch as d
from gridscreen.benchmark import CASES, PGLIB_COMMIT
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "freeze1.json"
FILES = ["docs/PROTOCOL.md", "pyproject.toml", "uv.lock",
         *sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "src/gridscreen").glob("*.py")),
         *sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT / "data/benchmarks/pglib-v23.07").iterdir())]


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def manifest() -> dict:
    return {
        "freeze": 1, "scope": "dataset/protocol (before main generation)",
        "protocol_version": "1.2",
        "config": {
            "case": "case118", "pglib_commit": PGLIB_COMMIT,
            "n_accepted_conditions": 200, "split_counts": {"train": 120, "val": 40, "test": 40},
            "split_unit": "operating condition", "split_salt": "gridscreen-freeze1-split-v1",
            "main_root_seed": d.MAIN_ROOT_SEED, "pilot_root_seed_excluded": d.PILOT_ROOT_SEED,
            "load_model": d.LOAD_MODEL, "acceptance": d.ACCEPT,
            "dispatch_policy": "A: AC-OPF proposal (OPF_FLOW_LIM=0) + independent audit + AC PF acceptance",
            "opf_kwargs": d.OPF_KW,
            "label_threshold": LABEL_THRESHOLD, "sensitivity_threshold": SENSITIVITY_THRESHOLD,
            "eligible_outages": 177,
            "primary_endpoint": "micro contingency recall at 89/177 (50.28%), label 1.001",
            "success_rule": "GNN-phys - comparator >= 2 pp and paired grouped-bootstrap 95% CI > 0",
            "workers": 1,
        },
        "sha256": {f: sha(ROOT / f) for f in FILES},
    }


if __name__ == "__main__":
    m = manifest()
    if "--check" in sys.argv:
        old = json.loads(OUT.read_text())
        bad = {f for f in set(old["sha256"]) | set(m["sha256"]) if old["sha256"].get(f) != m["sha256"].get(f)}
        same_cfg = old["config"] == json.loads(json.dumps(m["config"]))
        print("FREEZE1 OK" if not bad and same_cfg else f"FREEZE1 CHANGED: {sorted(bad)} config_same={same_cfg}")
        sys.exit(0 if not bad and same_cfg else 1)
    OUT.write_text(json.dumps(m, indent=1) + "\n")
    print(f"wrote {OUT.name}: {len(m['sha256'])} files hashed")
