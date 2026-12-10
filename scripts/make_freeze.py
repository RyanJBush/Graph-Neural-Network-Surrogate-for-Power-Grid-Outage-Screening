"""Freeze manifests (PROTOCOL.md, section C).

freeze1.json  — dataset/protocol freeze (tag freeze-1). Never rewritten after the tag.
freeze1a.json — pre-generation code freeze (tag freeze-1a): code written after freeze-1 that implements
                the frozen protocol (dataset driver, split, features, integrity checks), pinned before any
                main data existed. It also re-hashes every freeze-1 file to prove none changed.

  uv run python scripts/make_freeze.py --check               # verify freeze1.json (recorded files)
  uv run python scripts/make_freeze.py --check --generation  # verify freeze1a.json
  uv run python scripts/make_freeze.py --generation          # write freeze1a.json (only before generation)
"""
import hashlib
import json
import sys
from pathlib import Path

from gridscreen import dispatch as d
from gridscreen.benchmark import PGLIB_COMMIT
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD

ROOT = Path(__file__).resolve().parents[1]
F1 = ROOT / "freeze1.json"
F1A = ROOT / "freeze1a.json"


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def freeze1_files() -> list[str]:
    return ["docs/PROTOCOL.md", "pyproject.toml", "uv.lock",
            *sorted(rel(p) for p in (ROOT / "src/gridscreen").glob("*.py")),
            *sorted(rel(p) for p in (ROOT / "data/benchmarks/pglib-v23.07").iterdir())]


GENERATION_FILES = ["src/gridscreen/dataset.py", "src/gridscreen/features.py", "scripts/generate_main.py",
                    "scripts/check_dataset.py", "scripts/repro_check.py", "scripts/make_freeze.py",
                    ".gitattributes"]


def config() -> dict:
    return {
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
    }


def check(path: Path) -> int:
    old = json.loads(path.read_text())
    bad = sorted(f for f, h in old["sha256"].items() if not (ROOT / f).exists() or sha(ROOT / f) != h)
    cfg_ok = old["config"] == json.loads(json.dumps(config()))
    ok = not bad and cfg_ok
    added = sorted(set(freeze1_files()) - set(old["sha256"])) if path == F1 else []
    name = "FREEZE1A" if path == F1A else "FREEZE1"
    print(f"{name} OK" if ok else f"{name} CHANGED: {bad} config_same={cfg_ok}")
    if added:
        print(f"  files added to src/ after this freeze (pinned by freeze1a, not freeze1): {added}")
    return 0 if ok else 1


if __name__ == "__main__":
    gen = "--generation" in sys.argv
    if "--check" in sys.argv:
        sys.exit(check(F1A if gen else F1))
    if not gen:
        sys.exit("freeze1.json is tagged and must not be rewritten")
    if (ROOT / "data/generated/main/manifest.json").exists():
        sys.exit("refusing: main dataset already exists; freeze1a must predate it")
    if check(F1):
        sys.exit("freeze-1 files changed; refusing to write freeze1a")
    f1 = json.loads(F1.read_text())
    m = {"freeze": "1a", "scope": "pre-generation implementation of the frozen protocol",
         "parent_freeze_sha256_of_freeze1_json": sha(F1), "config": config(),
         "sha256": {**{f: sha(ROOT / f) for f in GENERATION_FILES}, **{f: sha(ROOT / f) for f in f1["sha256"]}}}
    F1A.write_text(json.dumps(m, indent=1) + "\n")
    print(f"wrote {F1A.name}: {len(m['sha256'])} files hashed")
