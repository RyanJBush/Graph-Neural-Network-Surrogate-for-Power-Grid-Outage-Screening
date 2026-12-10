"""Post-evaluation checks on committed final artifacts: headline numbers re-derive, demo runs."""
import os
import subprocess
import sys

import pytest

from gridscreen.dataset import ROOT

pytestmark = pytest.mark.integration
FINAL = ROOT / "results" / "final" / "final_evaluation.json"
ENV = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True, env=ENV, timeout=900)


@pytest.mark.skipif(not FINAL.exists(), reason="locked evaluation not run")
def test_verify_results_reproduces_reported_numbers():
    r = run("scripts/verify_results.py")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "ALL CHECKS PASS" in r.stdout
    assert "SUCCESS=False (reported False)" in r.stdout


@pytest.mark.skipif(not FINAL.exists(), reason="locked evaluation not run")
def test_demo_runs_and_matches_stored_scores():
    r = run("scripts/demo.py", "--top", "3", "--method", "gbm")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    for line in r.stdout.splitlines():
        if line.startswith("check "):
            assert float(line.rsplit("=", 1)[1]) < 1e-6, line
    assert "gbm ranking (top 3)" in r.stdout
