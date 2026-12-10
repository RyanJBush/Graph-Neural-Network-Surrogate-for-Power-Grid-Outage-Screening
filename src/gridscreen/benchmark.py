"""Pinned PGLib benchmark acquisition, raw MATPOWER parsing and canonical branch table.

The raw MATPOWER arrays parsed here are the *reference model*. They are parsed with a small
independent parser (not matpowercaseframes) so that the reference does not share code with
the pandapower conversion path that it is used to validate.
"""
from __future__ import annotations

import hashlib
import re
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

PGLIB_COMMIT = "dc6be4b2f85ca0e776952ec22cbd4c22396ea5a3"  # tag v23.07
PGLIB_TAG = "v23.07"
DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks" / "pglib-v23.07"

CASES = {
    "case118": ("pglib_opf_case118_ieee.m", "b1af0833849040c04babc3700631cff0d9afa66b79c5d3e13ae79bdf516cec78"),
    "case30": ("pglib_opf_case30_ieee.m", "cae3290639d989731d32428aacf30c0b918bc91db73bc54791f3aa62d3f76c70"),
}

# MATPOWER column indices (0-based), see MATPOWER caseformat.
BUS_I, BUS_TYPE, PD, QD, GS, BS, BUS_AREA, VM, VA, BASE_KV, ZONE, VMAX, VMIN = range(13)
GEN_BUS, PG, QG, QMAX, QMIN, VG, MBASE, GEN_STATUS, PMAX, PMIN = range(10)
F_BUS, T_BUS, BR_R, BR_X, BR_B, RATE_A, RATE_B, RATE_C, TAP, SHIFT, BR_STATUS = range(11)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def case_path(name: str, download: bool = False) -> Path:
    """Return the verified local path of a pinned case. Raises if the hash does not match."""
    fname, expected = CASES[name]
    path = DATA_DIR / fname
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} missing; call case_path(name, download=True)")
        url = f"https://raw.githubusercontent.com/power-grid-lib/pglib-opf/{PGLIB_COMMIT}/{fname}"
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA-256 mismatch for {path}: {actual} != {expected}")
    return path


def _matrix(text: str, name: str) -> np.ndarray:
    m = re.search(r"mpc\.%s\s*=\s*\[(.*?)\];" % re.escape(name), text, re.S)
    if m is None:
        raise ValueError(f"mpc.{name} not found")
    rows = []
    for line in m.group(1).splitlines():
        line = line.split("%")[0].strip().rstrip(";").strip()
        if line:
            rows.append([float(v) for v in line.split()])
    widths = {len(r) for r in rows}
    if len(widths) != 1:
        raise ValueError(f"ragged mpc.{name}: widths {widths}")
    return np.array(rows, dtype=np.float64)


@dataclass(frozen=True)
class RawCase:
    name: str
    path: Path
    base_mva: float
    bus: np.ndarray
    gen: np.ndarray
    branch: np.ndarray
    gencost: np.ndarray
    bus_index: dict = field(repr=False)  # MATPOWER bus number -> row position

    @property
    def n_bus(self) -> int:
        return self.bus.shape[0]

    @property
    def n_branch(self) -> int:
        return self.branch.shape[0]


def load_raw(name: str) -> RawCase:
    path = case_path(name)
    text = path.read_text()
    base = float(re.search(r"mpc\.baseMVA\s*=\s*([0-9.eE+-]+)", text).group(1))
    bus, gen, branch, gencost = (_matrix(text, k) for k in ("bus", "gen", "branch", "gencost"))
    idx = {int(b): i for i, b in enumerate(bus[:, BUS_I])}
    # Structural assertions required by the protocol (B5).
    assert np.all(branch[:, BR_STATUS] > 0), "out-of-service branch in base case"
    assert np.all(branch[:, RATE_A] > 0), "rateA must be positive"
    assert np.all(gen[:, GEN_STATUS] > 0), "out-of-service generator"
    return RawCase(name, path, base, bus, gen, branch, gencost, idx)


def element_mapping(raw: RawCase) -> np.ndarray:
    """Replicates pandapower 3.5.6 `_branch_to_which` on the *file* TAP values.

    from_mpc first rewrites TAP 0 -> 1, which does not change the classification.
    Returns an array of 'line' | 'trafo' | 'impedance'.
    """
    f = np.array([raw.bus_index[int(b)] for b in raw.branch[:, F_BUS]])
    t = np.array([raw.bus_index[int(b)] for b in raw.branch[:, T_BUS]])
    vf, vt = raw.bus[f, BASE_KV], raw.bus[t, BASE_KV]
    tap, shift = raw.branch[:, TAP], raw.branch[:, SHIFT]
    is_line = (vf == vt) & ((tap == 0) | (tap == 1)) & (shift == 0)
    is_trafo = ((tap != 0) & (tap != 1)) | (shift != 0)
    out = np.where(is_line, "line", np.where(is_trafo, "trafo", "impedance"))
    return out


def bridges(raw: RawCase) -> set[int]:
    """Branch rows whose single outage islands the network (multigraph-aware)."""
    g = nx.MultiGraph()
    for i, (f, t) in enumerate(raw.branch[:, [F_BUS, T_BUS]].astype(int)):
        g.add_edge(f, t, key=i)
    simple = nx.Graph(g)
    rows = set()
    for u, v in nx.bridges(simple):
        if g.number_of_edges(u, v) == 1:
            rows.add(next(iter(g[u][v].keys())))
    return rows


def canonical_branches(raw: RawCase, net=None) -> pd.DataFrame:
    """One row per MATPOWER branch row (canonical order 0..n_branch-1).

    Orientation convention: 'from' is always MATPOWER F_BUS. For pandapower transformers the
    terminal mapped to MATPOWER from is recorded explicitly (`pp_from_is_hv`).
    """
    br = raw.branch
    pairs = [tuple(sorted(p)) for p in br[:, [F_BUS, T_BUS]].astype(int)]
    group_ids = {p: i for i, p in enumerate(dict.fromkeys(pairs))}
    counts = pd.Series(pairs).map(pd.Series(pairs).value_counts())
    br_set = bridges(raw)
    df = pd.DataFrame({
        "row": np.arange(raw.n_branch),
        "f_bus": br[:, F_BUS].astype(int),
        "t_bus": br[:, T_BUS].astype(int),
        "r": br[:, BR_R], "x": br[:, BR_X], "b": br[:, BR_B],
        "tap": np.where(br[:, TAP] == 0, 1.0, br[:, TAP]),
        "shift_deg": br[:, SHIFT],
        "rate_a_mva": br[:, RATE_A],
        "element_type": element_mapping(raw),
        "parallel_group": [group_ids[p] for p in pairs],
        "parallel_count": counts.to_numpy(),
        "is_bridge": [i in br_set for i in range(raw.n_branch)],
    })
    if net is not None:
        lk = net._from_ppc_lookups["branch"]
        assert list(lk.element_type) == list(df.element_type), "pandapower mapping differs from replica"
        df["pp_index"] = lk.element.astype(int).to_numpy()
        pp_from = np.empty(raw.n_branch, dtype=int)
        pp_to = np.empty(raw.n_branch, dtype=int)
        from_is_hv = np.zeros(raw.n_branch, dtype=bool)
        for et, table, fcol, tcol in (("line", net.line, "from_bus", "to_bus"),
                                      ("trafo", net.trafo, "hv_bus", "lv_bus"),
                                      ("impedance", net.impedance, "from_bus", "to_bus")):
            m = df.element_type.to_numpy() == et
            pp_from[m] = table.loc[df.pp_index[m], fcol].to_numpy()
            pp_to[m] = table.loc[df.pp_index[m], tcol].to_numpy()
        # pandapower bus index = MATPOWER bus number - 1 (from_mpc index adjustment)
        mf, mt = df.f_bus.to_numpy() - 1, df.t_bus.to_numpy() - 1
        straight = (pp_from == mf) & (pp_to == mt)
        swapped = (pp_from == mt) & (pp_to == mf)
        assert np.all(straight | swapped), "pandapower element endpoints do not match MATPOWER"
        from_is_hv[df.element_type.to_numpy() == "trafo"] = straight[df.element_type.to_numpy() == "trafo"]
        df["pp_orientation_matches"] = straight
        df["pp_from_is_hv"] = from_is_hv
    return df


def eligible_outages(canon: pd.DataFrame) -> np.ndarray:
    """All in-service passive branches whose outage does not island the network (protocol A3)."""
    return canon.loc[~canon.is_bridge, "row"].to_numpy()
