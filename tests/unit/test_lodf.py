"""G3: LODF vs explicit post-outage DC solves, orientation, parallel, tap, phase shift, islanding,
and the corrected AC terminal-sign proxy."""
import numpy as np
import pytest

from gridscreen.benchmark import RawCase, bridges, load_raw
from gridscreen.lodf import (ac_proxy_loading, ac_proxy_terminal_flows, dc_injections, dc_post_outage_flows,
                             dc_power_flow, lodf)

TOL = 1e-9  # p.u.; both sides are exact linear algebra on the same matrices


def synthetic(reverse_row=None):
    """5-bus fixture: a parallel pair, an off-nominal tap, a phase shifter and a radial (islanding) branch."""
    bus = np.zeros((5, 13))
    bus[:, 0] = [1, 2, 3, 4, 5]
    bus[:, 1] = [3, 1, 2, 1, 1]
    bus[:, 2] = [0, 80, 20, 60, 15]
    bus[:, 9] = 138.0
    #            f  t  r     x    b    rateA      tap   shift st
    branch = np.array([
        [1, 2, 0.01, 0.10, 0.02, 100, 100, 100, 0.00, 0.0, 1],
        [1, 2, 0.01, 0.12, 0.02, 100, 100, 100, 0.00, 0.0, 1],   # parallel to row 0
        [2, 3, 0.02, 0.20, 0.00, 100, 100, 100, 0.97, 0.0, 1],   # off-nominal tap
        [1, 3, 0.01, 0.15, 0.00, 100, 100, 100, 1.00, 5.0, 1],   # phase shifter
        [3, 4, 0.01, 0.08, 0.01, 100, 100, 100, 0.00, 0.0, 1],
        [2, 4, 0.01, 0.09, 0.01, 100, 100, 100, 0.00, 0.0, 1],
        [4, 5, 0.01, 0.05, 0.00, 100, 100, 100, 0.00, 0.0, 1],   # radial -> islanding
    ], dtype=float)
    if reverse_row is not None:
        # Physically identical device described from the other end: swap endpoints and negate the
        # phase shift (MATPOWER places the shift on the from side). In the DC model the tap only
        # scales b, so it is unchanged.
        branch[reverse_row, [0, 1]] = branch[reverse_row, [1, 0]]
        branch[reverse_row, 9] *= -1
    gen = np.zeros((2, 10))
    gen[:, 0] = [1, 3]
    return RawCase("synthetic", None, 100.0, bus, gen, branch, np.zeros((0, 7)), {i + 1: i for i in range(5)})


def injections(raw):
    pg = np.zeros(raw.n_bus)
    pg[0], pg[2] = 120.0, 55.0
    return dc_injections(raw, pg)


def check_against_explicit(raw, p):
    m, isl = lodf(raw)
    base = dc_power_flow(raw, p)
    post = dc_post_outage_flows(m, base)
    worst = 0.0
    for k in np.flatnonzero(~isl):
        explicit = dc_power_flow(raw, p, out_of_service=(k,))
        pred = post[:, k].copy()
        pred[k] = explicit[k] = 0.0
        worst = max(worst, float(np.max(np.abs(pred - explicit))))
    return worst, isl


def test_synthetic_lodf_matches_explicit_dc():
    raw = synthetic()
    worst, isl = check_against_explicit(raw, injections(raw))
    assert worst < TOL
    assert set(np.flatnonzero(isl)) == bridges(raw) == {6}


@pytest.mark.parametrize("row", [0, 2, 3, 6])
def test_orientation_reversal(row):
    a, b = synthetic(), synthetic(reverse_row=row)
    ma, _ = lodf(a)
    mb, _ = lodf(b)
    fa, fb = dc_power_flow(a, injections(a)), dc_power_flow(b, injections(b))
    assert np.isclose(fb[row], -fa[row])
    sign = np.ones(a.n_branch)
    sign[row] = -1
    # reversing branch r flips row r and column r of LODF (diagonal unchanged)
    assert np.allclose(np.nan_to_num(mb), np.nan_to_num(ma * sign[:, None] * sign[None, :]), atol=1e-12)
    # DC post-outage loading is orientation invariant
    pa = np.abs(dc_post_outage_flows(ma, fa))
    pb = np.abs(dc_post_outage_flows(mb, fb))
    assert np.allclose(np.nan_to_num(pa), np.nan_to_num(pb), atol=1e-12)


def test_parallel_branch_outage_shifts_flow_to_twin():
    raw = synthetic()
    m, _ = lodf(raw)
    assert m[1, 0] > 0.5  # most of row-0 flow moves to its parallel twin


@pytest.mark.parametrize("name", ["case30", "case118"])
def test_benchmark_lodf_all_eligible_outages(name):
    raw = load_raw(name)
    p = dc_injections(raw, _file_pg_by_bus(raw))
    worst, isl = check_against_explicit(raw, p)
    assert worst < TOL, worst
    assert set(np.flatnonzero(isl)) == bridges(raw)


def _file_pg_by_bus(raw):
    pg = np.zeros(raw.n_bus)
    for g in raw.gen:
        pg[raw.bus_index[int(g[0])]] += g[1]
    # balance with the slack so the explicit DC solve is well posed
    return pg


def test_ac_proxy_terminal_signs_hand_case():
    sf = np.array([90 + 10j, 50 + 5j])
    st = np.array([-88 - 12j, -49 - 6j])
    # LODF[0, 1] chosen so that delta_P = 0.4 * 50 = 20 MW on branch 0 for outage of branch 1
    m = np.array([[-1.0, 0.4], [0.0, -1.0]])
    s_from, s_to = ac_proxy_terminal_flows(sf, st, m)
    assert np.isclose(s_from[0, 1].real, 110.0) and np.isclose(s_to[0, 1].real, -108.0)
    assert np.isclose(s_from[0, 1].imag, 10.0) and np.isclose(s_to[0, 1].imag, -12.0)
    load = ac_proxy_loading(sf, st, m, np.array([100.0, 100.0]))
    assert np.isclose(load[0, 1], max(abs(110 + 10j), abs(-108 - 12j)) / 100)


def test_ac_proxy_monitored_branch_orientation_invariant():
    """Reversing a monitored branch swaps its terminals and flips its LODF row: loading unchanged."""
    sf = np.array([90 + 10j, 50 + 5j])
    st = np.array([-88 - 12j, -49 - 6j])
    m = np.array([[-1.0, 0.4], [0.3, -1.0]])
    base = ac_proxy_loading(sf, st, m, np.array([100.0, 100.0]))
    sf_r, st_r = sf.copy(), st.copy()
    sf_r[0], st_r[0] = st[0], sf[0]
    m_r = m.copy()
    m_r[0, :] *= -1
    m_r[0, 0] = -1.0
    rev = ac_proxy_loading(sf_r, st_r, m_r, np.array([100.0, 100.0]))
    assert np.isclose(base[0, 1], rev[0, 1])
