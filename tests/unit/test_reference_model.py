"""Unit tests for the independent MATPOWER reference model (hand-checked small cases)."""
import numpy as np

from gridscreen.benchmark import RawCase
from gridscreen.reference import branch_flows_mva, make_ybus, mva_loading


def two_bus(r=0.01, x=0.1, b=0.02, tap=0.0, shift=0.0, reverse=False):
    bus = np.zeros((2, 13))
    bus[:, 0] = [1, 2]
    bus[:, 9] = 138.0
    f, t = (2, 1) if reverse else (1, 2)
    branch = np.array([[f, t, r, x, b, 100.0, 100.0, 100.0, tap, shift, 1.0]])
    return RawCase("toy", None, 100.0, bus, np.zeros((0, 10)), branch, np.zeros((0, 7)), {1: 0, 2: 1})


def test_line_admittance_matches_hand_calculation():
    ybus, yf, yt = make_ybus(two_bus())
    ys = 1 / (0.01 + 0.1j)
    expected = np.array([[ys + 0.01j, -ys], [-ys, ys + 0.01j]])
    assert np.max(np.abs(ybus.toarray() - expected)) < 1e-12


def test_transformer_tap_and_shift_on_from_side():
    tap, shift = 0.95, 10.0
    ybus, yf, yt = make_ybus(two_bus(b=0.0, tap=tap, shift=shift))
    ys = 1 / (0.01 + 0.1j)
    n = tap * np.exp(1j * np.deg2rad(shift))
    expected = np.array([[ys / abs(n) ** 2, -ys / np.conj(n)], [-ys / n, ys]])
    assert np.max(np.abs(ybus.toarray() - expected)) < 1e-12


def test_orientation_reversal_swaps_terminal_flows_not_negates():
    v = np.array([1.02 * np.exp(1j * 0.05), 0.98 * np.exp(-1j * 0.02)])
    fwd = two_bus()
    rev = two_bus(reverse=True)
    sf1, st1 = branch_flows_mva(fwd, v, *make_ybus(fwd)[1:])
    sf2, st2 = branch_flows_mva(rev, v, *make_ybus(rev)[1:])
    # Reversed branch: its 'from' terminal is bus 2, so terminal values swap.
    assert np.allclose(sf2, st1) and np.allclose(st2, sf1)
    # AC terminals are not exact negatives (losses and charging).
    assert abs(sf1[0] + st1[0]) > 1e-3


def test_mva_loading_uses_max_terminal():
    sf = np.array([90 + 30j])
    st = np.array([-88 - 45j])
    assert np.isclose(mva_loading(sf, st, np.array([100.0]))[0], abs(-88 - 45j) / 100)
