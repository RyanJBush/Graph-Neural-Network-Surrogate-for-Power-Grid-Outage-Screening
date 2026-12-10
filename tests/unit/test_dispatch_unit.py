import numpy as np
import scipy.sparse as sp

import gridscreen.dispatch as d  # noqa: F401  (installs the shim)
from gridscreen.generate import ranked_recall


def test_sparse_h_shim_is_conjugate_transpose():
    m = sp.csr_matrix(np.array([[1 + 2j, 0], [3j, 4 - 1j]]))
    assert np.array_equal(m.H.toarray(), m.toarray().conj().T)


def test_ranked_recall_tie_break_is_deterministic():
    scores = [np.array([0.5, 0.9, 0.9, 0.1])]
    pos = [np.array([False, False, True, True])]
    # budget 1: tie between positions 1 and 2 -> lower position (1, negative) wins
    assert ranked_recall(scores, pos, 1) == (0, 2)
    assert ranked_recall(scores, pos, 2) == (1, 2)
    # NaN scores rank last
    assert ranked_recall([np.array([np.nan, 0.2])], [np.array([True, False])], 1) == (0, 1)


def test_load_sampling_is_seeded_and_disjoint_from_main():
    from gridscreen.benchmark import load_raw
    raw = load_raw("case30")
    reg = d.regions(raw, 3)
    a = d.sample_condition(raw, reg, d.PILOT_ROOT_SEED, 3, "x")
    b = d.sample_condition(raw, reg, d.PILOT_ROOT_SEED, 3, "x")
    c = d.sample_condition(raw, reg, d.MAIN_ROOT_SEED, 3, "x")
    assert np.array_equal(a.p_mw, b.p_mw) and not np.allclose(a.p_mw, c.p_mw)
    assert np.all(a.p_mw[raw.bus[:, 2] == 0] == 0)  # zero loads stay zero
