import json

import numpy as np

from gridscreen import dataset as ds
from gridscreen import dispatch as d
from gridscreen.generate import LABEL_THRESHOLD, SENSITIVITY_THRESHOLD


def test_constants_match_freeze1():
    cfg = json.loads((ds.ROOT / "freeze1.json").read_text())["config"]
    assert cfg["n_accepted_conditions"] == ds.N_ACCEPTED == 200
    assert cfg["split_counts"] == ds.SPLIT_COUNTS == {"train": 120, "val": 40, "test": 40}
    assert cfg["split_salt"] == ds.SPLIT_SALT == "gridscreen-freeze1-split-v1"
    assert cfg["main_root_seed"] == d.MAIN_ROOT_SEED == 2026120902
    assert cfg["pilot_root_seed_excluded"] == d.PILOT_ROOT_SEED != d.MAIN_ROOT_SEED
    assert cfg["label_threshold"] == LABEL_THRESHOLD == 1.001
    assert cfg["sensitivity_threshold"] == SENSITIVITY_THRESHOLD == 1.05
    assert cfg["acceptance"] == d.ACCEPT and cfg["load_model"] == d.LOAD_MODEL


def test_split_deterministic_disjoint_order_free():
    ids = [f"case118-main-{i:04d}" for i in range(200)]
    a = ds.assign_splits(ids)
    b = ds.assign_splits(list(reversed(ids)))
    assert a == b
    assert {k: len(v) for k, v in a.items()} == ds.SPLIT_COUNTS
    assert set(a["train"]).isdisjoint(a["val"]) and set(a["train"]).isdisjoint(a["test"])
    assert set(a["val"]).isdisjoint(a["test"])
    assert set().union(*map(set, a.values())) == set(ids)
    assert ds.assign_splits(ids, salt="other") != a


def test_label_and_base_keys_disjoint():
    assert not set(ds.BASE_KEYS) & set(ds.LABEL_KEYS)


def test_sklearn_grouped_validation_disables_random_split():
    """HGB with X_val/y_val must not carve a random internal validation split (correction E)."""
    from sklearn.ensemble import HistGradientBoostingRegressor as H

    rng = np.random.default_rng(0)
    X = rng.normal(size=(12000, 5))
    y = X[:, 0] + 0.1 * rng.normal(size=12000)
    Xv, yv = X[:2000] + 0.01, y[:2000]
    fits = [H(early_stopping=True, random_state=rs, max_iter=50).fit(X, y, X_val=Xv, y_val=yv) for rs in (0, 1)]
    assert fits[0].n_iter_ == fits[1].n_iter_
    assert np.array_equal(fits[0].validation_score_, fits[1].validation_score_)
    assert np.array_equal(fits[0].predict(Xv), fits[1].predict(Xv))
    # contrast: default early stopping on > 10k rows uses a random internal split that depends on the seed
    auto = [H(random_state=rs, max_iter=50).fit(X, y) for rs in (0, 1)]
    assert not np.array_equal(auto[0].validation_score_, auto[1].validation_score_)
