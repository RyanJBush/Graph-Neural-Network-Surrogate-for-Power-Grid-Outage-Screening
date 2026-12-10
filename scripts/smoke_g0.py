"""G0 smoke tests: imports, numerics, PyG GINEConv fwd/bwd, pandapower PF, sklearn fit, Parquet round trip."""
import os
import platform
import sys
import tempfile
import time

results = {}


def check(name, fn):
    t0 = time.perf_counter()
    try:
        detail = fn()
        results[name] = ("PASS", detail, time.perf_counter() - t0)
    except Exception as exc:  # report, do not hide
        results[name] = ("FAIL", f"{type(exc).__name__}: {exc}", time.perf_counter() - t0)


def imports():
    import matplotlib, networkx, numba, numpy, pandas, pandapower, pyarrow, scipy, sklearn, torch, torch_geometric
    return {m.__name__: m.__version__ for m in
            [numpy, scipy, pandas, networkx, numba, pandapower, sklearn, torch, torch_geometric, matplotlib, pyarrow]}


def numerics():
    import numpy as np
    import scipy.sparse as sp
    import scipy.sparse.linalg as spla
    rng = np.random.default_rng(0)
    a = rng.standard_normal((50, 50)) + 50 * np.eye(50)
    b = rng.standard_normal(50)
    x = np.linalg.solve(a, b)
    xs = spla.spsolve(sp.csr_matrix(a), b)
    err = float(np.max(np.abs(a @ x - b)))
    assert err < 1e-10 and np.allclose(x, xs)
    return f"dense residual {err:.2e}; sparse == dense"


def pyg():
    import torch
    from torch_geometric.data import Batch, Data
    from torch_geometric.nn import GINEConv
    torch.manual_seed(0)
    graphs = []
    for _ in range(4):
        ei = torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]])
        graphs.append(Data(x=torch.randn(4, 8), edge_index=ei, edge_attr=torch.randn(6, 5)))
    batch = Batch.from_data_list(graphs)
    nn = torch.nn.Sequential(torch.nn.Linear(8, 16), torch.nn.ReLU(), torch.nn.Linear(16, 8))
    conv = GINEConv(nn, edge_dim=5)
    out = conv(batch.x, batch.edge_index, batch.edge_attr)
    loss = out.pow(2).mean()
    loss.backward()
    gnorm = sum(p.grad.norm().item() for p in conv.parameters() if p.grad is not None)
    assert out.shape == (16, 8) and gnorm > 0
    return f"out {tuple(out.shape)}, loss {loss.item():.4f}, grad-norm sum {gnorm:.4f}, threads {torch.get_num_threads()}"


def pandapower_pf():
    import pandapower as pp
    import pandapower.networks as pn
    net = pn.case30()
    pp.runpp(net)
    assert net.converged
    return f"case30 (pandapower built-in) converged; slack P {net.res_ext_grid.p_mw.iloc[0]:.3f} MW"


def sklearn_fit():
    import numpy as np
    from sklearn.ensemble import HistGradientBoostingRegressor
    rng = np.random.default_rng(0)
    X = rng.standard_normal((500, 5))
    y = X[:, 0] * 2 + rng.standard_normal(500) * 0.1
    m = HistGradientBoostingRegressor(max_iter=50, early_stopping=False, random_state=0).fit(X, y)
    r2 = m.score(X, y)
    assert r2 > 0.9
    return f"HGB R^2(train) {r2:.3f}"


def parquet():
    import numpy as np
    import pandas as pd
    df = pd.DataFrame({"a": np.arange(5, dtype=np.int64), "b": np.linspace(0, 1, 5, dtype=np.float32), "c": list("vwxyz")})
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.parquet")
        df.to_parquet(p, engine="pyarrow", index=False)
        back = pd.read_parquet(p)
    pd.testing.assert_frame_equal(df, back)
    return "round trip identical (int64, float32, str)"


if __name__ == "__main__":
    print("python", sys.version.split()[0], platform.platform(), sys.executable)
    for name, fn in [("imports", imports), ("numerics", numerics), ("pyg_gineconv_fwd_bwd", pyg),
                     ("pandapower_pf", pandapower_pf), ("sklearn_fit", sklearn_fit), ("parquet", parquet)]:
        check(name, fn)
    for name, (status, detail, secs) in results.items():
        print(f"[{status}] {name} ({secs:.2f}s): {detail}")
    sys.exit(0 if all(r[0] == "PASS" for r in results.values()) else 1)
