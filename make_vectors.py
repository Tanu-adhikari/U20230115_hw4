import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

K = 16
CUTOFF = "2026-03-02"
CONFIG = dict(rank=16, decay=0.5, alpha=0.0, power=0.5, value="binary", cold="ridge", ridge=1.0, knn=10, min_holders=3, emb="emb_bge", ipo=1.0)


def load(data="data", ext="external.parquet"):
    h = pd.read_csv(f"{data}/holdings.csv", dtype={"manager_id": str, "stock_id": str})
    comp = pd.read_csv(f"{data}/companies.csv", dtype=str)
    mgr = pd.read_csv(f"{data}/manager_info.csv", dtype=str)
    fil = pd.read_csv(f"{data}/filings.csv", dtype=str)
    return h, comp, mgr, fil, pd.read_parquet(ext)


def holdings_matrix(h, managers, stocks, decision_date, cfg):
    h = h[h.filing_date <= decision_date]
    quarters = sorted(h.quarter_end.unique())
    A = pd.DataFrame(0.0, index=managers, columns=stocks)
    for age, q in enumerate(reversed(quarters)):
        hq = h[h.quarter_end == q]
        if cfg["value"] == "binary":
            w = pd.Series(1.0, index=hq.index)
        else:
            w = np.sqrt(hq.value_usd / hq.groupby("manager_id").value_usd.transform("sum"))
        B = pd.DataFrame({"m": hq.manager_id, "s": hq.stock_id, "w": w}).pivot_table(index="m", columns="s", values="w", aggfunc="sum")
        A = A.add(cfg["decay"] ** age * B.reindex(index=managers, columns=stocks).fillna(0.0))
    return A


def spectral(A, cfg):
    X = A.to_numpy()
    r = X.sum(1, keepdims=True)
    c = X.sum(0, keepdims=True)
    Xn = X / np.where(r > 0, r, 1) ** cfg["alpha"] / np.where(c > 0, c, 1) ** cfg["alpha"]
    U, S, Vt = np.linalg.svd(Xn, full_matrices=False)
    k = cfg["rank"]
    sign = np.sign(Vt[np.arange(k), np.abs(Vt[:k]).argmax(1)])
    M = U[:, :k] * S[:k] ** cfg["power"] * sign
    V = Vt[:k].T * S[:k] ** cfg["power"] * sign
    pad = lambda Z: np.hstack([Z, np.zeros((Z.shape[0], K - k))])
    return pad(M), pad(V)


def unit(Z):
    n = np.linalg.norm(Z, axis=1, keepdims=True)
    return Z / np.where(n > 0, n, 1)


def text_to_space(T_train, Y_train, T_new, cfg):
    if cfg["cold"] == "ridge":
        return Ridge(alpha=cfg["ridge"]).fit(T_train, Y_train).predict(T_new)
    sim = T_new @ T_train.T
    top = np.argsort(-sim, axis=1)[:, :cfg["knn"]]
    w = np.take_along_axis(sim, top, 1).clip(0)
    return np.einsum("nk,nkd->nd", w, Y_train[top]) / w.sum(1, keepdims=True).clip(1e-9)


def build(h, comp, mgr, ext, decision_date, cfg=CONFIG):
    managers, stocks = mgr.manager_id.tolist(), comp.stock_id.tolist()
    A = holdings_matrix(h, managers, stocks, decision_date, cfg)
    M, V = spectral(A, cfg)
    holders = (A > 0).sum(axis=0).to_numpy()
    T = np.vstack(ext.set_index("stock_id").loc[stocks, cfg["emb"]].to_numpy())
    T = np.hstack([T, cfg["ipo"] * (comp.status != "established").to_numpy()[:, None]])
    warm = holders >= cfg["min_holders"]
    cold = ~warm
    V[cold] = text_to_space(T[warm], unit(V[warm]), T[cold], cfg)
    empty = np.abs(M).sum(1) == 0
    M[empty] = M[~empty].mean(0)
    return pd.DataFrame(M, index=managers), pd.DataFrame(V, index=stocks)


def write(df, path, id_col):
    df.columns = [f"d{j}" for j in range(1, K + 1)]
    df.index.name = id_col
    df.round(10).to_csv(path)


if __name__ == "__main__":
    h, comp, mgr, fil, ext = load()
    M, V = build(h, comp, mgr, ext, CUTOFF)
    write(V, "stocks.csv", "stock_id")
    write(M, "managers.csv", "manager_id")
