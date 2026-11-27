"""Data loading (8 UCI datasets, datasets_config.json) and simulated data generator (comment B.10)."""
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG = json.load(open(os.path.join(HERE, "datasets_config.json")))
DATA_DIR = os.environ.get("BWBK_UCI_DIR", os.path.join(HERE, "..", "data", "uci"))


def _read(path, **kw):
    return pd.read_csv(os.path.join(DATA_DIR, path), header=None, na_values=["?"], **kw)


def load(name):
    """Return (df, types, blocks, y) for one dataset of the configuration."""
    cfg = CONFIG[name]
    if name == "adult":
        raw = pd.concat([_read(cfg["file"][0], skipinitialspace=True),
                         _read(cfg["file"][1], skipinitialspace=True, skiprows=1)], ignore_index=True)
        y = raw[14].str.replace(".", "", regex=False)
    elif name == "horse_colic":
        raw = pd.concat([_read(f, sep=r"\s+") for f in cfg["file"]], ignore_index=True)
        y = raw[23]
    else:
        raw = _read(cfg["file"])
        y = raw[cfg["target"]["col"]]
    if name == "heart":
        y = (y > 0).astype(int)
    if name == "drug":
        y = raw[18].isin(["CL3", "CL4", "CL5", "CL6"]).astype(int)

    if name == "wisconsin":
        df = raw.iloc[:, 2:32].copy()
        df.columns = [f"v{j}" for j in range(30)]
        types = {c: "q" for c in df.columns}
        blocks = {"B1 Mean features": [f"v{j}" for j in range(0, 10)],
                  "B2 Standard error features": [f"v{j}" for j in range(10, 20)],
                  "B3 Worst features": [f"v{j}" for j in range(20, 30)]}
    else:
        var = cfg["variables"]
        df = pd.DataFrame({nm: raw[int(col)] for col, (nm, t) in var.items()})
        types = {nm: t for nm, t in var.values()}
        blocks = cfg["blocks"]
    keep = y.notna().to_numpy()
    df, y = df[keep].reset_index(drop=True), y[keep].reset_index(drop=True)
    y = pd.factorize(y, sort=True)[0]
    return df, types, blocks, y


def simulate(seed=0, n=600, K=3, delta=3.0, sigma=0.1, redundancy="linear", miss=0.0):
    """Simulated data of comment B.10.

    B1 informative : 4 quantitative, N(mu_k, I), centers separated by `delta`
    B2 redundant   : 4 quantitative, linear  x2 = W x1 + eps (W random orthogonal),
                     or nonlinear x2 = (x1 - mean)^2 + eps ; eps ~ N(0, sigma^2 I)
    B3 complementary: 2 quantitative + 2 qualitative (3 categories); separates cluster 3 only
    B4 noise       : 2 quantitative N(0, 1) + 2 qualitative uniform (3 categories)
    MCAR missing values with a common rate `miss`.
    """
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(K), n // K)
    n = z.size
    # cluster centers: regular simplex (pairwise distance = delta) rotated at random in R^4,
    # so that ALL 4 variables of the informative block separate the clusters (fix of version 1,
    # where only the first K-1 variables were informative)
    S = np.eye(K) - 1.0 / K
    S = S / np.linalg.norm(S[0] - S[1]) * delta            # K points, pairwise distance delta
    U, _, _ = np.linalg.svd(S.T @ S)
    S = S @ U[:, :K - 1]                                     # coordinates in R^(K-1)
    R, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    mu = np.hstack([S, np.zeros((K, 4 - (K - 1)))]) @ R      # random rotation into R^4
    x1 = mu[z] + rng.normal(size=(n, 4))
    if redundancy == "linear":
        W, _ = np.linalg.qr(rng.normal(size=(4, 4)))
        x2 = x1 @ W + sigma * rng.normal(size=(n, 4))
    else:
        x2 = (x1 - x1.mean(0)) ** 2 + sigma * rng.normal(size=(n, 4))
    last = (z == K - 1)
    x3 = rng.normal(size=(n, 2)) + (delta / 2) * last[:, None]   # weaker than the informative block
    c3 = np.column_stack([np.where(rng.random(n) < 0.6, np.where(last, 2, 0), rng.integers(3, size=n))
                          for _ in range(2)])
    x4 = rng.normal(size=(n, 2))
    c4 = rng.integers(3, size=(n, 2))
    df = pd.DataFrame(np.column_stack([x1, x2, x3, x4]),
                      columns=[f"inf{j}" for j in range(4)] + [f"red{j}" for j in range(4)]
                      + ["comp_q0", "comp_q1", "noise_q0", "noise_q1"])
    df["comp_c0"], df["comp_c1"] = c3[:, 0].astype(str), c3[:, 1].astype(str)
    df["noise_c0"], df["noise_c1"] = c4[:, 0].astype(str), c4[:, 1].astype(str)
    if miss > 0:
        for col in df.columns:
            df.loc[rng.random(n) < miss, col] = np.nan
    types = {c: ("c" if c.endswith(("c0", "c1")) and ("_c" in c) else "q") for c in df.columns}
    blocks = {"B1 Informative": [f"inf{j}" for j in range(4)],
              "B2 Redundant": [f"red{j}" for j in range(4)],
              "B3 Complementary": ["comp_q0", "comp_q1", "comp_c0", "comp_c1"],
              "B4 Noise": ["noise_q0", "noise_q1", "noise_c0", "noise_c1"]}
    return df, types, blocks, z
