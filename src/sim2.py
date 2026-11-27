"""Simulator v2 (sensitivity study): same generator as data.simulate, plus
  p_red   : size of the redundant block (linear: x2 = x1 W + eps, W random 4 x p_red with orthonormal rows/cols)
  n_noise : number of noise blocks (each 2 quantitative N(0,1) + 2 qualitative uniform)
With p_red=4, n_noise=1 the design equals data.simulate (different random stream)."""
import numpy as np, pandas as pd


def simulate2(seed=0, n=600, K=3, delta=3.0, sigma=0.1, p_red=4, n_noise=1, miss=0.0):
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(K), n // K); n = z.size
    S = np.eye(K) - 1.0 / K
    S = S / np.linalg.norm(S[0] - S[1]) * delta
    U, _, _ = np.linalg.svd(S.T @ S)
    S = S @ U[:, :K - 1]
    R, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    mu = np.hstack([S, np.zeros((K, 4 - (K - 1)))]) @ R
    x1 = mu[z] + rng.normal(size=(n, 4))
    G = rng.normal(size=(max(4, p_red), max(4, p_red)))
    Q, _ = np.linalg.qr(G)
    W = Q[:4, :p_red] if p_red >= 4 else Q[:4, :p_red]
    W = W / np.linalg.norm(W, axis=0, keepdims=True)              # each redundant variable has variance ~ 1 + sigma^2
    x2 = x1 @ W + sigma * rng.normal(size=(n, p_red))
    last = (z == K - 1)
    x3 = rng.normal(size=(n, 2)) + (delta / 2) * last[:, None]
    c3 = np.column_stack([np.where(rng.random(n) < 0.6, np.where(last, 2, 0), rng.integers(3, size=n))
                          for _ in range(2)])
    cols = {}
    for j in range(4): cols[f"inf{j}"] = x1[:, j]
    for j in range(p_red): cols[f"red{j}"] = x2[:, j]
    cols["comp_q0"], cols["comp_q1"] = x3[:, 0], x3[:, 1]
    cols["comp_c0"], cols["comp_c1"] = c3[:, 0].astype(str), c3[:, 1].astype(str)
    blocks = {"B1 Informative": [f"inf{j}" for j in range(4)],
              "B2 Redundant": [f"red{j}" for j in range(p_red)],
              "B3 Complementary": ["comp_q0", "comp_q1", "comp_c0", "comp_c1"]}
    types = {c: "q" for c in cols}
    types["comp_c0"] = types["comp_c1"] = "c"
    for h in range(n_noise):
        names = [f"n{h}_q0", f"n{h}_q1", f"n{h}_c0", f"n{h}_c1"]
        cols[names[0]], cols[names[1]] = rng.normal(size=n), rng.normal(size=n)
        cols[names[2]], cols[names[3]] = rng.integers(3, size=n).astype(str), rng.integers(3, size=n).astype(str)
        types.update({names[0]: "q", names[1]: "q", names[2]: "c", names[3]: "c"})
        blocks[f"B{4 + h} Noise"] = names
    df = pd.DataFrame(cols)
    if miss > 0:
        for c in df.columns:
            df.loc[rng.random(n) < miss, c] = np.nan
    return df, types, blocks, z


def simulate_dom(seed=0, n=600, delta=3.0, sigma=0.3, m_copies=3, n_noise=1, miss=0.0):
    """'Redundant dominance' design (mechanism targeted by the redundancy penalty):
    block A (4 q) separates cluster 0 from {1,2}; it is present in m_copies noisy rotated copies;
    block C (4 q) separates cluster 2 from {0,1}; both are needed for the 3 clusters;
    plus mixed blocks: one mixed informative block M (2q+2c, weak, all clusters) and n_noise noise blocks."""
    rng = np.random.default_rng(seed)
    K = 3; z = np.repeat(np.arange(K), n // K); n = z.size
    def rot(): return np.linalg.qr(rng.normal(size=(4, 4)))[0]
    a = rng.normal(size=(n, 4)); a[:, 0] += delta * (z == 0); a = a @ rot()
    c = rng.normal(size=(n, 4)); c[:, 0] += delta * (z == 2); c = c @ rot()
    cols, types, blocks = {}, {}, {}
    for h in range(m_copies):
        x = a @ rot() + sigma * rng.normal(size=(n, 4)) if h else a
        names = [f"A{h}_{j}" for j in range(4)]
        for j, nm in enumerate(names): cols[nm] = x[:, j]; types[nm] = "q"
        blocks[f"A{h}"] = names
    names = [f"C_{j}" for j in range(4)]
    for j, nm in enumerate(names): cols[nm] = c[:, j]; types[nm] = "q"
    blocks["C"] = names
    mq = rng.normal(size=(n, 2)) + 0.5 * delta * np.column_stack([z == 1, z == 1])
    mc = [np.where(rng.random(n) < 0.5, z, rng.integers(3, size=n)) for _ in range(2)]
    for j in range(2):
        cols[f"M_q{j}"] = mq[:, j]; types[f"M_q{j}"] = "q"
        cols[f"M_c{j}"] = mc[j].astype(str); types[f"M_c{j}"] = "c"
    blocks["M mixed"] = ["M_q0", "M_q1", "M_c0", "M_c1"]
    for h in range(n_noise):
        nm = [f"N{h}_q0", f"N{h}_q1", f"N{h}_c0", f"N{h}_c1"]
        cols[nm[0]], cols[nm[1]] = rng.normal(size=n), rng.normal(size=n)
        cols[nm[2]], cols[nm[3]] = rng.integers(3, size=n).astype(str), rng.integers(3, size=n).astype(str)
        types.update({nm[0]: "q", nm[1]: "q", nm[2]: "c", nm[3]: "c"}); blocks[f"N{h}"] = nm
    df = pd.DataFrame(cols)
    if miss > 0:
        for col in df.columns:
            df.loc[rng.random(n) < miss, col] = np.nan
    return df, types, blocks, z


def simulate_B(seed=0, n=600, B=10, delta=3.0, sigma=0.3):
    """Scalability design (A.9): B blocks of 4 variables. Block 0 informative (4 q), block 1
    complementary mixed (2q+2c), then alternately a noisy rotated copy of block 0 and a mixed noise block."""
    rng = np.random.default_rng(seed)
    K = 3; z = np.repeat(np.arange(K), n // K); n = z.size
    S = np.eye(K) - 1.0 / K; S = S / np.linalg.norm(S[0] - S[1]) * delta
    U, _, _ = np.linalg.svd(S.T @ S); S = S @ U[:, :K - 1]
    R, _ = np.linalg.qr(rng.normal(size=(4, 4)))
    x1 = (np.hstack([S, np.zeros((K, 4 - (K - 1)))]) @ R)[z] + rng.normal(size=(n, 4))
    cols, types, blocks = {}, {}, {}
    def add(name, arrs, tps):
        nm = [f"{name}_{j}" for j in range(len(arrs))]
        for a, t, c in zip(arrs, tps, nm): cols[c] = a; types[c] = t
        blocks[name] = nm
    add("B00_inf", list(x1.T), "qqqq")
    last = z == K - 1
    add("B01_comp", [rng.normal(size=n) + delta / 2 * last, rng.normal(size=n) + delta / 2 * last,
                     np.where(rng.random(n) < 0.6, np.where(last, 2, 0), rng.integers(3, size=n)).astype(str),
                     np.where(rng.random(n) < 0.6, np.where(last, 2, 0), rng.integers(3, size=n)).astype(str)], "qqcc")
    for b in range(2, B):
        if b % 2 == 0:
            W, _ = np.linalg.qr(rng.normal(size=(4, 4)))
            add(f"B{b:02d}_red", list((x1 @ W + sigma * rng.normal(size=(n, 4))).T), "qqqq")
        else:
            add(f"B{b:02d}_noise", [rng.normal(size=n), rng.normal(size=n),
                                    rng.integers(3, size=n).astype(str), rng.integers(3, size=n).astype(str)], "qqcc")
    return pd.DataFrame(cols), types, blocks, z


def simulate_real(seed=0, n=600, K=2, delta=2.0, p_bin=0.85, n_bin_noise=3, miss=0.0):
    """'Realistic' design (v5): K = 2 groups (like most real datasets), qualitative variables are
    BINARY and UNBALANCED. Block I (3q + 1 binary informative), block R (redundant copy of I's quantitative
    part, noisy), block Q (2q weakly informative + 2 binary informative), block N (2q noise + n_bin_noise
    unbalanced binary noise variables, P(1) = 1 - p_bin)."""
    rng = np.random.default_rng(seed)
    z = np.repeat(np.arange(K), n // K); n = z.size
    cols, types, blocks = {}, {}, {}
    def add(name, arrs, tps):
        nm = [f"{name}_{j}" for j in range(len(arrs))]
        for a, t, c in zip(arrs, tps, nm): cols[c] = a; types[c] = t
        blocks[name] = nm
    mu = rng.normal(size=3); mu = mu / np.linalg.norm(mu) * delta
    xi = rng.normal(size=(n, 3)) + np.outer(z, mu)
    bi = np.where(rng.random(n) < 0.75, z, 1 - z)
    add("I", list(xi.T) + [bi.astype(str)], "qqqc")
    W, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    add("R", list((xi @ W + 0.5 * rng.normal(size=(n, 3))).T), "qqq")
    xq = rng.normal(size=(n, 2)) + 0.5 * delta * z[:, None]
    bq = [np.where(rng.random(n) < 0.7, z, 1 - z) for _ in range(2)]
    add("Q", list(xq.T) + [b.astype(str) for b in bq], "qqcc")
    add("N", [rng.normal(size=n), rng.normal(size=n)] +
        [(rng.random(n) > p_bin).astype(int).astype(str) for _ in range(n_bin_noise)], "qq" + "c" * n_bin_noise)
    df = pd.DataFrame(cols)
    if miss > 0:
        for c in df.columns:
            df.loc[rng.random(n) < miss, c] = np.nan
    return df, types, blocks, z
