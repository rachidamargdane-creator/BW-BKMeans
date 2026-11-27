"""Tables on the 8 article datasets with the FROZEN v6 settings (no tuning).
Parts: abl (T9 ablation + T10 weights + convergence), part (T11 block partitions), g2 (T12 gamma2 on real),
sens (T13 gamma1 x gamma_tau on real), miss (T14 missing values), scal (Adult scalability)."""
import json, sys, time, itertools, os
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from data import load
from bwbkmeans import BWBKMeans, make_mixed_data, MixedData
from baselines import Prepared
from dev_criteria import subset
import evalreal as E

DS = ["heart", "adult", "dermatology", "credit", "hepatitis", "wisconsin", "horse_colic", "drug"]
BW = dict(gamma1=0.5, gamma2=2.0, gamma_tau=2.0, cat_scale="prior")
G7 = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
os.makedirs("tables_real", exist_ok=True)


def best_bw(d, K, cfg, A=None, n_init=10):
    best, it, cap, tt = None, [], [], []
    for r in range(n_init):
        t0 = time.perf_counter()
        m = BWBKMeans(K=K, seed=r, **cfg).fit(d, A=A); A = m.A
        tt.append(time.perf_counter() - t0); it.append(m.n_iter_); cap.append(m.n_iter_ >= m.max_iter)
        if best is None or m.J_[-1] < best.J_[-1]: best = m
    return best, A, dict(iters=float(np.mean(it)), pct_max=float(np.mean(cap)), time=float(np.mean(tt)))


def imputed(d):
    P = Prepared(d)
    return MixedData(P.Xq.copy(), P.Xc.copy(), d.var_type, d.var_col, d.var_block, d.names, d.block_names)


def meanmode(d):
    Xq = d.Xq.copy().astype(float); Xc = d.Xc.copy()
    for j in range(Xq.shape[1]):
        c = Xq[:, j]; c[np.isnan(c)] = np.nanmean(c)
    for j in range(Xc.shape[1]):
        c = Xc[:, j]; obs = c >= 0
        if (~obs).any(): c[~obs] = np.bincount(c[obs]).argmax()
    return MixedData(Xq, Xc, d.var_type, d.var_col, d.var_block, d.names, d.block_names)


def has_missing(d):
    return bool(np.isnan(d.Xq).any() or (d.Xc < 0).any())


def get(name):
    df, t, b, y = load(name)
    return df, t, b, y, make_mixed_data(df, t, b), len(np.unique(y))


# ---------------- T9 ablation, T10 weights, convergence ----------------
VARIANTS = {"a": dict(learn_tau=False, learn_omega=False), "b": dict(learn_omega=False),
            "c": dict(learn_tau=False), "d": dict(gamma2=0.0), "e": "impute", "f": dict()}


def job_abl(name):
    df, t, b, y, d, K = get(name)
    out, A = {}, None
    for v, extra in VARIANTS.items():
        if extra == "impute":
            if not has_missing(d): out[v] = None; continue
            m, _, conv = best_bw(imputed(d), K, BW)
        else:
            m, A, conv = best_bw(d, K, {**BW, **extra}, A)
        out[v] = dict(ARI=float(ari(y, m.labels_)), NMI=float(nmi(y, m.labels_)), conv=conv)
        if v == "f":
            out["weights"] = dict(blocks=list(b), sizes=[len(b[k]) for k in b], omega=m.omega_.tolist(),
                                  tau=m.tau_.tolist(), names=list(d.names), var_block=list(map(int, d.var_block)),
                                  A=A.tolist())
    json.dump(out, open(f"tables_real/abl_{name}.json", "w"))
    print("abl", name, {k: (round(v["ARI"], 3) if v else None) for k, v in out.items() if k in VARIANTS}, flush=True)


# ---------------- T11 block partitions ----------------
def assoc(x, y, tx, ty):
    ok = (~pd.isna(x)) & (~pd.isna(y))
    x, y = x[ok], y[ok]
    if len(x) < 5: return 0.0
    if tx == "q" and ty == "q":
        return float(np.corrcoef(x.astype(float), y.astype(float))[0, 1] ** 2) if x.std() > 0 and y.std() > 0 else 0.0
    if tx != "q" and ty != "q":
        ct = pd.crosstab(x, y).to_numpy(float); n = ct.sum()
        e = ct.sum(1, keepdims=True) @ ct.sum(0, keepdims=True) / n
        chi2 = ((ct - e) ** 2 / np.maximum(e, 1e-12)).sum(); k = min(ct.shape) - 1
        return float(chi2 / (n * k)) if k > 0 else 0.0
    q, c = (x, y) if tx == "q" else (y, x)
    q = q.astype(float); tot = ((q - q.mean()) ** 2).sum()
    btw = sum(len(q[c == g]) * (q[c == g].mean() - q.mean()) ** 2 for g in pd.unique(c))
    return float(btw / tot) if tot > 0 else 0.0


def p1_partition(df, t, B):
    cols = list(df.columns); p = len(cols)
    tt = {c: ("q" if t[c] in ("q", "o") else "c") for c in cols}
    S = np.eye(p)
    for i, j in itertools.combinations(range(p), 2):
        S[i, j] = S[j, i] = assoc(df[cols[i]].to_numpy(object), df[cols[j]].to_numpy(object), tt[cols[i]], tt[cols[j]])
    Z = linkage(squareform(1 - np.clip(S, 0, 1), checks=False), method="average")
    lab = fcluster(Z, B, criterion="maxclust")
    return {f"P1_{k}": [cols[i] for i in range(p) if lab[i] == k] for k in np.unique(lab)}


def job_part(name):
    df, t, b, y, d, K = get(name)
    if len(y) > 5000:
        idx = np.sort(np.random.default_rng(0).choice(len(y), 5000, replace=False)); df, y = df.iloc[idx].reset_index(drop=True), y[idx]
    B = len(b); sizes = [len(v) for v in b.values()]; cols = [c for v in b.values() for c in v]
    res = {}
    m, _, _ = best_bw(make_mixed_data(df, t, b), K, BW); res["P0"] = float(ari(y, m.labels_))
    p1 = p1_partition(df[cols], t, B)
    m, _, _ = best_bw(make_mixed_data(df, t, p1), K, BW); res["P1"] = float(ari(y, m.labels_)); res["P1_blocks"] = p1
    r2 = []
    for s in range(10):
        perm = np.random.default_rng(s).permutation(cols); p2, k = {}, 0
        for h, sz in enumerate(sizes): p2[f"R{h}"] = list(perm[k:k + sz]); k += sz
        m, _, _ = best_bw(make_mixed_data(df, t, p2), K, BW); r2.append(float(ari(y, m.labels_)))
    res["P2"] = r2; res["B"] = B; res["n_used"] = int(len(y))
    json.dump(res, open(f"tables_real/part_{name}.json", "w"))
    print("part", name, round(res["P0"], 3), round(res["P1"], 3), round(np.mean(r2), 3), round(np.std(r2), 3), flush=True)


# ---------------- T12 gamma2 on real ----------------
def job_g2(name):
    df, t, b, y, d, K = get(name)
    A, res = None, []
    for g2 in [0.0, 0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]:
        m, A, _ = best_bw(d, K, {**BW, "gamma2": g2}, A)
        res.append(dict(gamma2=g2, ARI=float(ari(y, m.labels_)), omega=m.omega_.tolist()))
    json.dump(dict(A=A.tolist(), blocks=list(b), res=res), open(f"tables_real/g2_{name}.json", "w"))
    print("g2", name, [round(r["ARI"], 3) for r in res], flush=True)


# ---------------- T13 gamma1 x gamma_tau on real ----------------
def job_sens(name):
    df, t, b, y, d, K = get(name)
    if d.n > 5000:
        idx = np.sort(np.random.default_rng(0).choice(d.n, 5000, replace=False)); d, y = subset(d, idx), y[idx]
    A, M = None, np.zeros((7, 7))
    for i, g1 in enumerate(G7):
        for j, gt in enumerate(G7):
            m, A, _ = best_bw(d, K, {**BW, "gamma1": g1, "gamma_tau": gt}, A)
            M[i, j] = ari(y, m.labels_)
    json.dump(dict(grid=G7, ARI=M.tolist(), n_used=int(d.n)), open(f"tables_real/sens_{name}.json", "w"))
    print("sens", name, "done", round(M.mean(), 3), flush=True)


# ---------------- T14 missing values ----------------
NATIVE = ["BW-BKMeans", "K-Medoids Gower", "Mixture (StepMix)"]
EMB = ["TW-K-Means", "W-K-Means", "K-Prototypes", "AE + K-means", "W-MV-KM-L2", "K-Medoids Mousavi", "Rezaei-Daneshpour"]
BWIMP = ["BW + zero", "BW + mean/mode", "BW + EM"]


def mcar(d, rate, seed):
    rng = np.random.default_rng(seed)
    Xq = d.Xq.copy().astype(float); Xc = d.Xc.copy()
    Xq[rng.random(Xq.shape) < rate] = np.nan
    Xc[rng.random(Xc.shape) < rate] = -1
    return MixedData(Xq, Xc, d.var_type, d.var_col, d.var_block, d.names, d.block_names)


def fit_any(method, d, K):
    if method == "BW-BKMeans": return best_bw(d, K, BW)[0].labels_
    if method == "BW + zero": return best_bw(d, K, {**BW, "missing_norm": False})[0].labels_
    if method == "BW + mean/mode": return best_bw(meanmode(d), K, BW)[0].labels_
    if method == "BW + EM": return best_bw(imputed(d), K, BW)[0].labels_
    return E.fit_on(method, d, K)


def job_miss(arg):
    name, rate, seed, method = arg
    df, t, b, y, d, K = get(name)
    dd = mcar(d, rate, seed) if rate > 0 else d
    z = fit_any(method, dd, K)
    return dict(name=name, rate=rate, seed=seed, method=method, ARI=float(ari(y, z)))


# ---------------- Adult scalability ----------------
def job_scal(n):
    df, t, b, y, d, K = get("adult")
    idx = np.sort(np.random.default_rng(0).choice(d.n, n, replace=False)) if n < d.n else np.arange(d.n)
    ds, ys = subset(d, idx), y[idx]
    t0 = time.perf_counter(); m0 = BWBKMeans(K=K, seed=0, **BW); m0._prepare(ds, None); tc = time.perf_counter() - t0
    m, _, conv = best_bw(ds, K, BW, A=m0.A)
    r = dict(n=int(n), t_crmp=tc, **conv, ARI=float(ari(ys, m.labels_)))
    print("scal", r, flush=True); return r


if __name__ == "__main__":
    part = sys.argv[1]
    with Pool(2) as pool:
        if part == "abl": pool.map(job_abl, DS, chunksize=1)
        elif part == "part": pool.map(job_part, DS, chunksize=1)
        elif part == "g2": pool.map(job_g2, ["dermatology", "heart"], chunksize=1)
        elif part == "sens": pool.map(job_sens, DS, chunksize=1)
        elif part == "miss":
            jobs = [("wisconsin", r, s, m) for r in [0.05, 0.10, 0.20, 0.30, 0.40, 0.50] for s in range(3)
                    for m in NATIVE + EMB + BWIMP] + [("horse_colic", 0.0, 0, m) for m in NATIVE + EMB + BWIMP]
            R = pool.map(job_miss, jobs, chunksize=1)
            json.dump(R, open("tables_real/miss.json", "w"))
        elif part == "scal":
            R = [job_scal(n) for n in [5000, 10000, 25000, 48842]]
            json.dump(R, open("tables_real/scal.json", "w"))
    print("done", part, flush=True)
