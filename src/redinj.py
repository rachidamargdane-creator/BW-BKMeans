"""Redundancy injection on REAL data (analogue of the MCAR injection): a block is copied m times as new blocks
(quantitative part: random rotation of the standardized block + N(0, 0.3^2) noise; qualitative variables: copy
with 10 % of the values replaced at random). Each block is copied in turn; results are averaged over blocks.
All methods use their frozen settings. Reported: ARI with the classes, and ARI with the method's own partition
without copies (stability, label-free)."""
import json, sys
import numpy as np, pandas as pd
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score as ari
from data import load, CONFIG
from data_new import load_new, SPEC as NEWSPEC
from bwbkmeans import BWBKMeans, make_mixed_data
from baselines import Prepared, KPrototypes, WKMeans, TWKMeans, KMedoidsGower
from baselines2 import AEKMeans
from metrics import gower_matrix

MS = ["BW-BKMeans v7"]
COPIES = [0, 2, 4, 6]
BWCFG = dict(gamma1=0.5, gamma2=2.0, gamma_tau=2.0, cat_scale="prior")


def inject(df, types, blocks, bname, m, seed):
    rng = np.random.default_rng(seed)
    df, types, blocks = df.copy(), dict(types), {k: list(v) for k, v in blocks.items()}
    q = [v for v in blocks[bname] if types[v] in ("q", "o")]; c = [v for v in blocks[bname] if types[v] == "c"]
    for h in range(m):
        names = []
        if q:
            X = df[q].to_numpy(float); mu, sd = np.nanmean(X, 0), np.nanstd(X, 0); sd[sd == 0] = 1
            Z = np.nan_to_num((X - mu) / sd)
            W = np.linalg.qr(rng.normal(size=(len(q), len(q))))[0] if len(q) > 1 else np.ones((1, 1))
            Y = Z @ W + 0.3 * rng.normal(size=Z.shape)
            Y[np.isnan(X).all(1)] = np.nan
            for j in range(len(q)):
                nm = f"{bname}_copy{h}_q{j}"; df[nm] = Y[:, j]; types[nm] = "q"; names.append(nm)
        for v in c:
            x = df[v].to_numpy(object).copy(); obs = pd.notna(x)
            flip = obs & (rng.random(len(x)) < 0.10)
            x[flip] = rng.choice(x[obs], size=flip.sum())
            nm = f"{bname}_copy{h}_{v}"; df[nm] = x; types[nm] = "c"; names.append(nm)
        blocks[f"{bname} copy {h + 1}"] = names
    return df, types, blocks


def fit(method, d, K):
    if method.startswith("BW"):
        cfg = dict(BWCFG); 
        if "lambda2=0" in method: cfg["gamma2"] = 0.0
        if "v7" in method: cfg = dict(gamma1=1.0, gamma2=2.0, gamma_tau=5.0, cat_scale="prior", omega_mode="redundancy")
        best, A = None, None
        for r in range(10):
            mm = BWBKMeans(K=K, seed=r, **cfg).fit(d, A=A); A = mm.A
            if best is None or mm.J_[-1] < best.J_[-1]: best = mm
        return best.labels_
    P = Prepared(d)
    if method == "K-Medoids Gower":
        G = gower_matrix(d); f = lambda rng: KMedoidsGower(K).fit(G, rng)
    elif method == "AE + K-means":
        H = AEKMeans(K, bottleneck=8).embed(P, 0); f = lambda rng: AEKMeans(K, bottleneck=8).fit(P, rng, H=H)
    elif method == "TW-K-Means": f = lambda rng: TWKMeans(K, gamma_lambda=0.5, gamma_eta=1.0).fit(P, rng)
    elif method == "W-K-Means": f = lambda rng: WKMeans(K, beta=5.0).fit(P, rng)
    else: f = lambda rng: KPrototypes(K, gamma=2.0).fit(P, rng)
    return min((f(np.random.default_rng(r)) for r in range(10)), key=lambda x: x[1])[0]


def job(arg):
    name, method = arg
    df, t, b, y = load_new(name) if name in NEWSPEC else load(name)
    if len(y) > 3000:
        idx = np.sort(np.random.default_rng(0).choice(len(y), 3000, replace=False)); df, y = df.iloc[idx].reset_index(drop=True), y[idx]
    K = len(np.unique(y)); out = {}
    z0 = fit(method, make_mixed_data(df, t, b), K)
    for m in COPIES:
        a, s = [], []
        for bi, bname in enumerate(b):
            if m == 0: z = z0
            else:
                d2 = make_mixed_data(*inject(df, t, b, bname, m, seed=100 * bi + m)); z = fit(method, d2, K)
            a.append(ari(y, z)); s.append(ari(z0, z))
        out[m] = dict(ARI=float(np.mean(a)), stab=float(np.mean(s)))
    print(name, method, {m: (round(v["ARI"], 3), round(v["stab"], 2)) for m, v in out.items()}, flush=True)
    return out


if __name__ == "__main__":
    names = sys.argv[1].split(","); tag = sys.argv[2]
    jobs = [(n, m) for n in names for m in MS]
    with Pool(2) as pool: R = pool.map(job, jobs, chunksize=1)
    json.dump(dict(jobs=jobs, res=R), open(f"redinj_{tag}.json", "w"))
    print("ALL DONE")
