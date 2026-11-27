"""FINAL EVALUATION on the 8 real datasets - run ONCE, two protocols decided before running:
  F (fixed)      : hyper-parameters frozen on simulated data (archive frozen_dev_v5)
  S (Silhouette) : per dataset, grid point with the best Gower Silhouette (1 initialization per grid point),
                   no true labels used.
Both: K = number of classes, best J over 10 K-means++ initializations (seeds 0-9), same for all methods.
Adult (n = 48 842): Silhouette / Davies-Bouldin and the n x n methods (K-Medoids Gower, K-Medoids Mousavi,
Rezaei-Daneshpour) use one random subsample of 4 000 individuals (seed 0); other methods use all individuals."""
import json, os, sys, time, itertools
import numpy as np
from multiprocessing import Pool
from data import load, CONFIG
from data_new import load_new, SPEC as NEWSPEC
from bwbkmeans import BWBKMeans, make_mixed_data, MixedData
from baselines import Prepared, KPrototypes, WKMeans, TWKMeans, KMedoidsGower
from baselines2 import WMVKML2, mousavi_distance, RezaeiDaneshpour, MixtureStepMix, AEKMeans
from metrics import gower_matrix, silhouette_gower, davies_bouldin_gower, external
from dev_criteria import subset

OUT = os.environ.get("BWBK_OUT", "eval6")
ONLY_F = True
G7 = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
DATASETS = [k for k in CONFIG if not k.startswith("_")]
NXN = {"K-Medoids Gower", "K-Medoids Mousavi", "Rezaei-Daneshpour"}
SPEC = {  # method: (Silhouette grid, fixed config v4, restarts)
    "BW-BKMeans": ([dict(gamma1=a, gamma2=b, gamma_tau=c, cat_scale="none") for a in G7 for b in G7 for c in G7],
                   dict(gamma1=0.5, gamma2=2.0, gamma_tau=2.0, cat_scale="prior"), 10),
    "TW-K-Means": ([dict(gamma_lambda=a, gamma_eta=b) for a in G7 for b in G7], dict(gamma_lambda=0.5, gamma_eta=1.0), 10),
    "W-K-Means": ([dict(beta=b) for b in [1.5, 2.0, 3.0, 5.0, 8.0]], dict(beta=5.0), 10),
    "K-Prototypes": ([dict(gamma=g) for g in [0.1, 0.25, 0.5, 1.0, 2.0]], dict(gamma=2.0), 10),
    "AE + K-means": ([dict(bottleneck=b) for b in [2, 4, 8]], dict(bottleneck=8), 10),
    "Rezaei-Daneshpour": ([dict(Tr=t) for t in [0.05, 0.1, 0.2, 0.3]], dict(Tr=0.2), 1),
    "W-MV-KM-L2": ([dict()], dict(), 1),
    "Mixture (StepMix)": ([dict()], dict(), 10),
    "K-Medoids Mousavi": ([dict()], dict(), 10),
    "K-Medoids Gower": ([dict()], dict(), 10),
}


def run(args):
    name, method = args
    out_file = OUT + f"/{name}__{method.replace(' ', '_').replace('+', 'p')}.json"
    if os.path.exists(out_file):
        return json.load(open(out_file))
    df, t, b, y = load_new(name) if name in NEWSPEC else load(name)
    d = make_mixed_data(df, t, b)
    K = len(np.unique(y))
    S = np.sort(np.random.default_rng(0).choice(d.n, 4000, replace=False)) if d.n > 5000 else np.arange(d.n)
    dS = subset(d, S) if S.size < d.n else d
    G = gower_matrix(dS)
    on_sub = method in NXN and S.size < d.n
    dd = dS if on_sub else d
    P = Prepared(dd)
    cache = {}
    if method == "K-Medoids Mousavi": cache["D"] = mousavi_distance(P)
    if method == "K-Medoids Gower": cache["D"] = G if on_sub or S.size == d.n else gower_matrix(d)

    def fit(params, seed):
        rng = np.random.default_rng(seed)
        if method == "BW-BKMeans":
            m = BWBKMeans(K=K, seed=seed, **params).fit(dd, A=cache.get("A")); cache["A"] = m.A
            return m.labels_, m.J_[-1]
        if method == "TW-K-Means": return TWKMeans(K, **params).fit(P, rng)
        if method == "W-K-Means": return WKMeans(K, **params).fit(P, rng)
        if method == "K-Prototypes": return KPrototypes(K, **params).fit(P, rng)
        if method == "AE + K-means":
            key = ("H", params["bottleneck"])
            if key not in cache: cache[key] = AEKMeans(K, **params).embed(P, 0)
            return AEKMeans(K, **params).fit(P, rng, H=cache[key])
        if method == "Rezaei-Daneshpour":
            mm = RezaeiDaneshpour(K, **params)
            key = ("R", params["Tr"])
            if key not in cache: cache[key] = mm._prepare(P)
            return mm.fit(P, cache=cache[key])
        if method == "W-MV-KM-L2": return WMVKML2(K).fit(P, rng)
        if method == "Mixture (StepMix)": return MixtureStepMix(K).fit(dd, rng)
        return KMedoidsGower(K).fit(cache["D"], rng)

    def sil(z):
        zs = z if on_sub or S.size == d.n else z[S]
        return silhouette_gower(G, zs)

    def final(params):
        best, times = None, []
        for r in range(SPEC[method][2]):
            t0 = time.perf_counter(); z, J = fit(params, r); times.append(time.perf_counter() - t0)
            if best is None or J < best[1]: best = (z, J)
        z = np.asarray(best[0]); yy = y[S] if on_sub else y
        zs = z if on_sub or S.size == d.n else z[S]
        res = {k: float(v) for k, v in external(yy, z).items()}
        res.update(Silhouette=silhouette_gower(G, zs), DB=davies_bouldin_gower(G, zs),
                   time_per_fit=float(np.mean(times)), params=params)
        return res

    grid, fixed, _ = SPEC[method]
    sils = [sil(np.asarray(fit(g, 0)[0])) for g in grid] if len(grid) > 1 and not ONLY_F else [0.0]
    if ONLY_F: grid = [fixed]
    chosen = grid[int(np.argmax(sils))]
    resF = final(fixed)
    resS = resF if chosen == fixed else final(chosen)
    out = dict(dataset=name, method=method, n=int(d.n), K=int(K), on_subsample=bool(on_sub),
               F=resF, S=resS, grid_sil=[float(s) for s in sils])
    json.dump(out, open(out_file, "w"))
    print(name, method, "F ARI %.3f" % resF["ARI"], "S ARI %.3f" % resS["ARI"], flush=True)
    return out


if __name__ == "__main__":
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else DATASETS
    jobs = [(n, m) for n in names for m in SPEC]
    jobs.sort(key=lambda j: j[0] == "adult")
    with Pool(2) as pool:
        pool.map(run, jobs, chunksize=1)
    print("ALL DONE", names, flush=True)


def fit_on(method, dd, K):
    """Fit one baseline with its frozen setting on an already-built MixedData (used by the missing-value table)."""
    _, params, restarts = SPEC[method]
    P = Prepared(dd); cache = {}
    if method == "K-Medoids Mousavi": cache["D"] = mousavi_distance(P)
    if method == "K-Medoids Gower": cache["D"] = gower_matrix(dd)
    best = None
    for r in range(restarts):
        rng = np.random.default_rng(r)
        if method == "TW-K-Means": z, J = TWKMeans(K, **params).fit(P, rng)
        elif method == "W-K-Means": z, J = WKMeans(K, **params).fit(P, rng)
        elif method == "K-Prototypes": z, J = KPrototypes(K, **params).fit(P, rng)
        elif method == "AE + K-means":
            if "H" not in cache: cache["H"] = AEKMeans(K, **params).embed(P, 0)
            z, J = AEKMeans(K, **params).fit(P, rng, H=cache["H"])
        elif method == "Rezaei-Daneshpour":
            mm = RezaeiDaneshpour(K, **params)
            if "R" not in cache: cache["R"] = mm._prepare(P)
            z, J = mm.fit(P, cache=cache["R"])
        elif method == "W-MV-KM-L2": z, J = WMVKML2(K).fit(P, rng)
        elif method == "Mixture (StepMix)": z, J = MixtureStepMix(K).fit(dd, rng)
        else: z, J = KMedoidsGower(K).fit(cache["D"], rng)
        if best is None or J < best[1]: best = (z, J)
    return np.asarray(best[0])
