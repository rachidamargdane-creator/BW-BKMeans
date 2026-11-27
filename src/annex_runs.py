"""Appendix computations (frozen v6 settings, no tuning).
init : for each method x dataset, ARI of each of the 10 initializations + ARI of the best-J solution;
       BW-BKMeans also with 10 random initializations.
dcor : CRMP vs dCor redundancy measure on simulated validation scenarios (F1 + F3, seeds 30-32)."""
import json, sys, os
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score as ari
from data import load
from bwbkmeans import BWBKMeans, make_mixed_data
from dev_criteria import subset
import evalreal as E
from baselines import Prepared, KPrototypes, WKMeans, TWKMeans, KMedoidsGower
from baselines2 import WMVKML2, mousavi_distance, RezaeiDaneshpour, MixtureStepMix, AEKMeans
from metrics import gower_matrix
DS = ["heart", "adult", "dermatology", "credit", "hepatitis", "wisconsin", "horse_colic", "drug"]
BW = dict(gamma1=0.5, gamma2=2.0, gamma_tau=2.0, cat_scale="prior")
NXN = {"K-Medoids Gower", "K-Medoids Mousavi", "Rezaei-Daneshpour"}
os.makedirs("annex", exist_ok=True)


def job_init(arg):
    name, method = arg
    out_f = f"annex/init_{name}__{method.replace(' ', '_')}.json"
    if os.path.exists(out_f): return json.load(open(out_f))
    df, t, b, y = load(name); d = make_mixed_data(df, t, b); K = len(np.unique(y))
    if method in NXN and d.n > 5000:
        idx = np.sort(np.random.default_rng(0).choice(d.n, 4000, replace=False)); d, y = subset(d, idx), y[idx]
    res = {}
    if method == "BW-BKMeans":
        for init in ["kmeans++", "random"]:
            A, runs = None, []
            for r in range(10):
                m = BWBKMeans(K=K, seed=r, init=init, **BW).fit(d, A=A); A = m.A
                runs.append((float(ari(y, m.labels_)), float(m.J_[-1])))
            res[init] = runs
    else:
        _, params, restarts = E.SPEC[method]
        P = Prepared(d); cache = {}
        if method == "K-Medoids Mousavi": cache["D"] = mousavi_distance(P)
        if method == "K-Medoids Gower": cache["D"] = gower_matrix(d)
        runs = []
        for r in range(restarts):
            rng = np.random.default_rng(r)
            if method == "TW-K-Means": z, J = TWKMeans(K, **params).fit(P, rng)
            elif method == "W-K-Means": z, J = WKMeans(K, **params).fit(P, rng)
            elif method == "K-Prototypes": z, J = KPrototypes(K, **params).fit(P, rng)
            elif method == "AE + K-means":
                if "H" not in cache: cache["H"] = AEKMeans(K, **params).embed(P, 0)
                z, J = AEKMeans(K, **params).fit(P, rng, H=cache["H"])
            elif method == "Rezaei-Daneshpour":
                mm = RezaeiDaneshpour(K, **params); z, J = mm.fit(P, cache=mm._prepare(P))
            elif method == "W-MV-KM-L2": z, J = WMVKML2(K).fit(P, rng)
            elif method == "Mixture (StepMix)": z, J = MixtureStepMix(K).fit(d, rng)
            else: z, J = KMedoidsGower(K).fit(cache["D"], rng)
            runs.append((float(ari(y, z)), float(J)))
        res["kmeans++"] = runs
    out = dict(dataset=name, method=method, runs=res)
    json.dump(out, open(out_f, "w")); print(name, method, flush=True)
    return out


def job_dcor(arg):
    from data import simulate
    from sim2 import simulate_dom
    fam, kw, seed = arg
    df, t, b, y = (simulate if fam == "F1" else simulate_dom)(seed=seed, **kw)
    d = make_mixed_data(df, t, b); out = {}
    for red in ["crmp", "dcor"]:
        best, A = None, None
        for r in range(10):
            m = BWBKMeans(K=3, seed=r, redundancy=red, **BW).fit(d, A=A); A = m.A
            if best is None or m.J_[-1] < best.J_[-1]: best = m
        out[red] = dict(ARI=float(ari(y, best.labels_)), A01=float(A[0, 1]), Amax=float(A.max()))
    return dict(fam=fam, kw=kw, seed=seed, **out)


if __name__ == "__main__":
    part = sys.argv[1]
    with Pool(2) as pool:
        if part == "init":
            jobs = [(n, m) for n in DS for m in E.SPEC]; jobs.sort(key=lambda j: j[0] == "adult")
            pool.map(job_init, jobs, chunksize=1)
        else:
            sc = [("F1", dict(sigma=0.1, redundancy="linear")), ("F1", dict(sigma=1.0, redundancy="linear")),
                  ("F1", dict(sigma=0.1, redundancy="nonlinear")), ("F3", dict(m_copies=6, n_noise=1))]
            R = pool.map(job_dcor, [(f, k, s) for f, k in sc for s in [30, 31, 32]])
            json.dump(R, open("annex/dcor.json", "w"))
    print("done", part, flush=True)
