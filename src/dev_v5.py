"""DEVELOPMENT v5 (adds F4: K = 2, binary unbalanced qualitative variables, weak signal; BW option cat_scale) (simulated data only) - final selection on a BROAD design, same effort for all.
Families: F1 original 5 types (data.simulate), F2 sensitivity (block sizes, noise blocks, missing),
F3 redundant dominance (copies of a partially informative block).
TRAIN seeds: F1 0-2, F2/F3 10-12.  VALID seeds: 30-32 (never seen).
Each number: best J of 10 initializations, 1 replicate. Config per method chosen on TRAIN mean ARI."""
import json, sys
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score as ari
from data import simulate
from sim2 import simulate2, simulate_dom, simulate_real
from bwbkmeans import BWBKMeans, make_mixed_data, MixedData
from baselines import Prepared, KPrototypes, WKMeans, TWKMeans, KMedoidsGower
from baselines2 import WMVKML2, mousavi_distance, RezaeiDaneshpour, MixtureStepMix, AEKMeans
from metrics import gower_matrix

F1 = [("F1", dict(sigma=0.1, redundancy="linear")), ("F1", dict(sigma=1.0, redundancy="linear")),
      ("F1", dict(sigma=0.1, redundancy="nonlinear")), ("F1", dict(sigma=0.1, redundancy="linear", miss=0.2)),
      ("F1", dict(sigma=0.1, redundancy="linear", miss=0.4))]
F2 = [("F2", dict(p_red=pr, n_noise=nn, miss=mi)) for pr in [4, 24] for nn in [1, 5] for mi in [0.0, 0.2]]
F3 = [("F3", dict(m_copies=m, n_noise=nn)) for m in [1, 3, 6] for nn in [1, 3]]
F4 = [("F4", dict(delta=dl, p_bin=pb)) for dl in [1.0, 1.5, 2.0] for pb in [0.5, 0.9]]
TYPES = F1 + F2 + F3 + F4
GEN = {"F1": simulate, "F2": simulate2, "F3": simulate_dom, "F4": simulate_real}

CFG = {
    "BW-BKMeans": [dict(gamma1=a, gamma2=b, cs=c) for c in ["onecluster", "sqrt", "none"] for a in [0.5, 1.0] for b in [0.5, 1.0, 2.0, 5.0]],
    "TW-K-Means": [dict(gamma_lambda=a, gamma_eta=b) for a in [0.1, 0.5, 1.0, 5.0] for b in [0.1, 0.5, 1.0, 5.0]],
    "W-K-Means": [dict(beta=b) for b in [1.5, 2.0, 3.0, 5.0, 8.0]],
    "K-Prototypes": [dict(gamma=g) for g in [0.1, 0.25, 0.5, 1.0, 2.0]],
    "AE + K-means": [dict(bottleneck=b) for b in [2, 4, 8]],
    "Rezaei-Daneshpour": [dict(Tr=t) for t in [0.05, 0.1, 0.2, 0.3]],
    "W-MV-KM-L2": [dict()], "Mixture (StepMix)": [dict()], "K-Medoids Mousavi": [dict()], "K-Medoids Gower": [dict()],
}
RESTARTS = {"W-MV-KM-L2": 1, "Rezaei-Daneshpour": 1}


def scen_list(split):
    out = []
    for fam, kw in TYPES:
        seeds = ([0, 1, 2] if fam == "F1" else [10, 11, 12]) if split == "train" else [30, 31, 32]
        out += [(fam, dict(seed=s, **kw)) for s in seeds]
    return out


def job(args):
    (fam, kw), method = args
    df, t, b, y = GEN[fam](**kw)
    d = make_mixed_data(df, t, b); P = Prepared(d)
    K = len(np.unique(y))
    D = mousavi_distance(P) if method == "K-Medoids Mousavi" else gower_matrix(d) if method == "K-Medoids Gower" else None
    res, A = [], {}
    for cfg in CFG[method]:
        best, H, R = None, None, None
        for r in range(RESTARTS.get(method, 10)):
            rng = np.random.default_rng(r)
            if method == "BW-BKMeans":
                m = BWBKMeans(K=K, seed=r, gamma1=cfg["gamma1"], gamma2=cfg["gamma2"], gamma_tau=1.0,
                              cat_scale=cfg["cs"]).fit(d, A=A.get(0))
                A[0] = m.A; z, J = m.labels_, m.J_[-1]
            elif method == "TW-K-Means": z, J = TWKMeans(K, **cfg).fit(P, rng)
            elif method == "W-K-Means": z, J = WKMeans(K, **cfg).fit(P, rng)
            elif method == "K-Prototypes": z, J = KPrototypes(K, **cfg).fit(P, rng)
            elif method == "AE + K-means":
                if H is None: H = AEKMeans(K, **cfg).embed(P, 0)
                z, J = AEKMeans(K, **cfg).fit(P, rng, H=H)
            elif method == "Rezaei-Daneshpour":
                mm = RezaeiDaneshpour(K, **cfg); z, J = mm.fit(P, cache=mm._prepare(P))
            elif method == "W-MV-KM-L2": z, J = WMVKML2(K).fit(P, rng)
            elif method == "Mixture (StepMix)": z, J = MixtureStepMix(K).fit(d, rng)
            else: z, J = KMedoidsGower(K).fit(D, rng)
            if best is None or J < best[1]: best = (z, J)
        res.append(float(ari(y, best[0])))
    return res


if __name__ == "__main__":
    methods = sys.argv[1].split("|") if len(sys.argv) > 1 else list(CFG)
    try: out = json.load(open("dev_v5.json"))
    except Exception: out = {}
    with Pool(2) as pool:
        for method in methods:
            tr = np.array(pool.map(job, [(s, method) for s in scen_list("train")]))
            va = np.array(pool.map(job, [(s, method) for s in scen_list("valid")]))
            i = int(np.argmax(tr.mean(0)))
            out[method] = dict(configs=CFG[method], train=tr.tolist(), valid=va.tolist(), chosen=i)
            print(method, "chosen on train:", CFG[method][i], "train", round(tr.mean(0)[i], 3),
                  "VALID", round(va[:, i].mean(), 3), flush=True)
            json.dump(out, open("dev_v5.json", "w"))
