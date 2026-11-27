"""DEVELOPMENT v6: BW-BKMeans variants on (i) simulated TRAIN scenarios (F1-F4) and (ii) the real DEV pool
(new datasets, data_new.DEV). The 8 article datasets and data_new.TEST are NOT used here."""
import json, sys, itertools
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score as ari
from bwbkmeans import BWBKMeans, make_mixed_data
from data_new import load_new, DEV
from dev_v5 import TYPES, GEN, scen_list

CFG = ([dict(cat_scale="prior", omega_mode="redundancy", gamma1=1.0, gamma2=r, gamma_tau=gt) for r in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0] for gt in [1.0, 2.0, 5.0]]
       + [dict(cat_scale="prior", gamma1=g1, gamma2=g2, gamma_tau=2.0) for g1 in [5.0, 20.0, 50.0] for g2 in [10.0, 50.0, 200.0]]
       + [dict(cat_scale="prior", gamma1=0.5, gamma2=2.0, gamma_tau=2.0)])


def fit_best(d, K, cfg, A=None, n_init=10):
    best = None
    for r in range(n_init):
        m = BWBKMeans(K=K, seed=r, **cfg).fit(d, A=A); A = m.A
        if best is None or m.J_[-1] < best.J_[-1]: best = m
    return best, A


def job(arg):
    kind, spec = arg
    if kind == "real":
        df, t, b, y = load_new(spec)
    else:
        df, t, b, y = GEN[spec[0]](**spec[1])
    d = make_mixed_data(df, t, b); K = len(np.unique(y)); A = None; out = []
    for cfg in CFG:
        m, A = fit_best(d, K, cfg, A)
        out.append((float(ari(y, m.labels_)), float(m.omega_.max()), float(np.bincount(m.labels_, minlength=K).min() / d.n)))
    return out


if __name__ == "__main__":
    which = sys.argv[1]
    jobs = [("real", n) for n in DEV] if which == "real" else [("sim", s) for s in scen_list("train")]
    with Pool(2) as pool:
        R = pool.map(job, jobs, chunksize=1)
    json.dump(dict(cfg=CFG, jobs=[str(j) for j in jobs], res=R), open(f"dev7_{which}.json", "w"))
    A = np.array(R)[:, :, 0]
    for i in np.argsort(-A.mean(0))[:12]: print(CFG[i], round(A.mean(0)[i], 3), flush=True)
    print("done", which)
