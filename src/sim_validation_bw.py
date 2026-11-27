"""BW-BKMeans (frozen settings) on the simulated VALIDATION data (seeds 30-32, 25 scenario types).
Reproduces results/v6_sim_valid.json, used in the simulation table of the paper
(baselines on the same data: dev_v5.py, split "valid").
Run from the results folder:  cd results && python ../src/sim_validation_bw.py
"""
import json
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score as ari
from bwbkmeans import BWBKMeans, make_mixed_data
from dev_v5 import GEN, scen_list

SETTINGS = dict(gamma1=0.5, gamma2=2.0, gamma_tau=2.0, cat_scale="prior")


def job(scen):
    fam, kw = scen
    df, t, b, y = GEN[fam](**kw)
    d = make_mixed_data(df, t, b)
    K = len(np.unique(y))
    best, A = None, None
    for r in range(10):
        m = BWBKMeans(K=K, seed=r, **SETTINGS).fit(d, A=A); A = m.A
        if best is None or m.J_[-1] < best.J_[-1]:
            best = m
    return float(ari(y, best.labels_))


if __name__ == "__main__":
    with Pool(2) as p:
        R = p.map(job, scen_list("valid"), chunksize=1)
    json.dump(R, open("v6_sim_valid.json", "w"))
    print("mean ARI:", np.mean(R))
