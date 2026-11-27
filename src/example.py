"""Minimal example: BW-BKMeans with the frozen settings of the paper on Heart Disease.

Run from the repository root:  python src/example.py
Expected output: ARI close to 0.404 (Table 6 of the paper).
"""
import numpy as np
from sklearn.metrics import adjusted_rand_score
from data import load
from bwbkmeans import BWBKMeans, make_mixed_data

# Frozen settings used in all experiments of the paper
SETTINGS = dict(gamma1=0.5, gamma2=2.0, gamma_tau=2.0, cat_scale="prior")
N_INIT = 10

df, types, blocks, y = load("heart")
data = make_mixed_data(df, types, blocks)
K = len(np.unique(y))

best, A = None, None
for seed in range(N_INIT):
    model = BWBKMeans(K=K, seed=seed, **SETTINGS).fit(data, A=A)
    A = model.A                       # the CRMP matrix is computed once and reused
    if best is None or model.J_[-1] < best.J_[-1]:
        best = model                  # keep the solution with the smallest objective J

print("ARI =", round(adjusted_rand_score(y, best.labels_), 3))
print("block weights omega =", np.round(best.omega_, 2))
