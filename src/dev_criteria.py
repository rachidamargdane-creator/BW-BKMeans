"""DEVELOPMENT ONLY (simulated data): which label-free criterion selects gamma best?

For each simulated scenario and each grid point we record:
  ARI (truth, for evaluating the criteria only), Silhouette-Gower, weighted Silhouette
  (distance built from the learned weights omega, tau), and stability (mean ARI between
  partitions fitted on 80% subsamples, compared on their common individuals).
Then, for each criterion: ARI obtained at the grid point it selects, and regret = max ARI - ARI.
"""
import itertools, json, sys
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score, silhouette_score
from data import simulate
from bwbkmeans import BWBKMeans, make_mixed_data, MixedData
from metrics import gower_matrix, silhouette_gower

GRID = [0.01, 0.1, 0.5, 1.0, 5.0]
N_SUB, FRAC = 4, 0.8


def subset(data, idx):
    return MixedData(data.Xq[idx], data.Xc[idx], data.var_type, data.var_col, data.var_block,
                     data.names, data.block_names)


def weighted_distance(m):
    """d(i,j) = sum_b omega_b * (d_b / N_ij,b) * sum_j tau_bj delta_i delta_j d(x_i, x_j) / s_bj."""
    data, n = m.data, m.data.n
    num = np.zeros((n, n, data.B)); cnt = np.zeros((n, n, data.B))
    for v in range(data.p):
        b = m.vb[v]
        obs = m.delta[:, v]
        both = (obs[:, None] & obs[None, :]).astype(float)
        if data.var_type[v] == "q":
            x = np.nan_to_num(data.Xq[:, data.var_col[v]])
            d = (x[:, None] - x[None, :]) ** 2
        else:
            x = data.Xc[:, data.var_col[v]]
            d = (x[:, None] != x[None, :]).astype(float)
        num[:, :, b] += both * m.tau_[v] * d / m.s[v]
        cnt[:, :, b] += both
    D = (m.omega_ * m.d_b * num / np.maximum(cnt, 1)).sum(2)
    np.fill_diagonal(D, 0.0)
    return D


def evaluate_point(args):
    scen, params = args
    df, types, blocks, y = simulate(**scen)
    data = make_mixed_data(df, types, blocks)
    G = gower_matrix(data)
    K = len(np.unique(y))
    fits = [BWBKMeans(K=K, seed=s, **params).fit(data) for s in range(2)]
    A = fits[0].A
    ari = np.mean([adjusted_rand_score(y, f.labels_) for f in fits])
    silg = np.mean([silhouette_gower(G, f.labels_) for f in fits])
    silw = np.mean([silhouette_score(weighted_distance(f), f.labels_, metric="precomputed")
                    if len(set(f.labels_)) > 1 else -1 for f in fits])
    rng = np.random.default_rng(123)
    subs, labs = [], []
    for r in range(N_SUB):
        idx = np.sort(rng.choice(data.n, int(FRAC * data.n), replace=False))
        f = BWBKMeans(K=K, seed=50 + r, **params).fit(subset(data, idx), A=A)
        lab = np.full(data.n, -1); lab[idx] = f.labels_
        subs.append(idx); labs.append(lab)
    stab = []
    for a, b in itertools.combinations(range(N_SUB), 2):
        common = np.intersect1d(subs[a], subs[b])
        stab.append(adjusted_rand_score(labs[a][common], labs[b][common]))
    return dict(params=params, ARI=ari, sil_gower=silg, sil_weighted=silw, stability=float(np.mean(stab)))


SCENARIOS = []
for seed in [0, 1, 2]:
    SCENARIOS += [dict(seed=seed, sigma=0.1, redundancy="linear"),
                  dict(seed=seed, sigma=1.0, redundancy="linear"),
                  dict(seed=seed, sigma=0.1, redundancy="nonlinear"),
                  dict(seed=seed, sigma=0.1, redundancy="linear", miss=0.2),
                  dict(seed=seed, sigma=0.1, redundancy="linear", miss=0.4)]

if __name__ == "__main__":
    grid = [dict(gamma1=a, gamma2=b, gamma_tau=c) for a, b, c in itertools.product(GRID, GRID, GRID)]
    out = []
    with Pool(2) as pool:
        for scen in SCENARIOS:
            res = pool.map(evaluate_point, [(scen, g) for g in grid])
            aris = np.array([r["ARI"] for r in res])
            summary = dict(scenario=scen, ARI_max=float(aris.max()), ARI_mean=float(aris.mean()))
            for crit in ["sil_gower", "sil_weighted", "stability"]:
                i = int(np.argmax([r[crit] for r in res]))
                summary[crit] = dict(params=res[i]["params"], ARI=float(aris[i]))
            dflt = [r for r in res if r["params"] == dict(gamma1=1.0, gamma2=1.0, gamma_tau=1.0)][0]
            summary["default_1_1_1"] = dict(ARI=float(dflt["ARI"]))
            out.append(dict(summary=summary, points=res))
            print(json.dumps(summary), flush=True)
            json.dump(out, open("dev_criteria.json", "w"))
