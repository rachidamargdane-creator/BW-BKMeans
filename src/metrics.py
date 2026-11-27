"""Evaluation: Gower distance (mixed data with missing values), Silhouette, Davies-Bouldin, ARI, NMI, ACC, Purity."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def gower_matrix(data):
    """Gower distance on the ORIGINAL data (same fixed distance for all methods and all gammas)."""
    n = data.n
    num = np.zeros((n, n))
    den = np.zeros((n, n))
    for v in range(data.p):
        if data.var_type[v] == "q":
            x = data.Xq[:, data.var_col[v]]
            obs = ~np.isnan(x)
            r = np.nanmax(x) - np.nanmin(x)
            d = np.abs(np.nan_to_num(x)[:, None] - np.nan_to_num(x)[None, :]) / (r if r > 0 else 1.0)
        else:
            x = data.Xc[:, data.var_col[v]]
            obs = x >= 0
            d = (x[:, None] != x[None, :]).astype(float)
        w = (obs[:, None] & obs[None, :]).astype(float)
        num += w * d
        den += w
    G = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    np.fill_diagonal(G, 0.0)
    return G


def silhouette_gower(G, labels):
    if len(set(labels)) < 2:
        return -1.0
    return float(silhouette_score(G, labels, metric="precomputed"))


def davies_bouldin_gower(G, labels):
    """Davies-Bouldin with medoid-based scatter on the Gower matrix (lower is better)."""
    ks = np.unique(labels)
    if ks.size < 2:
        return np.inf
    med, S = [], []
    for k in ks:
        idx = np.where(labels == k)[0]
        m = idx[G[np.ix_(idx, idx)].sum(1).argmin()]
        med.append(m)
        S.append(G[idx, m].mean())
    med, S = np.array(med), np.array(S)
    R = (S[:, None] + S[None, :]) / np.maximum(G[np.ix_(med, med)], 1e-12)
    np.fill_diagonal(R, -np.inf)
    return float(R.max(1).mean())


def accuracy(y, labels):
    ks, cs = np.unique(labels), np.unique(y)
    M = np.zeros((ks.size, cs.size))
    for a, k in enumerate(ks):
        for b, c in enumerate(cs):
            M[a, b] = np.sum((labels == k) & (y == c))
    r, c = linear_sum_assignment(-M)
    return M[r, c].sum() / len(y)


def purity(y, labels):
    return sum(np.bincount(y[labels == k]).max() for k in np.unique(labels)) / len(y)


def external(y, labels):
    return dict(ARI=adjusted_rand_score(y, labels), NMI=normalized_mutual_info_score(y, labels),
                ACC=accuracy(y, labels), Purity=purity(y, labels))
