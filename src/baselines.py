"""Baselines for the BW-BKMeans revision.

Methods without native missing-value handling (K-Prototypes, W-K-Means, TW-K-Means)
work on imputed data: iterative (EM-type) imputation for quantitative variables,
mode for qualitative variables. Quantitative variables are standardized (z-scores).
Dissimilarity per variable: squared difference (quantitative), mismatch (qualitative).

  K-Prototypes  Huang (1997)        : d = sum_q (x-c)^2 + gamma * sum_c 1{x != c}
  W-K-Means     Huang et al. (2005) : weights w_v^beta, w_v = 1 / sum_t (D_v / D_t)^(1/(beta-1))
  TW-K-Means    Chen et al. (2013)  : view weights w_t ~ exp(-D_t / lambda), variable weights
                                      v_j ~ exp(-E_j / eta) within each view (eqs. 8 and 14)
  K-Medoids + Gower (Kaufman & Rousseeuw 1987; Gower 1971): native missing values

Every method exposes fit(data, rng) -> labels, objective value.
"""
import numpy as np
from scipy.special import xlogy
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer


# ---------------------------------------------------------------------------
# Preprocessing for methods without native missing-value handling
# ---------------------------------------------------------------------------
class Prepared:
    def __init__(self, data, seed=0):
        Xq, Xc = data.Xq.copy(), data.Xc.copy()
        if np.isnan(Xq).any() or (Xc < 0).any():
            # one-hot of observed qualitative values helps the regression imputation
            oh = []
            for j in range(Xc.shape[1]):
                x = Xc[:, j]
                m = x.max() + 1
                o = np.full((len(x), m), np.nan)
                obs = x >= 0
                o[obs] = 0.0
                o[np.where(obs)[0], x[obs]] = 1.0
                oh.append(o)
            if Xq.shape[1] and np.isnan(Xq).any():
                full = np.hstack([Xq] + oh) if oh else Xq
                imp = IterativeImputer(max_iter=10, random_state=seed, sample_posterior=False)
                Xq = imp.fit_transform(full)[:, :Xq.shape[1]]
            for j in range(Xc.shape[1]):
                x = Xc[:, j]
                if (x < 0).any():
                    x[x < 0] = np.bincount(x[x >= 0]).argmax()
        sd = Xq.std(0) if Xq.shape[1] else np.zeros(0)
        sd[sd == 0] = 1.0
        self.Xq = (Xq - Xq.mean(0)) / sd if Xq.shape[1] else Xq
        self.Xc = Xc
        self.n = data.n
        self.var_type = np.array(data.var_type)
        self.var_col = np.array(data.var_col)
        self.var_block = np.array(data.var_block)
        self.p, self.B = data.p, data.B

    def dist(self, C):
        """D[i, k, v] for centroids C (K, p) in global variable order."""
        n, K, p = self.n, C.shape[0], self.p
        D = np.empty((n, K, p))
        for v in range(p):
            if self.var_type[v] == "q":
                x = self.Xq[:, self.var_col[v]]
                D[:, :, v] = (x[:, None] - C[None, :, v]) ** 2
            else:
                x = self.Xc[:, self.var_col[v]]
                D[:, :, v] = (x[:, None] != C[None, :, v].astype(int))
        return D

    def point(self, i):
        c = np.empty(self.p)
        for v in range(self.p):
            c[v] = (self.Xq[i, self.var_col[v]] if self.var_type[v] == "q"
                    else self.Xc[i, self.var_col[v]])
        return c

    def centroids(self, z, K, C_old):
        C = C_old.copy()
        for k in range(K):
            mk = z == k
            if not mk.any():
                continue
            for v in range(self.p):
                if self.var_type[v] == "q":
                    C[k, v] = self.Xq[mk, self.var_col[v]].mean()
                else:
                    C[k, v] = np.bincount(self.Xc[mk, self.var_col[v]]).argmax()
        return C

    def kmeanspp(self, K, rng, wv):
        C = [self.point(rng.integers(self.n))]
        dmin = None
        for _ in range(1, K):
            cost = (self.dist(np.array([C[-1]]))[:, 0, :] * wv).sum(1)
            dmin = cost if dmin is None else np.minimum(dmin, cost)
            pr = dmin / dmin.sum() if dmin.sum() > 0 else np.full(self.n, 1 / self.n)
            C.append(self.point(rng.choice(self.n, p=pr)))
        return np.array(C)


def _reseed_empty(z, D, wv, K):
    """Empty cluster -> take the point with the largest cost (same rule for all methods)."""
    cost = (D[np.arange(len(z)), z, :] * wv).sum(1)
    for k in range(K):
        if not (z == k).any():
            i = int(np.argmax(cost))
            z[i] = k
            cost[i] = -np.inf
    return z


# ---------------------------------------------------------------------------
# Weighted K-means engine (shared by K-Prototypes, W-K-Means, TW-K-Means)
# ---------------------------------------------------------------------------
def _engine(P, K, rng, weights_fn, update_fn, objective_fn, max_iter=100, tol=1e-6):
    wv = weights_fn(None)
    C = P.kmeanspp(K, rng, wv)
    J_prev = np.inf
    state = None
    for _ in range(max_iter):
        D = P.dist(C)
        z = (D * wv).sum(2).argmin(1)
        z = _reseed_empty(z, D, wv, K)
        C = P.centroids(z, K, C)
        D = P.dist(C)
        state = update_fn(z, D, state)
        wv = weights_fn(state)
        J = objective_fn(z, D, state, wv)
        if abs(J_prev - J) <= tol * max(1.0, abs(J)):
            break
        J_prev = J
    return z, J, state


class KPrototypes:
    name = "K-Prototypes"
    def __init__(self, K, gamma=0.5):
        self.K, self.gamma = K, gamma
    def fit(self, P, rng):
        wv = np.where(P.var_type == "q", 1.0, self.gamma)
        z, J, _ = _engine(P, self.K, rng, lambda s: wv, lambda z, D, s: None,
                          lambda z, D, s, w: (D[np.arange(P.n), z, :] * w).sum())
        return z, J


class WKMeans:
    name = "W-K-Means"
    def __init__(self, K, beta=2.0):
        self.K, self.beta = K, beta
    def fit(self, P, rng):
        b = self.beta
        def update(z, D, s):
            Dv = D[np.arange(P.n), z, :].sum(0)
            w = np.zeros(P.p)
            pos = Dv > 0
            ratio = (Dv[pos][:, None] / Dv[pos][None, :]) ** (1.0 / (b - 1.0))
            w[pos] = 1.0 / ratio.sum(1)
            return w
        weights = lambda s: (np.full(P.p, 1.0 / P.p) if s is None else s) ** b
        z, J, w = _engine(P, self.K, rng, weights, update,
                          lambda z, D, s, wv: (D[np.arange(P.n), z, :] * wv).sum())
        self.w_ = w
        return z, J


class TWKMeans:
    name = "TW-K-Means"
    def __init__(self, K, gamma_lambda=1.0, gamma_eta=1.0):
        self.K, self.gl, self.ge = K, gamma_lambda, gamma_eta
    def fit(self, P, rng):
        vb = P.var_block
        d_b = np.bincount(vb, minlength=P.B)
        # scale-free parameters (same rule as BW-BKMeans): one-cluster costs with uniform weights
        c0 = np.array([P.Xq[:, P.var_col[v]].mean() if P.var_type[v] == "q"
                       else np.bincount(P.Xc[:, P.var_col[v]]).argmax() for v in range(P.p)])
        D1 = P.dist(c0[None, :])[:, 0, :].sum(0)                     # per variable
        Dt1 = np.array([(D1[vb == t] / d_b[t]).sum() for t in range(P.B)])
        Ej1 = D1 / P.B
        lam = self.gl * max(np.median(Dt1), 1e-12)
        eta = self.ge * max(np.median(Ej1), 1e-12)

        def update(z, D, s):
            w = np.full(P.B, 1.0 / P.B) if s is None else s[0]
            v = 1.0 / d_b[vb] if s is None else s[1]
            Dz = D[np.arange(P.n), z, :].sum(0)                       # sum_i d(x_ij, z_lj)
            E = w[vb] * Dz                                            # eq. (9)
            v = np.zeros(P.p)
            for t in range(P.B):
                u = -E[vb == t] / eta; u -= u.max()
                v[vb == t] = np.exp(u) / np.exp(u).sum()              # eq. (8)
            Dt = np.array([(v[vb == t] * Dz[vb == t]).sum() for t in range(P.B)])
            u = -Dt / lam; u -= u.max()
            w = np.exp(u) / np.exp(u).sum()                           # eq. (14)
            return (w, v)
        def weights(s):
            if s is None:
                return (1.0 / P.B) * (1.0 / d_b[vb])
            return s[0][vb] * s[1]
        def objective(z, D, s, wv):
            w, v = s
            return ((D[np.arange(P.n), z, :] * wv).sum()
                    + eta * xlogy(v, v).sum() + lam * xlogy(w, w).sum())
        z, J, s = _engine(P, self.K, rng, weights, update, objective)
        self.w_, self.v_ = s
        return z, J


class KMedoidsGower:
    name = "K-Medoids Gower"
    def __init__(self, K):
        self.K = K
    def fit(self, G, rng, max_iter=100):
        n = G.shape[0]
        med = [int(rng.integers(n))]
        for _ in range(1, self.K):
            d = G[:, med].min(1) ** 2
            med.append(int(rng.choice(n, p=d / d.sum())) if d.sum() > 0 else int(rng.integers(n)))
        med = np.array(med)
        for _ in range(max_iter):
            z = G[:, med].argmin(1)
            new = med.copy()
            for k in range(self.K):
                idx = np.where(z == k)[0]
                if idx.size:
                    new[k] = idx[G[np.ix_(idx, idx)].sum(1).argmin()]
            if np.array_equal(new, med):
                break
            med = new
        z = G[:, med].argmin(1)
        return z, G[np.arange(n), med[z]].sum()
