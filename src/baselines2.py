"""Additional baselines (comments B.12, B.8, A.4/B.2).

  W-MV-KM-L2       Hussain et al. (2024), Symmetry 16(12):1646, eqs. (10)-(14); alpha = c / d_h and
                   tau_h = mean squared distance to the view centroid (computed from the data, no tuning)
  Mousavi distance Mousavi & Sehhati (2023), Pattern Recognition 138:109353, eqs. (1)-(18), used with
                   K-Medoids (decision B.12)
  Rezaei-Daneshpour Rezaei & Daneshpour (2023), Pattern Recognition 143:109815, Algorithms 1-2, eqs. (1)-(7)
  Mixture model    StepMix (latent class / Gaussian mixture, native missing values: continuous_nan, categorical_nan)
  AE + K-means     autoencoder embedding + K-means (deep-clustering reference point, A.4/B.2)

Methods without native missing-value handling use the same imputed / standardized data as the
other baselines (class Prepared in baselines.py).
"""
import numpy as np
from scipy.special import xlogy
from scipy.stats import gaussian_kde
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPRegressor
from baselines import _engine, KMedoidsGower


# ---------------------------------------------------------------------------
class WMVKML2:
    """W-MV-KM-L2: J = sum_h v_h^2 sum_i sum_k z_ik sum_j w_hj^2 d + alpha sum v_h^2 + tau sum w_hj^2."""
    name = "W-MV-KM-L2"

    def __init__(self, K):
        self.K = K

    def fit(self, P, rng):
        vb = P.var_block
        d_b = np.bincount(vb, minlength=P.B)
        alpha = self.K / d_b                                          # alpha = c / d_h (per view)
        c0 = np.array([P.Xq[:, P.var_col[v]].mean() if P.var_type[v] == "q"
                       else np.bincount(P.Xc[:, P.var_col[v]]).argmax() for v in range(P.p)])
        D0 = P.dist(c0[None, :])[:, 0, :]
        tau = np.array([D0[:, vb == h].sum(1).mean() for h in range(P.B)])   # sum_i ||x_i^h - xbar^h||^2 / n

        def update(z, D, s):
            v = np.full(P.B, 1.0 / P.B) if s is None else s[0]
            w = 1.0 / d_b[vb] if s is None else s[1]
            Ez = D[np.arange(P.n), z, :].sum(0)                       # sum_i sum_k z_ik (x_ij - a_kj)^2
            Dh = np.array([(w[vb == h] ** 2 * Ez[vb == h]).sum() for h in range(P.B)])
            v = 1.0 / ((Dh + alpha)[:, None] / (Dh + alpha)[None, :]).sum(1)        # eq. (13)
            w = np.zeros(P.p)
            for h in range(P.B):
                e = v[h] ** 2 * Ez[vb == h] + tau[h]
                w[vb == h] = 1.0 / (e[:, None] / e[None, :]).sum(1)                  # eq. (14)
            return (v, w)

        def weights(s):
            if s is None:
                return (1.0 / P.B) ** 2 * (1.0 / d_b[vb]) ** 2
            return s[0][vb] ** 2 * s[1] ** 2

        def objective(z, D, s, wv):
            v, w = s
            return ((D[np.arange(P.n), z, :] * wv).sum() + (alpha * v ** 2).sum()
                    + sum(tau[h] * (w[vb == h] ** 2).sum() for h in range(P.B)))

        z, J, s = _engine(P, self.K, rng, weights, update, objective)
        self.v_, self.w_ = s
        return z, J


# ---------------------------------------------------------------------------
def _entropy_mi(a, b):
    """Mutual information (nats) between two discrete codes."""
    ka, kb = a.max() + 1, b.max() + 1
    joint = np.zeros((ka, kb))
    np.add.at(joint, (a, b), 1.0)
    joint /= joint.sum()
    pa, pb = joint.sum(1), joint.sum(0)
    nz = joint > 0
    return float((joint[nz] * np.log(joint[nz] / np.outer(pa, pb)[nz])).sum())


def mousavi_distance(P, seed=0):
    """Generalized multi-aspect distance (GUDMM), pairwise matrix on the imputed data."""
    n = P.n
    num = [v for v in range(P.p) if P.var_type[v] == "q"]
    cat = [v for v in range(P.p) if P.var_type[v] == "c"]
    col = lambda v: (P.Xq[:, P.var_col[v]] if P.var_type[v] == "q" else P.Xc[:, P.var_col[v]])
    allv = num + cat
    d = len(allv)
    # relevance matrix R(Ar, As), eq. (18): MI normalized by the self-MI of Ar
    R = {}
    for r in allv:
        xr = col(r)
        for s in allv:
            xs = col(s)
            if P.var_type[r] == "c" and P.var_type[s] == "c":
                R[r, s] = _entropy_mi(xr, xs) / max(_entropy_mi(xr, xr), 1e-12)
            elif P.var_type[r] == "c":
                self_ = _entropy_mi(xr, xr)
                R[r, s] = mutual_info_classif(xs[:, None], xr, random_state=seed)[0] / max(self_, 1e-12)
            elif P.var_type[s] == "c":
                self_ = mutual_info_regression(xr[:, None], xr, random_state=seed)[0]
                R[r, s] = mutual_info_classif(xr[:, None], xs, random_state=seed)[0] / max(self_, 1e-12)
            else:
                self_ = mutual_info_regression(xr[:, None], xr, random_state=seed)[0]
                R[r, s] = mutual_info_regression(xs[:, None], xr, random_state=seed)[0] / max(self_, 1e-12)
            R[r, s] = float(np.clip(R[r, s], 0.0, 1.0)) if r != s else 1.0
    # categorical part: category-pair distance tables, eqs. (4)-(6) and (11)
    tables = {}
    for r in cat:
        xr = col(r)
        vr = xr.max() + 1
        T = np.zeros((vr, vr))
        for s in allv:
            xs = col(s)
            if P.var_type[s] == "c":
                vs = xs.max() + 1
                joint = np.zeros((vr, vs)); np.add.at(joint, (xr, xs), 1.0 / n)
                for m in range(vr):
                    for q in range(m + 1, vr):
                        pmn = joint[m] + joint[q]
                        E = -xlogy(pmn, pmn).sum() / np.log(max(vs, 2))
                        T[m, q] += R[r, s] * E
            else:
                grid = np.linspace(xs.min(), xs.max(), 256)
                dens = []
                for m in range(vr):
                    vals = xs[xr == m]
                    f = None
                    if vals.size > 2 and vals.std() > 0:
                        try:
                            f = gaussian_kde(vals, bw_method="silverman")(grid)
                        except np.linalg.LinAlgError:      # (almost) constant values: degenerate KDE
                            f = None
                    if f is None:
                        f = np.exp(-0.5 * ((grid - (vals.mean() if vals.size else 0)) / 0.1) ** 2)
                    dens.append(f / f.sum())
                for m in range(vr):
                    for q in range(m + 1, vr):
                        f, g = dens[m], dens[q]
                        mid = 0.5 * (f + g)
                        js = 0.5 * (xlogy(f, f / mid).sum() + xlogy(g, g / mid).sum()) / np.log(2)
                        T[m, q] += R[r, s] * np.sqrt(max(js, 0.0))
        T = (T + T.T) / d
        tables[r] = T
    Dc = np.zeros((n, n))
    for r in cat:
        x = col(r)
        Dc += tables[r][x[:, None], x[None, :]]
    # numerical part: modified Mahalanobis distance, eqs. (13)-(14)
    Du = np.zeros((n, n))
    if num:
        X = np.column_stack([col(v) for v in num])
        M = np.linalg.pinv(np.atleast_2d(np.cov(X, rowvar=False)))
        Rn = np.array([[R[a, b] for b in num] for a in num])
        MR = M * Rn
        q = np.einsum("ij,jk,ik->i", X, MR, X)
        G = X @ MR @ X.T
        Du = np.sqrt(np.maximum(q[:, None] + q[None, :] - 2 * G, 0.0))
    dc = len(cat)
    D = (Du + Dc) / (dc + 1)                     # eq. (1): each categorical attribute weighs as the numerical part
    np.fill_diagonal(D, 0.0)
    return D


class MousaviKMedoids:
    name = "K-Medoids Mousavi"

    def __init__(self, K):
        self.K = K

    def fit(self, D, rng):
        return KMedoidsGower(self.K).fit(D, rng)


# ---------------------------------------------------------------------------
class RezaeiDaneshpour:
    """Mixed data clustering based on a number of similar features (Algorithms 1 and 2)."""
    name = "Rezaei-Daneshpour"

    def __init__(self, K, Tr=0.1):
        self.K, self.Tr = K, Tr

    def _prepare(self, P):
        n, p = P.n, P.p
        per = np.zeros((n, n, p), dtype=np.float32)
        for v in range(p):
            if P.var_type[v] == "q":
                x = P.Xq[:, P.var_col[v]]
                rng_ = x.max() - x.min()
                per[:, :, v] = np.abs(x[:, None] - x[None, :]) / (rng_ if rng_ > 0 else 1.0)  # eq. (2)
            else:
                x = P.Xc[:, P.var_col[v]]
                per[:, :, v] = (x[:, None] != x[None, :])
        isq = P.var_type == "q"
        similar = np.where(isq[None, None, :], per <= self.Tr, per == 0)          # Definition 3
        s = similar.sum(2)
        cat_d = np.where(per[:, :, ~isq] > 0, 1.0 - s[:, :, None] / p, 0.0)       # eq. (6)
        D = per[:, :, isq].sum(2) + cat_d.sum(2)                                   # eq. (7)
        return D.astype(float), s

    @staticmethod
    def _algorithm1(D, idx, K):
        sums = D[np.ix_(idx, idx)].sum(1)
        order = np.argsort(sums, kind="stable")
        centers = [idx[order[0]]]
        avg = sums.mean()
        while len(centers) < K and avg > 1e-12:
            for o in order[1:]:
                if idx[o] in centers:
                    continue
                if all(abs(sums[o] - sums[list(idx).index(c)]) >= avg for c in centers):
                    centers.append(idx[o])
                if len(centers) == K:
                    break
            avg *= 0.9
        for o in order:                                # safety: fill if still fewer than K
            if len(centers) == K:
                break
            if idx[o] not in centers:
                centers.append(idx[o])
        return np.array(centers[:K])

    def fit(self, P, rng=None, cache=None):
        D, S = cache if cache is not None else self._prepare(P)
        n = P.n
        centers = self._algorithm1(D, np.arange(n), self.K)
        z = None
        for _ in range(100):
            d = D[:, centers]; s = S[:, centers]
            kmin = d.argmin(1); ksim = s.argmax(1)
            dk = d[np.arange(n), kmin]; ds = d[np.arange(n), ksim]
            close = (ds - dk) / np.maximum(ds, 1e-12) < self.Tr
            znew = np.where((ksim == kmin) | close, ksim, kmin)
            if z is not None and np.array_equal(znew, z):
                break
            z = znew
            for k in range(self.K):                    # Algorithm 1 with K = 1 inside each cluster
                idx = np.where(z == k)[0]
                if idx.size:
                    centers[k] = idx[D[np.ix_(idx, idx)].sum(1).argmin()]
        return z, float(D[np.arange(n), centers[z]].sum())


# ---------------------------------------------------------------------------
class MixtureStepMix:
    """Gaussian / multinomial mixture with native missing values (StepMix)."""
    name = "Mixture (StepMix)"

    def __init__(self, K):
        self.K = K

    def fit(self, data, rng):
        from stepmix.stepmix import StepMix
        Xq = data.Xq.astype(float)
        Xc = data.Xc.astype(float); Xc[Xc < 0] = np.nan
        desc, blocks = {}, []
        if Xq.shape[1]:
            sd = np.nanstd(Xq, 0); sd[sd == 0] = 1.0
            blocks.append((Xq - np.nanmean(Xq, 0)) / sd)
            desc["cont"] = {"model": "continuous_nan", "n_columns": Xq.shape[1]}
        if Xc.shape[1]:
            blocks.append(Xc)
            desc["cat"] = {"model": "categorical_nan", "n_columns": Xc.shape[1]}
        X = np.hstack(blocks)
        m = StepMix(n_components=self.K, measurement=desc, verbose=0, progress_bar=0,
                    random_state=int(rng.integers(1 << 30)), n_init=1, max_iter=300)
        m.fit(X)
        return m.predict(X), -float(m.score(X))


# ---------------------------------------------------------------------------
class AEKMeans:
    """Autoencoder (32-b-32, tanh) + K-means on the bottleneck (a ReLU bottleneck collapses: fixed)."""
    name = "AE + K-means"

    def __init__(self, K, bottleneck=4, hidden=32):
        self.K, self.b, self.h = K, bottleneck, hidden

    @staticmethod
    def design(P):
        cols = [P.Xq] if P.Xq.shape[1] else []
        for j in range(P.Xc.shape[1]):
            x = P.Xc[:, j]
            cols.append(np.eye(x.max() + 1)[x])
        return np.hstack(cols)

    def embed(self, P, seed):
        X = self.design(P)
        ae = MLPRegressor(hidden_layer_sizes=(self.h, self.b, self.h), activation="tanh",
                          max_iter=1000, random_state=seed, early_stopping=False)
        ae.fit(X, X)
        H = X
        for W, c in zip(ae.coefs_[:2], ae.intercepts_[:2]):
            H = np.tanh(H @ W + c)
        return H

    def fit(self, P, rng, H=None):
        if H is None:
            H = self.embed(P, int(rng.integers(1 << 30)))
        km = KMeans(self.K, n_init=1, random_state=int(rng.integers(1 << 30))).fit(H)
        return km.labels_, float(km.inertia_)
