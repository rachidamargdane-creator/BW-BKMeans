"""
BW-BKMeans -- Bi-level Weighted Block K-means with Redundancy Regularization
Implementation of the corrected theory (theorie_corrigee_BWBKmeans.tex, version 3).

Notation follows the document:
  blocks b = 1..B, variables j in block b (d_b variables), clusters k = 1..K
  delta_{i,bj}  observation indicator, N_{i,b} number of observed variables
  a_{i,b} = d_b / max(1, N_{i,b})                     (eq. 1, missing values)
  s_bj    = one-cluster dispersion (type scaling), floor s_min for qualitative variables
  A       = CRMP matrix (normalized by min(q_b, q_b')), computed once
  rho     = largest row sum of A, kappa = rho / 2
  lambda1 = gamma1 * M, lambda2 = gamma2 * M, lambda_tau = gamma_tau * M_tau
  M, M_tau computed once from one-cluster costs (deterministic)
"""
from __future__ import annotations

import numpy as np
from scipy.special import xlogy
from dataclasses import dataclass, field

S_MIN = 0.05          # floor on s_bj for qualitative variables
RARE = 0.05           # categories rarer than this are merged before the factorial step


# ---------------------------------------------------------------------------
# Data container
# ---------------------------------------------------------------------------
@dataclass
class MixedData:
    """Mixed data organized in blocks.

    Xq : (n, pq) float array, NaN = missing (quantitative variables)
    Xc : (n, pc) int array, -1 = missing (qualitative variables, codes 0..m-1)
    var_type  : list of 'q' / 'c' for every variable (global order)
    var_col   : column index of every variable inside Xq or Xc
    var_block : block index of every variable
    names     : variable names (global order)
    block_names : names of the blocks
    """
    Xq: np.ndarray
    Xc: np.ndarray
    var_type: list
    var_col: list
    var_block: list
    names: list
    block_names: list

    @property
    def n(self):
        return self.Xq.shape[0] if self.Xq.size else self.Xc.shape[0]

    @property
    def p(self):
        return len(self.var_type)

    @property
    def B(self):
        return len(self.block_names)


def make_mixed_data(df, types, blocks):
    """Build MixedData from a pandas DataFrame.

    types  : dict name -> 'q' (quantitative), 'o' (ordinal, treated as 'q'), 'c' (qualitative)
    blocks : dict block_name -> list of variable names
    """
    import pandas as pd
    q_cols, c_cols = [], []
    var_type, var_col, var_block, names = [], [], [], []
    qdata, cdata = [], []
    for b, (bname, vars_) in enumerate(blocks.items()):
        for v in vars_:
            t = types[v]
            names.append(v)
            var_block.append(b)
            if t in ("q", "o"):
                var_type.append("q")
                var_col.append(len(qdata))
                qdata.append(pd.to_numeric(df[v], errors="coerce").to_numpy(dtype=float))
            else:
                var_type.append("c")
                var_col.append(len(cdata))
                col = df[v]
                codes, _ = pd.factorize(col, sort=True)   # NaN -> -1
                cdata.append(codes.astype(int))
    n = len(df)
    Xq = np.column_stack(qdata) if qdata else np.zeros((n, 0))
    Xc = np.column_stack(cdata) if cdata else np.zeros((n, 0), dtype=int)
    return MixedData(Xq, Xc, var_type, var_col, var_block, names, list(blocks.keys()))


# ---------------------------------------------------------------------------
# Precomputations (done once, assumption H2)
# ---------------------------------------------------------------------------
def observation_mask(data: MixedData):
    """delta (n, p) boolean, in global variable order."""
    n, p = data.n, data.p
    delta = np.zeros((n, p), dtype=bool)
    for v in range(p):
        if data.var_type[v] == "q":
            delta[:, v] = ~np.isnan(data.Xq[:, data.var_col[v]])
        else:
            delta[:, v] = data.Xc[:, data.var_col[v]] >= 0
    return delta


def global_centers(data: MixedData, delta):
    """Mean (quantitative) / mode (qualitative) of observed values, per variable."""
    center = np.zeros(data.p)
    for v in range(data.p):
        obs = delta[:, v]
        if data.var_type[v] == "q":
            center[v] = data.Xq[obs, data.var_col[v]].mean() if obs.any() else 0.0
        else:
            x = data.Xc[obs, data.var_col[v]]
            center[v] = np.bincount(x).argmax() if x.size else 0
    return center


def type_scaling(data: MixedData, delta, center):
    """s_bj = one-cluster cost of variable j (variance / 1 - mode frequency), floor for qualitative."""
    s = np.zeros(data.p)
    for v in range(data.p):
        obs = delta[:, v]
        if not obs.any():
            continue
        if data.var_type[v] == "q":
            x = data.Xq[obs, data.var_col[v]]
            s[v] = np.mean((x - center[v]) ** 2)
        else:
            x = data.Xc[obs, data.var_col[v]]
            s[v] = max(np.mean(x != center[v]), S_MIN) if np.mean(x != center[v]) > 0 else 0.0
    return s


def missing_factor(data: MixedData, delta):
    """a_{i,b} = d_b / max(1, N_{i,b}), shape (n, B)."""
    vb = np.array(data.var_block)
    a = np.zeros((data.n, data.B))
    for b in range(data.B):
        cols = vb == b
        d_b = cols.sum()
        N = delta[:, cols].sum(axis=1)
        a[:, b] = d_b / np.maximum(1, N)
    return a


def _famd_scores(Q, C, inertia=0.80):
    """Factorial scores of one block (PCA / MCA / FAMD in one routine).

    Q : (n, pq) filled quantitative values; C : (n, pc) filled codes.
    Quantitative columns are standardized; qualitative columns are coded by
    indicators scaled by 1/sqrt(p_c) and centered (FAMD coding; with only
    qualitative columns this is MCA up to a constant). Scores = U * S.
    q_b = smallest number of components reaching `inertia` of the total.
    """
    parts = []
    if Q.shape[1]:
        sd = Q.std(axis=0)
        sd[sd == 0] = 1.0
        parts.append((Q - Q.mean(axis=0)) / sd)
    for j in range(C.shape[1]):
        x = C[:, j]
        cats, inv = np.unique(x, return_inverse=True)
        freq = np.bincount(inv) / len(x)
        # merge rare categories (< 5%) into one category
        rare = freq < RARE
        if rare.any() and (~rare).any():
            inv = np.where(rare[inv], -1, inv)
            cats2, inv = np.unique(inv, return_inverse=True)
            freq = np.bincount(inv) / len(x)
        ind = np.zeros((len(x), freq.size))
        ind[np.arange(len(x)), inv] = 1.0
        ind = ind / np.sqrt(freq)
        parts.append(ind - ind.mean(axis=0))
    Xb = np.hstack(parts)
    U, S, _ = np.linalg.svd(Xb, full_matrices=False)
    keep = S > 1e-10 * S.max()
    U, S = U[:, keep], S[keep]
    var = S ** 2
    cum = np.cumsum(var) / var.sum()
    q = int(np.searchsorted(cum, inertia) + 1)
    return U[:, :q] * S[:q]


def block_scores(data: MixedData, delta, center, inertia=0.80):
    """Factorial scores F_b of every block (missing entries filled by mean / mode for this step only)."""
    vb = np.array(data.var_block)
    F = []
    for b in range(data.B):
        qcols = [data.var_col[v] for v in range(data.p) if vb[v] == b and data.var_type[v] == "q"]
        ccols = [data.var_col[v] for v in range(data.p) if vb[v] == b and data.var_type[v] == "c"]
        qv = [v for v in range(data.p) if vb[v] == b and data.var_type[v] == "q"]
        cv = [v for v in range(data.p) if vb[v] == b and data.var_type[v] == "c"]
        Q = data.Xq[:, qcols].copy()
        for k, v in enumerate(qv):
            Q[~delta[:, v], k] = center[v]
        Cc = data.Xc[:, ccols].copy()
        for k, v in enumerate(cv):
            Cc[~delta[:, v], k] = int(center[v])
        F.append(_famd_scores(Q, Cc, inertia))
    return F


def _dcor(X, Y):
    """Sample distance correlation (Szekely et al., 2007) between two multivariate samples."""
    def centred(Z):
        D = np.sqrt(((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1))
        return D - D.mean(0) - D.mean(1)[:, None] + D.mean()
    A, B = centred(X), centred(Y)
    v = (A * B).mean()
    den = np.sqrt((A * A).mean() * (B * B).mean())
    return float(np.sqrt(max(v, 0.0) / den)) if den > 0 else 0.0


def dcor_matrix(data: MixedData, delta, center, inertia=0.80, max_n=2000, seed=0):
    """Nonlinear variant (comments A.7 / B.3): A_{bb'} = dCor(F_b, F_b'), symmetric, in [0, 1],
    zero diagonal; computed once, on a subsample of at most max_n individuals."""
    F = block_scores(data, delta, center, inertia)
    n = F[0].shape[0]
    idx = np.random.default_rng(seed).choice(n, min(n, max_n), replace=False)
    B = data.B
    A = np.zeros((B, B))
    for b in range(B):
        for c in range(b + 1, B):
            A[b, c] = A[c, b] = _dcor(F[b][idx], F[c][idx])
    return A, [f.shape[1] for f in F]


def crmp_matrix(data: MixedData, delta, center, inertia=0.80):
    """A_{bb'} = ||Corr(F_b, F_b')||_F^2 / min(q_b, q_b'), A_bb = 0 (Definition 1)."""
    vb = np.array(data.var_block)
    F = []
    for b in range(data.B):
        qcols = [data.var_col[v] for v in range(data.p) if vb[v] == b and data.var_type[v] == "q"]
        ccols = [data.var_col[v] for v in range(data.p) if vb[v] == b and data.var_type[v] == "c"]
        qv = [v for v in range(data.p) if vb[v] == b and data.var_type[v] == "q"]
        cv = [v for v in range(data.p) if vb[v] == b and data.var_type[v] == "c"]
        Q = data.Xq[:, qcols].copy()
        for k, v in enumerate(qv):
            Q[~delta[:, v], k] = center[v]
        Cc = data.Xc[:, ccols].copy()
        for k, v in enumerate(cv):
            Cc[~delta[:, v], k] = int(center[v])
        F.append(_famd_scores(Q, Cc, inertia))
    B = data.B
    A = np.zeros((B, B))
    for b in range(B):
        for c in range(b + 1, B):
            Fb = (F[b] - F[b].mean(0)) / F[b].std(0)
            Fc = (F[c] - F[c].mean(0)) / F[c].std(0)
            R = Fb.T @ Fc / Fb.shape[0]
            A[b, c] = A[c, b] = (R ** 2).sum() / min(Fb.shape[1], Fc.shape[1])
    q = [f.shape[1] for f in F]
    return A, q


# ---------------------------------------------------------------------------
# The algorithm
# ---------------------------------------------------------------------------
@dataclass
class BWBKMeans:
    K: int
    gamma1: float = 1.0
    gamma2: float = 1.0
    gamma_tau: float = 1.0
    tol: float = 1e-4            # stopping rule |J(t+1) - J(t)| < tol * M
    max_iter: int = 100
    reseed_budget: int | None = None   # R, default K
    inner_mm: int = 1            # T_in, MM iterations per omega-step
    kappa_rule: str = "rho/2"    # or "lambda_max/2"
    redundancy: str = "crmp"     # "crmp" (linear, Definition 1) or "dcor" (nonlinear variant)
    anneal: tuple = ()           # e.g. (8, 4, 2): preliminary stages with lambda1, lambda_tau multiplied
                                 # by these factors (flatter weights first); the final stage uses the
                                 # target values, and the convergence theorem applies to that stage
    anneal_iter: int = 15        # maximum iterations per preliminary stage
    seed: int | None = None
    record_substeps: bool = False  # store J after every substep (tests)
    # fitted attributes
    labels_: np.ndarray = field(default=None, init=False)
    omega_: np.ndarray = field(default=None, init=False)
    tau_: np.ndarray = field(default=None, init=False)
    J_: list = field(default_factory=list, init=False)
    substeps_: list = field(default_factory=list, init=False)
    cat_scale: str = "onecluster"
    omega_prior: str = "uniform"   # "size": reference weight of a block proportional to its number of variables
    missing_norm: bool = True   # False: a_ib = 1 ("zero imputation": missing cells contribute 0, no rescaling)
    init: str = "kmeans++"       # "kmeans++" or "random" (K distinct individuals drawn uniformly)
    omega_mode: str = "learned"  # "redundancy": omega fixed once from the CRMP only (no compactness term)
    learn_tau: bool = True      # ablation: False keeps tau at its reference pi
    learn_omega: bool = True    # ablation: False keeps omega at its reference pi_w
    nested: bool = False      # True: entropy of tau inside the omega-weighted block cost (tau update free of omega)
    n_iter_: int = field(default=0, init=False)
    n_reseed_: int = field(default=0, init=False)

    # ---------------- precomputation ----------------
    def _prepare(self, data: MixedData, A=None):
        self.data = data
        self.delta = observation_mask(data)
        self.center0 = global_centers(data, self.delta)
        self.s = type_scaling(data, self.delta, self.center0)
        cat = np.array(data.var_type) == "c"
        if self.cat_scale == "none":            # qualitative: plain 0/1 mismatch (no inflation of rare categories)
            self.s[cat & (self.s > 0)] = 1.0
        elif self.cat_scale == "sqrt":
            self.s[cat] = np.sqrt(self.s[cat])
        # reference weights pi_bj of the KL regularizer: uniform, or (cat_scale == "prior") proportional to the
        # one-cluster dispersion of qualitative variables, so that the weight on the RAW 0/1 mismatch,
        # tau_bj / s_bj, depends only on the relative cost (1 - R^2) of the variable
        vb_ = np.array(data.var_block)
        pi = np.ones(data.p)
        if self.cat_scale == "prior":
            pi[cat] = self.s[cat]
        self.pi = pi / np.bincount(vb_, weights=pi, minlength=data.B)[vb_]
        db_ = np.bincount(vb_, minlength=data.B).astype(float)
        self.pi_w = db_ / db_.sum() if self.omega_prior == "size" else np.full(data.B, 1.0 / data.B)
        if np.any(self.s == 0):
            bad = [data.names[v] for v in np.where(self.s == 0)[0]]
            raise ValueError(f"constant variables must be removed first: {bad}")
        self.a = missing_factor(data, self.delta) if self.missing_norm else np.ones((data.n, data.B))
        self.vb = np.array(data.var_block)
        self.d_b = np.bincount(self.vb, minlength=data.B)
        if A is None:
            fn = dcor_matrix if self.redundancy == "dcor" else crmp_matrix
            A, self.q_b = fn(data, self.delta, self.center0)
        self.A = A
        self.rho = A.sum(axis=1).max() if data.B > 1 else 0.0
        if self.kappa_rule == "lambda_max/2":
            self.kappa = max(np.linalg.eigvalsh(A).max(), 0.0) / 2
        else:
            self.kappa = self.rho / 2
        # deterministic M, M_tau from one-cluster costs (uniform weights)
        tau_u = self.pi
        om_u = self.pi_w
        D1 = self._dist_to(self.center0[None, :])[:, 0, :]          # (n, p)
        L1 = np.zeros(data.B)
        ell1 = np.zeros(data.p)
        for b in range(data.B):
            cols = self.vb == b
            L1[b] = (self.a[:, b] * (D1[:, cols] * tau_u[cols]).sum(1)).sum()
            ell1[cols] = om_u[b] * (self.a[:, [b]] * D1[:, cols]).sum(0)
        self.M = self._robust_median(L1)
        self.M_tau = self._robust_median(ell1)
        self.lambda1 = self.gamma1 * self.M
        self.lambda2 = self.gamma2 * self.M
        self.lambda_tau = self.gamma_tau * (self.M if self.nested else self.M_tau)

    @staticmethod
    def _robust_median(x):
        m = np.median(x)
        if m <= 0:
            m = np.mean(x)
        if m <= 0:
            m = 1e-12
        return float(m)

    # ---------------- per-variable scaled dissimilarities ----------------
    def _dist_to(self, C):
        """D[i, k, v] = delta_iv * d(x_iv, C_kv) / s_v  (0 if missing). C: (K, p)."""
        data = self.data
        n, p, K = data.n, data.p, C.shape[0]
        D = np.zeros((n, K, p))
        for v in range(p):
            obs = self.delta[:, v]
            if data.var_type[v] == "q":
                x = data.Xq[:, data.var_col[v]]
                diff = (np.nan_to_num(x)[:, None] - C[None, :, v]) ** 2
            else:
                x = data.Xc[:, data.var_col[v]]
                diff = (x[:, None] != C[None, :, v].astype(int)).astype(float)
            D[:, :, v] = np.where(obs[:, None], diff / self.s[v], 0.0)
        return D

    def _block_costs(self, D, tau):
        """E[i, k, b] = a_ib * sum_{j in b} tau_bj * D[i, k, j]."""
        n, K, _ = D.shape
        E = np.zeros((n, K, self.data.B))
        for b in range(self.data.B):
            cols = self.vb == b
            E[:, :, b] = self.a[:, [b]] * (D[:, :, cols] * tau[cols]).sum(axis=2)
        return E

    def objective(self, z, C, tau, omega):
        D = self._dist_to(C)
        E = self._block_costs(D, tau)
        inertia = (E[np.arange(len(z)), z, :] * omega).sum()
        ent_w = xlogy(omega, omega / self.pi_w).sum()          # convention 0 log 0 = 0
        if self.nested:
            ent_t = (omega * np.bincount(self.vb, weights=xlogy(tau, tau / self.pi), minlength=self.data.B)).sum()
        else:
            ent_t = xlogy(tau, tau / self.pi).sum()
        red = 0.5 * omega @ self.A @ omega
        return inertia + self.lambda1 * ent_w + self.lambda_tau * ent_t + self.lambda2 * red

    # ---------------- initialization ----------------
    def _kmeanspp(self, rng):
        data = self.data
        tau_u = self.pi
        om_u = self.pi_w

        def center_of(i):
            c = self.center0.copy()
            for v in range(data.p):
                if self.delta[i, v]:
                    c[v] = (data.Xq[i, data.var_col[v]] if data.var_type[v] == "q"
                            else data.Xc[i, data.var_col[v]])
            return c

        if self.init == "random":
            return np.array([center_of(i) for i in rng.choice(data.n, self.K, replace=False)])
        C = [center_of(rng.integers(data.n))]
        dmin = None
        for _ in range(1, self.K):
            D = self._dist_to(np.array([C[-1]]))
            cost = (self._block_costs(D, tau_u)[:, 0, :] * om_u).sum(1)
            dmin = cost if dmin is None else np.minimum(dmin, cost)
            prob = dmin / dmin.sum() if dmin.sum() > 0 else np.full(data.n, 1 / data.n)
            C.append(center_of(rng.choice(data.n, p=prob)))
        return np.array(C)

    # ---------------- steps ----------------
    def redundancy_weights(self, n_iter=500):
        """omega* = argmin_omega  gamma1 KL(omega || pi_w) + (gamma2 / 2) omega' A omega  on the simplex.
        Depends only on the CRMP matrix A and the ratio gamma2 / gamma1 (the scale M cancels).
        Solved by the same MM fixed point as the omega-step with L = 0."""
        r = self.gamma2 / max(self.gamma1, 1e-12)
        A = self.A; rho = max(A.sum(1).max(), 1e-12); kappa = rho / 2
        w = self.pi_w.copy()
        for _ in range(n_iter):
            beta = r * kappa / (1 + r * kappa)
            u = (1 - beta) * np.log(self.pi_w) + beta * np.log(np.maximum(w, 1e-300)) - r * (A @ w) / (1 + r * kappa)
            u -= u.max(); w_new = np.exp(u); w_new /= w_new.sum()
            if np.abs(w_new - w).max() < 1e-12: w = w_new; break
            w = w_new
        return w

    def _z_step(self, C, tau, omega):
        E = self._block_costs(self._dist_to(C), tau)
        cost = (E * omega).sum(axis=2)
        return cost.argmin(axis=1), E          # argmin = smallest index on ties

    def _reseed(self, z, C, E, omega):
        data = self.data
        while self.n_reseed_ < self.R:
            counts = np.bincount(z, minlength=self.K)
            empty = np.where(counts == 0)[0]
            if empty.size == 0:
                break
            k = empty[0]
            cur = (E[np.arange(data.n), z, :] * omega).sum(1)
            i = int(np.argmax(cur))            # first index on ties
            if cur[i] <= 0:
                break
            for v in range(data.p):
                if self.delta[i, v]:
                    C[k, v] = (data.Xq[i, data.var_col[v]] if data.var_type[v] == "q"
                               else data.Xc[i, data.var_col[v]])
            z[i] = k
            E[i, k, :] = 0.0                   # i matches the new centroid on observed values
            self.n_reseed_ += 1
        return z, C

    def _c_step(self, z, C):
        data = self.data
        C = C.copy()
        for k in range(self.K):
            mk = z == k
            if not mk.any():
                continue
            for v in range(data.p):
                b = self.vb[v]
                w = self.a[mk, b] * self.delta[mk, v]
                if w.sum() <= 0:
                    continue                    # J does not depend on this coordinate
                if data.var_type[v] == "q":
                    x = np.nan_to_num(data.Xq[mk, data.var_col[v]])
                    C[k, v] = (w * x).sum() / w.sum()
                else:
                    x = data.Xc[mk, data.var_col[v]]
                    obs = x >= 0
                    C[k, v] = np.bincount(x[obs], weights=w[obs]).argmax()  # first category on ties
        return C

    def _tau_step(self, z, C, omega):
        D = self._dist_to(C)
        Dz = D[np.arange(self.data.n), z, :]           # (n, p)
        tau = np.zeros(self.data.p)
        for b in range(self.data.B):
            cols = self.vb == b
            ell = (1.0 if self.nested else omega[b]) * (self.a[:, [b]] * Dz[:, cols]).sum(0)
            u = -ell / self.lambda_tau
            u -= u.max()
            w = self.pi[cols] * np.exp(u)
            tau[cols] = w / w.sum()
        return tau

    def _omega_step(self, z, C, tau, omega):
        E = self._block_costs(self._dist_to(C), tau)
        L = E[np.arange(self.data.n), z, :].sum(0)
        if self.nested:
            L = L + self.lambda_tau * np.bincount(self.vb, weights=xlogy(tau, tau / self.pi), minlength=self.data.B)
        den = self.lambda1 + self.lambda2 * self.kappa
        beta = self.lambda2 * self.kappa / den
        for _ in range(self.inner_mm):
            g = self.A @ omega
            u = (1 - beta) * np.log(self.pi_w) + beta * np.log(np.maximum(omega, 1e-300)) - (L + self.lambda2 * g) / den
            u -= u.max()
            omega = np.exp(u) / np.exp(u).sum()
        return omega

    # ---------------- main loop ----------------
    def fit(self, data: MixedData, A=None):
        rng = np.random.default_rng(self.seed)
        self._prepare(data, A)
        self.R = self.K if self.reseed_budget is None else self.reseed_budget
        self.n_reseed_ = 0
        tau = self.pi.copy()
        omega = self.pi_w.copy()
        if self.omega_mode == "redundancy":
            omega = self.redundancy_weights()
        C = self._kmeanspp(rng)
        z, _ = self._z_step(C, tau, omega)
        # optional annealing: preliminary stages with flatter weights (not part of the final objective)
        if self.anneal:
            l1, lt = self.lambda1, self.lambda_tau
            for f in self.anneal:
                self.lambda1, self.lambda_tau = f * l1, f * lt
                for _ in range(self.anneal_iter):
                    z_old = z.copy()
                    z, E = self._z_step(C, tau, omega)
                    z, C = self._reseed(z, C, E, omega)
                    C = self._c_step(z, C)
                    tau = self._tau_step(z, C, omega)
                    omega = self._omega_step(z, C, tau, omega)
                    if np.array_equal(z, z_old):
                        break
            self.lambda1, self.lambda_tau = l1, lt
            z, _ = self._z_step(C, tau, omega)
        J_prev = self.objective(z, C, tau, omega)
        self.J_ = [J_prev]
        self.substeps_ = []
        rec = self.record_substeps
        for t in range(self.max_iter):
            z, E = self._z_step(C, tau, omega)
            if rec: self.substeps_.append(("Z", self.objective(z, C, tau, omega)))
            z, C = self._reseed(z, C, E, omega)
            if rec: self.substeps_.append(("reseed", self.objective(z, C, tau, omega)))
            C = self._c_step(z, C)
            if rec: self.substeps_.append(("C", self.objective(z, C, tau, omega)))
            if self.learn_tau: tau = self._tau_step(z, C, omega)
            if rec: self.substeps_.append(("tau", self.objective(z, C, tau, omega)))
            if self.learn_omega and self.omega_mode == "learned": omega = self._omega_step(z, C, tau, omega)
            J = self.objective(z, C, tau, omega)
            if rec: self.substeps_.append(("omega", J))
            self.J_.append(J)
            self.n_iter_ = t + 1
            if abs(J_prev - J) < self.tol * self.M:
                break
            J_prev = J
        self.labels_, self.centers_, self.tau_, self.omega_ = z, C, tau, omega
        return self
