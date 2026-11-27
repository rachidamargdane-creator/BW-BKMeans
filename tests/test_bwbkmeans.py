"""Automatic tests for BW-BKMeans (theory v3). Run: python3 test_bwbkmeans.py"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from bwbkmeans import BWBKMeans, make_mixed_data, crmp_matrix, observation_mask, global_centers


def random_mixed(n, rng, miss=0.3, K=3, dup_block=False):
    """3 blocks: quantitative, qualitative, mixed; MCAR missing values."""
    z = rng.integers(K, size=n)
    df = pd.DataFrame()
    for j in range(3):
        df[f"q{j}"] = rng.normal(z * 1.5, 1.0) * rng.choice([1, 100])
    for j in range(3):
        df[f"c{j}"] = np.where(rng.random(n) < 0.6, z, rng.integers(K, size=n)).astype(str)
    df["m0"] = rng.normal(z, 1.0)
    df["m1"] = np.where(rng.random(n) < 0.5, z, rng.integers(K, size=n)).astype(str)
    blocks = {"Bq": ["q0", "q1", "q2"], "Bc": ["c0", "c1", "c2"], "Bm": ["m0", "m1"]}
    if dup_block:
        for j in range(3):
            df[f"d{j}"] = df[f"q{j}"] * 2.0 + 1.0
        blocks["Bdup"] = ["d0", "d1", "d2"]
    for col in df.columns:
        df.loc[rng.random(n) < miss, col] = np.nan
    types = {c: ("c" if c.startswith(("c", "m1")) else "q") for c in df.columns}
    return make_mixed_data(df, types, blocks), z


def test_monotone_all_substeps():
    """J never increases, at any substep, including reseeding (theorem, part a)."""
    rng = np.random.default_rng(0)
    worst, n_runs, n_reseed = -np.inf, 0, 0
    for rep in range(60):
        n = int(rng.integers(20, 120))
        K = int(rng.integers(2, 12))
        data, _ = random_mixed(n, rng, miss=rng.choice([0.0, 0.2, 0.4]), dup_block=rep % 2 == 0)
        g = dict(gamma1=float(rng.choice([0.01, 0.1, 1, 5])), gamma2=float(rng.choice([0, 0.1, 1, 10])),
                 gamma_tau=float(rng.choice([0.01, 0.1, 1, 5])))
        m = BWBKMeans(K=K, seed=rep, record_substeps=True, max_iter=40, **g).fit(data)
        vals = [m.J_[0]] + [v for _, v in m.substeps_]
        inc = np.diff(vals) / np.maximum(1.0, np.abs(vals[:-1]))
        worst = max(worst, inc.max())
        n_runs += 1
        n_reseed += m.n_reseed_
    assert worst < 1e-9, worst
    print(f"[ok] monotone: {n_runs} runs, {n_reseed} reseeds, max relative increase {worst:.1e}")


def test_omega_closed_form():
    """Closed form = minimizer of the surrogate g (Proposition 2)."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        B = int(rng.integers(2, 7))
        A = rng.random((B, B)); A = (A + A.T) / 2; np.fill_diagonal(A, 0)
        L = rng.random(B) * 100
        l1, l2 = rng.random() * 50 + 1, rng.random() * 100
        kappa = A.sum(1).max() / 2
        w0 = rng.dirichlet(np.ones(B))
        s = A @ w0
        den = l1 + l2 * kappa; beta = l2 * kappa / den
        u = beta * np.log(w0) - (L + l2 * s) / den
        w = np.exp(u - u.max()); w /= w.sum()

        def g(x):
            x = np.abs(x) / np.abs(x).sum()
            return x @ (L + l2 * s) + l1 * (x * np.log(x)).sum() + l2 * kappa * (x * np.log(x / w0)).sum()
        best = min(g(rng.dirichlet(np.ones(B))) for _ in range(300))
        assert g(w) <= best + 1e-8
    print("[ok] omega update is the minimizer of the surrogate (200 random cases)")


def test_scale_invariance():
    """Multiplying a quantitative variable by 1000 changes nothing (type scaling s_bj)."""
    rng = np.random.default_rng(2)
    data, _ = random_mixed(150, rng, miss=0.2)
    m1 = BWBKMeans(K=3, seed=5).fit(data)
    data.Xq = data.Xq * np.array([1000.0, 1.0, 0.001, 50.0])
    m2 = BWBKMeans(K=3, seed=5).fit(data)
    assert np.array_equal(m1.labels_, m2.labels_)
    assert np.allclose(m1.omega_, m2.omega_) and np.allclose(m1.tau_, m2.tau_)
    print("[ok] invariance to the scale of quantitative variables")


def test_crmp():
    """Exact copy of a block -> A = 1 ; independent blocks -> A close to 0."""
    rng = np.random.default_rng(3)
    data, _ = random_mixed(500, rng, miss=0.0, dup_block=True)
    delta = observation_mask(data)
    A, q = crmp_matrix(data, delta, global_centers(data, delta))
    names = data.block_names
    i, j = names.index("Bq"), names.index("Bdup")
    assert abs(A[i, j] - 1) < 1e-8, A[i, j]
    assert np.allclose(A, A.T) and np.all(np.diag(A) == 0) and A.max() <= 1 + 1e-12
    df = pd.DataFrame(rng.normal(size=(500, 6)), columns=list("abcdef"))
    ind = make_mixed_data(df, {c: "q" for c in df}, {"B1": list("abc"), "B2": list("def")})
    d2 = observation_mask(ind)
    A2, _ = crmp_matrix(ind, d2, global_centers(ind, d2))
    assert A2[0, 1] < 0.05, A2[0, 1]
    print(f"[ok] CRMP: copy = {A[i, j]:.3f}, independent = {A2[0, 1]:.3f}, q_b = {q}")


def test_lambda2_zero():
    """With lambda2 = 0 the omega update is the classical entropy-weighting formula."""
    rng = np.random.default_rng(4)
    data, _ = random_mixed(100, rng)
    m = BWBKMeans(K=3, seed=1, gamma2=0.0, max_iter=1).fit(data)
    z, C, tau = m.labels_, m.centers_, m.tau_
    E = m._block_costs(m._dist_to(C), tau)
    L = E[np.arange(data.n), z, :].sum(0)
    w = np.exp(-(L - L.min()) / m.lambda1); w /= w.sum()
    assert np.allclose(w, m.omega_)
    print("[ok] lambda2 = 0 gives omega proportional to exp(-L_b / lambda1)")


def test_reseed_forced():
    """Force empty clusters (centroids far from the data): reseeding never increases J."""
    rng = np.random.default_rng(5)
    worst, total = -np.inf, 0
    for rep in range(200):
        data, _ = random_mixed(int(rng.integers(15, 60)), rng, miss=float(rng.choice([0.0, 0.3])))
        K = int(rng.integers(3, 8))
        m = BWBKMeans(K=K, seed=rep)
        m._prepare(data)
        m.R, m.n_reseed_ = K, 0
        tau = 1.0 / m.d_b[m.vb]
        omega = rng.dirichlet(np.ones(data.B))
        C = m._kmeanspp(rng)
        far = rng.choice(K, size=int(rng.integers(1, K)), replace=False)
        for k in far:                                   # push some centroids far away
            for v in range(data.p):
                if data.var_type[v] == "q":
                    C[k, v] = 1e6
        z, E = m._z_step(C, tau, omega)
        J0 = m.objective(z, C, tau, omega)
        z, C = m._reseed(z.copy(), C.copy(), E.copy(), omega)
        J1 = m.objective(z, C, tau, omega)
        worst = max(worst, (J1 - J0) / max(1.0, abs(J0)))
        total += m.n_reseed_
    assert worst < 1e-9 and total > 0, (worst, total)
    print(f"[ok] forced reseeding: {total} reseeds in 200 cases, max relative increase {worst:.1e}")


if __name__ == "__main__":
    test_reseed_forced()
    test_omega_closed_form()
    test_crmp()
    test_lambda2_zero()
    test_scale_invariance()
    test_monotone_all_substeps()
    print("ALL TESTS PASSED")
