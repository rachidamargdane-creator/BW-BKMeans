"""Simulated parts of Tables 11, 12, 14 (no hyper-parameter selection: full grids are reported).
Report seeds 30-32. 10 K-means++ initializations, best J. Other gammas fixed at gamma1=0.5, gamma_tau=1
(common to both candidate rules)."""
import json, sys, time
import numpy as np
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score as ari
from data import simulate
from sim2 import simulate_dom, simulate_B
from bwbkmeans import BWBKMeans, make_mixed_data

G7 = [0.001, 0.01, 0.1, 0.5, 1.0, 5.0, 10.0]
SEEDS = [30, 31, 32]
RED11 = [("F1", dict(sigma=0.1, redundancy="linear")), ("F1", dict(sigma=0.5, redundancy="linear")),
         ("F1", dict(sigma=1.0, redundancy="linear")), ("F1", dict(sigma=0.1, redundancy="nonlinear")),
         ("F3", dict(m_copies=1, n_noise=1)), ("F3", dict(m_copies=3, n_noise=1)), ("F3", dict(m_copies=6, n_noise=1))]
SC12 = [("F1", dict(sigma=0.1, redundancy="linear")), ("F1", dict(sigma=1.0, redundancy="linear")),
        ("F1", dict(sigma=0.1, redundancy="nonlinear")), ("F1", dict(sigma=0.1, redundancy="linear", miss=0.2)),
        ("F1", dict(sigma=0.1, redundancy="linear", miss=0.4)), ("F3", dict(m_copies=6, n_noise=1))]
GEN = {"F1": simulate, "F3": simulate_dom}


def best_fit(d, A, **g):
    best, fits = None, []
    for r in range(10):
        t0 = time.perf_counter()
        m = BWBKMeans(K=3, seed=r, **g).fit(d, A=A)
        fits.append((time.perf_counter() - t0, m.n_iter_, m.n_iter_ >= m.max_iter))
        A = m.A
        if best is None or m.J_[-1] < best.J_[-1]: best = m
    return best, A, fits


def job11(args):
    (fam, kw), seed = args
    df, t, b, y = GEN[fam](seed=seed, **kw); d = make_mixed_data(df, t, b)
    names = list(b); A = None; out = []
    red = [i for i, nm in enumerate(names) if "Redundant" in nm or (nm.startswith("A") and nm != "A0")]
    for g2 in [0.0] + G7:
        m, A, _ = best_fit(d, A, gamma1=0.5, gamma2=g2, gamma_tau=1.0)
        out.append(dict(gamma2=g2, ARI=ari(y, m.labels_), omega=m.omega_.tolist(),
                        omega_red=float(m.omega_[red].sum()) if red else 0.0))
    ref = 1 if fam == "F1" else (1 if len(names) > 3 and names[1] == "A1" else None)
    return dict(blocks=names, A=A.tolist(), A_ref=float(A[0, 1]) if ref else None, points=out)


def job12(args):
    (fam, kw), seed, g2 = args
    df, t, b, y = GEN[fam](seed=seed, **kw); d = make_mixed_data(df, t, b)
    A, res = None, []
    for g1 in G7:
        for gt in G7:
            m, A, _ = best_fit(d, A, gamma1=g1, gamma2=g2, gamma_tau=gt)
            res.append(ari(y, m.labels_))
    return res


def job14(args):
    B, seed = args
    df, t, b, y = simulate_B(seed=seed, B=B); d = make_mixed_data(df, t, b)
    from bwbkmeans import crmp_matrix
    t0 = time.perf_counter()
    m0 = BWBKMeans(K=3, seed=0); m0._prepare(d, None)
    t_crmp = time.perf_counter() - t0
    m, A, fits = best_fit(d, m0.A, gamma1=0.5, gamma2=1.0, gamma_tau=1.0)
    return dict(B=B, p=d.p, t_prepare=t_crmp, t_fit=float(np.mean([f[0] for f in fits])),
                iters=float(np.mean([f[1] for f in fits])), pct_max=float(np.mean([f[2] for f in fits])),
                ARI=ari(y, m.labels_))


def job14conv(args):
    (fam, kw), seed = args
    df, t, b, y = GEN[fam](seed=seed, **kw); d = make_mixed_data(df, t, b)
    out = {}
    for g2 in [0.5, 2.0]:
        _, _, fits = best_fit(d, None, gamma1=0.5, gamma2=g2, gamma_tau=1.0)
        out[g2] = dict(iters=float(np.mean([f[1] for f in fits])), pct_max=float(np.mean([f[2] for f in fits])),
                       t_fit=float(np.mean([f[0] for f in fits])))
    return out


if __name__ == "__main__":
    part = sys.argv[1]
    with Pool(2) as pool:
        if part == "11":
            R = pool.map(job11, [(s, sd) for s in RED11 for sd in SEEDS])
            json.dump(dict(scen=[str(s) for s in RED11], res=R), open("tab11_sim.json", "w"))
        elif part == "12":
            out = {}
            for g2 in [0.5, 2.0]:
                R = pool.map(job12, [(s, sd, g2) for s in SC12 for sd in SEEDS])
                out[str(g2)] = R
                json.dump(dict(scen=[str(s) for s in SC12], grid=G7, res=out), open("tab12_sim.json", "w"))
        elif part == "14":
            R = pool.map(job14, [(B, sd) for B in [4, 10, 25, 50, 100] for sd in SEEDS])
            C = pool.map(job14conv, [(s, sd) for s in SC12 for sd in SEEDS])
            json.dump(dict(scal=R, conv=C), open("tab14_sim.json", "w"))
    print("done", part, flush=True)
