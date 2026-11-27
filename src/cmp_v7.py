import json, numpy as np
from multiprocessing import Pool
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from data import load
from bwbkmeans import make_mixed_data
from metrics import external
from tables_real import best_bw
DS = ["heart", "adult", "dermatology", "credit", "hepatitis", "wisconsin", "horse_colic", "drug"]
V7 = dict(gamma1=1.0, gamma2=2.0, gamma_tau=5.0, cat_scale="prior", omega_mode="redundancy")
def job(name):
    df, t, b, y = load(name); d = make_mixed_data(df, t, b); K = len(np.unique(y))
    m, A, conv = best_bw(d, K, V7)
    r = {k: float(v) for k, v in external(y, m.labels_).items()}; r.update(omega=m.omega_.tolist(), conv=conv)
    print(name, round(r["ARI"], 3), m.omega_.round(2), flush=True); return r
if __name__ == "__main__":
    with Pool(2) as p: R = p.map(job, DS, chunksize=1)
    json.dump(dict(zip(DS, R)), open("cmp_v7.json", "w"))
