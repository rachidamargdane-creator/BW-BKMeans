"""Build the LaTeX file of Tables 6-14 (frozen v6) from the stored JSON results."""
import json, glob
import numpy as np
from dev_v5 import TYPES

DS = ["heart", "adult", "dermatology", "credit", "hepatitis", "wisconsin", "horse_colic", "drug"]
DN = ["Heart", "Adult", "Derm.", "Credit", "Hepat.", "Wisc.", "Horse", "Drug"]
MS = ['BW-BKMeans', 'TW-K-Means', 'W-K-Means', 'K-Prototypes', 'W-MV-KM-L2', 'K-Medoids Gower',
      'K-Medoids Mousavi', 'Rezaei-Daneshpour', 'Mixture (StepMix)', 'AE + K-means']
MN = {'BW-BKMeans': r'\textbf{BW-BKMeans}', 'K-Medoids Gower': 'K-Medoids (Gower)',
      'K-Medoids Mousavi': 'K-Medoids (Mousavi)', 'Rezaei-Daneshpour': 'Rezaei--Daneshpour',
      'Mixture (StepMix)': r"Mod\`ele de m\'elange"}
nm = lambda m: MN.get(m, m)
esc = lambda s: s.replace('_', r'\_').replace('&', r'\&')


def rowfmt(vals, best=None, fmt="%.3f"):
    out = []
    for i, v in enumerate(vals):
        s = fmt % v
        out.append(r"\textbf{" + s + "}" if best is not None and abs(v - best[i]) < 1e-9 else s)
    return " & ".join(out)


R = [json.load(open(f)) for f in glob.glob('eval6_art/*.json')]
g = lambda d, m, k: next(r['F'][k] for r in R if r['dataset'] == d and r['method'] == m)
L = [r"""\documentclass{article}
\usepackage[utf8]{inputenc}\usepackage[T1]{fontenc}
\usepackage{booktabs,multirow,graphicx,amsmath}
\usepackage[margin=1.8cm]{geometry}
\begin{document}
% Tableaux 6 a 14 calcules avec la version figee v6 (gamma = (0.5, 2, 2), cat_scale = prior), 12/11/2026.
% Gras = meilleure valeur de la colonne."""]

# ---------------- T6
rows = []
for met, lab in [('ARI', 'ARI'), ('NMI', 'NMI'), ('ACC', 'ACC'), ('Purity', r"Puret\'e")]:
    T = np.array([[g(d, m, met) for d in DS] for m in MS]); best = list(T.max(0)) + [T.mean(1).max()]
    rk = np.array([[1 + (T[:, j] > T[i, j] + 1e-9).sum() for j in range(8)] for i in range(len(MS))]).mean(1)
    rows.append(r"\midrule" + "\n" + r"\multicolumn{11}{l}{\textit{" + lab + r"}} \\")
    for i, m in enumerate(MS):
        rows.append(nm(m) + " & " + rowfmt(list(T[i]) + [T[i].mean()], best) + f" & {rk[i]:.2f} " + r"\\")
T = np.array([[g(d, m, 'time_per_fit') for d in DS] for m in MS])
rows.append(r"\midrule" + "\n" + r"\multicolumn{11}{l}{\textit{Temps par ajustement (s)}} \\")
for i, m in enumerate(MS):
    rows.append(nm(m) + " & " + " & ".join("%.2f" % v for v in T[i]) + f" & {T[i].mean():.2f} & -- " + r"\\")
conv = [json.load(open(f'tables_real/abl_{d}.json'))['f']['conv'] for d in DS]
rows.append(r"\midrule" + "\n" + r"\multicolumn{11}{l}{\textit{Convergence de BW-BKMeans}} \\")
rows.append(r"It\'erations & " + " & ".join("%.1f" % c['iters'] for c in conv) + f" & {np.mean([c['iters'] for c in conv]):.1f} & -- " + r"\\")
rows.append(r"\% arr\^et\'es par $T_{\max}$ & " + " & ".join("%.0f" % (100 * c['pct_max']) for c in conv) + r" & 0 & -- \\")
L.append(r"""\begin{table}[htbp]\centering\small
\caption{Performances sur les 8 jeux r\'eels (r\'eglages fig\'es, meilleur $J$ sur 10 initialisations). Rang : rang moyen sur les 8 jeux. Adult : m\'ethodes $n\times n$ sur un sous-\'echantillon de 4\,000 individus.}\label{tab:results}
\resizebox{\textwidth}{!}{\begin{tabular}{l""" + "c" * 10 + r"""}\toprule
M\'ethode & """ + " & ".join(DN) + r""" & Moy. & Rang \\""" + "\n" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table}""")

# ---------------- T7 simulated
V = np.array(json.load(open('v6_sim_valid.json'))).reshape(len(TYPES), 3).mean(1)
fam = np.array([t[0] for t in TYPES])
o = json.load(open('dev_v5.json'))
sims = {'BW-BKMeans': V}
for m, r in o.items():
    if m != 'BW-BKMeans':
        sims[m] = np.array(r['valid'])[:, r['chosen']].reshape(len(TYPES), 3).mean(1)
i6 = [i for i, t in enumerate(TYPES) if t[1].get('m_copies') == 6]
cols = lambda v: [v[fam == f].mean() for f in ['F1', 'F2', 'F3', 'F4']] + [v[i6].mean(), v.mean()]
T = np.array([cols(sims[m]) for m in MS]); best = T.max(0)
L.append(r"""\begin{table}[htbp]\centering\small
\caption{ARI sur les donn\'ees simul\'ees de validation (graines 30--32, jamais utilis\'ees pour le r\'eglage).}\label{tab:sim}
\begin{tabular}{lcccccc}\toprule
M\'ethode & F1 origine & F2 bruit/taille & F3 dominance & F4 binaires & F3, 6 copies & Moyenne \\\midrule
""" + "\n".join(nm(m) + " & " + rowfmt(T[i], best) + r" \\" for i, m in enumerate(MS)) + r"""
\bottomrule\end{tabular}\end{table}""")

# ---------------- T8 redundancy injection
o = json.load(open('redinj_art.json')); J = [tuple(j) for j in o['jobs']]; RR = o['res']
o7 = json.load(open('redinj_art_v7.json')); J7 = [j[0] for j in o7['jobs']]
gi7 = lambda d, c, k: o7['res'][J7.index(d)][str(c)][k]
gi = lambda d, m, c, k: RR[J.index((d, m))][str(c)][k]
ms8 = ["BW-BKMeans", "TW-K-Means", "W-K-Means", "K-Prototypes", "K-Medoids Gower", "AE + K-means", "BW-BKMeans (lambda2=0)"]
T = np.array([[np.mean([gi(d, m, c, 'ARI') for d in DS]) for c in [0, 2, 4, 6]] +
              [np.mean([gi(d, m, c, 'stab') for d in DS]) for c in [2, 4, 6]] for m in ms8])
best = T[:6].max(0)
rows = []
for i, m in enumerate(ms8):
    lab = nm(m) if 'lambda2' not in m else r"\midrule" + "\n" + r"BW-BKMeans sans CRMP ($\gamma_2=0$)"
    rows.append(lab + " & " + rowfmt(T[i], best if i < 6 else None) + r" \\")
t7 = [np.mean([gi7(d, c, 'ARI') for d in DS]) for c in [0, 2, 4, 6]] + [np.mean([gi7(d, c, 'stab') for d in DS]) for c in [2, 4, 6]]
rows.append(r"Variante (g) : $\omega$ fix\'e par la CRMP & " + rowfmt(t7) + r" \\")
L.append(r"""\begin{table}[htbp]\centering\small
\caption{Injection de redondance sur les 8 jeux r\'eels : un bloc est recopi\'e $m$ fois (rotation al\'eatoire + bruit pour les quantitatives, 10\,\% de valeurs chang\'ees pour les qualitatives), chaque bloc \`a tour de r\^ole. ARI moyen et stabilit\'e (ARI avec la partition sans copie).}\label{tab:redinj}
\begin{tabular}{lccccccc}\toprule
 & \multicolumn{4}{c}{ARI, $m$ copies} & \multicolumn{3}{c}{Stabilit\'e, $m$ copies} \\
M\'ethode & 0 & 2 & 4 & 6 & 2 & 4 & 6 \\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")

# ---------------- T9 ablation
var = {"a": r"(a) $\omega$ et $\tau$ fixes (r\'ef\'erence)", "b": r"(b) $\tau$ appris, $\omega$ fixe",
       "c": r"(c) $\omega$ appris, $\tau$ fixe", "d": r"(d) sans CRMP ($\gamma_2=0$)",
       "e": r"(e) imputation EM puis BW-BKMeans", "f": r"(f) mod\`ele complet"}
A = {d: json.load(open(f'tables_real/abl_{d}.json')) for d in DS}
V7 = json.load(open('cmp_v7.json'))
for d in DS: A[d]["g"] = dict(ARI=V7[d]["ARI"])
var["g"] = r"(g) $\omega$ fix\'e une fois par la CRMP, $\tau$ appris"
rows = []
for k, lab in var.items():
    vals = [A[d][k]['ARI'] if A[d][k] else None for d in DS]
    v = [x for x in vals if x is not None]
    rows.append(lab + " & " + " & ".join("--" if x is None else "%.3f" % x for x in vals) + f" & {np.mean(v):.3f} " + r"\\")
rows.append(r"\midrule" + "\n" + r"\multicolumn{10}{l}{\textit{Avec 6 copies d'un bloc (Tableau~\ref{tab:redinj})}} \\")
for m, lab in [("BW-BKMeans (lambda2=0)", "(d) sans CRMP"), ("BW-BKMeans", r"(f) mod\`ele complet")]:
    vals = [gi(d, m, 6, 'ARI') for d in DS]
    rows.append(lab + " & " + " & ".join("%.3f" % x for x in vals) + f" & {np.mean(vals):.3f} " + r"\\")
vals = [gi7(d, 6, 'ARI') for d in DS]
rows.append(r"(g) $\omega$ fix\'e par la CRMP & " + " & ".join("%.3f" % x for x in vals) + f" & {np.mean(vals):.3f} " + r"\\")
L.append(r"""\begin{table}[htbp]\centering\small
\caption{\'Etude d'ablation (ARI). (e) seulement sur les jeux qui ont des valeurs manquantes. (g) : variante \`a poids de blocs fix\'es par la redondance (non retenue comme m\'ethode principale par la r\`egle de s\'election sur donn\'ees simul\'ees et de d\'eveloppement). Adult avec copies : sous-\'echantillon de 3\,000 individus.}\label{tab:ablation}
\resizebox{\textwidth}{!}{\begin{tabular}{l""" + "c" * 9 + r"""}\toprule
Variante & """ + " & ".join(DN) + r""" & Moy. \\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table}""")

# ---------------- T10 weights
rows = []
for d, dn in zip(DS, DN):
    w = A[d]['weights']; Am = np.array(w['A']); np.fill_diagonal(Am, 0)
    tau = np.array(w['tau']); vb = np.array(w['var_block']); names = w['names']
    for b, bn in enumerate(w['blocks']):
        idx = np.where(vb == b)[0]; top = idx[np.argsort(-tau[idx])][:3]
        tops = ", ".join(f"{esc(names[i])} ({tau[i]:.2f})" for i in top)
        rows.append(f"{dn if b == 0 else ''} & {esc(bn)} & {w['sizes'][b]} & {w['omega'][b]:.2f} & {Am[b].max():.2f} & {tops} " + r"\\")
    rows.append(r"\midrule")
L.append(r"""\begin{table}[htbp]\centering\scriptsize
\caption{Poids des blocs $\omega_b$, redondance maximale $\max_{b'}A_{bb'}$ et trois variables les plus pond\'er\'ees ($\tau_{bj}$) par bloc.}\label{tab:weights}
\resizebox{\textwidth}{!}{\begin{tabular}{llcccp{8cm}}\toprule
Jeu & Bloc & $d_b$ & $\omega_b$ & $\max A$ & Variables principales ($\tau_{bj}$) \\\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule\end{tabular}}\end{table}""")

# ---------------- T11 partitions
P = [json.load(open(f'tables_real/part_{d}.json')) for d in DS]
rows = [f"{dn} & {p['B']} & {p['P0']:.3f} & {p['P1']:.3f} & {np.mean(p['P2']):.3f} $\\pm$ {np.std(p['P2']):.3f} " + r"\\" for p, dn in zip(P, DN)]
rows.append(r"\midrule" + "\n" + f"Moyenne & & {np.mean([p['P0'] for p in P]):.3f} & {np.mean([p['P1'] for p in P]):.3f} & {np.mean([np.mean(p['P2']) for p in P]):.3f} " + r"\\")
L.append(r"""\begin{table}[htbp]\centering\small
\caption{Sensibilit\'e \`a la partition en blocs (ARI) : $P_0$ s\'emantique, $P_1$ classification ascendante des variables (association $r^2$, $\eta^2$, $V^2$ de Cram\'er), $P_2$ al\'eatoire de m\^emes tailles (10 tirages). Adult : sous-\'echantillon de 5\,000 individus.}\label{tab:partitions}
\begin{tabular}{lcccc}\toprule
Jeu & $B$ & $P_0$ & $P_1$ & $P_2$ \\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")

# ---------------- T12 gamma2
s = json.load(open('tab11_sim.json')); Rs = s['res']
labs = [r"Lin\'eaire forte ($\sigma=0.1$)", r"Lin\'eaire moyenne ($\sigma=0.5$)", r"Lin\'eaire faible ($\sigma=1$)",
        r"Non lin\'eaire ($x^2$)", "Dominance, 1 copie", "Dominance, 3 copies", "Dominance, 6 copies"]
rows = []
for i, lb in enumerate(labs):
    rs = Rs[3 * i:3 * i + 3]
    a = np.mean([r['A_ref'] for r in rs]) if rs[0]['A_ref'] is not None else None
    ar = np.mean([[p['ARI'] for p in r['points']] for r in rs], 0)
    rows.append(f"{lb} & {'--' if a is None else '%.2f' % a} & " + " & ".join("%.3f" % x for x in ar) + r" \\")
rows.append(r"\midrule")
for d, dn in [("dermatology", "Dermatology"), ("heart", "Heart Disease")]:
    gj = json.load(open(f'tables_real/g2_{d}.json')); Am = np.array(gj['A']); np.fill_diagonal(Am, 0)
    rows.append(f"{dn} & {Am.max():.2f} & " + " & ".join("%.3f" % r['ARI'] for r in gj['res']) + r" \\")
L.append(r"""\begin{table}[htbp]\centering\small
\caption{Effet de $\gamma_2$ selon le niveau de redondance ($\gamma_1=0.5$). $A$ : CRMP entre le bloc de r\'ef\'erence et sa copie (simul\'e) ou CRMP maximale entre deux blocs (r\'eel). Simul\'e : moyenne sur 3 jeux.}\label{tab:crmp}
\resizebox{\textwidth}{!}{\begin{tabular}{lc""" + "c" * 8 + r"""}\toprule
 & & \multicolumn{8}{c}{ARI pour $\gamma_2 =$} \\
Sc\'enario & $A$ & 0 & 0.001 & 0.01 & 0.1 & 0.5 & 1 & 5 & 10 \\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table}""")

# ---------------- T13 sensitivity
G = ["0.001", "0.01", "0.1", "0.5", "1", "5", "10"]
sim = np.array(json.load(open('tab12_sim.json'))['res']['2.0']).mean(0).reshape(7, 7)
real = np.mean([np.array(json.load(open(f'tables_real/sens_{d}.json'))['ARI']) for d in DS], 0)
rows = [r"\multicolumn{8}{l}{\textit{Donn\'ees simul\'ees (6 sc\'enarios $\times$ 3 jeux)}} \\"]
rows += [f"{gg} & " + " & ".join("%.3f" % x for x in r) + r" \\" for gg, r in zip(G, sim)]
rows += [r"\midrule" + "\n" + r"\multicolumn{8}{l}{\textit{Jeux r\'eels (moyenne sur les 8 jeux)}} \\"]
rows += [f"{gg} & " + " & ".join("%.3f" % x for x in r) + r" \\" for gg, r in zip(G, real)]
L.append(r"""\begin{table}[htbp]\centering\small
\caption{Sensibilit\'e \`a $\gamma_1$ (lignes) et $\gamma_\tau$ (colonnes), $\gamma_2=2$ : ARI moyen. Adult : sous-\'echantillon de 5\,000 individus.}\label{tab:sens}
\begin{tabular}{l""" + "c" * 7 + r"""}\toprule
$\gamma_1 \backslash \gamma_\tau$ & """ + " & ".join(G) + r""" \\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}""")

# ---------------- T14 missing
M = json.load(open('tables_real/miss.json'))
groups = [("(1) Traitement natif", ["BW-BKMeans", "K-Medoids Gower", "Mixture (StepMix)"]),
          ("(2) Imputation EM", ["TW-K-Means", "W-K-Means", "K-Prototypes", "AE + K-means", "W-MV-KM-L2",
                                 "K-Medoids Mousavi", "Rezaei-Daneshpour"]),
          ("(3) BW-BKMeans avec imputation", ["BW + zero", "BW + mean/mode", "BW + EM"])]
lab3 = {"BW + zero": r"BW-BKMeans + imputation z\'ero", "BW + mean/mode": "BW-BKMeans + moyenne/mode", "BW + EM": "BW-BKMeans + EM"}
rows = []
for gname, ms in groups:
    rows.append(r"\midrule" + "\n" + r"\multicolumn{8}{l}{\textit{" + gname + r"}} \\")
    for m in ms:
        w = [np.mean([r['ARI'] for r in M if r['method'] == m and r['name'] == 'wisconsin' and r['rate'] == q])
             for q in [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]]
        h = [r['ARI'] for r in M if r['method'] == m and r['name'] == 'horse_colic'][0]
        rows.append(lab3.get(m, nm(m)) + " & " + " & ".join("%.3f" % x for x in w) + f" & {h:.3f} " + r"\\")
L.append(r"""\begin{table}[htbp]\centering\small
\caption{Robustesse aux valeurs manquantes (ARI). Wisconsin BC : injection MCAR (moyenne sur 3 injections) ; Horse Colic : valeurs manquantes r\'eelles.}\label{tab:missing}
\resizebox{\textwidth}{!}{\begin{tabular}{l""" + "c" * 7 + r"""}\toprule
 & \multicolumn{6}{c}{Wisconsin BC, taux MCAR} & Horse \\
M\'ethode & 5\,\% & 10\,\% & 20\,\% & 30\,\% & 40\,\% & 50\,\% & Colic \\
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}}\end{table}""")

# ---------------- scalability
S = json.load(open('tables_real/scal.json')); B = json.load(open('tab14_sim.json'))['scal']
rows = [r"\multicolumn{6}{l}{\textit{(A) Taille de l'\'echantillon (Adult, $p=12$)}} \\",
        r"$n$ & Temps CRMP (s) & Temps / ajust. (s) & It\'erations & \% $T_{\max}$ & ARI \\", r"\midrule"]
rows += [f"{s['n']:,}".replace(",", r"\,") + f" & {s['t_crmp']:.3f} & {s['time']:.2f} & {s['iters']:.1f} & {100 * s['pct_max']:.0f} & {s['ARI']:.3f} " + r"\\" for s in S]
rows += [r"\midrule", r"\multicolumn{6}{l}{\textit{(B) Nombre de blocs (simul\'e, $n=600$, blocs de 4 variables)}} \\",
         r"$B$ & Temps CRMP (s) & Temps / ajust. (s) & It\'erations & \% $T_{\max}$ & ARI \\", r"\midrule"]
for b in [4, 10, 25, 50, 100]:
    r = [x for x in B if x['B'] == b]; mm = lambda k: np.mean([x[k] for x in r])
    rows.append(f"{b} & {mm('t_prepare'):.3f} & {mm('t_fit'):.2f} & {mm('iters'):.1f} & {100 * mm('pct_max'):.0f} & {mm('ARI'):.3f} " + r"\\")
L.append(r"""\begin{table}[htbp]\centering\small
\caption{Passage \`a l'\'echelle de BW-BKMeans (temps pour une initialisation).}\label{tab:scal}
\begin{tabular}{lccccc}\toprule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}\end{table}
\end{document}""")
open('tables_results.tex', 'w').write("\n\n".join(L))
print("ok")
