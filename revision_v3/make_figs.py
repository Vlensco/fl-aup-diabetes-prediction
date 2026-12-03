"""High-resolution figures (600 dpi, large fonts, uncertainty bands) for manuscript V3."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve

import analysis as A

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13, "legend.fontsize": 11.5,
                     "xtick.labelsize": 12, "ytick.labelsize": 12, "axes.grid": True, "grid.alpha": 0.3,
                     "font.family": "DejaVu Sans"})
os.makedirs("figs", exist_ok=True)
COL = {"main_static": "#1f77b4", "main_fup": "#ff7f0e", "main_aup": "#2ca02c", "base_recdp_ac": "#d62728",
       "base_recdp": "#9467bd", "central_smote": "#555555", "base_static_cw": "#8c564b"}
LAB = {"main_static": "STATIC", "main_fup": "FUP (heuristic)", "main_aup": "AUP (heuristic)",
       "base_recdp_ac": "FL-AUP-DP (z = 1)", "base_recdp": "DP-SGD-FL fixed C", "central_smote": "Centralized",
       "base_static_cw": "FedAvg + class weights"}
d = A.data()
yv, yt = d["yva"], d["yte"]
ex = lambda n: os.path.exists(f"results/{n}.json")
save = lambda name: (plt.savefig(f"figs/{name}.png", dpi=600, bbox_inches="tight"), plt.close())


def band(ax, x, Y, c, lab, ls="-"):
    m, s = Y.mean(0), Y.std(0, ddof=1)
    ax.plot(x, m, color=c, lw=2, ls=ls, label=lab)
    ax.fill_between(x, m - s, m + s, color=c, alpha=0.2, lw=0)


# Fig 2: client class distribution before / after local SMOTE
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, c, name in zip(axes, d["clients"], ["RS_01", "RS_02"]):
    n0, n1 = int((c["y"] == 0).sum()), int((c["y"] == 1).sum())
    xs = np.arange(2)
    b0 = ax.bar(xs - 0.2, [n0, n0], 0.38, color="#4c72b0", label="Non-diabetic (0)")
    b1 = ax.bar(xs + 0.2, [n1, n0], 0.38, color="#dd8452", label="Diabetic (1)")
    for b in list(b0) + list(b1):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 300, f"{int(b.get_height()):,}", ha="center", fontsize=11.5)
    ax.set_xticks(xs, ["Before SMOTE", "After local SMOTE"])
    ax.set_title(f"{name}: n = {len(c['y']):,}, prevalence = {100 * c['y'].mean():.2f}%")
    ax.set_ylim(0, 37500)
axes[0].set_ylabel("Number of training records")
axes[0].legend(loc="upper left")
save("fig2_client_distribution")

# Fig 3: validation threshold sweep with uncertainty bands + operating points
ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharey=True)
for n in ("main_static", "main_aup", "base_recdp_ac"):
    if not ex(n):
        continue
    r, p = A.load(n)
    P = np.array([[A.metrics(yv, p["p_val"][m], t)["precision"] for t in ts] for m in range(len(r["seeds"]))])
    R = np.array([[A.metrics(yv, p["p_val"][m], t)["recall"] for t in ts] for m in range(len(r["seeds"]))])
    F = 2 * P * R / np.maximum(P + R, 1e-9)
    for ax, Y, nm in zip(axes, (P, R, F), ("Precision", "Recall (sensitivity)", "F1-score")):
        band(ax, ts, Y, COL[n], LAB[n])
        ax.set_title(nm); ax.set_xlabel("Decision threshold τ")
axes[1].axhline(0.85, color="k", ls=":", lw=1.3); axes[1].text(0.06, 0.865, "recall = 0.85", fontsize=11)
axes[0].set_ylabel("Validation value (mean ± SD, 10 seeds)")
axes[0].legend(loc="lower right")
save("fig3_threshold_sweep")

# Fig 4: ROC and PR curves on the test set (mean curve ± SD)
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
grid = np.linspace(0, 1, 201)
for n in ("main_static", "main_aup", "base_recdp_ac", "central_smote"):
    if not ex(n):
        continue
    r, p = A.load(n)
    tpr, prec = [], []
    for m in range(len(r["seeds"])):
        fpr, tp_, _ = roc_curve(yt, p["p_te"][m]); tpr.append(np.interp(grid, fpr, tp_))
        pr, rc, _ = precision_recall_curve(yt, p["p_te"][m]); prec.append(np.interp(grid, rc[::-1], pr[::-1]))
    s = A.summary(A.per_seed(n))
    band(axes[0], grid, np.array(tpr), COL[n], f"{LAB[n]} (AUC {s['roc_auc'][0]:.3f})")
    band(axes[1], grid, np.array(prec), COL[n], f"{LAB[n]} (AP {s['pr_auc'][0]:.3f})")
axes[0].plot([0, 1], [0, 1], "k:", lw=1); axes[0].set_xlabel("1 − specificity"); axes[0].set_ylabel("Sensitivity")
axes[0].set_title("ROC curve (test set)"); axes[0].legend(loc="lower right")
axes[1].axhline(yt.mean(), color="k", ls=":", lw=1)
axes[1].set_xlabel("Recall"); axes[1].set_ylabel("Precision"); axes[1].set_title("Precision–recall curve (test set)")
axes[1].legend(loc="lower left"); axes[1].set_ylim(0, 1.02)
save("fig4_roc_pr")

# Fig 5: convergence (validation F1 at 0.5 and loss) with bands
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for n in ("main_static", "main_fup", "main_aup", "base_recdp_ac"):
    if not ex(n):
        continue
    r = json.load(open(f"results/{n}.json"))
    x = np.arange(1, len(r["hist"]["val_f1"]) + 1)
    band(axes[0], x, np.array(r["hist"]["val_f1"]).T, COL[n], LAB[n])
    band(axes[1], x, np.array(r["hist"]["val_loss"]).T, COL[n], LAB[n])
axes[0].set_title("Validation F1-score at τ = 0.50"); axes[1].set_title("Validation binary cross-entropy")
for ax in axes:
    ax.set_xlabel("Communication round")
axes[0].legend(loc="lower right"); axes[1].set_ylim(0.1, 0.35)
save("fig5_convergence")

# Fig 6: clipping behaviour. s_k^t = min(1, C^t / ||Δ_k^t||): fraction of the update that is kept
fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
for n in ("main_fup", "main_aup"):
    if not ex(n):
        continue
    r = json.load(open(f"results/{n}.json"))
    C = np.array(r["hist"]["clip"])          # [R,M]
    N = np.array(r["hist"]["norms"])         # [R,M,K]
    x = np.arange(1, len(C) + 1)
    # clipping threshold used in round t is the one before the update -> shift for AUP
    Cused = np.vstack([np.full((1, C.shape[1]), r["cfg"]["C0"]), C[:-1]])
    band(axes[0], x, Cused.T, COL[n], f"{LAB[n]}: threshold C$^t$")
    band(axes[0], x, N.mean(2).T, COL[n], f"{LAB[n]}: mean update norm", ls="--")
    s = np.minimum(1, Cused[:, :, None] / N)  # [R,M,K]
    band(axes[1], x, s.mean(2).T, COL[n], LAB[n])
axes[0].set_title("Update norm and clipping threshold"); axes[0].set_ylabel("L2 norm"); axes[0].legend(fontsize=10)
axes[1].set_title(r"Clipping factor $s_k^t=\min(1, C^t/\|\Delta_k^t\|_2)$"); axes[1].set_ylim(0, 1.05)
axes[1].legend(loc="lower right")
if ex("base_recdp_ac"):
    r = json.load(open("results/base_recdp_ac.json"))
    C = np.array(r["hist"]["clip"]); x = np.arange(1, len(C) + 1)
    band(axes[2], x, C.T, COL["base_recdp_ac"], "FL-AUP-DP per-example bound C$^t$")
    axes[2].set_title("FL-AUP-DP adaptive per-example bound"); axes[2].legend()
for ax in axes:
    ax.set_xlabel("Communication round")
save("fig6_clipping")

# Fig 7: privacy-utility trade-off
S = json.load(open("tables/summary.json"))
fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
for lab, c, mk in (("FL-AUP-DP", "#d62728", "o"), ("DP-SGD-FL fixed C", "#9467bd", "s"), ("DP-FedAvg client-level", "#7f7f7f", "^")):
    pts = sorted([(v["eps"], v["f1"][0], v["f1"][1], v["pr_auc"][0], v["pr_auc"][1], v["z"], v["C"]) for v in S["pu"].values()
                  if v["label"] == lab and v["eps"] is not None and (lab != "DP-SGD-FL fixed C" or v["C"] == 1.0)])
    if not pts:
        continue
    e = np.array(pts)
    axes[0].errorbar(e[:, 0], e[:, 1], e[:, 2], color=c, marker=mk, lw=1.8, capsize=3, label=lab)
    axes[1].errorbar(e[:, 0], e[:, 3], e[:, 4], color=c, marker=mk, lw=1.8, capsize=3, label=lab)
    if lab != "DP-SGD-FL fixed C":
        for row in e:
            axes[0].annotate(f"z={row[5]:g}", (row[0], row[1]), textcoords="offset points",
                             xytext=(-6, 9) if lab == "FL-AUP-DP" else (6, -4), fontsize=10, color=c)
for ax, key in zip(axes, ("f1", "pr_auc")):
    ref = S["main"]["main_static"][key][0]
    ax.axhline(ref, color="#1f77b4", ls="--", lw=1.5, label="STATIC (no privacy, ε = ∞)")
    ax.set_xscale("log"); ax.set_xlabel("ε per hospital (δ = 10$^{-5}$, log scale)")
axes[0].set_ylabel("Test F1-score (mean ± SD)"); axes[1].set_ylabel("Test PR-AUC (mean ± SD)")
axes[0].legend(fontsize=10.5, loc="lower left")
save("fig7_privacy_utility")

# Fig 8: reliability diagrams
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
from sklearn.linear_model import LogisticRegression
bins = np.linspace(0, 1, 11)
for ax, n in zip(axes, ("main_static", "main_aup", "base_recdp_ac")):
    if not ex(n):
        continue
    r, p = A.load(n)
    for kind, c in (("raw", COL[n]), ("Platt", "k")):
        curves = []
        for m in range(len(r["seeds"])):
            pt = p["p_te"][m]
            if kind == "Platt":
                lg = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))
                lr = LogisticRegression(C=1e6).fit(lg(p["p_val"][m])[:, None], yv)
                pt = lr.predict_proba(lg(pt)[:, None])[:, 1]
            idx = np.clip(np.digitize(pt, bins[1:-1]), 0, 9)
            curves.append([yt[idx == b].mean() if (idx == b).any() else np.nan for b in range(10)])
        cv = np.array(curves)
        mid = (bins[:-1] + bins[1:]) / 2
        ax.errorbar(mid, np.nanmean(cv, 0), np.nanstd(cv, 0), color=c, marker="o", capsize=3,
                    label=f"{'before' if kind == 'raw' else 'after'} Platt scaling")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    s = S["calib"].get(n)
    if s:
        ax.set_title(f"{LAB[n]}\nECE {s['raw']['ece'][0]:.3f} → {s['platt']['ece'][0]:.3f}")
    ax.set_xlabel("Predicted probability"); ax.legend(loc="upper left", fontsize=10.5)
axes[0].set_ylabel("Observed diabetes frequency")
save("fig8_calibration")

# Fig 9: multi-client heterogeneity heatmap (F1)
meths = [("static", "FedAvg"), ("aup", "AUP"), ("fedprox", "FedProx"), ("scaffold", "SCAFFOLD"), ("recdp_ac", "FL-AUP-DP")]
parts = [(f"dir_K{K}_a{a}", f"K={K}, Dir α={a}") for K in (5, 10, 20) for a in (0.5, 1.0, 5.0)] + \
        [(f"feat_K{K}", f"K={K}, age shift") for K in (5, 10, 20)]
M = np.full((len(parts), len(meths)), np.nan)
for i, (pk, _) in enumerate(parts):
    for j, (mk, _) in enumerate(meths):
        v = S["mc"].get(f"mc_{pk}_{mk}")
        if v:
            M[i, j] = v["f1"][0]
fig, ax = plt.subplots(figsize=(8.5, 8.5))
im = ax.imshow(M, cmap="viridis", vmin=np.nanmin(M), vmax=np.nanmax(M), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if not np.isnan(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=11,
                    color="w" if M[i, j] < np.nanmean(M) else "k")
ax.set_xticks(range(len(meths)), [m[1] for m in meths]); ax.set_yticks(range(len(parts)), [p[1] for p in parts])
ax.grid(False); plt.colorbar(im, ax=ax, label="Test F1-score (mean of 5 seeds)")
save("fig9_multiclient")
print("figures done")
