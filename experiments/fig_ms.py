"""Fig. 7 (revised): multi-hospital heatmap incl. multi-source secondary-data federations."""
import json, os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
plt.rcParams.update({"font.size": 13, "font.family": "DejaVu Sans"})
S = json.load(open("tables/summary.json"))
meths = [("static", "FedAvg"), ("aup", "AUP"), ("fedprox", "FedProx"), ("scaffold", "SCAFFOLD"), ("recdp_ac", "FL-AUP-DP")]
rows = [(f"mc_dir_K{K}_a{a}_", f"Kaggle K={K}, Dir α={a}") for K in (5, 10, 20) for a in (0.5, 1.0, 5.0)] + \
       [(f"mc_feat_K{K}_", f"Kaggle K={K}, age shift") for K in (5, 10, 20)] + \
       [(f"ms_K{K}_", f"Multi-source K={K}") for K in (3, 5, 10, 20)]
M = np.full((len(rows), len(meths)), np.nan)
for i, (p, _) in enumerate(rows):
    for j, (m, _) in enumerate(meths):
        if p.startswith("ms_"):
            f = f"results_ms/{p}{m}.json"
            if os.path.exists(f):
                M[i, j] = json.load(open(f))["pooled"]["f1"][0]
        else:
            v = S["mc"].get(p + m)
            if v: M[i, j] = v["f1"][0]
fig, ax = plt.subplots(figsize=(8.8, 10))
im = ax.imshow(M, cmap="viridis", vmin=np.nanmin(M), vmax=np.nanmax(M), aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]):
        if not np.isnan(M[i, j]):
            ax.text(j, i, f"{M[i, j]:.3f}", ha="center", va="center", fontsize=11, color="w" if M[i, j] < np.nanmean(M) else "k")
ax.axhline(11.5, color="white", lw=3)
ax.set_xticks(range(len(meths)), [m[1] for m in meths]); ax.set_yticks(range(len(rows)), [r[1] for r in rows])
plt.colorbar(im, ax=ax, label="Test F1-score (mean of 5 seeds)")
plt.savefig("figs/fig9_multiclient.png", dpi=600, bbox_inches="tight"); print("ok")
