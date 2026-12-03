"""Builds every table (CSV) and the numbers used in the manuscript (tables/summary.json)."""
import json
import os

import numpy as np
import pandas as pd

import analysis as A
import fldata

os.makedirs("tables", exist_ok=True)
S = {}
ex = lambda n: os.path.exists(f"results/{n}.json")
f4 = lambda m, s: f"{m:.4f} ± {s:.4f}"

METHODS = [
    ("main_static", "FedAvg (STATIC, no protection)"),
    ("main_fup", "FUP (heuristic, fixed C)"),
    ("main_aup", "AUP (heuristic, adaptive C)"),
    ("base_fedprox", "FedProx (μ = 0.01)"),
    ("base_scaffold", "SCAFFOLD"),
    ("base_cldp", "DP-FedAvg, client-level (S = 1.5)"),
    ("base_cldp_ac", "DP-FedAvg + adaptive clipping [53]"),
    ("base_static_cw", "FedAvg + class weights (no DP)"),
    ("base_recdp", "DP-SGD-FL, record-level (C = 1.0)"),
    ("base_recdp_ac", "FL-AUP-DP, record-level (adaptive C)"),
    ("central_smote", "Centralized (pooled data, SMOTE)"),
]


def eps_of(n):
    r = json.load(open(f"results/{n}.json"))
    if "epsilon_per_client" in r:
        return max(r["epsilon_per_client"]), "record"
    if "epsilon_client_level" in r:
        return r["epsilon_client_level"], "client"
    return None, None


# ------------------------------------------------------------ 1. main comparison
rows = []
S["main"] = {}
for n, lab in METHODS:
    if not ex(n):
        continue
    ps = A.per_seed(n)
    s = A.summary(ps)
    ci = A.bootstrap_ci_fast(n, B=500)
    e, lvl = eps_of(n)
    etxt = "—" if n.startswith(("main_static", "base_fedprox", "base_scaffold", "base_static_cw", "central")) else \
        ("> 10^{10}" if n in ("main_fup", "main_aup") else f"{e:.2f} ({lvl})")
    S["main"][n] = {k: s[k] for k in s} | {"ci": ci, "eps": e, "eps_level": lvl, "n_seeds": len(ps)}
    rows.append({"Method": lab, "Seeds": len(ps), "F1": f4(*s["f1"]), "F1 95% CI": f"{ci['f1'][0]:.4f}–{ci['f1'][1]:.4f}",
                 "Recall": f4(*s["recall"]), "Specificity": f4(*s["specificity"]), "Precision": f4(*s["precision"]),
                 "MCC": f4(*s["mcc"]), "ROC-AUC": f4(*s["roc_auc"]), "PR-AUC": f4(*s["pr_auc"]),
                 "Brier": f4(*s["brier"]), "ECE": f4(*s["ece"]), "Threshold": f"{s['threshold'][0]:.3f}",
                 "FN": f"{s['fn'][0]:.1f}", "FP": f"{s['fp'][0]:.1f}", "epsilon (δ=1e-5)": etxt})
pd.DataFrame(rows).to_csv("tables/T_main.csv", index=False)

# ------------------------------------------------------------ 2. paired statistics
PAIRS = [("main_static", "main_fup"), ("main_static", "main_aup"), ("main_fup", "main_aup"),
         ("main_static", "base_fedprox"), ("main_static", "base_scaffold"),
         ("base_static_cw", "base_recdp_ac"), ("base_recdp", "base_recdp_ac"), ("main_aup", "base_recdp_ac")]
rows = []
S["paired"] = {}
for a, b in PAIRS:
    if not (ex(a) and ex(b)):
        continue
    for key in ("f1", "pr_auc"):
        r = A.paired(A.per_seed(a), A.per_seed(b), key, margin=0.01)
        S["paired"][f"{b}-{a}-{key}"] = r
        rows.append({"Comparison": f"{b} − {a}", "Metric": key, "Mean diff": f"{r['mean_diff']:+.4f}",
                     "95% CI": f"{r['ci95'][0]:+.4f} to {r['ci95'][1]:+.4f}", "t-test p": f"{r['t_p']:.3f}",
                     "Wilcoxon p": f"{r['wilcoxon_p']:.3f}", "Cohen dz": f"{r['cohen_dz']:+.2f}",
                     "TOST p (±0.01)": "< 0.001" if r['tost_p'] < 0.001 else f"{r['tost_p']:.3f}", "Equivalent": "yes" if r["equivalent"] else "no"})
pd.DataFrame(rows).to_csv("tables/T_paired.csv", index=False)

# ------------------------------------------------------------ 3. operating points
rows = []
S["oper"] = {}
for n in ("main_static", "main_aup", "base_recdp_ac"):
    if not ex(n):
        continue
    for pol, lab in (("0.5", "τ = 0.50"), ("f1", "Max F1 (original)"), ("youden", "Youden J"),
                     ("recall85", "Recall ≥ 0.85"), ("recall90", "Recall ≥ 0.90")):
        s = A.summary(A.per_seed(n, pol))
        S["oper"][f"{n}|{pol}"] = s
        rows.append({"Model": n, "Operating point": lab, "τ": f"{s['threshold'][0]:.3f}",
                     "Sensitivity": f"{s['recall'][0]:.4f}", "Specificity": f"{s['specificity'][0]:.4f}",
                     "PPV": f"{s['precision'][0]:.4f}", "NPV": f"{s['npv'][0]:.4f}", "F1": f"{s['f1'][0]:.4f}",
                     "Balanced acc.": f"{s['balanced_accuracy'][0]:.4f}", "MCC": f"{s['mcc'][0]:.4f}",
                     "FN": f"{s['fn'][0]:.0f}", "FP": f"{s['fp'][0]:.0f}"})
pd.DataFrame(rows).to_csv("tables/T_operating.csv", index=False)

# ------------------------------------------------------------ 4. per-client test performance
d = A.data()
rows = []
S["client"] = {}
for n in ("main_static", "main_aup", "base_recdp_ac"):
    if not ex(n):
        continue
    for k, tp in enumerate(d["tparts"]):
        for pol in ("f1", "recall85"):
            s = A.summary(A.per_seed(n, pol, subset=tp))
            S["client"][f"{n}|RS_0{k + 1}|{pol}"] = s
            rows.append({"Model": n, "Client test set": f"RS_0{k + 1} (n={len(tp)}, prev={d['yte'][tp].mean():.3f})",
                         "Operating point": pol, "Sensitivity": f"{s['recall'][0]:.4f}",
                         "Specificity": f"{s['specificity'][0]:.4f}", "PPV": f"{s['precision'][0]:.4f}",
                         "NPV": f"{s['npv'][0]:.4f}", "F1": f"{s['f1'][0]:.4f}", "PR-AUC": f"{s['pr_auc'][0]:.4f}",
                         "Brier": f"{s['brier'][0]:.4f}"})
pd.DataFrame(rows).to_csv("tables/T_client.csv", index=False)

# ------------------------------------------------------------ 5. calibration
rows = []
S["calib"] = {}
for n in ("main_static", "main_aup", "base_static_cw", "base_recdp_ac"):
    if not ex(n):
        continue
    raw = A.summary(A.per_seed(n))
    pl = A.summary(A.calibrate(n, "platt")); iso = A.summary(A.calibrate(n, "isotonic"))
    S["calib"][n] = {"raw": raw, "platt": pl, "iso": iso}
    rows.append({"Model": n, "Brier raw": f4(*raw["brier"]), "ECE raw": f4(*raw["ece"]),
                 "Brier Platt": f4(*pl["brier"]), "ECE Platt": f4(*pl["ece"]),
                 "Brier isotonic": f4(*iso["brier"]), "ECE isotonic": f4(*iso["ece"]),
                 "F1 after Platt": f4(*pl["f1"]), "τ(recall≥0.85) after Platt": f"{pl['t_recall85'][0]:.2f}"})
pd.DataFrame(rows).to_csv("tables/T_calibration.csv", index=False)

# ------------------------------------------------------------ 6. privacy-utility
rows = []
S["pu"] = {}
pu = [("base_recdp_ac", "FL-AUP-DP", 1.0, 1.0)] + [(f"pu_recdp_ac_z{z}", "FL-AUP-DP", z, 1.0) for z in (0.5, 0.7, 1.5, 2.0, 3.0)] + \
     [("base_recdp", "DP-SGD-FL fixed C", 1.0, 1.0)] + [(f"pu_recdp_z{z}", "DP-SGD-FL fixed C", z, 1.0) for z in (0.5, 2.0)] + \
     [(f"pu_recdp_C{c}", "DP-SGD-FL fixed C", 1.0, c) for c in (0.1, 0.3, 3.0)] + \
     [("main_fup", "FUP heuristic", 1.0, 1.5)] + [(f"pu_fup_z{z}", "FUP heuristic", float(z), 1.5) for z in (10, 100, 1000, 10000)] + \
     [("base_cldp", "DP-FedAvg client-level", 1.0, 1.5)] + [(f"pu_cldp_z{z}", "DP-FedAvg client-level", z, 1.5) for z in (0.1, 0.3)]
for n, lab, z, c in pu:
    if not ex(n):
        continue
    s = A.summary(A.per_seed(n))
    e, lvl = eps_of(n)
    S["pu"][n] = {"label": lab, "z": z, "C": c, "eps": e, "level": lvl, "f1": s["f1"], "pr_auc": s["pr_auc"],
                  "recall": s["recall"], "roc_auc": s["roc_auc"]}
    rows.append({"Mechanism": lab, "z": z, "C/S": c, "ε (δ=1e-5)": "> 10^10 (heuristic)" if e is None else f"{e:.2f}",
                 "F1": f4(*s["f1"]), "PR-AUC": f4(*s["pr_auc"]), "ROC-AUC": f4(*s["roc_auc"])})
pd.DataFrame(rows).to_csv("tables/T_privacy_utility.csv", index=False)

# ------------------------------------------------------------ 7. membership inference
rows = []
S["mia"] = {}
for n, lab in METHODS:
    if not ex(n) or n.startswith("central"):
        continue
    m = A.mia(n)
    s = {k: (float(np.mean([x[k] for x in m])), float(np.std([x[k] for x in m], ddof=1))) for k in m[0]}
    S["mia"][n] = s
    rows.append({"Method": lab, "MIA AUC": f4(*s["auc"]), "Advantage": f4(*s["advantage"]),
                 "TPR @ 1% FPR": f4(*s["tpr_at_1fpr"])})
pd.DataFrame(rows).to_csv("tables/T_mia.csv", index=False)
if os.path.exists("tables/reconstruction.json"):
    S["recon"] = json.load(open("tables/reconstruction.json"))

# ------------------------------------------------------------ 8. multi-client
rows = []
S["mc"] = {}
meths = ["static", "aup", "fedprox", "scaffold", "recdp_ac"]
for K in (5, 10, 20):
    for part in [f"dir_K{K}_a{a}" for a in (0.5, 1.0, 5.0)] + [f"feat_K{K}"]:
        row = {"Partition": part}
        for m in meths:
            n = f"mc_{part}_{m}"
            if not ex(n):
                continue
            s = A.summary(A.per_seed(n))
            S["mc"][n] = {"f1": s["f1"], "pr_auc": s["pr_auc"], "recall": s["recall"], "eps": eps_of(n)[0]}
            row[m] = f4(*s["f1"])
            if m == "recdp_ac":
                row["ε max (FL-AUP-DP)"] = f"{eps_of(n)[0]:.2f}"
        r0 = json.load(open(f"results/mc_{part}_static.json")) if ex(f"mc_{part}_static") else None
        if r0:
            nn = np.array(r0["client_n"]); pp = np.array(r0["client_npos"]) / nn
            row["client size min–max"] = f"{nn.min():.0f}–{nn.max():.0f}"
            row["prevalence min–max"] = f"{pp.min():.3f}–{pp.max():.3f}"
            S["mc"][f"{part}|sizes"] = [nn.min(), nn.max(), pp.min(), pp.max()]
        rows.append(row)
pd.DataFrame(rows).to_csv("tables/T_multiclient.csv", index=False)

# ------------------------------------------------------------ 9. sensitivity
rows = []
S["sens"] = {}
sens = [("main_aup", "AUP default (q=0.8, η=0.05, C0=1, [0.1,10])")] + \
       [(f"sens_aup_q{q}", f"AUP quantile {q}") for q in (0.5, 0.7, 0.9)] + \
       [(f"sens_aup_eta{e}", f"AUP η_C = {e}") for e in (0.01, 0.1, 0.2)] + \
       [(f"sens_aup_C0{c}", f"AUP C0 = {c}") for c in (0.5, 2.0, 5.0)] + \
       [("sens_aup_b0.01_100.0", "AUP bounds [0.01, 100]"), ("sens_aup_b0.5_5.0", "AUP bounds [0.5, 5]")] + \
       [("mc_dir_K10_a1.0_aup", "AUP K=10, α=1 default")] + \
       [(f"sens_aupK10_q{q}", f"AUP K=10, α=1, quantile {q}") for q in (0.5, 0.9)] + \
       [(f"sens_aupK10_eta{e}", f"AUP K=10, α=1, η_C = {e}") for e in (0.01, 0.2)] + \
       [("base_recdp_ac", "FL-AUP-DP default (γ=0.8, η_r=0.2, C0=1)")] + \
       [(f"sens_rec_g{g}", f"FL-AUP-DP γ = {g}") for g in (0.5, 0.9)] + \
       [(f"sens_rec_eta{e}", f"FL-AUP-DP η_r = {e}") for e in (0.05, 0.5)] + \
       [(f"sens_rec_C0{c}", f"FL-AUP-DP C0 = {c}") for c in (0.1, 5.0)]
for n, lab in sens:
    if not ex(n):
        continue
    r = json.load(open(f"results/{n}.json"))
    s = A.summary(A.per_seed(n))
    clip = np.array(r["hist"]["clip"])  # [R,M]
    clipped = np.array(r["hist"]["clipped"]) if r["hist"]["clipped"] else None
    frac = float(clipped[14:].mean()) if clipped is not None and clipped.size else float("nan")
    S["sens"][n] = {"f1": s["f1"], "pr_auc": s["pr_auc"], "final_C": float(clip[-1].mean()), "clipped_after15": frac}
    rows.append({"Setting": lab, "Seeds": len(r["seeds"]), "F1": f4(*s["f1"]), "PR-AUC": f4(*s["pr_auc"]),
                 "Final C": f"{clip[-1].mean():.3f}",
                 "Clipped updates (rounds 15–50)": "—" if n.startswith(("sens_rec", "base_rec")) else f"{100 * frac:.1f}%"})
pd.DataFrame(rows).to_csv("tables/T_sensitivity.csv", index=False)

# ------------------------------------------------------------ 10. preprocessing / imbalance / ablation
rows = []
S["design"] = {}
design = [("main_static", "Pooled = federated scaler, SMOTE", "STATIC"), ("main_aup", "Pooled = federated scaler, SMOTE", "AUP"),
          ("pre_local_static", "Local (per-hospital) scaler", "STATIC"), ("pre_local_aup", "Local (per-hospital) scaler", "AUP"),
          ("imb_static_smotenc", "SMOTENC", "STATIC"), ("imb_aup_smotenc", "SMOTENC", "AUP"),
          ("base_static_cw", "Class-weighted BCE", "STATIC"), ("imb_aup_cw", "Class-weighted BCE", "AUP"),
          ("imb_static_focal", "Focal loss (γ=2, α=0.75)", "STATIC"), ("imb_aup_focal", "Focal loss (γ=2, α=0.75)", "AUP"),
          ("imb_static_none", "No imbalance handling", "STATIC"), ("imb_aup_none", "No imbalance handling", "AUP"),
          ("abl_static_nohba1c", "Without HbA1c", "STATIC"), ("abl_aup_nohba1c", "Without HbA1c", "AUP"),
          ("abl_static_noglu", "Without blood glucose", "STATIC"), ("abl_aup_noglu", "Without blood glucose", "AUP"),
          ("abl_static_noboth", "Without HbA1c and glucose", "STATIC"), ("abl_aup_noboth", "Without HbA1c and glucose", "AUP"),
          ("central_smote", "Centralized, all features", "—"), ("central_smote_noboth", "Centralized, without HbA1c and glucose", "—")]
for n, lab, sc in design:
    if not ex(n):
        continue
    s = A.summary(A.per_seed(n))
    r = json.load(open(f"results/{n}.json"))
    conv = [h for h in r["best_round"]]
    S["design"][n] = {k: s[k] for k in ("f1", "recall", "specificity", "pr_auc", "roc_auc", "brier", "ece")} | {"best_round": conv}
    rows.append({"Setting": lab, "Scenario": sc, "F1": f4(*s["f1"]), "Recall": f4(*s["recall"]),
                 "Specificity": f4(*s["specificity"]), "ROC-AUC": f4(*s["roc_auc"]), "PR-AUC": f4(*s["pr_auc"]),
                 "Brier": f4(*s["brier"]), "Best round": f"{np.mean(conv):.1f} ± {np.std(conv, ddof=1):.1f}"})
pd.DataFrame(rows).to_csv("tables/T_design.csv", index=False)

# clinically invalid synthetic records produced by SMOTE vs SMOTENC (one seed, both clients)
from imblearn.over_sampling import SMOTE, SMOTENC
inv = {}
for k, c in enumerate(d["clients"]):
    X, y = c["X"], c["y"]
    xs, ys = SMOTE(random_state=101 + k).fit_resample(X, y)
    syn = xs[len(X):]
    bad_cat = ~(np.isclose(syn[:, 4:7].max(1), 1) & np.isclose(syn[:, 4:7].sum(1), 1) &
                np.isclose(syn[:, 7:13].max(1), 1) & np.isclose(syn[:, 7:13].sum(1), 1))
    bad_bin = ~np.all(np.isclose(syn[:, 13:15], 0) | np.isclose(syn[:, 13:15], 1), axis=1)
    inv[f"RS_0{k + 1}"] = {"n_synthetic": int(len(syn)), "invalid_onehot": float(bad_cat.mean()),
                           "invalid_binary": float(bad_bin.mean()), "any_invalid": float((bad_cat | bad_bin).mean())}
S["smote_invalid"] = inv

# ------------------------------------------------------------ 11. external validation (NHANES 2017-2018)
nh = pd.read_csv("nhanes1718.csv")
red = [f for f in fldata.FEATURES if not f.startswith("smoking") and f not in ("hypertension", "heart_disease")]
mu, sd = d["mu"], d["sd"]
Xn = np.column_stack([(nh[["RIDAGEYR", "BMXBMI", "LBXGH", "LBXGLU"]].values - mu) / sd,
                      (nh.RIAGENDR == 2).astype(float), (nh.RIAGENDR == 1).astype(float), np.zeros(len(nh))]).astype(np.float32)
import flsim
rows = []
S["ext"] = {"n": int(len(nh)), "prev": float(nh.dm.mean()), "prev_dx": float(nh.dm_dx.mean())}
for n, lab in (("ext_static", "FedAvg (STATIC)"), ("ext_aup", "AUP"), ("ext_recdp_ac", "FL-AUP-DP"), ("ext_central", "Centralized")):
    if not ex(n):
        continue
    r, p = A.load(n)
    P = [p[f"W{i}"] for i in range(6)]
    pn = flsim.predict(P, Xn)
    yv = A.data()["yva"]
    for lname, yl in (("ADA definition", nh.dm.values), ("Diagnosed only", nh.dm_dx.values)):
        res = []
        for m in range(len(r["seeds"])):
            t = r["threshold"][m]
            t85 = A.thr_for_recall(yv, p["p_val"][m], 0.85)
            a = A.metrics(yl, pn[m], t); b = A.metrics(yl, pn[m], t85)
            res.append({"roc_auc": a["roc_auc"], "pr_auc": a["pr_auc"], "brier": a["brier"], "ece": a["ece"],
                        "sens_f1": a["recall"], "spec_f1": a["specificity"], "sens_85": b["recall"], "spec_85": b["specificity"],
                        "ppv_85": b["precision"]})
        s = A.summary(res)
        # internal test with the same reduced feature set
        si = A.summary(A.per_seed(n))
        S["ext"][f"{n}|{lname}"] = s | {"internal_roc_auc": si["roc_auc"], "internal_pr_auc": si["pr_auc"]}
        rows.append({"Model": lab, "Outcome definition": lname, "Internal ROC-AUC": f"{si['roc_auc'][0]:.4f}",
                     "External ROC-AUC": f4(*s["roc_auc"]), "External PR-AUC": f4(*s["pr_auc"]),
                     "Brier": f4(*s["brier"]), "ECE": f4(*s["ece"]),
                     "Sens/Spec at τ_F1": f"{s['sens_f1'][0]:.3f} / {s['spec_f1'][0]:.3f}",
                     "Sens/Spec at τ_R85": f"{s['sens_85'][0]:.3f} / {s['spec_85'][0]:.3f}"})
pd.DataFrame(rows).to_csv("tables/T_external.csv", index=False)

# ------------------------------------------------------------ 12. computational cost
rows = []
S["cost"] = {"message": json.load(open("tables/message_size.json"))}
proto = pd.read_csv("tables/prototype_timing.csv", header=[0, 1], index_col=0)
S["cost"]["prototype"] = {sc: {c: float(proto.loc[sc, (c, "mean")]) for c in ("total_s", "round_s", "rs01_s", "rs02_s", "agg_s")}
                          for sc in proto.index}
for m in ("static", "fup", "aup", "fedprox", "scaffold", "recdp_ac"):
    n = f"time_{m}"
    if not ex(n):
        continue
    r = json.load(open(f"results/{n}.json"))
    tl = np.array(r["hist"]["t_local"])  # [R,K]
    ta = np.array(r["hist"]["t_agg"])
    S["cost"][n] = {"local_rs01": float(tl[:, 0].mean()), "local_rs02": float(tl[:, 1].mean()), "agg": float(ta.mean()),
                    "total": r["time_total"], "rows": r["client_train_rows"]}
    msg = S["cost"]["message"]["json_bytes"] + (16 if m == "recdp_ac" else 0)
    rows.append({"Method": m, "Local time RS_01 (s/round)": f"{tl[:, 0].mean():.2f}", "Local time RS_02 (s/round)": f"{tl[:, 1].mean():.2f}",
                 "Aggregation (ms/round)": f"{1000 * ta.mean():.1f}", "Total 50 rounds (s)": f"{r['time_total']:.0f}",
                 "Upload per client per round (KB)": f"{msg / 1024:.1f}",
                 "Total traffic 50 rounds, 2 clients (MB)": f"{(msg * 2 * 2 * 50) / 1024 / 1024:.2f}"})
pd.DataFrame(rows).to_csv("tables/T_cost.csv", index=False)

json.dump(S, open("tables/summary.json", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
print("done")

# ------------------------------------------------------------ per-seed metrics of every configuration
import glob
rows = []
for fjs in sorted(glob.glob("results/*.json")):
    n = os.path.basename(fjs)[:-5]
    if not os.path.exists(f"results/{n}.npz"):
        continue
    r = json.load(open(fjs))
    for pol in ("f1", "recall85"):
        for seed, mt in zip(r["seeds"], A.per_seed(n, pol)):
            rows.append({"config": n, "seed": seed, "policy": pol, **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in mt.items()}})
pd.DataFrame(rows).to_csv("tables/per_seed_metrics.csv", index=False)
print("per-seed rows", len(rows))
