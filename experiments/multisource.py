"""Multi-source federated experiments with secondary data (reviewer A3, supervisor's suggestion).

Hospitals are formed from three independent sources instead of one simulated dataset:
  Kaggle Diabetes Prediction Dataset (deduplicated, original 70/10/20 split),
  NHANES 2017-2018 and NHANES 2021-2023 (adults, fasting subsample; outcome by ADA criteria).
Shared variables: age, gender, BMI, HbA1c, glucose (7 model inputs). Every source keeps its own validation and
test partition; the federation validates on the union, and test metrics are reported per source.
Settings: K = 3 (one client per source) and K = 5/10/20 (Kaggle split by Dirichlet alpha = 1 into K-2/K*0.6 clients,
each NHANES cycle split IID). Leave-one-source-out (LOSO) trains on two sources and tests on the third.
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import analysis as A
import fldata
import flsim

OUT = "results_ms"
SEEDS = [1, 2, 3, 4, 5]


def codes_kaggle(X):
    g = X["gender"].map({v: i for i, v in enumerate(fldata.GENDER)}).values
    return np.column_stack([X[fldata.NUM].values.astype(float), g])


def codes_nhanes(df):
    g = np.where(df.RIAGENDR == 2, 0, 1)  # Female = 0, Male = 1
    return np.column_stack([df[["RIDAGEYR", "BMXBMI", "LBXGH", "LBXGLU"]].values.astype(float), g])


def enc(C, mu, sd):
    g = np.zeros((len(C), 3)); g[np.arange(len(C)), C[:, 4].astype(int)] = 1
    return np.column_stack([(C[:, :4] - mu) / sd, g]).astype(np.float32)


def sources():
    df, _ = fldata.load_raw()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = fldata.split(df)
    S = {"Kaggle": {"tr": (codes_kaggle(Xtr), ytr), "va": (codes_kaggle(Xva), yva), "te": (codes_kaggle(Xte), yte)}}
    for name, f in (("NHANES 2017-18", "nhanes1718.csv"), ("NHANES 2021-23", "nhanes2123.csv")):
        d = pd.read_csv(f)
        C, y = codes_nhanes(d), d.dm.values.astype(int)
        Ctv, Cte, ytv, yte_ = train_test_split(C, y, test_size=0.2, random_state=42, stratify=y)
        Ctr, Cva, ytr_, yva_ = train_test_split(Ctv, ytv, test_size=0.125, random_state=42, stratify=ytv)
        S[name] = {"tr": (Ctr, ytr_), "va": (Cva, yva_), "te": (Cte, yte_)}
    return S


def split_iid(n, parts, seed):
    idx = np.random.default_rng(seed).permutation(n)
    return np.array_split(idx, parts)


def build(K, use=("Kaggle", "NHANES 2017-18", "NHANES 2021-23")):
    S = sources()
    plan = {3: (1, 1), 5: (3, 1), 10: (6, 2), 20: (12, 4)}
    if len(use) < 3:  # LOSO: one client per training source
        plan = {K: (1, 1)}
    kk, kn = plan[K]
    parts = []  # (source, codes, y)
    for name in use:
        C, y = S[name]["tr"]
        if name == "Kaggle" and kk > 1:
            idx = fldata.partition_dirichlet(y, kk, 1.0, seed=42, min_size=50)
        else:
            idx = split_iid(len(y), kk if name == "Kaggle" else kn, 7)
        for p in idx:
            parts.append((name, C[p], y[p]))
    # federated normalization from client sufficient statistics
    mu, sd = fldata.stats_to_scaler([fldata.scaler_stats(c) for _, c, _ in parts])
    clients = [{"C": c, "X": enc(c, mu, sd), "y": y, "mu": mu, "sd": sd, "source": s} for s, c, y in parts]
    va = [(n, *S[n]["va"]) for n in use]
    allsrc = list(S)
    te = [(n, *S[n]["te"]) for n in allsrc]
    data = {"clients": clients,
            "Xva": np.concatenate([enc(c, mu, sd) for _, c, _ in va]), "yva": np.concatenate([y for _, _, y in va]),
            "va_src": np.concatenate([[n] * len(y) for n, _, y in va]),
            "Xte": np.concatenate([enc(c, mu, sd) for _, c, _ in te]), "yte": np.concatenate([y for _, _, y in te]),
            "te_src": np.concatenate([[n] * len(y) for n, _, y in te])}
    return data


METH = {"static": {}, "aup": dict(priv="aup", z=1.0, C0=1.0), "fedprox": dict(alg="fedprox"), "scaffold": dict(alg="scaffold"),
        "recdp_ac": dict(priv="recdp_ac", z=1.0, rec_C0=1.0, imbalance="cw")}


def configs():
    C = []
    for K in (3, 5, 10, 20):
        for m, kw in METH.items():
            C.append(dict(name=f"ms_K{K}_{m}", K=K, use=["Kaggle", "NHANES 2017-18", "NHANES 2021-23"], **kw))
    C.append(dict(name="ms_central", K=1, use=["Kaggle", "NHANES 2017-18", "NHANES 2021-23"], central=True))
    for src in ("Kaggle", "NHANES 2017-18", "NHANES 2021-23"):  # local-only training (no federation)
        C.append(dict(name=f"ms_local_{src.replace(' ', '_')}", K=1, use=[src], local=True))
    for held in ("Kaggle", "NHANES 2017-18", "NHANES 2021-23"):
        use = [s for s in ("Kaggle", "NHANES 2017-18", "NHANES 2021-23") if s != held]
        for m in ("static", "aup", "recdp_ac"):
            C.append(dict(name=f"ms_loso_{held.replace(' ', '_')}_{m}", K=2, use=use, held=held, **METH[m]))
    return C


def run_one(c):
    fn = f"{OUT}/{c['name']}.json"
    if os.path.exists(fn):
        return
    cfg = {k: v for k, v in c.items() if k not in ("K", "use", "central", "local", "held")}
    cfg["seeds"] = SEEDS
    if c.get("central") or c.get("local"):
        d = build(3, tuple(c["use"])) if not c.get("local") else build(1, tuple(c["use"]))
        cl = d["clients"]
        merged = {"C": np.concatenate([x["C"] for x in cl]), "X": np.concatenate([x["X"] for x in cl]),
                  "y": np.concatenate([x["y"] for x in cl]), "mu": cl[0]["mu"], "sd": cl[0]["sd"]}
        d["clients"] = [merged]
    else:
        d = build(c["K"], tuple(c["use"]))
    res, pr = flsim.run(cfg, data=d, verbose=False)
    yv, yt, src = d["yva"], d["yte"], d["te_src"]
    out = {"name": c["name"], "K": len(d["clients"]), "client_n": res["client_n"], "client_npos": res["client_npos"],
           "client_src": [x.get("source", "merged") for x in d["clients"]], "eps": res.get("epsilon_per_client"),
           "per_source": {}}
    for s in np.unique(src):
        m_ = src == s
        rows = {"f1": [], "auc": [], "pr": [], "s85": [], "sp85": [], "sens": [], "spec": [], "brier": []}
        for i in range(len(SEEDS)):
            a = A.metrics(yt[m_], pr["p_te"][i][m_], res["threshold"][i])
            t85 = A.thr_for_recall(yv, pr["p_val"][i], 0.85)
            b = A.metrics(yt[m_], pr["p_te"][i][m_], t85)
            for k, v in (("f1", a["f1"]), ("auc", a["roc_auc"]), ("pr", a["pr_auc"]), ("sens", a["recall"]),
                         ("spec", a["specificity"]), ("brier", a["brier"]), ("s85", b["recall"]), ("sp85", b["specificity"])):
                rows[k].append(v)
        if s in set(d.get("va_src", [])):  # site-specific threshold chosen on the hospital's own validation data
            mv = d["va_src"] == s
            for i in range(len(SEEDS)):
                ts_ = A.select_threshold(yv[mv], pr["p_val"][i][mv][None])[0] if hasattr(A, "select_threshold") else None
                t_site = flsim.select_threshold(yv[mv], pr["p_val"][i][mv][None])[0]
                a2 = A.metrics(yt[m_], pr["p_te"][i][m_], t_site)
                rows.setdefault("f1_site", []).append(a2["f1"]); rows.setdefault("sens_site", []).append(a2["recall"])
                rows.setdefault("spec_site", []).append(a2["specificity"])
        out["per_source"][s] = {k: [float(np.mean(v)), float(np.std(v, ddof=1))] for k, v in rows.items()}
    allm = [A.metrics(yt, pr["p_te"][i], res["threshold"][i]) for i in range(len(SEEDS))]
    out["pooled"] = {k: [float(np.mean([x[k] for x in allm])), float(np.std([x[k] for x in allm], ddof=1))]
                     for k in ("f1", "roc_auc", "pr_auc", "recall", "specificity")}
    json.dump(out, open(fn, "w"), indent=1)
    print("done", c["name"], round(out["pooled"]["f1"][0], 4), flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    cf = configs()
    if len(sys.argv) > 1 and sys.argv[1] == "list":
        print(len(cf)); sys.exit()
    with Pool(2) as p:
        p.map(run_one, cf, chunksize=1)
