"""Data loading, splitting, preprocessing and client partitioning for the FL-AUP revision experiments.

The split reproduces Data_Preparation_Revised.ipynb exactly (seed 42, 70:10:20, stratified).
"""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "diabetes_prediction_dataset.csv")
SPLIT_SEED = 42
NUM = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
GENDER = ["Female", "Male", "Other"]
SMOKING = ["Unknown", "current", "ever", "former", "never", "not current"]
BIN = ["hypertension", "heart_disease"]
FEATURES = NUM + [f"gender_{g}" for g in GENDER] + [f"smoking_history_{s}" for s in SMOKING] + BIN


def load_raw():
    with open(DATA_PATH, "r", encoding="utf-8-sig") as f:
        head = f.readline()
    sep = ";" if head.count(";") > head.count(",") else ","
    df = pd.read_csv(DATA_PATH, sep=sep, encoding="utf-8-sig")
    n_raw = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    df["smoking_history"] = df["smoking_history"].replace("No Info", "Unknown")
    return df, n_raw


def split(df):
    X = df.drop("diabetes", axis=1)
    y = df["diabetes"].astype(int).values
    Xtv, Xte, ytv, yte = train_test_split(X, y, test_size=0.20, random_state=SPLIT_SEED, stratify=y)
    Xtr, Xva, ytr, yva = train_test_split(Xtv, ytv, test_size=0.10 / 0.80, random_state=SPLIT_SEED, stratify=ytv)
    return (Xtr.reset_index(drop=True), ytr), (Xva.reset_index(drop=True), yva), (Xte.reset_index(drop=True), yte)


# ---------------------------------------------------------------- encoding
def codes(Xraw):
    """Integer-coded (pre one-hot) representation: 4 numeric, gender code, smoking code, 2 binary."""
    g = Xraw["gender"].map({v: i for i, v in enumerate(GENDER)}).values
    s = Xraw["smoking_history"].map({v: i for i, v in enumerate(SMOKING)}).values
    return np.column_stack([Xraw[NUM].values.astype(np.float64), g, s, Xraw[BIN].values]).astype(np.float64)


def scaler_stats(C):
    """Sufficient statistics a client would share for federated normalization: n, sum, sum of squares."""
    num = C[:, :4]
    return len(num), num.sum(0), (num ** 2).sum(0)


def stats_to_scaler(stats_list):
    n = sum(s[0] for s in stats_list)
    s1 = sum(s[1] for s in stats_list)
    s2 = sum(s[2] for s in stats_list)
    mu = s1 / n
    sd = np.sqrt(np.maximum(s2 / n - mu ** 2, 1e-12))
    return mu, sd


def encode(C, mu, sd, drop=()):
    """codes -> 15-dim model input (same column order as the original ColumnTransformer)."""
    num = (C[:, :4] - mu) / sd
    g = np.zeros((len(C), 3)); g[np.arange(len(C)), C[:, 4].astype(int)] = 1
    s = np.zeros((len(C), 6)); s[np.arange(len(C)), C[:, 5].astype(int)] = 1
    X = np.column_stack([num, g, s, C[:, 6:8]]).astype(np.float32)
    if drop:
        keep = [i for i, f in enumerate(FEATURES) if f not in drop]
        X = X[:, keep]
    return X


# ---------------------------------------------------------------- partitions
def partition_label2(y, rng_seed=SPLIT_SEED, pos_share=0.70, neg_share=0.45):
    """Original label-skewed split (RS_01 gets 70% of positives and 45% of negatives)."""
    rng = np.random.default_rng(rng_seed)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    rng.shuffle(pos); rng.shuffle(neg)
    a = np.concatenate([pos[:int(round(len(pos) * pos_share))], neg[:int(round(len(neg) * neg_share))]])
    b = np.concatenate([pos[int(round(len(pos) * pos_share)):], neg[int(round(len(neg) * neg_share)):]])
    rng.shuffle(a); rng.shuffle(b)
    return [a, b]


def partition_dirichlet(y, K, alpha, seed=SPLIT_SEED, min_size=50):
    """Label-distribution skew with Dirichlet(alpha) class proportions per client (Hsu et al.).
    Produces unequal client sizes and different prevalences."""
    rng = np.random.default_rng(seed)
    for _ in range(1000):
        parts = [[] for _ in range(K)]
        for c in (0, 1):
            idx = np.where(y == c)[0]
            rng.shuffle(idx)
            p = rng.dirichlet(alpha * np.ones(K))
            cuts = (np.cumsum(p) * len(idx)).astype(int)[:-1]
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        if min(len(p_) for p_ in parts) >= min_size:
            return [rng.permutation(np.array(p_)) for p_ in parts]
    raise RuntimeError("could not satisfy min_size")


def partition_quantity(y, K, alpha, seed=SPLIT_SEED, min_size=200):
    """IID labels but Dirichlet(alpha) client sizes (quantity skew)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    for _ in range(1000):
        p = rng.dirichlet(alpha * np.ones(K))
        if (p * len(y)).min() >= min_size:
            cuts = (np.cumsum(p) * len(y)).astype(int)[:-1]
            return [np.array(c) for c in np.split(idx, cuts)]
    raise RuntimeError


def partition_feature(Xraw, K, seed=SPLIT_SEED, noise_sd=5.0):
    """Covariate (feature-distribution) shift: clients are formed from noisy age strata, which also
    induces different prevalence because diabetes risk rises with age."""
    rng = np.random.default_rng(seed)
    a = Xraw["age"].values + rng.normal(0, noise_sd, len(Xraw))
    q = np.quantile(a, np.linspace(0, 1, K + 1))
    lab = np.clip(np.searchsorted(q, a, side="right") - 1, 0, K - 1)
    return [rng.permutation(np.where(lab == k)[0]) for k in range(K)]


def build(partition="label2", K=2, alpha=0.5, preproc="pooled", drop=(), seed=SPLIT_SEED):
    """Returns dict with client train codes/arrays, global val/test, and (for label2) per-client val/test idx."""
    df, n_raw = load_raw()
    (Xtr, ytr), (Xva, yva), (Xte, yte) = split(df)
    Ctr, Cva, Cte = codes(Xtr), codes(Xva), codes(Xte)
    if partition == "label2":
        parts = partition_label2(ytr)
        vparts = partition_label2(yva, rng_seed=SPLIT_SEED + 1)
        tparts = partition_label2(yte, rng_seed=SPLIT_SEED + 2)
    elif partition == "central":
        parts = [np.arange(len(ytr))]
        vparts = [np.arange(len(yva))]; tparts = [np.arange(len(yte))]
    elif partition == "dirichlet":
        parts = partition_dirichlet(ytr, K, alpha, seed)
        vparts = tparts = None
    elif partition == "quantity":
        parts = partition_quantity(ytr, K, alpha, seed)
        vparts = tparts = None
    elif partition == "feature":
        parts = partition_feature(Xtr, K, seed)
        vparts = partition_feature(Xva, K, seed + 1)
        tparts = partition_feature(Xte, K, seed + 2)
    else:
        raise ValueError(partition)

    out = {"n_raw": n_raw, "n_clean": len(df), "parts": parts, "ytr": ytr, "yva": yva, "yte": yte,
           "Ctr": Ctr, "Cva": Cva, "Cte": Cte, "Xtr_raw": Xtr, "Xva_raw": Xva, "Xte_raw": Xte,
           "vparts": vparts, "tparts": tparts}
    clients = []
    if preproc in ("pooled", "federated"):
        if preproc == "pooled":
            mu = Ctr[:, :4].mean(0); sd = Ctr[:, :4].std(0)
        else:
            mu, sd = stats_to_scaler([scaler_stats(Ctr[p]) for p in parts])
        for p in parts:
            clients.append({"C": Ctr[p], "X": encode(Ctr[p], mu, sd, drop), "y": ytr[p], "mu": mu, "sd": sd})
        out["Xva"] = encode(Cva, mu, sd, drop); out["Xte"] = encode(Cte, mu, sd, drop)
        out["mu"], out["sd"] = mu, sd
    elif preproc == "local":
        assert vparts is not None, "local preprocessing needs client-specific val/test"
        Xva = np.zeros((len(yva), len(FEATURES) - len(drop)), np.float32)
        Xte = np.zeros((len(yte), len(FEATURES) - len(drop)), np.float32)
        for p, vp, tp in zip(parts, vparts, tparts):
            mu = Ctr[p][:, :4].mean(0); sd = Ctr[p][:, :4].std(0)
            clients.append({"C": Ctr[p], "X": encode(Ctr[p], mu, sd, drop), "y": ytr[p], "mu": mu, "sd": sd})
            Xva[vp] = encode(Cva[vp], mu, sd, drop); Xte[tp] = encode(Cte[tp], mu, sd, drop)
        out["Xva"], out["Xte"] = Xva, Xte
    else:
        raise ValueError(preproc)
    out["clients"] = clients
    return out
