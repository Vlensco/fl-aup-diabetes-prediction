"""Metrics, uncertainty, statistical tests, calibration and attack evaluation for the revision results."""
import json
import os

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

import fldata

RES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
_DATA = {}


def data(partition="label2"):
    if partition not in _DATA:
        _DATA[partition] = fldata.build(partition if partition != "label2" else "label2")
    return _DATA[partition]


def load(name):
    r = json.load(open(os.path.join(RES, name + ".json")))
    p = np.load(os.path.join(RES, name + ".npz")) if os.path.exists(os.path.join(RES, name + ".npz")) else None
    return r, p


def confusion(y, p, t):
    pred = p >= t
    tp = int((pred & (y == 1)).sum()); fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum()); tn = int((~pred & (y == 0)).sum())
    return tp, fp, fn, tn


def ece(y, p, bins=15):
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return e


def metrics(y, p, t):
    tp, fp, fn, tn = confusion(y, p, t)
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1); npv = tn / max(tn + fn, 1)
    f1 = 2 * tp / max(2 * tp + fp + fn, 1)
    den = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return {"threshold": float(t), "accuracy": (tp + tn) / len(y), "precision": prec, "recall": sens,
            "specificity": spec, "f1": f1, "balanced_accuracy": (sens + spec) / 2, "mcc": mcc, "npv": npv,
            "roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p),
            "log_loss": float(-np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def thr_for_recall(y, p, target):
    """Largest threshold whose validation recall is >= target (exact, from the sorted positive-class scores)."""
    pos = np.sort(p[y == 1])
    k = int(np.floor((1 - target) * len(pos)))  # at most k positives may fall below the threshold
    return float(pos[k])


def thr_youden(y, p):
    ts = np.round(np.arange(0.001, 0.9995, 0.001), 3)
    j = []
    for t in ts:
        tp, fp, fn, tn = confusion(y, p, t)
        j.append(tp / max(tp + fn, 1) + tn / max(tn + fp, 1) - 1)
    return float(ts[int(np.argmax(j))])


def per_seed(name, policy="f1", subset=None, partition="label2"):
    """Test metrics for every seed of a run. policy: f1 (original), 0.5, recall85, recall90, youden."""
    r, p = load(name)
    d = data(partition)
    yv, yt = d["yva"], d["yte"]
    rows = []
    for m in range(len(r["seeds"])):
        pv, pt = p["p_val"][m], p["p_te"][m]
        if policy == "f1":
            t = r["threshold"][m]
        elif policy == "0.5":
            t = 0.5
        elif policy.startswith("recall"):
            t = thr_for_recall(yv, pv, int(policy[6:]) / 100)
        elif policy == "youden":
            t = thr_youden(yv, pv)
        ys, ps = (yt, pt) if subset is None else (yt[subset], pt[subset])
        rows.append(metrics(ys, ps, t))
    return rows


def summary(rows, keys=None):
    keys = keys or list(rows[0].keys())
    return {k: (float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows], ddof=1)) if len(rows) > 1 else 0.0)
            for k in keys}


def bootstrap_ci(name, key="f1", B=1000, seed=0, policy="f1"):
    """95% CI of the seed-averaged metric, resampling test records (captures test-set sampling error)."""
    r, p = load(name)
    d = data()
    yt = d["yte"]
    ths = [row["threshold"] for row in per_seed(name, policy)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        idx = rng.integers(0, len(yt), len(yt))
        vals.append(np.mean([metrics(yt[idx], p["p_te"][m][idx], ths[m])[key] for m in range(len(ths))]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_ci_fast(name, keys=("f1", "recall", "specificity", "precision", "mcc"), B=1000, seed=0, policy="f1"):
    r, p = load(name)
    yt = data()["yte"]
    ths = np.array([row["threshold"] for row in per_seed(name, policy)])
    pred = p["p_te"] >= ths[:, None]  # [M,N]
    rng = np.random.default_rng(seed)
    out = {k: [] for k in keys}
    for _ in range(B):
        idx = rng.integers(0, len(yt), len(yt))
        y = yt[idx] == 1; pr = pred[:, idx]
        tp = (pr & y).sum(1); fp = (pr & ~y).sum(1); fn = (~pr & y).sum(1); tn = (~pr & ~y).sum(1)
        v = {"f1": 2 * tp / (2 * tp + fp + fn), "recall": tp / (tp + fn), "specificity": tn / (tn + fp),
             "precision": tp / np.maximum(tp + fp, 1),
             "mcc": (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn).astype(float))}
        for k in keys:
            out[k].append(v[k].mean())
    return {k: (float(np.percentile(out[k], 2.5)), float(np.percentile(out[k], 97.5))) for k in keys}


def paired(a_rows, b_rows, key="f1", margin=0.01):
    """Paired comparison b - a over seeds: t-test, Wilcoxon, Cohen's dz, TOST equivalence (+/- margin)."""
    a = np.array([r[key] for r in a_rows]); b = np.array([r[key] for r in b_rows])
    d = b - a
    n = len(d)
    md, sd = d.mean(), d.std(ddof=1)
    se = sd / np.sqrt(n)
    t_p = stats.ttest_rel(b, a).pvalue
    try:
        w_p = stats.wilcoxon(b, a).pvalue
    except ValueError:
        w_p = 1.0
    dz = md / sd if sd > 0 else 0.0
    tcrit = stats.t.ppf(0.975, n - 1)
    ci = (md - tcrit * se, md + tcrit * se)
    p_low = 1 - stats.t.cdf((md + margin) / se, n - 1)
    p_up = stats.t.cdf((md - margin) / se, n - 1)
    return {"mean_diff": md, "sd_diff": sd, "ci95": ci, "t_p": t_p, "wilcoxon_p": w_p, "cohen_dz": dz,
            "tost_p": max(p_low, p_up), "equivalent": bool(max(p_low, p_up) < 0.05)}


def mia(name, partition="label2"):
    """Loss-threshold membership inference (Yeom et al.): AUC and TPR at 1% FPR, per seed."""
    r, p = load(name)
    yt = data(partition)["yte"]
    out = []
    for m in range(len(r["seeds"])):
        pm = np.clip(p["p_mem"][m], 1e-7, 1 - 1e-7); ym = p["y_mem"]
        pn = np.clip(p["p_te"][m][p["nonmem_idx"]], 1e-7, 1 - 1e-7); yn = yt[p["nonmem_idx"]]
        lm = -(ym * np.log(pm) + (1 - ym) * np.log(1 - pm)); ln = -(yn * np.log(pn) + (1 - yn) * np.log(1 - pn))
        s = np.concatenate([-lm, -ln]); lab = np.concatenate([np.ones(len(lm)), np.zeros(len(ln))])
        auc = roc_auc_score(lab, s)
        from sklearn.metrics import roc_curve
        fpr_, tpr_, _ = roc_curve(lab, s)
        tpr = float(np.interp(0.01, fpr_, tpr_))
        out.append({"auc": auc, "tpr_at_1fpr": tpr, "advantage": 2 * auc - 1})
    return out


def calibrate(name, method="platt"):
    """Recalibrate on validation (Platt or isotonic) and report test calibration per seed."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    r, p = load(name)
    d = data()
    yv, yt = d["yva"], d["yte"]
    out = []
    for m in range(len(r["seeds"])):
        pv, pt = p["p_val"][m], p["p_te"][m]
        if method == "platt":
            lg = lambda q: np.log(np.clip(q, 1e-7, 1 - 1e-7) / (1 - np.clip(q, 1e-7, 1 - 1e-7)))
            lr = LogisticRegression(C=1e6).fit(lg(pv)[:, None], yv)
            fv, ft = lr.predict_proba(lg(pv)[:, None])[:, 1], lr.predict_proba(lg(pt)[:, None])[:, 1]
        else:
            ir = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(pv, yv)
            fv, ft = ir.predict(pv), ir.predict(pt)
        ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
        f = [2 * confusion(yv, fv, t)[0] / max(2 * confusion(yv, fv, t)[0] + confusion(yv, fv, t)[1] + confusion(yv, fv, t)[2], 1) for t in ts]
        t = float(ts[int(np.argmax(f))])
        row = metrics(yt, ft, t)
        row["t_recall85"] = thr_for_recall(yv, fv, 0.85)
        out.append(row)
    return out
