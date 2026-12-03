"""Empirical gradient-reconstruction attack (analytic first-layer inversion, Phong et al. 2018 / Geiping et al. 2020).

For a fully connected first layer with bias, dL/dW1[:, j] = x * dL/db1[j] for a single record, so the input is
recovered exactly as x_hat = dW1[:, j] / db1[j]. For a mini-batch or a whole local epoch the same ratio returns
a weighted mixture of records. We apply the attack to the message a client would send under each protection
scheme and measure how well individual records are recovered.
"""
import json
import numpy as np
import fldata

d = fldata.build()
mu, sd = d["mu"], d["sd"]
W = np.load("results/main_static.npz")
P = [W[f"W{i}"][0] for i in range(6)]  # trained global model (seed 1, selected round)
X = d["clients"][0]["X"]; y = d["clients"][0]["y"].astype(float)
n_k = len(y)
rng = np.random.default_rng(0)


def grads(P, xb, yb):
    a1 = xb @ P[0] + P[1]; h1 = np.maximum(a1, 0)
    a2 = h1 @ P[2] + P[3]; h2 = np.maximum(a2, 0)
    p = 1 / (1 + np.exp(-(h2 @ P[4])[:, 0] - P[5]))
    dz = (p - yb) / len(yb)
    da2 = dz[:, None] * P[4][:, 0] * (a2 > 0)
    da1 = (da2 @ P[2].T) * (a1 > 0)
    return [xb.T @ da1, da1.sum(0), h1.T @ da2, da2.sum(0), h2.T @ dz[:, None], np.array([dz.sum()])]


def attack(G):
    j = int(np.argmax(np.abs(G[1])))
    return G[0][:, j] / G[1][j]


def protect(G, mode, C=1.5, z=1.0):
    if mode == "none":
        return G
    nrm = np.sqrt(sum((g ** 2).sum() for g in G))
    s = min(1.0, C / (nrm + 1e-12))
    std = z * C / n_k if mode == "heuristic" else z * C  # record-level DP: noise std z*C on the summed gradient
    return [g * s + rng.normal(0, std, g.shape) for g in G]


TOL = np.array([1.0, 0.5, 0.1, 5.0])  # age (y), BMI, HbA1c (%), glucose (mg/dL)


def match(xh, xt):
    """Record counted as recovered if all numeric attributes are within clinical tolerance and all
    categorical/binary attributes are correct."""
    if not np.all(np.isfinite(xh)):
        return False
    num_ok = np.all(np.abs((xh[:4] - xt[:4]) * sd) <= TOL)
    cat_ok = (np.argmax(xh[4:7]) == np.argmax(xt[4:7])) and (np.argmax(xh[7:13]) == np.argmax(xt[7:13])) \
        and np.all((xh[13:15] > 0.5) == (xt[13:15] > 0.5))
    return bool(num_ok and cat_ok)


def err(xh, xt):
    if not np.all(np.isfinite(xh)):
        return np.nan, np.nan, False
    return abs((xh[2] - xt[2]) * sd[2]), abs((xh[3] - xt[3]) * sd[3]), match(xh, xt)


out = {}
models = {"init": None, "trained": P}
from flsim import init_params
Pi = [a[0].astype(np.float64) for a in init_params([1], 15)]
models["init"] = Pi
idx = rng.choice(n_k, 300, replace=False)
X = X.astype(np.float64)
for mname, PM in models.items():
    for mode, z in [("none", 0), ("heuristic", 1.0), ("heuristic", 100.0), ("recdp", 0.5), ("recdp", 1.0)]:
        eh, eg, ok = [], [], []
        for i in idx:
            G = protect(grads(PM, X[i:i + 1], y[i:i + 1]), mode, C=1.5 if mode != "recdp" else 1.0, z=z)
            a, b, c = err(attack(G), X[i]); eh.append(a); eg.append(b); ok.append(c)
        key = f"{mname}_B1_{mode}_z{z}"
        out[key] = {"hba1c_median_abs_err": float(np.nanmedian(eh)), "glucose_median_abs_err": float(np.nanmedian(eg)),
                    "record_recovered_rate": float(np.mean(ok))}
        print(key, out[key])
    for B in (8, 64):
        hit = []
        for _ in range(200):
            b = rng.choice(n_k, B, replace=False)
            xh = attack(grads(PM, X[b], y[b]))
            hit.append(any(match(xh, X[i]) for i in b))
        out[f"{mname}_batch{B}_none"] = {"record_recovered_rate": float(np.mean(hit))}
        print(mname, B, out[f"{mname}_batch{B}_none"])
# whole local epoch update (what FL-AUP clients actually send): Delta of the first layer after one epoch
import flsim
json.dump(out, open("tables/reconstruction.json", "w"), indent=1)

# whole local epoch updates (the message actually sent by FL-AUP clients), small and large hospitals
cfg = {**flsim.DEFAULT, "imbalance": "none"}
for size in (64, 512, 4096):
    hits = []
    for trial in range(10):
        sub = rng.choice(n_k, size, replace=False)
        cl = {"X": X[sub].astype(np.float32), "y": y[sub][None].astype(np.float32), "w": np.ones((1, size), np.float32), "n": size}
        Pg = [p[None].astype(np.float32) for p in P]
        st = {"t": 0, "m": [np.zeros_like(p) for p in Pg], "v": [np.zeros_like(p) for p in Pg]}
        Pk, _ = flsim.local_epoch(Pg, st, cl, cfg, rng, np.array([100.0]))
        D = [(a - b)[0].astype(np.float64) for a, b in zip(Pk, Pg)]
        best = 0
        for j in range(64):  # try every hidden unit as the attacker would
            if abs(D[1][j]) > 0:
                xh = D[0][:, j] / D[1][j]
                if not np.all(np.isfinite(xh)):
                    continue
                Xs = X[sub]
                num_ok = np.all(np.abs((xh[:4] - Xs[:, :4]) * sd) <= TOL, axis=1)
                cand = np.where(num_ok)[0]
                best = max(best, any(match(xh, Xs[i]) for i in cand))
        hits.append(best)
    out[f"trained_epoch_update_n{size}"] = {"record_recovered_rate": float(np.mean(hits))}
    print(size, out[f"trained_epoch_update_n{size}"])
json.dump(out, open("tables/reconstruction.json", "w"), indent=1)
