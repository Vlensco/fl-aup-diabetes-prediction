"""Single-process federated learning simulator used for the FL-AUP revision experiments.

It follows the protocol of federated_server.py / auto_client.py (MLP 15-64-32-1 with dropout 0.2/0.1,
Glorot-uniform initialisation, Keras-style Adam lr=1e-3 eps=1e-7 whose state persists across rounds on each
client, one local epoch with batch 64, FedAvg weighted by the number of real records, best round selected by
validation F1 at 0.5, decision threshold selected on validation) and adds the methods requested by the reviewers.

Several random seeds of one configuration are trained at the same time as a batch of independent models
(leading axis M), which makes 10-seed experiments affordable on a CPU. All seeds are fully independent.

Privacy modes (cfg["priv"]):
  none      : no clipping, no noise (STATIC)
  fup       : heuristic fixed update perturbation (clip whole update to C, noise std z*C/n_k)   [original FUP]
  aup       : heuristic adaptive update perturbation (quantile rule of the original paper)       [original AUP]
  cldp      : client-level DP-FedAvg (McMahan et al.), fixed clip S, noise on the weighted aggregate
  cldp_ac   : client-level DP-FedAvg with adaptive clipping of Andrew et al. (private quantile estimate)
  recdp     : record-level DP: DP-SGD inside each client (per-example clipping C, Poisson sampling)
  recdp_ac  : record-level DP with adaptive per-example clipping bound learned from a private quantile
              estimate (FL-AUP-DP, the formal variant proposed in the revision)
Algorithms (cfg["alg"]): fedavg, fedprox, scaffold.
"""
import argparse
import json
import os
import time
import tracemalloc

import numpy as np
from imblearn.over_sampling import SMOTE, SMOTENC

import fldata

BETA1, BETA2, EPS_ADAM = 0.9, 0.999, 1e-7

DEFAULT = dict(
    name="run", partition="label2", K=2, alpha=0.5, preproc="pooled", drop=[], imbalance="smote",
    alg="fedavg", priv="none", z=0.0, C0=100.0, quantile=0.8, eta=0.05, cmin=0.1, cmax=10.0,
    mu_prox=0.01, rounds=50, B=64, lr=1e-3, seeds=list(range(1, 11)), delta=1e-5,
    rec_C0=1.0, rec_gamma=0.8, rec_eta=0.2, cl_S0=1.0, cl_gamma=0.5, cl_eta=0.2,
    focal_gamma=2.0, focal_alpha=0.75, n_members=5000, part_seed=42, save_probs=True,
)


# ------------------------------------------------------------------ model
def init_params(seeds, d):
    shapes = [(d, 64), (64,), (64, 32), (32,), (32, 1), (1,)]
    P = [np.zeros((len(seeds),) + s, np.float32) for s in shapes]
    for m, s in enumerate(seeds):
        r = np.random.default_rng(10_000 + s)
        for li in (0, 2, 4):
            fi, fo = shapes[li]
            lim = np.sqrt(6.0 / (fi + fo))
            P[li][m] = r.uniform(-lim, lim, shapes[li]).astype(np.float32)
    return P


def predict(P, X, chunk=20000):
    """X [N,d] shared by all models -> probabilities [M,N] (no dropout)."""
    out = []
    for i in range(0, len(X), chunk):
        x = X[i:i + chunk][None]
        h1 = np.maximum(x @ P[0] + P[1][:, None, :], 0)
        h2 = np.maximum(h1 @ P[2] + P[3][:, None, :], 0)
        z = (h2 @ P[4])[..., 0] + P[5]
        out.append(1.0 / (1.0 + np.exp(-np.clip(z, -40, 40))))
    return np.concatenate(out, 1)


def loss_grad(p, y, w, cfg):
    """d loss / d logit for each example (before averaging)."""
    if cfg["imbalance"] == "focal":
        g, a = cfg["focal_gamma"], cfg["focal_alpha"]
        pc = np.clip(p, 1e-7, 1 - 1e-7)
        pos = a * (1 - pc) ** g * (g * pc * np.log(pc) - (1 - pc))
        neg = (1 - a) * pc ** g * (pc - g * (1 - pc) * np.log(1 - pc))
        return np.where(y == 1, pos, neg)
    return (p - y) * w


def flat_norm(D):
    return np.sqrt(sum((d.reshape(d.shape[0], -1).astype(np.float64) ** 2).sum(1) for d in D))


# ------------------------------------------------------------------ client data
def prepare_clients(data, cfg, seeds):
    M = len(seeds)
    clients = []
    for k, c in enumerate(data["clients"]):
        X, y = c["X"], c["y"].astype(np.float32)
        npos = int(y.sum())
        entry = {"n": len(y), "npos": npos, "X_real": X, "y_real": y}
        imb = cfg["imbalance"]
        if imb in ("smote", "smotenc") and 2 <= npos < len(y) - 1:
            kn = min(5, npos - 1)
            Xs, ys = [], []
            for s in seeds:
                rs = s * 100 + k + 1
                if imb == "smote":
                    xr, yr = SMOTE(random_state=rs, k_neighbors=kn).fit_resample(X, y.astype(int))
                else:
                    C = c["C"].copy()
                    C[:, :4] = (C[:, :4] - c["mu"]) / c["sd"]
                    cr, yr = SMOTENC(categorical_features=[4, 5, 6, 7], random_state=rs,
                                     k_neighbors=kn).fit_resample(C, y.astype(int))
                    xr = fldata.encode(cr, np.zeros(4), np.ones(4), tuple(cfg["drop"]))
                Xs.append(xr.astype(np.float32)); ys.append(yr.astype(np.float32))
            entry["X"] = np.stack(Xs); entry["y"] = np.stack(ys)
            entry["w"] = np.ones_like(entry["y"])
        else:
            entry["X"] = X; entry["y"] = np.broadcast_to(y, (M, len(y))).copy()
            if imb == "cw" and 0 < npos < len(y):
                w = np.where(y == 1, len(y) / (2 * npos), len(y) / (2 * (len(y) - npos))).astype(np.float32)
            else:
                w = np.ones_like(y)
            entry["w"] = np.broadcast_to(w, (M, len(y))).copy()
        clients.append(entry)
    return clients


# ------------------------------------------------------------------ local training
def local_epoch(Pg, st, cl, cfg, rng, C_rec, ctrl=None):
    """One local epoch for all M models on one client. Returns new params and info dict."""
    M = Pg[0].shape[0]
    P = [p.copy() for p in Pg]
    X, Y, W = cl["X"], cl["y"], cl["w"]
    shared_X = X.ndim == 2
    N = Y.shape[1]
    B = cfg["B"]
    rec = cfg["priv"] in ("recdp", "recdp_ac")
    ar = np.arange(M)[:, None]
    info = {"cnt": np.zeros(M), "exp": 0.0}
    gsum = [np.zeros_like(p) for p in P] if cfg["alg"] == "scaffold" else None
    nsteps = 0
    if rec:
        q = B / cl["n"]
        S = max(1, int(round(cl["n"] / B)))
        z = cfg["z"]
        sig_b = B / 20.0
        sig_d = (z ** -2 - (2 * sig_b) ** -2) ** -0.5 if (cfg["priv"] == "recdp_ac" and z > 0) else z
    else:
        perm = np.argsort(rng.random((M, N)), axis=1)
        S = int(np.ceil(N / B))
    for s in range(S):
        if rec:
            sizes = rng.binomial(cl["n"], q, size=M)
            bmax = max(1, sizes.max())
            idx = rng.integers(0, cl["n"], size=(M, bmax))
            for m in range(M):  # remove (rare) duplicates so that each record appears at most once per step
                u = np.unique(idx[m, :sizes[m]])
                while len(u) < sizes[m]:
                    u = np.unique(np.concatenate([u, rng.integers(0, cl["n"], sizes[m] - len(u))]))
                idx[m, :sizes[m]] = u
            valid = (np.arange(bmax)[None, :] < sizes[:, None]).astype(np.float32)
        else:
            idx = perm[:, s * B:(s + 1) * B]
            valid = np.ones(idx.shape, np.float32)
        xb = X[idx] if shared_X else X[ar, idx]
        yb = Y[ar, idx]; wb = W[ar, idx]
        k1 = rng.random((M, xb.shape[1], 64)) >= 0.2
        k2 = rng.random((M, xb.shape[1], 32)) >= 0.1
        a1 = xb @ P[0] + P[1][:, None, :]
        d1 = (a1 > 0) * k1 / 0.8
        h1 = a1 * d1
        a2 = h1 @ P[2] + P[3][:, None, :]
        d2 = (a2 > 0) * k2 / 0.9
        h2 = a2 * d2
        zl = (h2 @ P[4])[..., 0] + P[5]
        p = 1.0 / (1.0 + np.exp(-np.clip(zl, -40, 40)))
        dz = loss_grad(p, yb, wb, cfg).astype(np.float32)
        da2 = dz[..., None] * P[4][:, None, :, 0] * d2
        da1 = (da2 @ P[2].transpose(0, 2, 1)) * d1
        if rec:
            n2 = (dz ** 2) * ((h2 ** 2).sum(-1) + 1) + ((h1 ** 2).sum(-1) + 1) * (da2 ** 2).sum(-1) \
                + ((xb ** 2).sum(-1) + 1) * (da1 ** 2).sum(-1)
            nrm = np.sqrt(n2)
            c = np.minimum(1.0, C_rec[:, None] / (nrm + 1e-12)) * valid
            info["cnt"] += (((nrm <= C_rec[:, None]) - 0.5) * valid).sum(1) + rng.normal(0, sig_b, M)
            info["exp"] += B
        else:
            c = valid / valid.sum(1, keepdims=True)
        cz = c * dz
        G = [
            (xb * c[..., None]).transpose(0, 2, 1) @ da1,
            (c[..., None] * da1).sum(1),
            (h1 * c[..., None]).transpose(0, 2, 1) @ da2,
            (c[..., None] * da2).sum(1),
            (h2 * cz[..., None]).sum(1)[..., None],
            cz.sum(1)[:, None],
        ]
        if rec:
            for i in range(6):
                std = (sig_d * C_rec).reshape((M,) + (1,) * (G[i].ndim - 1))
                G[i] = (G[i] + rng.normal(0, 1, G[i].shape) * std) / B
        if gsum is not None:
            for i in range(6):
                gsum[i] += G[i]
            G = [g - ctrl["ck"][i] + ctrl["c"][i] for i, g in enumerate(G)]
        if cfg["alg"] == "fedprox":
            G = [g + cfg["mu_prox"] * (p_ - pg) for g, p_, pg in zip(G, P, Pg)]
        st["t"] += 1
        t = st["t"]
        alpha = cfg["lr"] * np.sqrt(1 - BETA2 ** t) / (1 - BETA1 ** t)
        for i in range(6):
            st["m"][i] = BETA1 * st["m"][i] + (1 - BETA1) * G[i]
            st["v"][i] = BETA2 * st["v"][i] + (1 - BETA2) * G[i] ** 2
            P[i] = (P[i] - alpha * st["m"][i] / (np.sqrt(st["v"][i]) + EPS_ADAM)).astype(np.float32)
        nsteps += 1
    if gsum is not None:
        info["ck_new"] = [g / nsteps for g in gsum]
    info["steps"] = nsteps
    return P, info


# ------------------------------------------------------------------ metrics helpers
def f1_at(y, p, t):
    pred = p >= t
    tp = (pred & (y == 1)).sum(-1); fp = (pred & (y == 0)).sum(-1); fn = ((~pred) & (y == 1)).sum(-1)
    return np.where(tp > 0, 2 * tp / np.maximum(2 * tp + fp + fn, 1), 0.0)


def bce(y, p):
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    return -(y * np.log(pc) + (1 - y) * np.log(1 - pc)).mean(-1)


def select_threshold(y, p):
    ts = np.round(np.arange(0.05, 0.951, 0.01), 2)
    f = np.stack([f1_at(y, p, t) for t in ts], 1)  # [M, T]
    out = []
    for m in range(p.shape[0]):
        cand = ts[np.isclose(f[m], f[m].max())]
        out.append(float(cand[np.argmin(np.abs(cand - 0.5))]))
    return np.array(out)


def epsilon(q, steps, z, delta):
    if z <= 0:
        return float("inf")
    from dp_accounting import dp_event
    from dp_accounting.rdp import rdp_privacy_accountant as rdp
    orders = [1 + x / 10.0 for x in range(1, 100)] + list(range(12, 256)) + [512, 1024]
    acc = rdp.RdpAccountant(orders)
    ev = dp_event.GaussianDpEvent(z) if q >= 1 else dp_event.PoissonSampledDpEvent(q, dp_event.GaussianDpEvent(z))
    acc.compose(dp_event.SelfComposedDpEvent(ev, int(steps)))
    return float(acc.get_epsilon(delta))


# ------------------------------------------------------------------ main loop
def run(cfg, data=None, verbose=True):
    cfg = {**DEFAULT, **cfg}
    seeds = cfg["seeds"]; M = len(seeds)
    t0 = time.time()
    if data is None:
        data = fldata.build(cfg["partition"], cfg["K"], cfg["alpha"], cfg["preproc"], tuple(cfg["drop"]),
                            cfg["part_seed"])
    clients = prepare_clients(data, cfg, seeds)
    t_prep = time.time() - t0
    K = len(clients)
    d = data["Xva"].shape[1]
    import zlib; rng = np.random.default_rng(zlib.crc32(cfg["name"].encode()))
    Pg = init_params(seeds, d)
    states = [{"t": 0, "m": [np.zeros_like(p) for p in Pg], "v": [np.zeros_like(p) for p in Pg]} for _ in range(K)]
    n = np.array([c["n"] for c in clients], float)
    wts = n / n.sum()
    priv = cfg["priv"]
    C = np.full(M, cfg["C0"] if priv in ("none", "fup", "aup") else
                (cfg["cl_S0"] if priv.startswith("cldp") else cfg["rec_C0"]), float)
    if priv == "none":
        C[:] = cfg["C0"]
    ctrl = None
    if cfg["alg"] == "scaffold":
        zeros = [np.zeros_like(p) for p in Pg]
        ctrl = {"c": [z.copy() for z in zeros], "ck": [[z.copy() for z in zeros] for _ in range(K)]}
    yva, yte = data["yva"], data["yte"]
    best_f1 = np.full(M, -1.0); best_round = np.zeros(M, int); bestP = [p.copy() for p in Pg]
    hist = {"val_f1": [], "val_loss": [], "clip": [], "norms": [], "clipped": [], "t_local": [], "t_agg": []}
    for r in range(1, cfg["rounds"] + 1):
        deltas, norms, infos = [], [], []
        tl = []
        for k, cl in enumerate(clients):
            if ctrl is not None:
                ctrl_k = {"c": ctrl["c"], "ck": ctrl["ck"][k]}
            else:
                ctrl_k = None
            ts = time.time()
            Pk, info = local_epoch(Pg, states[k], cl, cfg, rng, C, ctrl_k)
            tl.append(time.time() - ts)
            D = [a - b for a, b in zip(Pk, Pg)]
            deltas.append(D); norms.append(flat_norm(D)); infos.append(info)
        ta = time.time()
        norms = np.stack(norms, 1)  # [M,K]
        clipped = np.zeros((M, K), bool)
        agg = [np.zeros_like(p) for p in Pg]
        if priv in ("none", "fup", "aup"):
            z = cfg["z"] if priv != "none" else 0.0
            for k in range(K):
                s = np.minimum(1.0, C / (norms[:, k] + 1e-12)); clipped[:, k] = norms[:, k] > C
                std = z * C / n[k]
                for i in range(6):
                    sh = (M,) + (1,) * (agg[i].ndim - 1)
                    upd = deltas[k][i] * s.reshape(sh)
                    if z > 0:
                        upd = upd + rng.normal(0, 1, upd.shape) * std.reshape(sh)
                    agg[i] += wts[k] * upd
            if priv == "aup":
                qn = np.quantile(norms, cfg["quantile"], axis=1)
                C = np.clip(C * np.exp(-cfg["eta"] * (C - qn)), cfg["cmin"], cfg["cmax"])
        elif priv.startswith("cldp"):
            z = cfg["z"]
            sig_b = K / 20.0
            zd = (z ** -2 - (2 * sig_b) ** -2) ** -0.5 if (priv == "cldp_ac" and z > 0 and z < 2 * sig_b) else z
            for k in range(K):
                s = np.minimum(1.0, C / (norms[:, k] + 1e-12)); clipped[:, k] = norms[:, k] > C
                for i in range(6):
                    agg[i] += wts[k] * deltas[k][i] * s.reshape((M,) + (1,) * (agg[i].ndim - 1))
            for i in range(6):
                sh = (M,) + (1,) * (agg[i].ndim - 1)
                agg[i] += rng.normal(0, 1, agg[i].shape) * (zd * C * wts.max()).reshape(sh)
            if priv == "cldp_ac":
                b = ((norms <= C[:, None]).sum(1) + rng.normal(0, sig_b, M)) / K
                C = C * np.exp(-cfg["cl_eta"] * (b - cfg["cl_gamma"]))
        else:  # record-level DP: noise already added inside the clients
            for k in range(K):
                for i in range(6):
                    agg[i] += wts[k] * deltas[k][i]
            if priv == "recdp_ac":
                frac = sum(inf["cnt"] for inf in infos) / sum(inf["exp"] for inf in infos) + 0.5
                C = C * np.exp(-cfg["rec_eta"] * (frac - cfg["rec_gamma"]))
        Pg = [(p + a).astype(np.float32) for p, a in zip(Pg, agg)]
        if ctrl is not None:
            for k in range(K):
                ctrl["ck"][k] = infos[k]["ck_new"]
            ctrl["c"] = [sum(wts[k] * ctrl["ck"][k][i] for k in range(K)) for i in range(6)]
        t_agg = time.time() - ta
        pv = predict(Pg, data["Xva"])
        f1 = f1_at(yva, pv, 0.5); ls = bce(yva, pv)
        imp = f1 > best_f1
        for i in range(6):
            bestP[i][imp] = Pg[i][imp]
        best_f1[imp] = f1[imp]; best_round[imp] = r
        hist["val_f1"].append(f1.tolist()); hist["val_loss"].append(ls.tolist())
        hist["clip"].append(C.tolist()); hist["norms"].append(norms.tolist()); hist["clipped"].append(clipped.tolist())
        hist["t_local"].append(tl); hist["t_agg"].append(t_agg)
        if verbose and (r % 10 == 0 or r == 1):
            print(f"[{cfg['name']}] round {r}: valF1 {f1.mean():.4f}±{f1.std():.4f} loss {ls.mean():.4f} "
                  f"C {C.mean():.3f} norm {norms.mean():.3f} ({time.time() - t0:.0f}s)", flush=True)
    pv = predict(bestP, data["Xva"]); pt = predict(bestP, data["Xte"])
    thr = select_threshold(yva, pv)
    # membership-inference sample: real training records (members) vs test records (non-members)
    mr = np.random.default_rng(7)
    allX = np.concatenate([c["X_real"] for c in clients]); ally = np.concatenate([c["y_real"] for c in clients])
    mi = mr.choice(len(ally), min(cfg["n_members"], len(ally)), replace=False)
    ni = mr.choice(len(yte), min(cfg["n_members"], len(yte)), replace=False)
    pm = predict(bestP, allX[mi])
    res = {"cfg": cfg, "seeds": seeds, "best_round": best_round.tolist(), "best_val_f1": best_f1.tolist(),
           "threshold": thr.tolist(), "hist": hist, "time_total": time.time() - t0, "time_prep": t_prep,
           "client_n": n.tolist(), "client_npos": [c["npos"] for c in clients],
           "client_train_rows": [int(c["y"].shape[1]) for c in clients],
           "n_params": int(sum(p[0].size for p in Pg))}
    # privacy accounting
    if priv in ("recdp", "recdp_ac"):
        R = cfg["rounds"]
        res["epsilon_per_client"] = [epsilon(cfg["B"] / c["n"], R * max(1, int(round(c["n"] / cfg["B"]))),
                                             cfg["z"], cfg["delta"]) for c in clients]
    elif priv.startswith("cldp"):
        res["epsilon_client_level"] = epsilon(1.0, cfg["rounds"], cfg["z"], cfg["delta"])
    probs = {"p_val": pv.astype(np.float32), "p_te": pt.astype(np.float32), "p_mem": pm.astype(np.float32),
             "y_mem": ally[mi], "nonmem_idx": ni, "best": [b for b in bestP]}
    return res, probs


def save(res, probs, outdir):
    os.makedirs(outdir, exist_ok=True)
    name = res["cfg"]["name"]
    with open(os.path.join(outdir, name + ".json"), "w") as f:
        json.dump(res, f)
    if res["cfg"]["save_probs"]:
        np.savez_compressed(os.path.join(outdir, name + ".npz"), p_val=probs["p_val"], p_te=probs["p_te"],
                            p_mem=probs["p_mem"], y_mem=probs["y_mem"], nonmem_idx=probs["nonmem_idx"],
                            **{f"W{i}": w for i, w in enumerate(probs["best"])})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", required=True, help="JSON list of configs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    cfgs = json.load(open(a.configs))
    for i, c in enumerate(cfgs):
        if i % a.nshards != a.shard:
            continue
        if os.path.exists(os.path.join(a.out, c["name"] + ".json")):
            continue
        r, p = run(c)
        save(r, p, a.out)
