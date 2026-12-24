"""FedUA: update-amplitude-aware federated aggregation.

The core experiment is deliberately small and fully deterministic given a seed.
It implements a NumPy two-layer MLP, Dirichlet label-skew partitions and five
server aggregation/local-objective baselines used in the course paper.
"""
import math
import time
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
TRAIN = np.loadtxt(BASE_DIR / "data" / "optdigits.tra", delimiter=",")
TEST = np.loadtxt(BASE_DIR / "data" / "optdigits.tes", delimiter=",")
XTRA = TRAIN[:, :-1] / 16.0
YTRA = TRAIN[:, -1].astype(int)
XTE = TEST[:, :-1] / 16.0
YTE = TEST[:, -1].astype(int)

def init_params(rng):
    return {
        "W1": rng.normal(0, math.sqrt(2/64), (64, 64)),
        "b1": np.zeros(64),
        "W2": rng.normal(0, math.sqrt(2/64), (64, 10)),
        "b2": np.zeros(10),
    }

def forward(params, x):
    z1 = x @ params["W1"] + params["b1"]
    h = np.maximum(z1, 0)
    logits = h @ params["W2"] + params["b2"]
    return h, logits

def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)

def accuracy(params, x, y):
    _, logits = forward(params, x)
    return float((logits.argmax(1) == y).mean())

def macro_f1(params, x, y):
    _, logits = forward(params, x)
    pred = logits.argmax(1)
    scores = []
    for c in range(10):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        scores.append(2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0)
    return float(np.mean(scores))

def class_recall(params, x, y):
    _, logits = forward(params, x)
    pred = logits.argmax(1)
    return [round(float((pred[y == c] == c).mean()), 5) if (y == c).any() else 0.0 for c in range(10)]

def flatten(p):
    return np.concatenate([p["W1"].ravel(), p["b1"], p["W2"].ravel(), p["b2"]])

def unflatten(vec):
    return {
        "W1": vec[:4096].reshape(64,64).copy(),
        "b1": vec[4096:4160].copy(),
        "W2": vec[4160:4800].reshape(64,10).copy(),
        "b2": vec[4800:].copy(),
    }

def split_dirichlet(y, k, alpha, seed):
    rng = np.random.default_rng(seed)
    parts = [[] for _ in range(k)]
    for c in range(10):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        props = rng.dirichlet(np.full(k, alpha))
        cuts = np.floor(np.cumsum(props) * len(idx)).astype(int)
        cuts[-1] = len(idx)
        start = 0
        for j in range(k):
            parts[j].extend(idx[start:cuts[j]].tolist())
            start = cuts[j]
    # avoid an empty shard
    for j in range(k):
        if len(parts[j]) == 0:
            donor = max(range(k), key=lambda q: len(parts[q]))
            parts[j].append(parts[donor].pop())
    return [np.array(sorted(p), dtype=int) for p in parts]

def local_train(theta, x, y, rng, epochs=2, batch=32, lr=0.05, prox_mu=0.0, seed=0):
    p = {k: v.copy() for k, v in theta.items()}
    rng = np.random.default_rng(seed)
    n = len(y)
    for ep in range(epochs):
        order = rng.permutation(n)
        for st in range(0, n, batch):
            ix = order[st:st+batch]
            xb, yb = x[ix], y[ix]
            h, logits = forward(p, xb)
            probs = softmax(logits)
            probs[np.arange(len(ix)), yb] -= 1
            probs /= len(ix)
            dW2 = h.T @ probs
            db2 = probs.sum(0)
            dh = probs @ p["W2"].T
            dz1 = dh * (h > 0)
            dW1 = xb.T @ dz1
            db1 = dz1.sum(0)
            if prox_mu:
                dW1 += prox_mu * (p["W1"] - theta["W1"])
                db1 += prox_mu * (p["b1"] - theta["b1"])
                dW2 += prox_mu * (p["W2"] - theta["W2"])
                db2 += prox_mu * (p["b2"] - theta["b2"])
            p["W1"] -= lr*dW1
            p["b1"] -= lr*db1
            p["W2"] -= lr*dW2
            p["b2"] -= lr*db2
    return p

def aggregate(theta, client_params, sizes, method, gamma=1.0, trim=0.2):
    K = len(client_params)
    deltas = [flatten(p)-flatten(theta) for p in client_params]
    if method == "fedavg":
        w = np.array(sizes,float); w/=w.sum()
        out = np.sum([wi*d for wi,d in zip(w,deltas)],axis=0)
    elif method == "fedmedian":
        out = np.median(np.stack(deltas),axis=0)
    elif method == "trimmed":
        a=np.sort(np.stack(deltas),axis=0)
        cut=int(math.floor(K*trim))
        out=a[cut:K-cut].mean(axis=0) if cut>0 else a.mean(axis=0)
    elif method == "fedua":
        # w_k ∝ n_k * (||Δ_k||_2 / mean_j ||Δ_j||_2)^gamma
        norms=np.array([np.linalg.norm(d)+1e-12 for d in deltas])
        ww=np.array(sizes,float)*(norms/norms.mean())**gamma
        ww/=ww.sum()
        out=(np.stack(deltas)*ww[:,None]).sum(0)
    else:
        raise ValueError(f"unknown method: {method}")
    return unflatten(flatten(theta)+out)

def run(method="fedavg", alpha=0.2, seed=0, K=10, R=100, local_epochs=2, lr=0.05, batch=32, gamma=1.0, prox_mu=0.0, track_every=10):
    rng=np.random.default_rng(seed)
    theta=init_params(rng)
    shards=split_dirichlet(YTRA,K,alpha,1000+seed)
    hist=[]
    t0=time.time()
    for r in range(R):
        cps=[]
        for k,idx in enumerate(shards):
            cps.append(local_train(theta,XTRA[idx],YTRA[idx],rng,epochs=local_epochs,batch=batch,lr=lr,prox_mu=prox_mu,seed=seed*10000+r*100+k))
        theta=aggregate(theta,cps,[len(x) for x in shards],method,gamma=gamma)
        if (r+1)%track_every==0 or r==R-1:
            hist.append({"round":r+1,"acc":accuracy(theta,XTE,YTE)})
    return {"method":method,"alpha":alpha,"seed":seed,"gamma":gamma,"prox_mu":prox_mu,"seconds":round(time.time()-t0,2),"final":hist[-1]["acc"],"macro_f1":macro_f1(theta,XTE,YTE),"class_recall":class_recall(theta,XTE,YTE),"hist":hist}
