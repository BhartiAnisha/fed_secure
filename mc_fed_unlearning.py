"""
Multi-Channel Privacy-Preserving Federated Unlearning (MC-FU)
=============================================================
Implements the patent claims on four channels:
  agriculture | banking | healthcare(hospital) | IoT

Claim map
  1 a,b,c,d,e,f,g -> Client, local_train, FedServer.aggregate, MultiChannelCoordinator,
                     InfluenceEstimator, SelectiveUnlearner, AuditLedger
  2  adaptive engine -> InfluenceEstimator (influence + gradient contribution) +
                        SelectiveUnlearner (Newton parameter tuning + light calibration)
  3  privacy         -> clip + Gaussian noise (DP), pairwise-mask secure aggregation,
                        HMAC-signed requests with nonces (replay protection), MIA check
  4  channels        -> 4 channels, raw data never leaves its client
  5  selective FU    -> record / client / user level requests, no global retraining
  6  scheduler       -> UnlearningScheduler (priority, cost, privacy, resources)
  7  cross channel   -> MultiChannelCoordinator keeps models/data/ledgers separated
  8  method          -> run_channel(): train -> secure aggregate -> validate request ->
                        estimate -> remove -> validate -> signed evidence
  9  audit           -> AuditLedger: hash-chained, Ed25519-signed, tamper-evident

Run:  python mc_fed_unlearning.py --data ./data --out ./results
"""
import argparse, hashlib, heapq, hmac, json, os, time, itertools
import numpy as np, pandas as pd
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

# ----------------------------------------------------------------- utilities
def sigmoid(z): return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))
def add_bias(X): return np.hstack([X, np.ones((len(X), 1))])
def acc(th, X, y): return float(((sigmoid(X @ th) > .5) == y).mean())
def f1(th, X, y):
    p = sigmoid(X @ th) > .5
    tp = (p & (y == 1)).sum(); fp = (p & (y == 0)).sum(); fn = (~p & (y == 1)).sum()
    return float(2 * tp / max(2 * tp + fp + fn, 1))
def per_loss(th, X, y):
    p = np.clip(sigmoid(X @ th), 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))
def grad_sum(th, X, y): return X.T @ (sigmoid(X @ th) - y)
def hess_sum(th, X):
    p = sigmoid(X @ th); return (X * (p * (1 - p))[:, None]).T @ X
def auc(pos, neg):                       # P(pos > neg) via ranks
    s = np.concatenate([pos, neg]); r = pd.Series(s).rank().values
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))

# ------------------------------------------------------------------ datasets
def load_channel(name, d):
    if name == "healthcare":
        df = pd.read_csv(f"{d}/Hospital_management.csv").drop(columns=["Sample code number"])
        df = df.replace("?", np.nan).apply(pd.to_numeric)
        df = df.fillna(df.median()); y = (df["Class"] == 4).astype(int).values
        X = df.drop(columns="Class").values.astype(float)
    elif name == "banking":
        df = pd.read_csv(f"{d}/banking_management.csv", sep=";")
        y = (df["y"] == "yes").astype(int).values
        X = pd.get_dummies(df.drop(columns="y"), drop_first=True).astype(float).values
    elif name == "iot":
        df = pd.read_csv(f"{d}/IOT-temp.csv")
        t = pd.to_datetime(df["noted_date"], format="%d-%m-%Y %H:%M")
        y = (df["out/in"].str.strip() == "Out").astype(int).values
        h = t.dt.hour + t.dt.minute / 60
        T = df["temp"].astype(float)
        X = np.c_[T, T**2, np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24),
                  np.sin(4*np.pi*h/24), np.cos(4*np.pi*h/24), t.dt.month, t.dt.dayofweek]
        X = np.c_[X, pd.get_dummies(t.dt.month).astype(float).values]
    elif name == "agriculture":
        df = pd.read_csv(f"{d}/agriculture_.csv", usecols=["Area", "Item", "Element", "Year", "Value"], encoding="latin-1")
        df = df[df.Element == "Yield"].dropna().sample(40000, random_state=0)
        y = (df.Value > df.groupby("Item").Value.transform("median")).astype(int).values
        X = np.c_[pd.get_dummies(df[["Area", "Item"]]).astype(float).values,
                  (df.Year.values - 1990) / 15.0]
    X = np.asarray(X, float)
    return X, y

def prep(X, y, rng, n_clients, n_bad, flip):
    idx = rng.permutation(len(y)); nte = int(.25 * len(y))
    te, tr = idx[:nte], idx[nte:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Z = add_bias((X - mu) / sd)
    parts = np.array_split(tr, n_clients)
    clients = []
    for k, p in enumerate(parts):
        yk = y[p].copy(); bad = np.zeros(len(p), bool)
        if k >= n_clients - n_bad:                  # faulty / poisoned / retracted clients
            bad = rng.random(len(p)) < flip; yk[bad] = 1 - yk[bad]
        clients.append(dict(id=k, X=Z[p], y=yk, bad=bad, y_clean=y[p]))
    return clients, Z[te], y[te]

# -------------------------------------------------------------- privacy layer
def secure_sum(msgs, rng):
    """Pairwise additive masking: masks cancel in the sum, server sees only masked msgs."""
    n = len(msgs); masked = [m.copy() for m in msgs]
    for i in range(n):
        for j in range(i + 1, n):
            mask = rng.normal(0, 10, msgs[0].shape)
            masked[i] += mask; masked[j] -= mask
    return sum(masked)

def clip_noise(delta, clip, sigma, rng):
    nrm = np.linalg.norm(delta); delta = delta * min(1, clip / (nrm + 1e-12))
    return delta + rng.normal(0, sigma * clip, delta.shape)

class Client:                                                           # claim 1(a)(b)
    def __init__(s, d, lam, key): s.d, s.lam, s.key, s.used = d, lam, key, set()
    def local_train(s, th, epochs, lr):                                  # raw data stays here
        w = th.copy(); X, y = s.d["X"], s.d["y"]
        for _ in range(epochs):
            w -= lr * (X.T @ (sigmoid(X @ w) - y) / len(y) + s.lam * w)
        return w - th
    def stats(s, th, mask=None):                       # G, H (sums) for Newton / influence
        X, y = s.d["X"], s.d["y"]
        if mask is not None: X, y = X[mask], y[mask]
        return grad_sum(th, X, y), hess_sum(th, X), len(y)
    def sign_request(s, rid, nonce, payload):
        msg = json.dumps([rid, nonce, payload], sort_keys=True).encode()
        return hmac.new(s.key, msg, hashlib.sha256).hexdigest()

class FedServer:                                                        # claim 1(c)
    def __init__(s, dim, rng, clip, sigma): s.th = np.zeros(dim); s.rng, s.clip, s.sigma = rng, clip, sigma
    def aggregate(s, clients, n_total, epochs, lr, use_dp=True):
        ups = []
        for c in clients:
            dlt = c.local_train(s.th, epochs, lr)
            ups.append(clip_noise(dlt, s.clip, s.sigma, s.rng) * len(c.d["y"]) if use_dp
                       else dlt * len(c.d["y"]))
        s.th = s.th + secure_sum(ups, s.rng) / n_total

# ----------------------------------------------------------------- audit (9)
class AuditLedger:
    def __init__(s): s.sk = Ed25519PrivateKey.generate(); s.pk = s.sk.public_key(); s.chain = []
    def add(s, rid, cid, channel, model_ver, info):
        prev = s.chain[-1]["hash"] if s.chain else "0" * 64
        rec = dict(request_id=rid, client_id=cid, channel=channel, model_version=model_ver,
                   timestamp=time.time(), info=info, prev_hash=prev)
        body = json.dumps(rec, sort_keys=True).encode()
        rec["hash"] = hashlib.sha256(body).hexdigest()
        rec["signature"] = s.sk.sign(rec["hash"].encode()).hex()
        s.chain.append(rec); return rec
    def verify(s):
        prev = "0" * 64
        for r in s.chain:
            body = {k: v for k, v in r.items() if k not in ("hash", "signature")}
            if body["prev_hash"] != prev: return False
            if hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != r["hash"]: return False
            try: s.pk.verify(bytes.fromhex(r["signature"]), r["hash"].encode())
            except Exception: return False
            prev = r["hash"]
        return True

# --------------------------------------------------------- unlearning engine
class InfluenceEstimator:                                               # claim 1(e), 2
    """Influence of a removal set R on the parameters:  dtheta ~ +H^-1 * sum_R grad l_i / n."""
    def __init__(s, lam): s.lam = lam
    def estimate(s, th, Htot, n, Xr, yr):
        H = Htot / n + s.lam * np.eye(len(th))
        return np.linalg.solve(H, grad_sum(th, Xr, yr)) / n

class SelectiveUnlearner:                                               # claim 1(f), 5
    """Removes only the contribution of the requested data; unaffected clients are not
    contacted for the first (influence) step.  No retraining of the global model."""
    def __init__(s, lam, rng): s.lam, s.rng = lam, rng
    def unlearn(s, th, Gtot, Htot, n, removed, remaining, calib):
        G, H, m = Gtot.copy(), Htot.copy(), n
        for Xr, yr in removed:                         # computed locally at the owner of R
            G -= grad_sum(th, Xr, yr); H -= hess_sum(th, Xr); m -= len(yr)
        I = np.eye(len(th))
        th = th - np.linalg.solve(H / m + s.lam * I, G / m + s.lam * th)       # Newton step
        th_inf = th.copy()
        for _ in range(calib):          # light calibration: few secure-aggregated Newton rounds
            Gs = secure_sum([c.stats(th)[0] for c in remaining], s.rng)
            Hs = secure_sum([c.stats(th)[1] for c in remaining], s.rng)
            th = th - np.linalg.solve(Hs / m + s.lam * I, Gs / m + s.lam * th)
        return th, th_inf, m

# ------------------------------------------------------------ scheduler (6)
class UnlearningScheduler:
    def __init__(s, budget): s.q, s.budget, s.cnt = [], budget, itertools.count()
    def submit(s, req, w=(1.0, 0.8, 0.5, 0.7)):
        cost = req["n_records"] * req["dim"] ** 2 / 1e6
        score = w[0]*req["priority"] + w[1]*req["privacy"] + w[2]*req["model_impact"] - w[3]*cost
        heapq.heappush(s.q, (-score, next(s.cnt), dict(req, cost=cost, score=score)))
    def next_batch(s):
        out, spent = [], 0.0
        while s.q and (not out or spent + s.q[0][2]["cost"] <= s.budget):
            r = heapq.heappop(s.q)[2]; spent += r["cost"]; out.append(r)
        return out

# ----------------------------------------------------- coordination (7, 1d)
class MultiChannelCoordinator:
    """Per-channel isolated state (models, clients, ledger); shared protocol only."""
    def __init__(s): s.channels, s.nonces = {}, {}
    def register(s, name, ledger): s.channels[name] = dict(ledger=ledger, version=1); s.nonces[name] = set()
    def validate(s, name, client, rid, nonce, payload, sig):
        if nonce in s.nonces[name]: return False, "replay"
        if not hmac.compare_digest(sig, client.sign_request(rid, nonce, payload)): return False, "bad-signature"
        s.nonces[name].add(nonce); return True, "ok"

# --------------------------------------------------------------- main method
def run_channel(name, data_dir, seed, a):
    rng = np.random.default_rng(seed)
    X, y = load_channel(name, data_dir)
    cd, Xte, yte = prep(X, y, rng, a.clients, a.bad, a.flip)
    dim, lam = Xte.shape[1], a.lam
    clients = [Client(d, lam, os.urandom(32)) for d in cd]
    n = sum(len(c.d["y"]) for c in clients)

    def train(cls, seed2=0):
        srv = FedServer(dim, np.random.default_rng(seed + seed2), a.clip, a.sigma)
        nt = sum(len(c.d["y"]) for c in cls)
        for _ in range(a.rounds): srv.aggregate(cls, nt, a.epochs, a.lr)
        return srv.th

    th0 = train(clients)                                         # (a)(b)(c) local + secure FL
    st = [c.stats(th0) for c in clients]
    Gtot, Htot = sum(s[0] for s in st), sum(s[1] for s in st)

    ledger, coord = AuditLedger(), MultiChannelCoordinator(); coord.register(name, ledger)
    sched = UnlearningScheduler(a.budget); removed_info = {}
    bad_clients = [c for c in clients if c.d["bad"].any()]
    replay_rejected = None
    for i, c in enumerate(bad_clients):                          # (c)(d) requests
        level = "record" if i % 2 == 0 else "client"
        mask = c.d["bad"].copy() if level == "record" else np.ones(len(c.d["y"]), bool)
        rid, nonce = f"{name}-req-{i}", os.urandom(8).hex()
        payload = dict(level=level, n=int(mask.sum()))
        sig = c.sign_request(rid, nonce, payload)
        ok, why = coord.validate(name, c, rid, nonce, payload, sig)
        if i == 0: replay_rejected = (coord.validate(name, c, rid, nonce, payload, sig)[1] == "replay")
        if ok:
            sched.submit(dict(id=rid, client=c, mask=mask, level=level, priority=2 - i, privacy=1.0,
                              model_impact=1.0, n_records=payload["n"], dim=dim))
    infl = InfluenceEstimator(lam); un = SelectiveUnlearner(lam, np.random.default_rng(seed + 3))
    th, th_inf, order, forgotten = th0.copy(), th0.copy(), [], []
    est_norm = 0.0; t0 = time.time()
    while sched.q:                                               # (e)(f) scheduled unlearning
        batch = sched.next_batch(); removed = []
        for r in batch:
            c = r["client"]; Xr, yr = c.d["X"][r["mask"]], c.d["y"][r["mask"]]
            est_norm += float(np.linalg.norm(infl.estimate(th, Htot, n, Xr, yr)))
            removed.append((Xr, yr)); forgotten.append((Xr, yr)); order.append(r["id"])
            if r["level"] == "client": c.d["X"], c.d["y"], c.d["bad"] = c.d["X"][:0], c.d["y"][:0], c.d["bad"][:0]
            else: keep = ~r["mask"]; c.d["X"], c.d["y"], c.d["bad"] = c.d["X"][keep], c.d["y"][keep], c.d["bad"][keep]
        remaining = [c for c in clients if len(c.d["y"]) > 0]
        th, th_i, n = un.unlearn(th, Gtot, Htot, n, removed, remaining, a.calib)
        th_inf = th_i
        st = [c.stats(th) for c in remaining]                    # refresh cache for next batch
        Gtot, Htot = sum(s[0] for s in st), sum(s[1] for s in st)
    t_un = time.time() - t0
    remaining = [c for c in clients if len(c.d["y"]) > 0]
    t0 = time.time(); th_rt = train(remaining, seed2=7); t_rt = time.time() - t0   # baseline only

    fX = np.vstack([f[0] for f in forgotten]); fy = np.concatenate([f[1] for f in forgotten])
    mia = lambda w: auc(-per_loss(w, fX, fy), -per_loss(w, Xte, yte))               # 0.5 = no leakage
    res = dict(channel=name, seed=seed, n_train=sum(len(d["y"]) for d in cd), n_forgotten=len(fy),
        acc_before=acc(th0, Xte, yte), acc_after=acc(th, Xte, yte), acc_retrain=acc(th_rt, Xte, yte),
        acc_influence_only=acc(th_inf, Xte, yte),
        f1_before=f1(th0, Xte, yte), f1_after=f1(th, Xte, yte), f1_retrain=f1(th_rt, Xte, yte),
        forget_acc_before=acc(th0, fX, fy), forget_acc_after=acc(th, fX, fy),
        mia_auc_before=mia(th0), mia_auc_after=mia(th), mia_auc_retrain=mia(th_rt),
        dist_retrain_before=float(np.linalg.norm(th0 - th_rt)),
        dist_retrain_after=float(np.linalg.norm(th - th_rt)),
        t_unlearn_s=t_un, t_retrain_s=t_rt, replay_rejected=replay_rejected, schedule=order)
    for rid in order:                                            # (i)/(9) evidence
        ledger.add(rid, rid.split("-")[-1], name, "v1->v2", dict(
            acc_before=res["acc_before"], acc_after=res["acc_after"],
            model_hash=hashlib.sha256(th.tobytes()).hexdigest()))
    res["ledger_valid"] = ledger.verify()
    if ledger.chain:
        ledger.chain[0]["info"]["acc_after"] = -1.0
        res["tamper_detected"] = not ledger.verify()
        ledger.chain[0]["info"]["acc_after"] = res["acc_after"]
    res["ledger"] = ledger.chain
    return res

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data"); p.add_argument("--out", default="results")
    p.add_argument("--seeds", type=int, default=3); p.add_argument("--clients", type=int, default=5)
    p.add_argument("--bad", type=int, default=2); p.add_argument("--flip", type=float, default=0.35)
    p.add_argument("--rounds", type=int, default=40); p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.5); p.add_argument("--lam", type=float, default=1e-3)
    p.add_argument("--clip", type=float, default=5.0); p.add_argument("--sigma", type=float, default=0.02)
    p.add_argument("--calib", type=int, default=3); p.add_argument("--budget", type=float, default=1e9)
    a = p.parse_args(); os.makedirs(a.out, exist_ok=True)
    rows, ledgers = [], {}
    for ch in ["agriculture", "banking", "healthcare", "iot"]:
        for sd in range(a.seeds):
            r = run_channel(ch, a.data, sd, a); ledgers[f"{ch}-{sd}"] = r.pop("ledger"); rows.append(r)
            print(f"{ch:12s} seed{sd}: before={r['acc_before']:.4f} after={r['acc_after']:.4f} "
                  f"retrain={r['acc_retrain']:.4f} MIA {r['mia_auc_before']:.3f}->{r['mia_auc_after']:.3f}")
    df = pd.DataFrame(rows); df.drop(columns="schedule").to_csv(f"{a.out}/per_seed.csv", index=False)
    num = df.drop(columns=["schedule", "seed"]).groupby("channel").mean(numeric_only=True)
    num["acc_gain"] = num.acc_after - num.acc_before; num.to_csv(f"{a.out}/summary.csv")
    json.dump(ledgers, open(f"{a.out}/audit_ledgers.json", "w"), indent=1)
    print(num[["acc_before", "acc_after", "acc_retrain", "acc_gain", "forget_acc_before",
               "forget_acc_after", "mia_auc_before", "mia_auc_after"]].round(4).to_string())

if __name__ == "__main__": main()
