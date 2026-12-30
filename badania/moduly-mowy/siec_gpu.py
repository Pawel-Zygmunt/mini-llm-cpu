"""Mały dowód: czy koszt połączeń w przestrzeni tworzy osobny „obszar mowy” w sieci uczącej się 4 zadań."""
import json, math, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.set_num_threads(1)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.set_default_device(DEV)
T = 12
# ---------------- słownik ----------------
DIG = list(range(0, 10))
POS = list(range(10, 18))
SYM = list(range(18, 26))
THE, BIG, SMALL, THAT, DOT = 26, 27, 28, 29, 30
N_SG, N_PL = [31, 32, 33], [34, 35, 36]
V_SG, V_PL = [37, 38, 39], [40, 41, 42]
GO, BLANK = 43, 44
V = 45
NTASK = 4
TASKS = ["jezyk", "liczby", "przestrzen", "sekwencja"]


def gen_lang(rng, n, rel_only=False):
    """Zwraca x, y, maska straty, maska oceny (pozycja czasownika głównego), oczekiwana liczba."""
    x = np.full((n, T), BLANK); y = np.full((n, T), BLANK)
    m = np.zeros((n, T)); em = np.zeros((n, T)); num = np.zeros(n, dtype=int)
    for i in range(n):
        n1 = rng.integers(2)
        s = [THE]
        if rng.random() < 0.5: s.append(rng.choice([BIG, SMALL]))
        s.append(rng.choice(N_PL if n1 else N_SG))
        rel = rel_only or rng.random() < 0.7
        if rel:
            n2 = rng.integers(2)
            s += [THAT, THE]
            if rng.random() < 0.3: s.append(rng.choice([BIG, SMALL]))
            s.append(rng.choice(N_PL if n2 else N_SG))
            s.append(rng.choice(V_PL if n2 else V_SG))
        vpos = len(s)
        s.append(rng.choice(V_PL if n1 else V_SG))
        s.append(DOT)
        L = len(s)
        x[i, :L - 1] = s[:-1]; y[i, :L - 1] = s[1:]; m[i, :L - 1] = 1
        if rel:
            em[i, vpos - 1] = 1  # wejście przed czasownikiem głównym
        num[i] = n1
    return x, y, m, em, num


def gen_num(rng, n):
    x = np.full((n, T), BLANK); y = np.full((n, T), BLANK); m = np.zeros((n, T))
    for i in range(n):
        d1, d2 = rng.integers(10), rng.integers(10)
        k1, k2 = rng.integers(0, 4), rng.integers(0, 4)
        s = [d1] + [BLANK] * k1 + [d2] + [BLANK] * k2 + [GO]
        x[i, :len(s)] = s; y[i, len(s) - 1] = (d1 + d2) % 10; m[i, len(s) - 1] = 1
    return x, y, m, m.copy()


def gen_space(rng, n):
    x = np.full((n, T), BLANK); y = np.full((n, T), BLANK); m = np.zeros((n, T))
    for i in range(n):
        p = rng.integers(8); k = rng.integers(1, 7)
        s = [POS[p]] + [BLANK] * k + [GO]
        x[i, :len(s)] = s; y[i, len(s) - 1] = POS[(p + 4) % 8]; m[i, len(s) - 1] = 1
    return x, y, m, m.copy()


def gen_seq(rng, n):
    x = np.full((n, T), BLANK); y = np.full((n, T), BLANK); m = np.zeros((n, T))
    for i in range(n):
        a = rng.integers(8, size=3); k = rng.integers(0, 3)
        s = [SYM[j] for j in a] + [BLANK] * k + [GO, BLANK, BLANK]
        g = 3 + k
        x[i, :len(s)] = s
        for j in range(3):
            y[i, g + j] = SYM[a[2 - j]]; m[i, g + j] = 1
    return x, y, m, m.copy()


def batch(rng, n_per, eval_mode=False):
    out = []
    for t in range(NTASK):
        if t == 0:
            x, y, m, em, num = gen_lang(rng, n_per, rel_only=eval_mode)
            out.append((x, y, m, em, num))
        else:
            x, y, m, em = [gen_num, gen_space, gen_seq][t - 1](rng, n_per)
            out.append((x, y, m, em, None))
    return out


def to_input(x, t):
    xt = torch.as_tensor(x, dtype=torch.long)
    oh = F.one_hot(xt, V).float()
    cue = torch.zeros(*xt.shape, NTASK); cue[..., t] = 1
    return torch.cat([oh, cue], -1)


class RNN(nn.Module):
    def __init__(self, side=12):
        super().__init__()
        self.N = side * side
        g = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), -1).reshape(-1, 2)
        D = np.sqrt(((g[:, None] - g[None]) ** 2).sum(-1))
        self.register_buffer("D", torch.tensor(D / D[D > 0].mean(), dtype=torch.float32))
        self.coords = g
        self.Win = nn.Linear(V + NTASK, self.N)
        self.Wrec = nn.Parameter(torch.randn(self.N, self.N) * 0.5 / math.sqrt(self.N))
        self.Wout = nn.Linear(self.N, V)

    def forward(self, inp, lesion=None):
        B = inp.shape[0]
        h = torch.zeros(B, self.N)
        mask = None if lesion is None else lesion
        outs = []
        for t in range(inp.shape[1]):
            h = torch.tanh(self.Win(inp[:, t]) + h @ self.Wrec.T)
            if mask is not None: h = h * mask
            outs.append(self.Wout(h))
        return torch.stack(outs, 1)


def task_loss(model, data, lesion=None):
    losses = []
    for t, (x, y, m, em, num) in enumerate(data):
        logits = model(to_input(x, t), lesion)
        ce = F.cross_entropy(logits.reshape(-1, V), torch.as_tensor(y).long().reshape(-1), reduction="none")
        mm = torch.as_tensor(m, dtype=torch.float32).reshape(-1)
        losses.append((ce * mm).sum() / mm.sum())
    return losses


@torch.no_grad()
def evaluate(model, data, lesion=None):
    accs, losses = [], []
    for t, (x, y, m, em, num) in enumerate(data):
        logits = model(to_input(x, t), lesion)
        yy = torch.as_tensor(y).long()
        mm = torch.as_tensor(m, dtype=torch.float32)
        ce = F.cross_entropy(logits.reshape(-1, V), yy.reshape(-1), reduction="none").reshape(yy.shape)
        losses.append(float((ce * mm).sum() / mm.sum()))
        pred = logits.argmax(-1)
        emt = torch.as_tensor(em).bool()
        if t == 0:
            p = pred[emt]  # jedna pozycja na zdanie (tylko zdania z wtrąceniem)
            nn_ = torch.as_tensor(num)
            ok = torch.where(nn_ == 1, torch.isin(p, torch.tensor(V_PL)), torch.isin(p, torch.tensor(V_SG)))
            accs.append(float(ok.float().mean()))
        else:
            accs.append(float((pred[emt] == yy[emt]).float().mean()))
    return np.array(accs), np.array(losses)


def train(cond, lam, seed, steps, n_per=64, log=False):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = RNN()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for s in range(steps):
        data = batch(rng, n_per)
        L = sum(task_loss(model, data)) / NTASK
        W = model.Wrec.abs()
        if cond == "L1": L = L + lam * W.sum()
        elif cond == "przestrzen": L = L + lam * (W * model.D).sum()
        opt.zero_grad(); L.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if log and s % 500 == 0:
            print(s, float(L), flush=True)
    return model


def modularity_q(W):
    """Modularność Newmana grafu |W| (symetryzacja) z podziałem spektralnym rekurencyjnym na 2."""
    A = np.abs(W); A = (A + A.T) / 2; np.fill_diagonal(A, 0)
    k = A.sum(1); m2 = k.sum()
    B = A - np.outer(k, k) / m2
    comm = np.zeros(len(A), dtype=int)
    stack = [np.arange(len(A))]; nxt = 1; groups = []
    while stack:
        idx = stack.pop()
        Bg = B[np.ix_(idx, idx)].copy(); Bg -= np.diag(Bg.sum(1))
        w, v = np.linalg.eigh(Bg)
        if w[-1] < 1e-8 or len(idx) < 4:
            groups.append(idx); continue
        s = np.sign(v[:, -1]); s[s == 0] = 1
        dq = s @ Bg @ s
        if dq <= 1e-8 or s.min() == s.max():
            groups.append(idx); continue
        stack.append(idx[s > 0]); stack.append(idx[s < 0])
    for gi, g in enumerate(groups): comm[g] = gi
    Q = sum(B[np.ix_(g, g)].sum() for g in groups) / m2
    return float(Q), len(groups)


def analyse(model, seed, K=20):
    rng = np.random.default_rng(1000 + seed)
    data = batch(rng, 400, eval_mode=True)
    acc0, loss0 = evaluate(model, data)
    N = model.N
    imp = np.zeros((N, NTASK))
    for u in range(N):
        les = torch.ones(N); les[u] = 0
        _, l = evaluate(model, data, les)
        imp[u] = l - loss0
    impn = imp / np.clip(imp.clip(0).sum(0, keepdims=True), 1e-9, None)
    groups = [np.argsort(-impn[:, t])[:K] for t in range(NTASK)]
    M = np.zeros((NTASK, NTASK))  # wiersz: wyłączona grupa, kolumna: zadanie; spadek dokładności w p.p.
    for g in range(NTASK):
        les = torch.ones(N); les[groups[g]] = 0
        a, _ = evaluate(model, data, les)
        M[g] = (acc0 - a) * 100
    # losowe grupy jako odniesienie
    Mr = []
    for r in range(10):
        les = torch.ones(N); les[rng.choice(N, K, replace=False)] = 0
        a, _ = evaluate(model, data, les); Mr.append((acc0 - a) * 100)
    spec = [M[t, t] - np.mean([M[t, j] for j in range(NTASK) if j != t]) for t in range(NTASK)]
    C = model.coords.astype(float)

    def mean_dist(ix):
        d = np.sqrt(((C[ix][:, None] - C[ix][None]) ** 2).sum(-1))
        return d[np.triu_indices(len(ix), 1)].mean()
    rand_d = np.mean([mean_dist(rng.choice(N, K, replace=False)) for _ in range(200)])
    compact = [mean_dist(g) / rand_d for g in groups]
    jac = [[len(set(groups[a]) & set(groups[b])) / len(set(groups[a]) | set(groups[b])) for b in range(NTASK)] for a in range(NTASK)]
    W = model.Wrec.detach().cpu().numpy()
    Q, ng = modularity_q(W)
    Dn = model.D.cpu().numpy()
    absW = np.abs(W)
    return dict(acc=acc0.tolist(), M=M.tolist(), M_losowe=np.mean(Mr, 0).tolist(), spec=spec, compact=compact,
                jaccard=jac, Q=Q, n_modulow=ng, sumW=float(absW.sum()),
                frac_slabe=float((absW < 0.01).mean()),
                dlugosc_kabli=float((absW * Dn).sum() / absW.sum()), imp=impn.tolist(),
                groups=[g.tolist() for g in groups])


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "pilot":
        steps = int(sys.argv[2])
        res = {}
        for cond, lam in [("brak", 0)] + [("przestrzen", l) for l in [3e-5, 1e-4, 3e-4]] + [("L1", 1e-4)]:
            t0 = time.time(); m = train(cond, lam, 0, steps)
            a, _ = evaluate(m, batch(np.random.default_rng(99), 400, eval_mode=True))
            W = m.Wrec.detach().abs().numpy()
            res[f"{cond}_{lam}"] = dict(acc=a.round(3).tolist(), czas=round(time.time() - t0), slabe=float((W < 0.01).mean()))
            print(cond, lam, res[f"{cond}_{lam}"], flush=True)
        json.dump(res, open("pilot.json", "w"), indent=1)
    elif mode == "run":
        cond, lam, seed, steps = sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
        t0 = time.time(); m = train(cond, lam, seed, steps)
        r = analyse(m, seed); r.update(cond=cond, lam=lam, seed=seed, steps=steps, czas=round(time.time() - t0))
        torch.save(m.state_dict(), f"wyniki/{cond}_{seed}.pt")
        json.dump(r, open(f"wyniki/{cond}_{seed}.json", "w"))
        print(cond, seed, "acc", np.round(r["acc"], 3), "spec", np.round(r["spec"], 1), "compact", np.round(r["compact"], 2), "Q", round(r["Q"], 3), flush=True)
