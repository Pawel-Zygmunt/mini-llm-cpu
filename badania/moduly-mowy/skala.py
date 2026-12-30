"""Etap skali: czy przy trudniejszym języku i większej sieci (144 / 1024 / 10 000 neuronów) powstaje osobny
obszar mowy, gdy wszystkie zadania wchodzą jednym kanałem? Plus warunek oszczędnej (rzadkiej) aktywności.

Tryby:
  python skala.py dane                         -> buduje i sprawdza dane (dane.pt, dane_raport.txt)
  python skala.py bench SIDE K                 -> pomiar szybkości
  python skala.py kalibr SIDE STEPS LR OUT  'nazwa:sp:l1:act,...'   -> jedna sieć na wariant (ziarno 0)
  python skala.py run SIDE STEPS LR OUT LAM LAMA SEEDS CHUNK         -> 4 warunki x ziarna
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

torch.set_float32_matmul_precision("high")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
T, V, NT = 16, 64, 4
GO, BLANK = 62, 63
TASKS = ["jezyk", "liczby", "przestrzen", "sekwencja"]
# ---- słownik języka (ids 0..61); inne zadania używają TYCH SAMYCH ids od 0 (wspólne wejście) ----
THE, THAT, NEAR, DOT = 0, 1, 2, 3
ADJ = list(range(4, 10)); NSG = list(range(10, 22)); NPL = list(range(22, 34))
IVSG = list(range(34, 42)); IVPL = list(range(42, 50)); TVSG = list(range(50, 56)); TVPL = list(range(56, 62))
MOVE = {8: -1, 9: 1, 10: 4}  # przestrzeń: ruchy L, P, NAPRZECIW (ids 8-10, czyli te same co rzeczowniki/cyfry)
NAZWY = (["THE", "THAT", "NEAR", "."] + [f"adj{i}" for i in range(6)] + [f"n{i}" for i in range(12)] +
         [f"n{i}S" for i in range(12)] + [f"iv{i}S" for i in range(8)] + [f"iv{i}" for i in range(8)] +
         [f"tv{i}S" for i in range(6)] + [f"tv{i}" for i in range(6)] + ["GO", "_"])


# =============================== DANE ===============================
def fraza(rng, depth):
    """Fraza rzeczownikowa. Zwraca tokeny, liczbę głowy (0 poj., 1 mn.), lemat, liczby rzeczowników wtrąconych."""
    num = int(rng.integers(2)); lem = int(rng.integers(12))
    t = [THE]
    if rng.random() < 0.4: t.append(ADJ[rng.integers(6)])
    t.append((NPL if num else NSG)[lem])
    attr = []
    if depth > 0:
        r = rng.random()
        if r < 0.25:
            pass
        elif r < 0.5:  # przyimek: near NP
            t2, n2, _, a2 = fraza(rng, depth - 1); t += [NEAR] + t2; attr += [n2] + a2
        elif r < 0.75:  # wtrącenie podmiotowe: that TV NP  (TV zgadza się z głową)
            tv = (TVPL if num else TVSG)[rng.integers(6)]
            t2, n2, _, a2 = fraza(rng, depth - 1); t += [THAT, tv] + t2; attr += [n2] + a2
        else:  # wtrącenie dopełnieniowe: that NP TV  (TV zgadza się z wtrąconym NP)
            t2, n2, _, a2 = fraza(rng, depth - 1)
            tv = (TVPL if n2 else TVSG)[rng.integers(6)]
            t += [THAT] + t2 + [tv]; attr += [n2] + a2
    return t, num, lem, attr


def zdanie(rng, min_depth=0):
    depth = int(rng.choice([0, 1, 2], p=[0.15, 0.45, 0.40]))
    depth = max(depth, min_depth)
    while True:
        t, num, lem, attr = fraza(rng, depth)
        if len(attr) >= min_depth: break
    vl = int(rng.integers(8))
    mv = (IVPL if num else IVSG)[vl]
    s = t + [mv, DOT]
    return s, num, lem, vl, attr, len(t) - 1  # pozycja wejścia, po której pada czasownik główny


def sprawdz_zgodnosc(s):
    """Niezależny parser (stos) sprawdzający, czy WSZYSTKIE czasowniki w zdaniu zgadzają się liczbą."""
    i = 0

    def np_(i):
        assert s[i] == THE; i += 1
        if s[i] in ADJ: i += 1
        assert s[i] in NSG + NPL; num = s[i] in NPL; i += 1
        if s[i] == NEAR:
            i, _ = np_(i + 1)
        elif s[i] == THAT:
            if s[i + 1] in TVSG + TVPL:  # podmiotowe
                assert (s[i + 1] in TVPL) == num, "TV podmiotowe"; i, _ = np_(i + 2)
            else:
                i, n2 = np_(i + 1); assert (s[i] in TVPL) == n2, "TV dopełnieniowe"; i += 1
        return i, num
    i, num = np_(0)
    assert (s[i] in IVPL) == num and s[i] in IVSG + IVPL, "czasownik główny"
    assert s[i + 1] == DOT and len(s) == i + 2
    return True


def pula_jezyk(rng, n, pary, min_depth):
    X, Y, M, E, lab, att = [], [], [], [], [], []
    seen = set()
    while len(X) < n:
        s, num, lem, vl, attr, vpos = zdanie(rng, min_depth)
        if (lem, vl) not in pary: continue
        key = tuple(s)
        if key in seen: continue
        seen.add(key)
        x = np.full(T, BLANK); y = np.full(T, BLANK); m = np.zeros(T); e = np.zeros(T)
        L = len(s); assert L - 1 <= T
        x[:L - 1] = s[:-1]; y[:L - 1] = s[1:]; m[:L - 1] = 1; e[vpos] = 1
        X.append(x); Y.append(y); M.append(m); E.append(e); lab.append(num); att.append(int(any(a != num for a in attr)))
    return [np.array(a) for a in (X, Y, M, E, lab, att)], seen


def pula_prosta(rng, n, combos, make):
    X, Y, M, E = [], [], [], []
    for _ in range(n):
        c = combos[rng.integers(len(combos))]
        x, y, m, e = make(rng, c)
        X.append(x); Y.append(y); M.append(m); E.append(e)
    z = np.zeros(n, dtype=int)
    return [np.array(a) for a in (X, Y, M, E)] + [z, z]


def mk_liczby(rng, c):
    """c = (a, b, d, wzorce przerw dozwolone w tej puli)."""
    a, b, wz = c; k = wz[rng.integers(len(wz))]
    s = [a] + [BLANK] * k[0] + [b] + [BLANK] * k[1] + [GO]
    x = np.full(T, BLANK); y = np.full(T, BLANK); m = np.zeros(T)
    x[:len(s)] = s; y[len(s) - 1] = (a + b) % 10; m[len(s) - 1] = 1
    return x, y, m, m.copy()


def mk_przestrzen(rng, c):
    p, moves = c[0], c[1:]; k = rng.integers(0, 3)
    s = [p] + list(moves) + [BLANK] * k + [GO]
    x = np.full(T, BLANK); y = np.full(T, BLANK); m = np.zeros(T)
    x[:len(s)] = s; y[len(s) - 1] = (p + sum(MOVE[mv] for mv in moves)) % 8; m[len(s) - 1] = 1
    return x, y, m, m.copy()


def mk_sekw(rng, c):
    k = rng.integers(0, 3)
    s = list(c) + [BLANK] * k + [GO, BLANK, BLANK, BLANK]; g = 4 + k
    x = np.full(T, BLANK); y = np.full(T, BLANK); m = np.zeros(T)
    x[:len(s)] = s
    for j in range(4): y[g + j] = c[3 - j]; m[g + j] = 1
    return x, y, m, m.copy()


def zbuduj_dane(path="dane.pt", n_train=200000, n_test=2000):
    rng = np.random.default_rng(0)
    rap = []
    # język: odkładamy 16 z 96 par (podmiot-lemat, czasownik-lemat), zbalansowane po lematach
    wszystkie = [(l, v) for l in range(12) for v in range(8)]
    odl = set()
    perm = rng.permutation(12)
    for i, l in enumerate(perm[:8]): odl.add((int(l), int(i % 8)))
    for i, l in enumerate(perm[4:12]): odl.add((int(l), int((i + 3) % 8)))
    tr_pary = set(wszystkie) - odl
    trL, seen_tr = pula_jezyk(rng, n_train, tr_pary, 0)
    teL, seen_te = pula_jezyk(rng, n_test, odl, 1)
    for s in list(seen_tr)[:20000]: sprawdz_zgodnosc(list(s))
    for s in seen_te: sprawdz_zgodnosc(list(s))
    rap.append(f"JĘZYK: trening {len(seen_tr)} unikalnych zdań, test {len(seen_te)} (odłożone pary podmiot-czasownik: {len(odl)}/96)")
    rap.append(f"  część wspólna trening/test: {len(seen_tr & seen_te)} zdań; parser sprawdził 20000+{len(seen_te)} zdań: 0 błędów zgodności")
    rap.append(f"  test: liczba mnoga {teL[4].mean():.2f}, z atraktorem (wtrącony rzeczownik o innej liczbie) {teL[5].mean():.2f}")
    rap.append(f"  trening: liczba mnoga {trL[4].mean():.2f}, z atraktorem {trL[5].mean():.2f}, średnia długość {trL[2].sum(1).mean():.1f}")
    out = {"jezyk": (trL, teL)}
    # liczby: (a+b+c) mod 10; test = wszystkie trójki, ale 3 z 27 wzorców przerw nigdy nie widziane w treningu
    # (wersja z odłożonymi trójkami dawała „loterię” 6-99% przy tych samych ustawieniach; zmiana przed wynikami głównymi)
    import itertools
    wz = list(itertools.product(range(4), repeat=2)); pw = rng.permutation(16)
    wz_te = [wz[i] for i in pw[:3]]; wz_tr = [wz[i] for i in pw[3:]]
    trip = [(a, b) for a in range(10) for b in range(10)]
    out["liczby"] = (pula_prosta(rng, 50000, [t + (wz_tr,) for t in trip], mk_liczby),
                     pula_prosta(rng, 1000, [t + (wz_te,) for t in trip], mk_liczby))
    rap.append(f"LICZBY: odłożone wzorce przerw {wz_te}")
    # przestrzeń: start + 2-4 ruchy, odłożone 10% kombinacji
    comb = [(p,) + mv for p in range(8) for L in (2, 3, 4) for mv in itertools.product([8, 9, 10], repeat=L)]
    pr = rng.permutation(len(comb)); nte = len(comb) // 10
    out["przestrzen"] = (pula_prosta(rng, 50000, [comb[i] for i in pr[nte:]], mk_przestrzen),
                         pula_prosta(rng, 1000, [comb[i] for i in pr[:nte]], mk_przestrzen))
    # sekwencja: odwróć 4 symbole z 8, odłożone 10%
    sq = list(itertools.product(range(8), repeat=4)); pr = rng.permutation(len(sq)); nte = len(sq) // 10
    out["sekwencja"] = (pula_prosta(rng, 50000, [sq[i] for i in pr[nte:]], mk_sekw),
                        pula_prosta(rng, 1000, [sq[i] for i in pr[:nte]], mk_sekw))
    for t in TASKS[1:]:
        tr, te = out[t]
        a = {r.tobytes() for r in tr[0]}; b = {r.tobytes() for r in te[0]}
        ytr = tr[1][tr[3].astype(bool)]
        cnt = np.bincount(ytr, minlength=10)[:10]
        rap.append(f"{t.upper()}: unikalnych wejść trening {len(a)}, test {len(b)}, wspólnych {len(a & b)}; "
                   f"rozkład odpowiedzi (trening) min/max udział {cnt[cnt > 0].min() / cnt.sum():.3f}/{cnt.max() / cnt.sum():.3f}")
        assert len(a & b) == 0
    assert len(seen_tr & seen_te) == 0
    rap.append("Przykłady zdań testowych:")
    for i in range(5):
        x = teL[0][i]; L = int(teL[2][i].sum())
        rap.append("  " + " ".join(NAZWY[t] for t in x[:L]) + "  -> " + NAZWY[teL[1][i][L - 1]] +
                   f"   [czasownik główny po pozycji {int(np.argmax(teL[3][i]))}, mnoga={teL[4][i]}, atraktor={teL[5][i]}]")
    torch.save({k: tuple(tuple(torch.as_tensor(a) for a in part) for part in v) for k, v in out.items()}, path)
    open("dane_raport.txt", "w").write("\n".join(rap) + "\n")
    print("\n".join(rap))


def zaladuj(path=None):
    d = torch.load(path or os.environ.get("DANE", "dane.pt"))
    return {k: tuple(tuple((a.float() if a.is_floating_point() else a).to(DEV) for a in part) for part in v) for k, v in d.items()}


def zloz(d, split, idxs):
    """idxs: lista 4 tensorów indeksów (po jednym na zadanie). Zwraca X,Y,M,E,lab,att,task (B,...)."""
    parts = [[d[t][split][j][idxs[i]] for j in range(6)] for i, t in enumerate(TASKS)]
    out = [torch.cat([p[j] for p in parts]) for j in range(6)]
    task = torch.cat([torch.full((len(idxs[i]),), i, device=DEV) for i in range(NT)])
    return out + [task]


def test_batch(d, n_lang=2000, n_other=1000):
    idxs = [torch.arange(min(n_lang if i == 0 else n_other, len(d[t][1][0])), device=DEV) for i, t in enumerate(TASKS)]
    return zloz(d, 1, idxs)


# =============================== SIEĆ (K sieci naraz) ===============================
def siatka(side):
    g = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), -1).reshape(-1, 2).astype(np.float32)
    return g


class Sieci:
    def __init__(self, K, side, seeds):
        N = side * side; self.K, self.N, self.side = K, N, side
        g = siatka(side); self.coords = g
        gt = torch.tensor(g, device=DEV)
        D = torch.cdist(gt, gt)
        mean = D.sum() / (N * N - N)
        self.D = D / mean
        c = (side - 1) / 2
        self.din = torch.cdist(gt, torch.tensor([[0.0, c]], device=DEV))[:, 0] / mean    # ucho u góry
        self.dout = torch.cdist(gt, torch.tensor([[side - 1.0, c]], device=DEV))[:, 0] / mean  # usta u dołu
        Win, Wrec, Wout, bin_, bout = [], [], [], [], []
        for s in seeds:
            gen = torch.Generator(device="cpu").manual_seed(int(s))
            a = 1 / math.sqrt(V + NT); b = 1 / math.sqrt(N)
            Win.append((torch.rand(V + NT, N, generator=gen) * 2 - 1) * a)
            bin_.append((torch.rand(N, generator=gen) * 2 - 1) * a)
            Wrec.append(torch.randn(N, N, generator=gen) * 0.5 / math.sqrt(N))
            Wout.append((torch.rand(N, V, generator=gen) * 2 - 1) * b)
            bout.append((torch.rand(V, generator=gen) * 2 - 1) * b)
        mk = lambda L: torch.stack(L).to(DEV).requires_grad_(True)
        self.Win, self.bin, self.Wrec, self.Wout, self.bout = mk(Win), mk(bin_), mk(Wrec), mk(Wout), mk(bout)
        self.params = [self.Win, self.bin, self.Wrec, self.Wout, self.bout]

    def forward(self, X, task, lesion=None, keep_h=False, ks=None):
        """X: (K,B,T) lub (B,T) (wspólne). lesion: (K,N) maska 0/1."""
        Win, bin_, Wrec, Wout, bout = self.params if ks is None else [p[ks] for p in self.params]
        K = Win.shape[0]; N = self.N
        if X.dim() == 2: X = X.unsqueeze(0).expand(K, -1, -1)
        base = torch.arange(K, device=DEV)[:, None, None] * (V + NT)
        Wf = Win.reshape(-1, N)
        cue = Wf[(base[:, :, 0] + V + task[None, :])]  # K,B,N
        inp = Wf[base + X] + (cue + bin_[:, None, :])[:, :, None, :]
        h = torch.zeros(K, X.shape[1], N, device=DEV); hs = []
        WT = Wrec.transpose(1, 2)
        les = None if lesion is None else lesion[:, None, :]
        for t in range(T):
            h = torch.tanh(inp[:, :, t] + torch.bmm(h, WT))
            if les is not None: h = h * les
            if keep_h: h.retain_grad()
            hs.append(h)
        H = torch.stack(hs, 2)
        logits = torch.einsum("kbtn,knv->kbtv", H, Wout) + bout[:, None, None, :]
        return logits, H, hs

    def kary(self, lam_sp, lam_l1):
        Wa, Ia, Oa = self.Wrec.abs(), self.Win.abs(), self.Wout.abs()
        sp = (Wa * self.D).sum((1, 2)) + (Ia[:, :V] * self.din).sum((1, 2)) + Ia[:, V:].sum((1, 2)) + \
             (Oa * self.dout[:, None]).sum((1, 2))
        l1 = Wa.sum((1, 2)) + Ia.sum((1, 2)) + Oa.sum((1, 2))
        return lam_sp * sp + lam_l1 * l1


def straty(logits, Y, M, task):
    K = logits.shape[0]
    ce = F.cross_entropy(logits.reshape(-1, V), Y.expand(K, -1, -1).reshape(-1), reduction="none").reshape(Y.expand(K, -1, -1).shape)
    out = []
    for t in range(NT):
        r = task == t
        out.append((ce[:, r] * M[r]).sum((1, 2)) / M[r].sum())
    return torch.stack(out, 1)  # K,4


IVSG_t = None


def dokladnosc(logits, Y, E, lab, att, task):
    """Język: masa prawdopodobieństwa na czasownikach głównych dobrej liczby > złej. Inne: argmax na pozycjach oceny."""
    global IVSG_t
    K = logits.shape[0]
    acc = torch.zeros(K, NT + 1, device=DEV)
    r = task == 0
    pos = E[r].argmax(1)
    lg = logits[:, r][:, torch.arange(r.sum(), device=DEV), pos]  # K,b,V
    p = lg.softmax(-1)
    sg = p[..., 34:42].sum(-1); pl = p[..., 42:50].sum(-1)
    ok = torch.where(lab[r][None] == 1, pl > sg, sg > pl).float()
    acc[:, 0] = ok.mean(1)
    a = att[r].bool()
    acc[:, NT] = ok[:, a].mean(1) if a.any() else 0
    pred = logits.argmax(-1)
    for t in range(1, NT):
        rr = task == t
        e = E[rr].bool()
        acc[:, t] = (pred[:, rr][:, e] == Y[rr][e][None]).float().mean(1)
    return acc  # K,5 (ostatnia: język z atraktorem)


# =============================== TRENING ===============================
def trenuj(side, steps, lr, specs, d, n_per=64, log_every=2000, tag=""):
    """specs: lista (nazwa, seed, lam_sp, lam_l1, lam_act)."""
    K = len(specs)
    seeds = [s[1] for s in specs]
    net = Sieci(K, side, seeds)
    lam_sp = torch.tensor([s[2] for s in specs], device=DEV)
    lam_l1 = torch.tensor([s[3] for s in specs], device=DEV)
    lam_a = torch.tensor([s[4] for s in specs], device=DEV)
    opt = torch.optim.Adam(net.params, lr=lr)
    useeds = sorted(set(seeds)); sidx = torch.tensor([useeds.index(s) for s in seeds], device=DEV)
    gens = [torch.Generator(device=DEV).manual_seed(1000 + s) for s in useeds]
    sizes = [len(d[t][0][0]) for t in TASKS]
    tb = test_batch(d, 500, 300)
    t0 = time.time()
    for step in range(steps + 1):
        Xs, rest = [], None
        for g in gens:
            idxs = [torch.randint(0, sizes[i], (n_per,), device=DEV, generator=g) for i in range(NT)]
            X, Y, M, E, lab, att, task = zloz(d, 0, idxs)
            Xs.append((X, Y, M))
        Xk = torch.stack([x[0] for x in Xs])[sidx]
        Yk = torch.stack([x[1] for x in Xs])[sidx]
        Mk = torch.stack([x[2] for x in Xs])[sidx].float()
        logits, H, _ = net.forward(Xk, task)
        ce = F.cross_entropy(logits.reshape(-1, V), Yk.reshape(-1), reduction="none").reshape(Yk.shape)
        L_t = torch.stack([(ce[:, task == t] * Mk[:, task == t]).sum((1, 2)) / Mk[:, task == t].sum((1, 2)) for t in range(NT)], 1)
        act = H.abs().mean((1, 2, 3))
        loss_k = L_t.mean(1) + net.kary(lam_sp, lam_l1) + lam_a * act
        opt.zero_grad(set_to_none=True)
        loss_k.sum().backward()
        with torch.no_grad():  # przycinanie gradientu osobno dla każdej sieci (norma 1)
            nrm = torch.sqrt(sum((p.grad ** 2).flatten(1).sum(1) for p in net.params))
            sc = (1.0 / (nrm + 1e-6)).clamp(max=1.0)
            for p in net.params: p.grad.mul_(sc.view(-1, *[1] * (p.dim() - 1)))
        opt.step()
        if step % log_every == 0 or step == steps:
            with torch.no_grad():
                X, Y, M, E, lab, att, task_te = tb
                acc = torch.cat([dokladnosc(net.forward(X, task_te, ks=slice(i, i + 8))[0], Y, E, lab, att, task_te)
                                 for i in range(0, K, 8)])
            print(f"{tag} krok {step} {time.time() - t0:.0f}s " + " | ".join(
                f"{specs[k][0]}/{specs[k][1]}: " + " ".join(f"{a:.2f}" for a in acc[k].tolist()) for k in range(K)), flush=True)
    return net


# =============================== ANALIZA ===============================
@torch.no_grad()
def ocena(net, k, tb, lesion=None):
    X, Y, M, E, lab, att, task = tb
    accs, ls = [], []
    for i in range(0, len(X), 2500):
        sl = slice(i, i + 2500)
        lg, H, _ = net.forward(X[sl], task[sl], lesion=lesion, ks=slice(k, k + 1))
        ls.append(lg)
    lg = torch.cat(ls, 1)
    acc = dokladnosc(lg, Y, E, lab, att, task)[0]
    L = straty(lg, Y, M.float(), task)[0]
    return acc.cpu().numpy(), L.cpu().numpy()


def atrybucja(net, k, tb):
    """Ważność neuronu ≈ przewidywany wzrost straty po jego wyłączeniu: -sum_t h_t * dL/dh_t (pierwszy rząd)."""
    X, Y, M, E, lab, att, task = tb
    imp = np.zeros((net.N, NT))
    for t in range(NT):
        r = torch.nonzero(task == t)[:, 0][:600]
        lg, H, hs = net.forward(X[r], task[r], keep_h=True, ks=slice(k, k + 1))
        ce = F.cross_entropy(lg[0].reshape(-1, V), Y[r].reshape(-1), reduction="none").reshape(Y[r].shape)
        L = (ce * M[r]).sum() / M[r].sum()
        L.backward()
        s = sum((h * h.grad).sum((0, 1)) for h in hs)
        imp[:, t] = (-s).detach().cpu().numpy()
        net.Win.grad = net.bin.grad = net.Wrec.grad = net.Wout.grad = net.bout.grad = None
    return imp


def analizuj(net, k, tb, n_val=100):
    N, side = net.N, net.side
    rng = np.random.default_rng(k)
    acc0, L0 = ocena(net, k, tb)
    imp = atrybucja(net, k, tb)
    # walidacja: atrybucja vs prawdziwe wyłączanie pojedynczych neuronów
    def spearmanr(a, b):
        ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return (np.corrcoef(ra, rb)[0, 1],)
    us = rng.choice(N, min(n_val, N), replace=False)
    real = np.zeros((len(us), NT))
    for i, u in enumerate(us):
        les = torch.ones(1, N, device=DEV); les[0, u] = 0
        real[i] = ocena(net, k, tb, les)[1] - L0
    rho = [float(spearmanr(imp[us, t], real[:, t])[0]) for t in range(NT)]
    impn = imp.clip(0) / np.clip(imp.clip(0).sum(0, keepdims=True), 1e-12, None)
    Kg = int(math.ceil(0.14 * N))
    groups = [np.argsort(-impn[:, t])[:Kg] for t in range(NT)]
    Mx = np.zeros((NT, NT))
    for g in range(NT):
        les = torch.ones(1, N, device=DEV); les[0, groups[g]] = 0
        Mx[g] = (acc0[:NT] - ocena(net, k, tb, les)[0][:NT]) * 100
    Mr = []
    for _ in range(5):
        les = torch.ones(1, N, device=DEV); les[0, rng.choice(N, Kg, replace=False)] = 0
        Mr.append((acc0[:NT] - ocena(net, k, tb, les)[0][:NT]) * 100)
    spec = [Mx[t, t] - np.mean([Mx[t, j] for j in range(NT) if j != t]) for t in range(NT)]
    C = net.coords

    def md(ix):
        ix = ix if len(ix) <= 400 else rng.choice(ix, 400, replace=False)
        dd = np.sqrt(((C[ix][:, None] - C[ix][None]) ** 2).sum(-1)); return dd[np.triu_indices(len(ix), 1)].mean()
    rd = np.mean([md(rng.choice(N, Kg, replace=False)) for _ in range(20)])
    compact = [md(g) / rd for g in groups]
    jac = [[len(set(groups[a]) & set(groups[b])) / len(set(groups[a]) | set(groups[b])) for b in range(NT)] for a in range(NT)]
    # mapy łat (10x10 położeń, bok łaty = side/4 -> ~6% neuronów)
    p = max(2, round(side / 4)); posn = np.round(np.linspace(0, side - p, 10)).astype(int)
    drops = np.zeros((10, 10, NT))
    for i, a in enumerate(posn):
        for j, b in enumerate(posn):
            les = torch.ones(side, side, device=DEV); les[a:a + p, b:b + p] = 0
            drops[i, j] = (acc0[:NT] - ocena(net, k, tb, les.reshape(1, -1))[0][:NT]) * 100
    w = np.unravel_index(np.argmax(drops[..., 0]), drops.shape[:2])
    patch_sel = float(drops[w][0] - drops[w][1:].mean())
    # rzadkość aktywności na danych testowych
    with torch.no_grad():
        X, Y, M, E, lab, att, task = tb
        frac, mabs, ever = [], [], []
        for t in range(NT):
            r = torch.nonzero(task == t)[:, 0][:500]
            _, H, _ = net.forward(X[r], task[r], ks=slice(k, k + 1))
            frac.append(float((H.abs() > 0.1).float().mean()))
            mabs.append(float(H.abs().mean()))
            ever.append(float((H.abs() > 0.1).any(2).float().mean()))
    Wa = net.Wrec[k].detach().abs()
    spec = [float(x) for x in spec]; compact = [float(x) for x in compact]
    return dict(acc=acc0.tolist(), M=Mx.tolist(), M_losowe=np.mean(Mr, 0).tolist(), spec=spec, compact=compact,
                jaccard=jac, rho_atryb=rho, patch_drops=drops.tolist(), patch_sel=patch_sel, Kg=Kg,
                aktywne_frac=frac, aktywnosc_srednia=mabs, aktywne_w_zdaniu=ever,
                dlugosc_kabli=float((Wa * net.D).sum() / Wa.sum()), frac_slabe=float((Wa < 0.01 / math.sqrt(N / 144)).float().mean()),
                imp=impn.astype(np.float32).tolist() if N <= 1024 else None, groups=[g.tolist() for g in groups])


def zapisz(net, k, out, name, res):
    json.dump(res, open(f"{out}/{name}.json", "w"), default=lambda o: o.item() if hasattr(o, "item") else o.tolist())
    torch.save({n: p[k].detach().half().cpu() for n, p in zip(["Win", "bin", "Wrec", "Wout", "bout"], net.params)}, f"{out}/{name}.pt")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "dane":
        zbuduj_dane()
    elif mode == "bench":
        side, K = int(sys.argv[2]), int(sys.argv[3])
        d = zaladuj()
        trenuj(side, 100, 1e-3, [("b", s, 0, 0, 0) for s in range(K)], d, log_every=50)
    elif mode == "kalibr":
        side, steps, lr, out = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
        specs = []
        for item in sys.argv[6].split(","):
            n, a, b, c = item.split(":"); specs.append((n, 0, float(a), float(b), float(c)))
        os.makedirs(out, exist_ok=True)
        d = zaladuj(); tb = test_batch(d)
        net = trenuj(side, steps, lr, specs, d, tag=f"[{side}]")
        res = {}
        for k, s in enumerate(specs):
            acc, _ = ocena(net, k, tb)
            X, Y, M, E, lab, att, task = tb
            with torch.no_grad():
                _, H, _ = net.forward(X[:1500], task[:1500], ks=slice(k, k + 1))
            res[s[0]] = dict(spec=s, acc=acc.round(4).tolist(), aktywne=float((H.abs() > 0.1).float().mean()))
            print(s[0], res[s[0]], flush=True)
        json.dump(res, open(f"{out}/kalibracja_{side}.json", "w"), indent=1)
        print("KONIEC")
    elif mode == "run":
        side, steps, lr, out = int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
        lam, lama, nseeds, chunk = float(sys.argv[6]), float(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9])
        os.makedirs(out, exist_ok=True)
        d = zaladuj(); tb = test_batch(d)
        conds = [("brak", 0, 0, 0), ("L1", 0, lam, 0), ("przestrzen", lam, 0, 0), ("przestrzen_rzadka", lam, 0, lama)]
        specs = [(c[0], s, c[1], c[2], c[3]) for s in range(1, nseeds + 1) for c in conds]
        specs = [s for s in specs if not os.path.exists(f"{out}/{s[0]}_{s[1]}.json")]
        for i in range(0, len(specs), chunk):
            part = specs[i:i + chunk]
            net = trenuj(side, steps, lr, part, d, tag=f"[{side}]")
            for k, s in enumerate(part):
                t0 = time.time()
                r = analizuj(net, k, tb); r.update(cond=s[0], seed=s[1], lam_sp=s[2], lam_l1=s[3], lam_act=s[4],
                                                    side=side, steps=steps, lr=lr)
                zapisz(net, k, out, f"{s[0]}_{s[1]}", r)
                print(f"ANALIZA {s[0]}_{s[1]} ({time.time() - t0:.0f}s) acc", np.round(r["acc"], 3), "spec", np.round(r["spec"], 1),
                      "zwart", np.round(r["compact"], 2), "łata", round(r["patch_sel"], 1), "aktywne", np.round(r["aktywne_frac"], 3),
                      "rho", np.round(r["rho_atryb"], 2), flush=True)
            del net; torch.cuda.empty_cache()
        print("KONIEC")
