# TEST 2: nauka nowego słowa z jednego przykładu (szybkie wagi Hebba) vs gradient
import torch, math, json, sys, time
import torch.nn as nn
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
THE, NEAR, DOT, GO = 0, 1, 2, 3
NSG, NPL, IVSG, IVPL = (4, 16), (16, 28), (28, 36), (36, 44)
VK, D = 44, 32

class Net(nn.Module):
    def __init__(s, N, plastic, seed):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        r = lambda *sh: torch.randn(*sh, generator=g)
        s.N, s.plastic = N, plastic
        s.E = nn.Parameter(r(VK, D) / math.sqrt(D))
        s.Win = nn.Parameter(r(D, N) / math.sqrt(D))
        s.W = nn.Parameter(r(N, N) * 0.9 / math.sqrt(N))
        s.b = nn.Parameter(torch.zeros(N))
        s.Wout = nn.Parameter(torch.zeros(N, 2)); s.bout = nn.Parameter(torch.zeros(2))
        if plastic:
            s.alpha = nn.Parameter(r(N, N) * 0.01)
            s.eta_p = nn.Parameter(torch.tensor(-2.0))
    def krok(s, x, h, Hb):
        rec = h @ s.W
        if s.plastic: rec = rec + torch.bmm(h.unsqueeze(1), s.alpha * Hb).squeeze(1)
        hn = torch.tanh(x @ s.Win + rec + s.b)
        if s.plastic:
            eta = torch.sigmoid(s.eta_p)
            Hb = (1 - eta) * Hb + eta * torch.bmm(h.unsqueeze(2), hn.unsqueeze(1))
        return hn, Hb
    def biegnij(s, X, h, Hb):
        for t in range(X.shape[1]): h, Hb = s.krok(X[:, t], h, Hb)
        return h, Hb
    def epizod(s, Xi, Xq):
        B = Xq.shape[0]
        h = torch.zeros(B, s.N, device=Xq.device)
        Hb = torch.zeros(B, s.N, s.N, device=Xq.device) if s.plastic else None
        if Xi is not None: h, Hb = s.biegnij(Xi, h, Hb)
        h = torch.zeros_like(h)                     # RESET stanu: zostają tylko szybkie wagi
        h, Hb = s.biegnij(Xq, h, Hb)
        return h @ s.Wout + s.bout

def losuj(lo_hi, sh, g): return torch.randint(lo_hi[0], lo_hi[1], sh, generator=g, device=DEV)

def generuj(B, nw, g, obce=False):
    num = (torch.argsort(torch.rand(B, nw, generator=g, device=DEV), 1) < nw // 2).long()  # zawsze pół na pół
    nov = torch.randn(B, nw, D, generator=g, device=DEV) / math.sqrt(D)
    order = torch.argsort(torch.rand(B, nw, generator=g, device=DEV), 1)
    verb = torch.where(num == 0, losuj(IVSG, (B, nw), g), losuj(IVPL, (B, nw), g))
    q = torch.randint(0, nw, (B,), generator=g, device=DEV)
    anum = torch.randint(0, 2, (B,), generator=g, device=DEV)
    attr = torch.where(anum == 0, losuj(NSG, (B,), g), losuj(NPL, (B,), g))
    ar = torch.arange(B, device=DEV)
    ext = torch.randn(B, D, generator=g, device=DEV) / math.sqrt(D)
    wq = ext if obce else nov[ar, q]
    return dict(num=num, nov=nov, order=order, verb=verb, q=q, attr=attr, wq=wq, y=num[ar, q], anum=anum)

def wejscia(net, ep):
    E = net.E; B, nw = ep['num'].shape; ar = torch.arange(B, device=DEV)
    parts = []
    for i in range(nw):
        k = ep['order'][:, i]
        parts += [E[THE].expand(B, D), ep['nov'][ar, k], E[ep['verb'][ar, k]], E[DOT].expand(B, D)]
    Xi = torch.stack(parts, 1)
    Xq = torch.stack([E[THE].expand(B, D), ep['wq'], E[NEAR].expand(B, D), E[THE].expand(B, D),
                      E[ep['attr']], E[GO].expand(B, D)], 1)
    return Xi, Xq

def ocen(net, nw, n=4096, seed=999, obce=False):
    g = torch.Generator(device=DEV).manual_seed(seed)
    with torch.no_grad():
        ep = generuj(n, nw, g, obce); Xi, Xq = wejscia(net, ep)
        return (net.epizod(Xi, Xq).argmax(1) == ep['y']).float().mean().item()

def trenuj_epizody(N, plastic, seed, steps, lr, B=256, nw=4):
    torch.manual_seed(seed); net = Net(N, plastic, seed).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    g = torch.Generator(device=DEV).manual_seed(seed + 100); krzywa = []
    for st in range(1, steps + 1):
        ep = generuj(B, nw, g); Xi, Xq = wejscia(net, ep)
        loss = nn.functional.cross_entropy(net.epizod(Xi, Xq), ep['y'])
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        if st % 1000 == 0 or st == steps:
            a = ocen(net, nw); o = ocen(net, nw, n=1024, obce=True); krzywa.append((st, a)); print(f'  {"plast" if plastic else "zwykla"} s{seed} krok {st} loss {loss.item():.3f} acc {a:.3f} obce {o:.3f}', flush=True)
    return net, krzywa

# ---------- P2: klasyczna sieć + gradientowe douczanie ----------
def seq_znane(net, B, g):
    num = torch.randint(0, 2, (B,), generator=g, device=DEV)
    n = torch.where(num == 0, losuj(NSG, (B,), g), losuj(NPL, (B,), g))
    anum = torch.randint(0, 2, (B,), generator=g, device=DEV)
    attr = torch.where(anum == 0, losuj(NSG, (B,), g), losuj(NPL, (B,), g))
    E = net.E
    Xs = torch.stack([E[THE].expand(B, D), E[n], E[GO].expand(B, D)], 1)
    Xq = torch.stack([E[THE].expand(B, D), E[n], E[NEAR].expand(B, D), E[THE].expand(B, D), E[attr], E[GO].expand(B, D)], 1)
    return Xs, Xq, num

def pretrenuj(N, seed, steps, lr, B=256):
    torch.manual_seed(seed); net = Net(N, False, seed).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=lr); g = torch.Generator(device=DEV).manual_seed(seed + 200)
    for st in range(1, steps + 1):
        Xs, Xq, num = seq_znane(net, B, g)
        loss = nn.functional.cross_entropy(net.epizod(None, Xs), num) + nn.functional.cross_entropy(net.epizod(None, Xq), num)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    with torch.no_grad():
        Xs, Xq, num = seq_znane(net, 4096, torch.Generator(device=DEV).manual_seed(5))
        acc = (net.epizod(None, Xq).argmax(1) == num).float().mean().item()
    return net, acc

def douczanie_wektora(net, nw, k, lr, n=2048, seed=999):
    # każdy epizod ma własne wektory nowych słów; Adam jest elementowy, więc epizody są niezależne
    g = torch.Generator(device=DEV).manual_seed(seed); ep = generuj(n, nw, g)
    for p in net.parameters(): p.requires_grad_(False)
    e = torch.randn(n, nw, D, generator=g, device=DEV) / math.sqrt(D)   # start: losowy wektor
    e.requires_grad_(True); opt = torch.optim.Adam([e], lr=lr); E = net.E; ar = torch.arange(n, device=DEV)
    for _ in range(k):
        loss = 0
        for i in range(nw):
            Xs = torch.stack([E[THE].expand(n, D), e[:, i], E[GO].expand(n, D)], 1)
            loss = loss + nn.functional.cross_entropy(net.epizod(None, Xs), ep['num'][:, i], reduction='sum')
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        Xq = torch.stack([E[THE].expand(n, D), e[ar, ep['q']], E[NEAR].expand(n, D), E[THE].expand(n, D), E[ep['attr']], E[GO].expand(n, D)], 1)
        acc = (net.epizod(None, Xq).argmax(1) == ep['y']).float().mean().item()
    for p in net.parameters(): p.requires_grad_(True)
    return acc

def douczanie_wszystkiego(net0, nw, k, lr, n=32, seed=999):
    import copy
    g = torch.Generator(device=DEV).manual_seed(seed); ep = generuj(n, nw, g); ok = 0
    for j in range(n):
        net = copy.deepcopy(net0); e = (torch.randn(nw, D, generator=g, device=DEV) / math.sqrt(D)).requires_grad_(True)
        opt = torch.optim.Adam(list(net.parameters()) + [e], lr=lr); E = net.E
        for _ in range(k):
            Xs = torch.stack([E[THE].expand(nw, D), e, E[GO].expand(nw, D)], 1)
            loss = nn.functional.cross_entropy(net.epizod(None, Xs), ep['num'][j])
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            q = ep['q'][j]
            Xq = torch.stack([E[THE], e[q], E[NEAR], E[THE], E[ep['attr'][j]], E[GO]], 0).unsqueeze(0)
            ok += int(net.epizod(None, Xq).argmax(1).item() == ep['y'][j].item())
    return ok / n

def main(N, steps, lr, nseeds, out):
    import os; os.makedirs(out, exist_ok=True); res = {}
    for sd in range(1, nseeds + 1):
        r = {}
        for plastic in (True, False):
            t0 = time.time(); net, kr = trenuj_epizody(N, plastic, sd, steps, lr)
            nm = 'plast' if plastic else 'zwykla'
            r[nm] = dict(acc=ocen(net, 4), krzywa=kr, obce=ocen(net, 4, obce=True),
                         pojemnosc={w: ocen(net, w) for w in (2, 4, 6, 8)}, czas=time.time() - t0)
            if plastic: r[nm]['eta'] = torch.sigmoid(net.eta_p).item()
            torch.save(net.state_dict(), f'{out}/{nm}_{N}_{sd}.pt')
            print(nm, sd, {k: v for k, v in r[nm].items() if k != 'krzywa'}, flush=True)
        base, accz = pretrenuj(N, sd, steps, lr)
        torch.save(base.state_dict(), f'{out}/klasyczna_{N}_{sd}.pt')
        r['gradient'] = dict(znane=accz, wektor={}, wszystko={})
        for k in (1, 3, 10, 30, 100):
            r['gradient']['wektor'][k] = {l: douczanie_wektora(base, 4, k, l) for l in (0.01, 0.03, 0.1, 0.3)}
            r['gradient']['wszystko'][k] = {l: douczanie_wszystkiego(base, 4, k, l * 0.1) for l in (0.01, 0.03, 0.1, 0.3)}
        print('gradient', sd, r['gradient'], flush=True)
        res[sd] = r; json.dump(res, open(f'{out}/szybkie_{N}.json', 'w'))
    print('KONIEC', flush=True)

if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
