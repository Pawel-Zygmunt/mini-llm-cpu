# TEST 3: sen = przepisanie szybkiej pamięci (Hebb) do trwałej
import torch, math, json, sys, copy, time
import torch.nn as nn
import szybkie as Z
DEV, D = Z.DEV, Z.D
F = nn.functional

def zapytaj(net, v, attr, Hb, chunk=1024, grad=False):
    # v (B,D), attr (B,), Hb (B,N,N) lub None (zera) -> logits (B,2)
    out = []
    for i in range(0, v.shape[0], chunk):
        sl = slice(i, i + chunk); b = v[sl].shape[0]; E = net.E
        Xq = torch.stack([E[Z.THE].expand(b, D), v[sl], E[Z.NEAR].expand(b, D), E[Z.THE].expand(b, D), E[attr[sl]], E[Z.GO].expand(b, D)], 1)
        H0 = torch.zeros(b, net.N, net.N, device=DEV) if Hb is None else Hb[sl]
        h, _ = net.biegnij(Xq, torch.zeros(b, net.N, device=DEV), H0)
        out.append(h @ net.Wout + net.bout)
    return torch.cat(out)

def atraktory(n, g):
    anum = torch.randint(0, 2, (n,), generator=g, device=DEV)
    return torch.where(anum == 0, Z.losuj(Z.NSG, (n,), g), Z.losuj(Z.NPL, (n,), g))

def wstep(net, vec, num, verb, Hb, g):
    # vec (S,w,D) - jedno zdanie na słowo, losowa kolejność; zwraca Hb po epizodzie
    S, w, _ = vec.shape; E = net.E; ar = torch.arange(S, device=DEV)
    order = torch.argsort(torch.rand(S, w, generator=g, device=DEV), 1); parts = []
    for i in range(w):
        k = order[:, i]
        parts += [E[Z.THE].expand(S, D), vec[ar, k], E[verb[ar, k]], E[Z.DOT].expand(S, D)]
    h = torch.zeros(S, net.N, device=DEV)
    _, Hb = net.biegnij(torch.stack(parts, 1), h, Hb)
    return Hb

def test_slowa(net, V, Y, Hb, g, M=4):
    S, W, _ = V.shape
    v = V.unsqueeze(2).expand(S, W, M, D).reshape(-1, D); y = Y.unsqueeze(2).expand(S, W, M).reshape(-1)
    Hx = None if Hb is None else Hb.unsqueeze(1).expand(S, W * M, net.N, net.N).reshape(-1, net.N, net.N)
    with torch.no_grad():
        ok = (zapytaj(net, v, atraktory(v.shape[0], g), Hx, chunk=512).argmax(1) == y).float().view(S, W, M).mean(2)
    return ok   # (S,W)

def strumien(net, S, nep, w, g):
    num = torch.stack([(torch.argsort(torch.rand(S, w, generator=g, device=DEV), 1) < w // 2).long() for _ in range(nep)], 1)  # (S,nep,w)
    V = torch.randn(S, nep, w, D, generator=g, device=DEV) / math.sqrt(D)
    verb = torch.where(num == 0, Z.losuj(Z.IVSG, num.shape, g), Z.losuj(Z.IVPL, num.shape, g))
    return num, V, verb

def sen_wektory(net, V, lab, g, kroki=30, lr=0.1, M=2):
    # V (S,w,D) bazowe wektory; uczymy poprawki d; sieć zamrożona
    S, w, _ = V.shape; d = torch.zeros_like(V, requires_grad=True); opt = torch.optim.Adam([d], lr=lr)
    y = lab.unsqueeze(2).expand(S, w, M).reshape(-1)
    for _ in range(kroki):
        v = (V + d).unsqueeze(2).expand(S, w, M, D).reshape(-1, D)
        loss = F.cross_entropy(zapytaj(net, v, atraktory(v.shape[0], g), None, chunk=10 ** 9), y, reduction='sum')
        opt.zero_grad(); loss.backward(); opt.step()
    return (V + d).detach()

def pseudo(net, V, Hb, g, M=4):
    S, w, _ = V.shape
    v = V.unsqueeze(2).expand(S, w, M, D).reshape(-1, D)
    Hx = Hb.unsqueeze(1).expand(S, w * M, net.N, net.N).reshape(-1, net.N, net.N)
    with torch.no_grad():
        p = F.softmax(zapytaj(net, v, atraktory(v.shape[0], g), Hx, chunk=512), 1)[:, 1].view(S, w, M).mean(2)
    return (p > 0.5).long()

def main(N, sd, out, S=128, nep=6, w=4, SC=32):
    net = Z.Net(N, True, sd).to(DEV); net.load_state_dict(torch.load(f'{out}/plast_{N}_{sd}.pt', map_location=DEV))
    for p in net.parameters(): p.requires_grad_(False)
    g = torch.Generator(device=DEV).manual_seed(1000 + sd)
    num, V, verb = strumien(net, S, nep, w, g); res = {}
    Zr = lambda n: torch.zeros(n, N, N, device=DEV)
    # A: tylko szybka pamięć
    Hb = Zr(S)
    with torch.no_grad():
        for e in range(nep): Hb = wstep(net, V[:, e], num[:, e], verb[:, e], Hb, g)
    res['A'] = test_slowa(net, V.reshape(S, -1, D), num.reshape(S, -1), Hb, g).mean(0).view(nep, w).mean(1).tolist()
    # A0: kontrola - pamięć wyczyszczona bez snu
    res['A0_bez_pamieci'] = test_slowa(net, V.reshape(S, -1, D), num.reshape(S, -1), None, g).mean(0).view(nep, w).mean(1).tolist()
    # B i D
    trafne_pseudo = []
    for nm in ('B', 'D'):
        Vn = V.clone()
        for e in range(nep):
            with torch.no_grad(): Hb = wstep(net, V[:, e], num[:, e], verb[:, e], Zr(S), g)
            lab = pseudo(net, V[:, e], Hb, g) if nm == 'B' else num[:, e]
            if nm == 'B': trafne_pseudo.append((lab == num[:, e]).float().mean().item())
            Vn[:, e] = sen_wektory(net, V[:, e], lab, g)
        res[nm] = test_slowa(net, Vn.reshape(S, -1, D), num.reshape(S, -1), None, g).mean(0).view(nep, w).mean(1).tolist()
    res['trafnosc_pseudo'] = trafne_pseudo
    # C: sen do wspólnych wag
    accC = torch.zeros(nep)
    for s in range(SC):
        n2 = copy.deepcopy(net)
        par = [n2.W, n2.Win, n2.b, n2.Wout, n2.bout]
        for p in par: p.requires_grad_(True)
        opt = torch.optim.Adam(par, lr=1e-3)
        for e in range(nep):
            with torch.no_grad(): Hb = wstep(n2, V[s:s + 1, e], num[s:s + 1, e], verb[s:s + 1, e], Zr(1), g)
            lab = pseudo(n2, V[s:s + 1, e], Hb, g)
            for _ in range(30):
                v = V[s, e].repeat_interleave(2, 0); y = lab[0].repeat_interleave(2, 0)
                loss = F.cross_entropy(zapytaj(n2, v, atraktory(v.shape[0], g), None), y)
                opt.zero_grad(); loss.backward(); opt.step()
        accC += test_slowa(n2, V[s:s + 1].reshape(1, -1, D), num[s:s + 1].reshape(1, -1), None, g).view(nep, w).mean(1).cpu()
    res['C'] = (accC / SC).tolist()
    print(sd, {k: [round(x, 3) for x in v] for k, v in res.items()}, flush=True)
    return res

if __name__ == '__main__':
    N, out, ns = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); R = {}
    for sd in range(1, ns + 1):
        R[sd] = main(N, sd, out); json.dump(R, open(f'{out}/sen_{N}.json', 'w'))
    print('KONIEC', flush=True)
