# Etap 2: równoległa pamięć (Hebb z zanikiem / reguła delta) + impulsowe MLP + przycinanie.
#   python etap2.py train WARIANT ZIARNO OUT [ZNAKI]
#   python etap2.py czas WARIANT          (500 kroków w pojedynkę)
import json, math, os, sys, time
import torch
import torch.nn as nn
import torch.nn.functional as F
import zlozona as Z

DEV, L, B, LOG2 = Z.DEV, Z.L, Z.B, Z.LOG2
D_MOD, NL, NH = int(os.environ.get('SZER', 192)), 3, int(os.environ.get('GLOWY', 4)); HID = 4 * D_MOD


class Kod(nn.Module):  # impulsy całkowite -K..K (STE), skala α na kanał
    def __init__(s, d, K):
        super().__init__(); s.K = K; s.a = nn.Parameter(torch.ones(d))

    def forward(s, u):
        uc = u.clamp(-s.K - 0.5, s.K + 0.5); q = torch.round(uc).clamp(-s.K, s.K)
        s.n = q.abs().sum(-1).mean()          # impulsy (AC-jednostki) na znak
        return (uc + (q - uc).detach()) * s.a


class Mix(nn.Module):
    def __init__(s, d, H, typ):
        super().__init__()
        s.d, s.H, s.dk, s.typ = d, H, d // H, typ
        s.qkv = nn.Linear(d, 3 * d, bias=False)
        w = torch.zeros(3 * d, 4); w[:, 3] = 1.0; s.conv = nn.Parameter(w + 0.1 * torch.randn(3 * d, 4))
        s.o = nn.Linear(d, d, bias=False)
        s.norm = nn.LayerNorm(s.dk); s.enc = None
        if typ == 'delta': s.beta = nn.Linear(d, H)
        else:  # γ na głowę: 1 - 2^-(4..7)
            g = 1 - 2.0 ** -torch.arange(4, 4 + H).float(); s.gam = nn.Parameter(torch.log(g / (1 - g)))

    def forward(s, x, conv0, S0, seg=None):
        Bn, T, d = x.shape; H, dk = s.H, s.dk
        z = s.qkv(x); zc = torch.cat([conv0, z], 1)
        if seg is None:
            y = F.silu(sum(zc[:, j:j + T] * s.conv[:, j] for j in range(4)))
        else:  # reset: splot nie sięga przez granicę bajki
            segc = torch.cat([torch.zeros(Bn, 3, dtype=seg.dtype, device=x.device), seg], 1)
            y = F.silu(sum(zc[:, j:j + T] * s.conv[:, j] * (segc[:, j:j + T] == seg)[..., None] for j in range(4)))
            same = (seg[:, :, None] == seg[:, None, :])[:, None].float()      # B,1,T,T
            first = (seg == 0)[:, None, :, None].float()                      # B,1,T,1  (przed pierwszą granicą)
            last = (seg == seg[:, -1:])[:, None, :, None].float()              # B,1,T,1  (ostatni odcinek)
            keep0 = (seg[:, -1] == 0)[:, None, None, None].float()             # czy S0 przeżywa do końca okna
        conv1 = zc[:, -3:]
        q, k, v = (t.reshape(Bn, T, H, dk).transpose(1, 2) for t in y.split(d, -1))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        tt = torch.arange(T, device=x.device)
        if s.typ == 'hebb':
            lg = F.logsigmoid(s.gam)                                        # log γ (H)
            dif = (tt[:, None] - tt[None, :]).float()
            Dm = torch.exp(dif.clamp(min=0) * lg[:, None, None]) * (dif >= 0)  # H,T,T
            if seg is not None: Dm = Dm * same
            r0 = torch.exp(lg[:, None] * (tt + 1).float())[None, :, :, None] * (q @ S0)
            O = ((q @ k.transpose(-1, -2)) * Dm) @ v + (r0 * first if seg is not None else r0)
            w = torch.exp(lg[:, None] * (T - 1 - tt).float())[None, :, :, None]  # 1,H,T,1
            if seg is not None: w = w * last; S0 = S0 * keep0
            S1 = torch.exp(lg * T)[None, :, None, None] * S0 + (k * w).transpose(-1, -2) @ v
        else:
            beta = torch.sigmoid(s.beta(x)).transpose(1, 2)[..., None]        # B,H,T,1
            KK, QK = torch.tril(k @ k.transpose(-1, -2), -1), torch.tril(q @ k.transpose(-1, -2))
            kS, qS = k @ S0, q @ S0
            if seg is not None: KK, QK, kS, qS = KK * same, QK * same, kS * first, qS * first
            A = torch.eye(T, device=x.device) + beta * KK
            U = torch.linalg.solve_triangular(A, beta * (v - kS), upper=False, unitriangular=True)
            O = qS + QK @ U
            S1 = (S0 * keep0 + k.transpose(-1, -2) @ (U * last)) if seg is not None else S0 + k.transpose(-1, -2) @ U
        O = s.norm(O).transpose(1, 2).reshape(Bn, T, d)
        if s.enc is not None: O = s.enc(O)
        return s.o(O), conv1, S1


class MLP(nn.Module):
    def __init__(s, d, h, imp):
        super().__init__(); s.imp = imp
        s.w1, s.w2 = nn.Linear(d, h), nn.Linear(h, d)
        if imp: nn.init.constant_(s.w1.bias, -0.5)
        s.register_buffer('mask', torch.ones(h))

    def forward(s, x):
        a = s.w1(x)
        hid = (Z.spike(a) if s.imp else F.gelu(a)) * s.mask
        return s.w2(hid), hid


class Blok(nn.Module):
    def __init__(s, d, H, typ, h, imp, K=0):
        super().__init__()
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.mix, s.mlp = Mix(d, H, typ), MLP(d, h, imp)
        s.K = K
        if K: s.e1, s.e3, s.mix.enc = Kod(d, K), Kod(d, K), Kod(d, K)

    def wej(s, ln, e, h): return e(ln(h)) if s.K else ln(h)


class Lin(nn.Module):
    kind = 'lin'

    def __init__(s, V, seed, typ, imp, h, reset=False, K=0):
        super().__init__(); torch.manual_seed(seed)
        s.V, s.typ, s.imp, s.reset, s.K = V, typ, imp, reset, K
        s.tok = nn.Embedding(V, D_MOD)
        s.bloki = nn.ModuleList([Blok(D_MOD, NH, typ, h, imp, K) for _ in range(NL)])
        s.ln, s.head = nn.LayerNorm(D_MOD), nn.Linear(D_MOD, V)

    def stan(s, Bn):
        st = {}
        for i in range(NL):
            st[f'c{i}'] = torch.zeros(Bn, 3, 3 * D_MOD, device=DEV)
            st[f'S{i}'] = torch.zeros(Bn, NH, D_MOD // NH, D_MOD // NH, device=DEV)
        return st

    def chunk(s, x, st):
        h = s.tok(x); st2 = {}; hids = []
        seg = torch.cumsum((x == 0).long(), 1) if s.reset else None   # znak 0 = koniec/początek bajki
        for i, b in enumerate(s.bloki):
            m, st2[f'c{i}'], st2[f'S{i}'] = b.mix(b.wej(b.ln1, getattr(b, 'e1', None), h), st[f'c{i}'], st[f'S{i}'], seg)
            h = h + m
            m, hid = b.mlp(b.wej(b.ln2, getattr(b, 'e3', None), h)); h = h + m; hids.append(hid)
        st2 = {k: v.detach() for k, v in st2.items()}
        return s.head(s.ln(h)), st2, hids


WARIANTY = {  # typ, impulsy, kara, przycinanie, reset
    'hebb_par': ('hebb', False, 0.0, False, False),
    'delta': ('delta', False, 0.0, False, False),
    'delta_imp': ('delta', True, 0.5, False, False),
    'zlozona2': ('delta', True, 0.5, True, False),
    'hebb_reset': ('hebb', False, 0.0, False, True),
    'hebb_imp0': ('hebb', True, 0.0, False, True),
    'hebb_imp': ('hebb', True, 0.1, False, True),
    'zlozona3': ('hebb', True, 0.1, True, True),
    'delta_reset': ('delta', False, 0.0, False, True),
    'imp_all1': ('hebb', True, 0.1, False, True, 1),
    'imp_all3': ('hebb', True, 0.1, False, True, 3),
}
war5 = lambda w: (tuple(WARIANTY[w]) + (0,))[:6]   # typ, impulsy, kara, przycinanie, reset, K


@torch.no_grad()
def ocena(model, val):
    Bv = 32; n = len(val) // Bv
    X = torch.stack([val[i * n:(i + 1) * n] for i in range(Bv)]).long().to(DEV)
    st = model.stan(Bv); nll = 0.0; cnt = 0; akt = 0.0; tok = 0; spk = [0.0, 0.0, 0.0]; nch = 0
    for k0 in range(0, n - 1, L):
        x, y = X[:, k0:k0 + L], X[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]
        lg, st, hids = model.chunk(x, st)
        nll += F.cross_entropy(lg.reshape(-1, model.V), y.reshape(-1), reduction='sum').item(); cnt += y.numel()
        akt += sum((hd != 0).float().sum().item() for hd in hids); tok += y.numel()
        if model.K:
            nch += 1
            for b in model.bloki:
                for j, e in enumerate((b.e1, b.mix.enc, b.e3)): spk[j] += e.n.item() / NL
    return nll / cnt / LOG2, akt / tok / NL, [v / max(nch, 1) for v in spk]   # MLP; impulsy wejść na warstwę


def energia(model, akt_na_warstwe, spk=None):
    d, dk, V = D_MOD, D_MOD // NH, model.V
    mac, ac = d * V, 0.0
    for b in model.bloki:
        h = b.mlp.mask.sum().item()
        mac += 3 * d * dk + 12 * d + (d * NH if model.typ == 'delta' else 0)
        if model.K: ac += spk[0] * 3 * d + spk[1] * d + spk[2] * h; mac += 3 * d   # α (do wliczenia w wagi, liczone uczciwie)
        else: mac += 4 * d * d + d * h
        if model.imp: ac += akt_na_warstwe * d
        else: mac += d * h
    return 4.6 * mac + 0.9 * ac


def energia_gpt(ctx, V, d=192, nl=3):
    return 4.6 * (12 * nl * d * d + 2 * nl * ctx * d + d * V)


def train(war, seed, out, n_chars=60_000_000, max_krok=None):
    os.makedirs(out, exist_ok=True)
    d = torch.load(f'{Z.DD}/' + os.environ.get('DANE', 'zn.pt')); itos = d['itos']; V = len(itos)
    tr = d['train'][:n_chars].to(DEV); val = d['val']
    typ, imp, lam, prune, reset, K = war5(war); lr = 1e-3
    h0 = 2 * HID if prune else HID
    model = Lin(V, seed, typ, imp, h0, reset, K).to(DEV)
    npar = sum(p.numel() for p in model.parameters())
    lr_t = torch.tensor(lr, device=DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr_t, capturable=True)
    S_len = len(tr) // B; steps = (S_len - 1) // L
    fl = lambda k: min(1, (k + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * k / steps)))
    offs = torch.arange(B, device=DEV) * S_len; ar = torch.arange(L + 1, device=DEV)
    pkt = sorted(set([c for c in (1e6, 3e6, 10e6, 30e6, 60e6, 100e6) if c <= n_chars]))
    pkt_kroki = {int(round(c / (B * L))): c for c in pkt}; pkt_kroki[steps] = steps * B * L
    st = model.stan(B)
    rate_ema = [torch.zeros(h0, device=DEV) for _ in range(NL)]; krzywa = []
    p_start, p_end = int(0.05 * steps), int(0.35 * steps)
    xs = torch.zeros(B, L, dtype=torch.long, device=DEV); ys = torch.zeros_like(xs)

    def cialo():
        lg, st2, hids = model.chunk(xs, st)
        rate = sum(hd.mean() * h0 / b.mlp.mask.sum() for hd, b in zip(hids, model.bloki)) / NL
        with torch.no_grad():
            for re_, hd in zip(rate_ema, hids): re_.mul_(0.99).add_(0.01 * (hd.abs() > 0.1).float().mean((0, 1)))
        ce = F.cross_entropy(lg.reshape(-1, V), ys.reshape(-1))
        (ce + lam * rate).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for key in st: st[key].copy_(st2[key])
        return ce.detach(), rate.detach()

    kopia = [p.detach().clone() for p in model.parameters()]
    sw = torch.cuda.Stream(); sw.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(sw):
        for _ in range(3): opt.zero_grad(set_to_none=True); cialo()
    torch.cuda.current_stream().wait_stream(sw)
    g = torch.cuda.CUDAGraph(); opt.zero_grad(set_to_none=True)
    with torch.cuda.graph(g): ce_s, rate_s = cialo()
    with torch.no_grad():
        for p, c in zip(model.parameters(), kopia): p.copy_(c)
        for stt in opt.state.values():
            for v in stt.values(): v.zero_()
        for v in st.values(): v.zero_()
        for re_ in rate_ema: re_.zero_()
    del kopia
    torch.cuda.synchronize(); t0 = time.time()
    print(f'{war} s{seed}: parametry {npar}, kroki {steps}', flush=True)
    for k in range(1, (max_krok or steps) + 1):
        ch = tr[offs[:, None] + (k - 1) * L + ar].long(); xs.copy_(ch[:, :-1]); ys.copy_(ch[:, 1:])
        lr_t.fill_(lr * fl(k - 1)); g.replay()
        if prune and p_start <= k <= p_end and k % 50 == 0:
            with torch.no_grad():
                cel = int(round(h0 - (h0 - HID) * (k - p_start) / (p_end - p_start)))
                for b, re_ in zip(model.bloki, rate_ema):
                    m = b.mlp.mask; alive = m.nonzero()[:, 0]
                    if len(alive) > cel:
                        imp_ = re_ * (b.mlp.w1.weight.abs().sum(1) + b.mlp.w2.weight.abs().sum(0))
                        m[alive[imp_[alive].argsort()[:len(alive) - cel]]] = 0
        if k % 500 == 0:
            torch.cuda.synchronize()
            print(f'  {war} s{seed} krok {k}/{steps} {time.time() - t0:.1f}s ce {ce_s.item() / LOG2:.3f} '
                  f'aktywność {rate_s.item():.3f} żywe {[int(b.mlp.mask.sum()) for b in model.bloki]}', flush=True)
            if max_krok: return time.time() - t0
        if k in pkt_kroki:
            model.eval(); bpc, akt, spk = ocena(model, val); model.train()
            rec = dict(znaki=pkt_kroki[k], bpc=bpc, aktywne_mlp=akt, frakcja_mlp=akt / HID, energia_pJ=energia(model, akt, spk),
                       impulsy_wej=spk)
            if typ == 'hebb': rec['gamma'] = [torch.sigmoid(b.mix.gam).tolist() for b in model.bloki]
            krzywa.append(rec); print('  WAL', rec, flush=True)
    model.eval()
    res = dict(war=war, seed=seed, szerokosc=D_MOD, glowy=NH, parametry=npar, krzywa=krzywa, imiona=Z.test_imion(model, d['imiona'], False),
               probka=Z.probka(model, False, itos), czas=time.time() - t0,
               energia_transformer=dict(ctx128=energia_gpt(128, V), ctx2048=energia_gpt(2048, V)))
    print('IMIONA', res['imiona'], flush=True); print('PROBKA', res['probka'][:400], flush=True)
    json.dump(res, open(f'{out}/{war}_{seed}.json', 'w'), indent=1)
    torch.save(model.state_dict(), f'{out}/{war}_{seed}.pt')
    print('KONIEC', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'czas': print('CZAS', sys.argv[2], train(sys.argv[2], 0, 'test2', max_krok=500))
    else: train(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(float(sys.argv[5])) if len(sys.argv) > 5 else 60_000_000)
