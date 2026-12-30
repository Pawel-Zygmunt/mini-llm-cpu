# Etap 11: hebb_reset / imp_all3 na tokenach BPE 4096 (+ Muon/WSD, + sztuczki mini-llm-cpu).
#   python etap11.py train NAZWA SIEC(hr|imp) OPT(adam|muon) MOD(0|1) ZIARNO [ZNAKI] [max_krok]
import json, math, os, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import zlozona as Z
from etap2 import Kod
from tokenizers import Tokenizer

DEV, LOG2, BD = 'cuda', math.log(2), os.environ.get('BPE_DIR', 'dane/bpe/')
D, NL, NH = int(os.environ.get('SZER', 192)), 3, 4; HID = 4 * D
L, B = int(os.environ.get('OKNO', 128)), 32
WYN = os.environ.get('WYN', 'wyniki11')
rms = lambda x: F.rms_norm(x, (x.size(-1),))


class Mix(nn.Module):  # pamięć Hebba z zanikiem na głowę i resetem na granicy bajki (jak etap2, typ 'hebb')
    def __init__(s, d, H, mod):
        super().__init__()
        s.d, s.H, s.dk = d, H, d // H
        s.qkv = nn.Linear(d, 3 * d, bias=False)
        w = torch.zeros(3 * d, 4); w[:, 3] = 1.0; s.conv = nn.Parameter(w + 0.1 * torch.randn(3 * d, 4))
        s.o = nn.Linear(d, d, bias=False); s.norm = nn.LayerNorm(s.dk); s.enc = None
        g = 1 - 2.0 ** -torch.arange(4, 4 + H).float(); s.gam = nn.Parameter(torch.log(g / (1 - g)))
        s.g = None
        if mod:
            s.g = nn.Linear(d, H); nn.init.zeros_(s.g.weight); nn.init.constant_(s.g.bias, 2.0)

    def forward(s, x, conv0, S0, seg):
        Bn, T, d = x.shape; H, dk = s.H, s.dk
        z = s.qkv(x); zc = torch.cat([conv0, z], 1)
        segc = torch.cat([torch.zeros(Bn, 3, dtype=seg.dtype, device=x.device), seg], 1)
        y = F.silu(sum(zc[:, j:j + T] * s.conv[:, j] * (segc[:, j:j + T] == seg)[..., None] for j in range(4)))
        same = (seg[:, :, None] == seg[:, None, :])[:, None].float()
        first = (seg == 0)[:, None, :, None].float()
        last = (seg == seg[:, -1:])[:, None, :, None].float()
        keep0 = (seg[:, -1] == 0)[:, None, None, None].float()
        conv1 = zc[:, -3:]
        q, k, v = (t.reshape(Bn, T, H, dk).transpose(1, 2) for t in y.split(d, -1))
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        tt = torch.arange(T, device=x.device)
        lg = F.logsigmoid(s.gam); dif = (tt[:, None] - tt[None, :]).float()
        Dm = torch.exp(dif.clamp(min=0) * lg[:, None, None]) * (dif >= 0) * same
        r0 = torch.exp(lg[:, None] * (tt + 1).float())[None, :, :, None] * (q @ S0)
        O = ((q @ k.transpose(-1, -2)) * Dm) @ v + r0 * first
        w = torch.exp(lg[:, None] * (T - 1 - tt).float())[None, :, :, None] * last
        S1 = torch.exp(lg * T)[None, :, None, None] * (S0 * keep0) + (k * w).transpose(-1, -2) @ v
        O = s.norm(O)
        if s.g is not None: O = O * torch.sigmoid(s.g(x)).transpose(1, 2)[..., None]
        O = O.transpose(1, 2).reshape(Bn, T, d)
        if s.enc is not None: O = s.enc(O)
        return s.o(O), conv1, S1


class MLP(nn.Module):
    def __init__(s, d, h, imp, mod):
        super().__init__(); s.imp, s.mod = imp, mod
        s.w1, s.w2 = nn.Linear(d, h), nn.Linear(h, d)
        if imp: nn.init.constant_(s.w1.bias, -0.5)

    def forward(s, x):
        a = s.w1(x)
        hid = Z.spike(a) if s.imp else (F.relu(a).square() if s.mod else F.gelu(a))
        return s.w2(hid), hid


class Blok(nn.Module):
    def __init__(s, d, H, h, imp, K, mod):
        super().__init__(); s.K, s.mod = K, mod
        if not mod: s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        else: s.lam = nn.Parameter(torch.tensor([1.0, 0.0]))
        s.mix, s.mlp = Mix(d, H, mod), MLP(d, h, imp, mod)
        if K: s.e1, s.e3, s.mix.enc = Kod(d, K), Kod(d, K), Kod(d, K)

    def wej(s, i, h):
        n = rms(h) if s.mod else (s.ln1 if i == 0 else s.ln2)(h)
        return (s.e1 if i == 0 else s.e3)(n) if s.K else n


class Siec(nn.Module):
    def __init__(s, V, seed, imp, K, mod):
        super().__init__(); torch.manual_seed(seed)
        s.V, s.imp, s.K, s.mod = V, imp, K, mod
        s.tok = nn.Embedding(V, D)
        s.bloki = nn.ModuleList([Blok(D, NH, HID, imp, K, mod) for _ in range(NL)])
        if not mod: s.ln, s.head = nn.LayerNorm(D), nn.Linear(D, V)
        else:
            for m in s.modules():
                if isinstance(m, nn.Linear) and m.weight.shape[0] > 12: nn.init.normal_(m.weight, std=1 / math.sqrt(m.in_features))
            for b in s.bloki: nn.init.zeros_(b.mix.o.weight); nn.init.zeros_(b.mlp.w2.weight)

    def stan(s, Bn):
        st = {}
        for i in range(NL):
            st[f'c{i}'] = torch.zeros(Bn, 3, 3 * D, device=DEV)
            st[f'S{i}'] = torch.zeros(Bn, NH, D // NH, D // NH, device=DEV)
        return st

    def chunk(s, x, st):
        h = s.tok(x); st2 = {}; hids = []
        if s.mod: h = rms(h)
        x0 = h; seg = torch.cumsum((x == 0).long(), 1)
        for i, b in enumerate(s.bloki):
            if s.mod: h = b.lam[0] * h + b.lam[1] * x0
            m, st2[f'c{i}'], st2[f'S{i}'] = b.mix(b.wej(0, h), st[f'c{i}'], st[f'S{i}'], seg); h = h + m
            m, hid = b.mlp(b.wej(1, h)); h = h + m; hids.append(hid)
        st2 = {k: v.detach() for k, v in st2.items()}
        if s.mod: lg = 15 * torch.tanh(F.linear(rms(h), s.tok.weight) / math.sqrt(D) * 4 / 15)
        else: lg = s.head(s.ln(h))
        return lg, st2, hids


def ns5(G):
    a, b, c = 3.4445, -4.7750, 2.0315; X = G.bfloat16(); tr = X.size(0) > X.size(1)
    if tr: X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(5):
        A = X @ X.T; X = a * X + (b * A + c * A @ A) @ X
    return (X.T if tr else X).to(G.dtype)


class Muon:  # jak w mini-llm-cpu, ale lr/momentum jako tensory (do CUDA graph)
    def __init__(s, params, lr_t, mom_t): s.p, s.lr, s.mom = params, lr_t, mom_t; s.m = [torch.zeros_like(p) for p in params]

    @torch.no_grad()
    def step(s):
        for p, m in zip(s.p, s.m):
            m.lerp_(p.grad, 1 - s.mom); u = p.grad.lerp(m, s.mom)
            if p.shape[0] == 3 * p.shape[1]: u = torch.cat([ns5(x) for x in u.chunk(3, 0)]); sc = 1.0
            else: u = ns5(u); sc = max(1, p.size(0) / p.size(1)) ** 0.5
            p.add_(u * (-sc * s.lr))


@torch.no_grad()
def ocena(model, val, zv):
    Bv = 32; n = len(val) // Bv
    X = torch.stack([val[i * n:(i + 1) * n] for i in range(Bv)]).long().to(DEV)
    st = model.stan(Bv); bits = 0.0; cnt = 0; akt = 0.0; spk = [0.0, 0.0, 0.0]; nch = 0
    for k0 in range(0, n - 1, L):
        x, y = X[:, k0:k0 + L], X[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]
        lg, st, hids = model.chunk(x, st)
        bits += F.cross_entropy(lg.float().reshape(-1, model.V), y.reshape(-1), reduction='sum').item() / LOG2; cnt += y.numel()
        akt += sum((hd != 0).float().sum().item() for hd in hids)
        if model.K:
            nch += 1
            for b in model.bloki:
                for j, e in enumerate((b.e1, b.mix.enc, b.e3)): spk[j] += e.n.item() / NL
    return bits / (cnt * zv), akt / cnt / NL, [v / max(nch, 1) for v in spk]


def energia(model, akt, spk, zv):  # pJ na ZNAK (model 45 nm jak w etapie 2)
    d, dk, V, h = D, D // NH, model.V, HID; mac, ac = d * V, 0.0
    for b in model.bloki:
        mac += 3 * d * dk + 12 * d + (d * NH if model.mod else 0)
        if model.K: ac += spk[0] * 3 * d + spk[1] * d + spk[2] * h; mac += 3 * d
        else: mac += 4 * d * d + d * h
        if model.imp: ac += akt * d
        else: mac += d * h
    return (4.6 * mac + 0.9 * ac) / zv


@torch.no_grad()
def probka(model, tok, n=250, T=0.8):
    st = model.stan(1); x = torch.zeros(1, 1, dtype=torch.long, device=DEV); out = []; g = torch.Generator(device=DEV).manual_seed(1)
    for _ in range(n):
        lg, st, _ = model.chunk(x, st); p = torch.softmax(lg[0, -1].float() / T, -1)
        x = torch.multinomial(p, 1, generator=g)[None]; out.append(x.item())
    return tok.decode(out)


def train(nazwa, siec, optn, mod, seed, znaki=2e8, max_krok=None):
    info = json.load(open(BD + 'info.json')); zpt = info['znaki_train'] / info['tokeny_train']; zv = info['znaki_val'] / info['tokeny_val']
    ntok = int(znaki / zpt)
    tr = torch.from_numpy(np.fromfile(BD + 'train.bin', dtype=np.uint16)[:ntok].astype(np.int32)).to(DEV)
    val = torch.from_numpy(np.fromfile(BD + 'valid.bin', dtype=np.uint16).astype(np.int64))
    imp = siec == 'imp'; K = 3 if imp else 0; lam = 0.1 if imp else 0.0; V = 4096
    model = Siec(V, seed, imp, K, mod).to(DEV); npar = sum(p.numel() for p in model.parameters())
    S_len = len(tr) // B; steps = (S_len - 1) // L
    lr_t, lr_r, mom = (torch.tensor(v, device=DEV) for v in (1e-3, 3e-3, 0.85))
    if optn == 'adam':
        opts = [torch.optim.Adam(model.parameters(), lr=lr_t, capturable=True)]; base = 1e-3
        fl = lambda k: min(1, (k + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * k / steps)))
    else:
        hid = [m.weight for n, m in model.named_modules() if isinstance(m, nn.Linear) and n.startswith('bloki') and m.weight.shape[0] > 12]
        ids = {id(p) for p in hid}; emb = [model.tok.weight]
        rest = [p for p in model.parameters() if id(p) not in ids and p is not model.tok.weight]
        opts = [Muon(hid, lr_t, mom), torch.optim.AdamW([dict(params=emb, lr=lr_r), dict(params=rest, lr=lr_r.clone())], betas=(0.8, 0.95),
                                                        eps=1e-10, weight_decay=0.0, capturable=True)]
        base = 0.03

        def fl(k):
            f = k / steps
            return f / 0.03 if f < 0.03 else (1.0 if f < 0.55 else max(0.0, (1 - f) / 0.45))
    adam_g = opts[-1].param_groups
    offs = torch.arange(B, device=DEV) * S_len; ar = torch.arange(L + 1, device=DEV)
    st = model.stan(B); xs = torch.zeros(B, L, dtype=torch.long, device=DEV); ys = torch.zeros_like(xs)
    params = list(model.parameters())

    def cialo():
        lg, st2, hids = model.chunk(xs, st)
        rate = sum(hd.mean() for hd in hids) / NL
        ce = F.cross_entropy(lg.float().reshape(-1, V), ys.reshape(-1))
        (ce + lam * rate).backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        for o in opts: o.step()
        with torch.no_grad():
            for key in st: st[key].copy_(st2[key])
        return ce.detach(), rate.detach()

    def zeruj():
        for p in params: p.grad = None

    kopia = [p.detach().clone() for p in params]
    sw = torch.cuda.Stream(); sw.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(sw):
        for _ in range(3): zeruj(); cialo()
    torch.cuda.current_stream().wait_stream(sw)
    g = torch.cuda.CUDAGraph(); zeruj()
    with torch.cuda.graph(g): ce_s, rate_s = cialo()
    with torch.no_grad():
        for p, c in zip(params, kopia): p.copy_(c)
        for o in opts:
            if isinstance(o, Muon):
                for m in o.m: m.zero_()
            else:
                for stt in o.state.values():
                    for v in stt.values(): v.zero_()
        for v in st.values(): v.zero_()
    del kopia
    torch.cuda.synchronize(); t0 = time.time(); krzywa = []
    pkt = {int(c / zpt / (B * L)): c for c in (2e7, 5e7) if c < znaki}
    print(f'{nazwa}: parametry {npar}, kroki {steps}', flush=True)
    for k in range(1, (max_krok or steps) + 1):
        ch = tr[offs[:, None] + (k - 1) * L + ar].long(); xs.copy_(ch[:, :-1]); ys.copy_(ch[:, 1:])
        m = fl(k - 1)
        if optn == 'adam': lr_t.fill_(base * m)
        else:
            lr_t.fill_(0.03 * m); f = (k - 1) / steps; mom.fill_(0.85 + 0.10 * min(1, f / 0.1))
            adam_g[0]['lr'].fill_(0.03 * m); adam_g[1]['lr'].fill_(3e-3 * m)
        g.replay()
        if k % 1000 == 0 or (max_krok and k % 100 == 0):
            torch.cuda.synchronize()
            print(f'  {nazwa} krok {k}/{steps} {time.time() - t0:.1f}s ce {ce_s.item() / LOG2 / zpt:.3f} bpc(tr) akt {rate_s.item():.3f}', flush=True)
        if k in pkt:
            model.eval(); bpc, akt, spk = ocena(model, val, zv); model.train()
            krzywa.append(dict(znaki=pkt[k], bpc=bpc)); print('  WAL', krzywa[-1], flush=True)
    if max_krok: return
    czas = time.time() - t0; model.eval(); bpc, akt, spk = ocena(model, val, zv)
    tok = Tokenizer.from_file(BD + 'tok.json')
    res = dict(nazwa=nazwa, siec=siec, opt=optn, mod=mod, seed=seed, szer=D, parametry=npar, znaki=znaki, kroki=steps, czas=czas, bpc=bpc,
               aktywne_mlp=akt, impulsy_wej=spk, energia_pJ=energia(model, akt, spk, zv), krzywa=krzywa, probka=probka(model, tok))
    print('WYNIK', json.dumps({k: v for k, v in res.items() if k != 'probka'}), flush=True); print('PROBKA', res['probka'][:500], flush=True)
    os.makedirs(WYN, exist_ok=True); json.dump(res, open(f'{WYN}/{nazwa}.json', 'w'), indent=1)
    torch.save(model.state_dict(), f'{WYN}/{nazwa}.pt'); print('KONIEC', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    train(a[1], a[2], a[3], int(a[4]), int(a[5]), float(a[6]) if len(a) > 6 else 2e8, int(a[7]) if len(a) > 7 else None)
