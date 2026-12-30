# Sieć złożona (impulsy + Hebb + przycinanie + kara) vs tanh vs transformer na TinyStories, poziom znaków.
#   python zlozona.py prep
#   python zlozona.py train WARIANT ZIARNO OUT [ZNAKI]
import json, math, os, re, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
torch.set_float32_matmul_precision('high')
DD = os.environ.get('DANE_DIR', 'dane')
L = 128
B = int(os.environ.get('B', '32'))
NBASE = int(os.environ.get('N', '1024'))
TH = 1.0
LOG2 = math.log(2)


# =============================== DANE ===============================
def koduj(s, stoi):
    a = np.frombuffer(s.encode('utf-32-le'), dtype=np.uint32)
    u, inv = np.unique(a, return_inverse=True)
    lut = np.array([stoi.get(chr(c), 1) for c in u], dtype=np.uint8)
    return torch.from_numpy(lut[inv].copy())


def nowe_imie(rng, zakazane):
    C, Vw = 'bdfgklmnprstvz', 'aeiou'
    while True:
        n = ''.join(rng.choice(list(C)) + rng.choice(list(Vw)) for _ in range(3)).capitalize()
        if n not in zakazane: return n


def prep(n_train=60_000_000, n_val=1_000_000):
    tr = open(f'{DD}/train.txt', encoding='utf-8', errors='ignore').read().replace('<|endoftext|>', '\x03')[:n_train]
    va = open(f'{DD}/valid.txt', encoding='utf-8', errors='ignore').read().replace('<|endoftext|>', '\x03')
    from collections import Counter
    cnt = Counter(tr)
    chars = [c for c, _ in cnt.most_common() if c != '\x03'][:95]
    itos = ['\x03', '\x00'] + chars; stoi = {c: i for i, c in enumerate(itos)}
    pokrycie = sum(cnt[c] for c in chars + ['\x03']) / len(tr)
    # test imion: bajki z „named X”, X powtórzone ≥3 razy; X -> nowe, wymyślone imię (nieobecne w treningu)
    rng = np.random.default_rng(0); slowa = set(re.findall(r'[A-Za-z]+', tr))
    imiona = []
    for st in va[n_val:].split('\x03'):
        m = re.search(r'named ([A-Z][a-z]+)', st)
        if not m: continue
        x = m.group(1); occ = [mm.start() for mm in re.finditer(r'\b' + x + r'\b', st)]
        if len(occ) < 3 or len(st) > 2000: continue
        new = nowe_imie(rng, slowa)
        st2 = re.sub(r'\b' + x + r'\b', new, st)
        spans = [(mm.start() + 1, mm.end() + 1) for mm in re.finditer(r'\b' + new + r'\b', st2)]  # +1: znak \x03 na początku
        imiona.append((koduj('\x03' + st2, stoi), spans, new))
        if len(imiona) >= 400: break
    d = dict(itos=itos, train=koduj(tr, stoi), val=koduj(va[:n_val], stoi), imiona=imiona)
    torch.save(d, f'{DD}/zn.pt')
    print(f'znaki: {len(itos)}, pokrycie treningu {pokrycie:.5f}, trening {len(d["train"])}, walidacja {len(d["val"])}, '
          f'bajki z imionami {len(imiona)}, przykład imienia {imiona[0][2]}')
    print('próbka:', ''.join(itos[i] for i in d['val'][:300].tolist()).replace('\x03', '<K>'))


# =============================== SIECI ===============================
class Impuls(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): ctx.save_for_backward(x); return (x > 0).float()

    @staticmethod
    def backward(ctx, g): x, = ctx.saved_tensors; return g / (5 * x.abs() + 1) ** 2


spike = Impuls.apply


class RNN(nn.Module):
    def __init__(s, kind, N, hebb, seed, V):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        s.kind, s.N, s.hebb, s.V = kind, N, hebb, V
        a = 1 / math.sqrt(V) * (8.0 if kind == 'lif' else 1.0)
        P = nn.Parameter
        s.Win = P((torch.rand(V, N, generator=g) * 2 - 1) * a)
        s.b = P((torch.rand(N, generator=g) * 2 - 1) * a)
        s.W = P(torch.randn(N, N, generator=g) * 0.5 / math.sqrt(N))      # W[pre, post]
        s.Wout = P((torch.rand(N, V, generator=g) * 2 - 1) / math.sqrt(N))
        s.bout = P(torch.zeros(V))
        if kind == 'lif': s.beta_p = P(torch.full((N,), 2.2))
        if hebb:
            s.alpha = P(torch.full((N,), 0.01)); s.eta_p = P(torch.tensor(-3.9))   # η ≈ 0,02
        s.register_buffer('mask', torch.ones(N))

    def stan(s, Bn):
        z = torch.zeros(Bn, s.N, device=DEV)
        if s.kind == 'tanh': return dict(h=z)
        st = dict(v=z, s=z.clone())
        if s.hebb: st['Hb'] = torch.zeros(Bn, s.N, s.N, device=DEV)
        return st

    def chunk(s, x, st):
        Bn, Lc = x.shape
        inp = s.Win[x] + s.b
        m = s.mask
        outs = []
        if s.kind == 'tanh':
            h = st['h']
            for t in range(Lc):
                h = torch.tanh(inp[:, t] + h @ s.W) * m; outs.append(h)
            H = torch.stack(outs, 1)
            return H @ s.Wout + s.bout, dict(h=h.detach()), H
        beta = torch.sigmoid(s.beta_p); v, sp = st['v'], st['s']
        if s.hebb:
            eta = torch.sigmoid(s.eta_p); keep = 1 - eta; Hb0 = st['Hb']; K, Vv = [], []
        for t in range(Lc):
            I = inp[:, t] + sp @ s.W
            if s.hebb:
                r = keep ** t * torch.bmm(sp.unsqueeze(1), Hb0).squeeze(1)
                if t > 0:
                    Ks, Vs = torch.stack(K, 1), torch.stack(Vv, 1)
                    w = eta * keep ** torch.arange(t - 1, -1, -1, device=x.device, dtype=torch.float32)
                    sc = torch.bmm(Ks, sp.unsqueeze(2)).squeeze(2) * w
                    r = r + torch.bmm(sc.unsqueeze(1), Vs).squeeze(1)
                I = I + s.alpha * r / s.N
            v = beta * v + I - TH * sp
            sn = spike(v / TH - 1) * m
            if s.hebb: K.append(sp); Vv.append(sn)
            sp = sn; outs.append(sn)
        S = torch.stack(outs, 1)
        st2 = dict(v=v.detach(), s=sp.detach())
        if s.hebb:
            with torch.no_grad():
                Ks, Vs = torch.stack(K, 1), torch.stack(Vv, 1)
                w = eta * keep ** torch.arange(Lc - 1, -1, -1, device=x.device, dtype=torch.float32)
                st2['Hb'] = keep ** Lc * Hb0 + torch.bmm((Ks * w[None, :, None]).transpose(1, 2), Vs)
        return S @ s.Wout + s.bout, st2, S


class Blok(nn.Module):
    def __init__(s, d, nh):
        super().__init__(); s.nh = nh
        s.ln1, s.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        s.qkv, s.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        s.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(s, x):
        Bn, T, d = x.shape
        q, k, v = s.qkv(s.ln1(x)).view(Bn, T, 3, s.nh, d // s.nh).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(Bn, T, d)
        x = x + s.proj(a)
        return x + s.mlp(s.ln2(x))


class GPT(nn.Module):
    def __init__(s, V, seed, d=192, nl=3, nh=4, ctx=L):
        super().__init__(); torch.manual_seed(seed)
        s.d, s.nl, s.ctx, s.V = d, nl, ctx, V
        s.tok, s.pos = nn.Embedding(V, d), nn.Embedding(ctx, d)
        s.bloki = nn.ModuleList([Blok(d, nh) for _ in range(nl)])
        s.ln, s.head = nn.LayerNorm(d), nn.Linear(d, V)

    def forward(s, x):
        h = s.tok(x) + s.pos(torch.arange(x.shape[1], device=x.device))
        for b in s.bloki: h = b(h)
        return s.head(s.ln(h))


WARIANTY = {  # kind, hebb, kara, przycinanie, lr
    'tanh': ('tanh', False, 0.0, False, 2e-3),
    'lif': ('lif', False, 0.0, False, 2e-3),
    'lif_hebb': ('lif', True, 0.0, False, 2e-3),
    'lif_hebb_kara': ('lif', True, 0.5, False, 2e-3),
    'zlozona': ('lif', True, 0.5, True, 2e-3),
    'transformer': (None, False, 0.0, False, 1e-3),
}


# =============================== OCENA ===============================
@torch.no_grad()
def logp_gpt(model, seqs):
    """seqs: lista tensorów (każdy od nowa). Zwraca listę log-prawd. następnego znaku (len-1) - okna 128, krok 64."""
    out = []
    for q in seqs:
        q = q.to(DEV).long(); n = len(q); lp = torch.zeros(n - 1, device=DEV)
        starts = list(range(0, max(1, n - 1 - L), L // 2)) + [max(0, n - 1 - L)]
        for st in sorted(set(starts)):
            x = q[st:st + L].unsqueeze(0); y = q[st + 1:st + L + 1]
            l = F.log_softmax(model(x)[0, :len(y)], -1).gather(1, y[:, None])[:, 0]
            lo = 0 if st == 0 else L // 2
            lp[st + lo:st + len(y)] = l[lo:]
        out.append(lp)
    return out


@torch.no_grad()
def logp_rnn(model, seqs, chunk=L):
    """Wszystkie sekwencje naraz od zerowego stanu (dopełnione na końcu)."""
    n = max(len(q) for q in seqs); X = torch.zeros(len(seqs), n + 1, dtype=torch.long)
    for i, q in enumerate(seqs): X[i, :len(q)] = q.long()
    X = X.to(DEV); st = model.stan(len(seqs)); lps = []; spk = 0.0; kroki = 0
    for k in range(0, n - 1, chunk):
        x, y = X[:, k:k + chunk], X[:, k + 1:k + chunk + 1]
        x = x[:, :y.shape[1]]
        lg, st, S = model.chunk(x, st)
        lps.append(F.log_softmax(lg, -1).gather(2, y[..., None])[..., 0])
        if model.kind == 'lif': spk += S.sum().item(); kroki += S.shape[0] * S.shape[1]
    lp = torch.cat(lps, 1)
    return [lp[i, :len(q) - 1] for i, q in enumerate(seqs)], (spk / max(kroki, 1))


@torch.no_grad()
def ocena_val(model, val, gpt):
    if gpt:
        lp = logp_gpt(model, [val])[0]; return (-lp.mean() / LOG2).item(), None
    Bv = 32; n = len(val) // Bv
    seqs = [val[i * n:(i + 1) * n] for i in range(Bv)]
    lps, spk = logp_rnn(model, seqs)
    return (-torch.cat(lps).mean() / LOG2).item(), spk


def energia(model, gpt, spk_na_krok, V):
    if gpt:
        mac = 12 * model.nl * model.d ** 2 + 2 * model.nl * model.ctx * model.d + model.d * V; return 4.6 * mac
    Na = model.mask.sum().item()
    if model.kind == 'tanh': return 4.6 * (Na * Na + Na * V)
    ac = spk_na_krok * (Na + V); mac = Na
    if model.hebb: ac += spk_na_krok * Na + spk_na_krok ** 2; mac += Na
    return 4.6 * mac + 0.9 * ac


@torch.no_grad()
def test_imion(model, imiona, gpt):
    seqs = [q for q, _, _ in imiona]
    if gpt: lps = logp_gpt(model, seqs)
    else:
        lps = []
        for i in range(0, len(seqs), 25):
            lps += logp_rnn(model, seqs[i:i + 25])[0]
    grupy = {'pierwsze': [], 'blisko': [], 'daleko': []}
    for (q, spans, _), lp in zip(imiona, lps):
        bits = -lp / LOG2            # bits[p] = koszt znaku p+1
        prev = None
        for (a, e) in spans:
            b = bits[a:e - 1].tolist()   # znaki a+1..e-1 (bez pierwszej litery)
            g = 'pierwsze' if prev is None else ('blisko' if a - prev <= L else 'daleko')
            grupy[g] += b; prev = a
    return {k: (float(np.mean(v)) if v else None, len(v)) for k, v in grupy.items()}


@torch.no_grad()
def probka(model, gpt, itos, n=500, temp=0.8, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    stoi = {c: i for i, c in enumerate(itos)}
    pro = '\x03Once upon a time'; ids = [stoi.get(c, 1) for c in pro]
    if gpt:
        seq = list(ids)
        for _ in range(n):
            x = torch.tensor(seq[-L:], device=DEV)[None]
            p = F.softmax(model(x)[0, -1] / temp, -1); seq.append(torch.multinomial(p, 1, generator=g).item())
    else:
        st = model.stan(1); x = torch.tensor(ids, device=DEV)[None]
        lg, st, _ = model.chunk(x, st); seq = list(ids)
        for _ in range(n):
            p = F.softmax(lg[0, -1] / temp, -1); c = torch.multinomial(p, 1, generator=g).item(); seq.append(c)
            lg, st, _ = model.chunk(torch.tensor([[c]], device=DEV), st)
    return ''.join(itos[i] for i in seq).replace('\x03', '\n<KONIEC BAJKI>\n')


# =============================== TRENING ===============================
def train(war, seed, out, n_chars=60_000_000):
    os.makedirs(out, exist_ok=True)
    d = torch.load(f'{DD}/' + os.environ.get('DANE', 'zn.pt')); itos = d['itos']; V = len(itos)
    tr = d['train'][:n_chars].to(DEV); val = d['val']
    kind, hebb, lam, prune, lr = WARIANTY[war]; gpt = kind is None
    N0 = 2 * NBASE if prune else NBASE
    model = (GPT(V, seed, d=int(os.environ.get('SZER', 192))) if gpt else RNN(kind, N0, hebb, seed, V)).to(DEV)
    npar = sum(p.numel() for p in model.parameters())
    graf = DEV == 'cuda' and os.environ.get('GRAF', '1') == '1'
    lr_t = torch.tensor(lr, device=DEV) if graf else lr
    opt = torch.optim.Adam(model.parameters(), lr=lr_t, capturable=graf)
    S_len = len(tr) // B; steps = (S_len - 1) // L
    fl = lambda k: min(1, (k + 1) / 100) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * k / steps)))
    offs = torch.arange(B, device=DEV) * S_len; ar = torch.arange(L + 1, device=DEV)
    pkt = sorted(set([c for c in (1e6, 3e6, 10e6, 30e6, 60e6, 100e6) if c <= n_chars] + [steps * B * L]))
    pkt_kroki = {int(round(c / (B * L))): c for c in pkt}; pkt_kroki[steps] = steps * B * L
    st = None if gpt else model.stan(B)
    rate_ema = torch.zeros(N0, device=DEV); krzywa = []
    p_start, p_end = int(0.05 * steps), int(0.35 * steps)
    xs = torch.zeros(B, L, dtype=torch.long, device=DEV); ys = torch.zeros_like(xs)

    chunk_tr = None if gpt else (torch.compile(model.chunk) if os.environ.get('COMPILE') == '1' else model.chunk)

    def cialo():  # jeden krok treningu na stałych buforach (xs, ys, st)
        st2 = None
        if gpt: lg = model(xs); rate = torch.zeros((), device=DEV)
        else:
            lg, st2, H = chunk_tr(xs, st)
            rate = H.abs().mean() * model.N / model.mask.sum() if kind == 'lif' else torch.zeros((), device=DEV)
            with torch.no_grad():
                rate_ema.mul_(0.99).add_(0.01 * (H.abs() > (0.5 if kind == 'lif' else 0.1)).float().mean((0, 1)))
        ce = F.cross_entropy(lg.reshape(-1, V), ys.reshape(-1))
        (ce + lam * rate).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if st2 is not None:
            with torch.no_grad():
                for key in st: st[key].copy_(st2[key])  # dopiero po backward (stary stan jest potrzebny do gradientu)
        return ce.detach(), rate.detach()

    if graf:  # rozgrzewka (potem cofnięta), nagranie całego kroku jako CUDA graph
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
            if st is not None:
                for v in st.values(): v.zero_()
            rate_ema.zero_()
        del kopia
    t0 = time.time()
    print(f'{war} s{seed}: parametry {npar}, kroki {steps}, znaki/krok {B * L}, graf {graf}', flush=True)
    for k in range(1, steps + 1):
        ch = tr[offs[:, None] + (k - 1) * L + ar].long(); xs.copy_(ch[:, :-1]); ys.copy_(ch[:, 1:])
        if graf: lr_t.fill_(lr * fl(k - 1)); g.replay(); ce, rate = ce_s, rate_s
        else:
            for gr in opt.param_groups: gr['lr'] = lr * fl(k - 1)
            opt.zero_grad(set_to_none=True); ce, rate = cialo()
        if prune and p_start <= k <= p_end and k % 50 == 0:
            with torch.no_grad():
                cel = int(round(N0 - (N0 - NBASE) * (k - p_start) / (p_end - p_start)))
                alive = model.mask.nonzero()[:, 0]
                if len(alive) > cel:
                    imp = rate_ema * (model.W.abs().sum(1) + model.Wout.abs().sum(1))
                    kill = alive[imp[alive].argsort()[:len(alive) - cel]]
                    model.mask[kill] = 0
                    for key in ('v', 's'): st[key][:, kill] = 0
        if k % 500 == 0:
            print(f'  {war} s{seed} krok {k}/{steps} {time.time() - t0:.0f}s ce {ce.item() / LOG2:.3f} bpc  '
                  f'impulsy {rate.item():.3f} żywe {int(model.mask.sum()) if not gpt else "-"}', flush=True)
        if k in pkt_kroki:
            model.eval(); bpc, spk = ocena_val(model, val, gpt); model.train()
            e = energia(model, gpt, spk or 0, V)
            rec = dict(znaki=pkt_kroki[k], bpc=bpc, impulsy_na_krok=spk, energia_pJ=e)
            if not gpt and hebb: rec['eta'] = torch.sigmoid(model.eta_p).item(); rec['alpha'] = model.alpha.mean().item()
            krzywa.append(rec); print('  WAL', rec, flush=True)
    model.eval()
    res = dict(war=war, seed=seed, parametry=npar, krzywa=krzywa, imiona=test_imion(model, d['imiona'], gpt),
               probka=probka(model, gpt, itos), czas=time.time() - t0)
    print('IMIONA', res['imiona'], flush=True); print('PROBKA', res['probka'][:400], flush=True)
    json.dump(res, open(f'{out}/{war}_{seed}.json', 'w'), indent=1)
    torch.save(model.state_dict(), f'{out}/{war}_{seed}.pt')
    print('KONIEC', flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'prep': prep(*(int(a) for a in sys.argv[2:]))
    else: train(sys.argv[2], int(sys.argv[3]), sys.argv[4], int(float(sys.argv[5])) if len(sys.argv) > 5 else 60_000_000)
