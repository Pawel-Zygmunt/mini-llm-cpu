# Etap 13b: „neurogeneza KV” — każdy przeczytany token staje się neuronem pamięci (klucz/wartość w każdej warstwie i głowie).
#   SWIAT=dev|test python pamiec.py ocen MODEL k P WARSTWA_OD
import json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
os.environ.setdefault('BPE_DIR', 'dane/strumien/'); os.environ.setdefault('WYN', 'wyniki13')
import strumien as S
from model import rms

DEV, L0, QN = 'cuda', 1024, 24
BETA = float(os.environ.get('BETA', 0))  # przesunięcie logitów pamięci (ujemne = ostrożniej)


def rope(x, pos):
    hd = x.size(-1); f = 1.0 / (10000 ** (torch.arange(0, hd, 2, device=x.device).float() / hd)); t = pos.float()[:, None] * f
    c, s = t.cos()[None, :, None, :].to(x.dtype), t.sin()[None, :, None, :].to(x.dtype); x1, x2 = x.chunk(2, -1)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], -1)


@torch.no_grad()
def fwd(m, idx, P=0, mem=None, k=8, od=0, zapisz=False):
    """mem: lista per warstwa (K,V) o kształcie (M,H,hd), klucze bez RoPE (pozycja 0); zapytania do pamięci obrócone na pozycję P."""
    c = m.c; x = m.emb(idx)
    if c.smear:
        g = torch.sigmoid(m.smear(x[:, 1:, :12])); x = torch.cat([x[:, :1], x[:, 1:] + g * x[:, :-1]], 1)
    x = rms(x); x0 = x; B, T, C = x.shape; pos = torch.arange(T, device=DEV); kvs = []
    for li, b in enumerate(m.blocks):
        x = b.lam[0] * x + b.lam[1] * x0; h = rms(x)
        q, kk, v = b.qkv(h).view(B, T, 3, b.H, b.hd).unbind(2); q, kk = rms(q), rms(kk)
        if zapisz: kvs.append((kk, v))
        qr, kr = rope(q, pos), rope(kk, pos)
        y = F.scaled_dot_product_attention(qr.transpose(1, 2), kr.transpose(1, 2), v.transpose(1, 2), is_causal=True)  # B H T hd
        if mem is not None and li >= od and mem[li][0].shape[0] > 0:
            Km, Vm = mem[li]; sc = 1 / math.sqrt(b.hd)
            qq = qr[:, -QN:].transpose(1, 2)  # B H Q hd
            qm = rope(q[:, -QN:], torch.full((QN,), P, device=DEV)).transpose(1, 2)  # pamięć wygląda na „P tokenów temu”
            sl = torch.einsum('bhqd,bthd->bhqt', qq, kr) * sc
            msk = torch.arange(T, device=DEV)[None, :] > (torch.arange(QN, device=DEV) + T - QN)[:, None]
            sl = sl.masked_fill(msk, float('-inf'))
            sm = torch.einsum('bhqd,mhd->bhqm', qm, Km) * sc; tv, ti = sm.topk(min(k, sm.shape[-1]), -1); tv = tv + BETA
            w = torch.softmax(torch.cat([sl.float(), tv.float()], -1), -1).to(v.dtype)
            Vh = Vm.transpose(0, 1)  # H M hd
            vm = Vh[torch.arange(b.H, device=DEV)[None, :, None, None], ti]  # B H Q k hd
            yq = torch.einsum('bhqt,bthd->bhqd', w[..., :T], v) + torch.einsum('bhqk,bhqkd->bhqd', w[..., T:], vm)
            y = torch.cat([y[:, :, :-QN], yq], 2)
        y = y.transpose(1, 2)
        if c.gate: y = y * torch.sigmoid(b.g(h)).unsqueeze(-1)
        x = x + b.o(y.reshape(B, T, C)); hh = b.up(rms(x)); hh = F.relu(hh).square() if c.relu2 else F.gelu(hh); x = x + b.down(hh)
    x = rms(x); lg = F.linear(x, m.emb.weight) / math.sqrt(c.d) * 4
    if c.softcap: lg = c.softcap * torch.tanh(lg / c.softcap)
    return lg, kvs


@torch.no_grad()
def buduj(m, stream):  # neurony pamięci dla całego strumienia: (N, H, hd) na warstwę
    N = len(stream); L = len(m.blocks); H = m.blocks[0].H; hd = m.blocks[0].hd
    K = torch.zeros(L, N, H, hd, dtype=torch.bfloat16, device=DEV); V = torch.zeros_like(K); x = torch.from_numpy(stream).to(DEV)
    for s0 in range(0, N, L0 // 2):
        e = min(N, s0 + L0); a = 0 if s0 == 0 else L0 // 2; lo = s0 + a
        if lo >= e: break
        with torch.autocast('cuda', dtype=torch.bfloat16): _, kvs = fwd(m, x[s0:e][None], zapisz=True)
        for li, (kk, v) in enumerate(kvs): K[li, lo:e] = kk[0, a:].bfloat16(); V[li, lo:e] = v[0, a:].bfloat16()
        if e == N: break
    return K, V


def ocen(nazwa, k, P, od):
    sw = os.environ.get('SWIAT', 'test'); W = json.load(open(S.SD + f'{sw}.json')); stream = np.load(S.SD + f'{sw}_stream.npy')
    m, _ = S.wczytaj(nazwa); t0 = time.time(); K, V = buduj(m, stream); tb = time.time() - t0
    pyt = W['pyt']; cps = sorted(set(p['cp'] for p in pyt)); qtok = {}
    for p in pyt: qtok.setdefault(p['q'], S.TOK.encode(p['q'], add_special_tokens=False).ids)
    trafy = []
    for cp in cps:
        grp = [p for p in pyt if p['cp'] == cp]; mq = min(len(qtok[p['q']]) for p in grp); me = cp - L0 + mq
        mem = [(K[li, :me], V[li, :me]) for li in range(len(m.blocks))]
        rows = torch.tensor([stream[cp - (L0 - len(qtok[p['q']])):cp].tolist() + qtok[p['q']] for p in grp], device=DEV)
        for i in range(0, len(grp), 4):
            with torch.autocast('cuda', dtype=torch.bfloat16): lg, _ = fwd(m, rows[i:i + 4], P, mem, k, od)
            for p, l in zip(grp[i:i + 4], lg[:, -1].float()):
                c = S.CAND[p['attr']]; trafy.append(dict(hop=p['hop'], kosz=p['kosz'], ok=int(c[int(l[c].argmax())] == p['odp'])))
    # jakość języka: bity ostatnich QN pozycji okien bajek, z pamięcią całego strumienia i bez niej
    v = torch.from_numpy(np.fromfile(S.SD + 'valid.bin', dtype=np.uint16)[:65 * L0 + 1].astype(np.int64)).to(DEV)
    X = torch.stack([v[i * L0:(i + 1) * L0 + 1] for i in range(64)]); memf = [(K[li], V[li]) for li in range(len(m.blocks))]; bity = {}
    iv = json.load(open(S.SD + 'info.json')); zv = iv['znaki_val'] / iv['tokeny_val']
    for nm, mm in (('bez', None), ('z_pamiecia', memf)):
        b_ = 0.0
        for i in range(0, 64, 4):
            with torch.autocast('cuda', dtype=torch.bfloat16): lg, _ = fwd(m, X[i:i + 4, :-1], P, mm, k, od)
            b_ += F.cross_entropy(lg[:, -QN:].float().transpose(1, 2), X[i:i + 4, -QN:], reduction='sum').item() / S.LOG2
        bity[nm] = b_ / (64 * QN) / zv
    tab = {}
    for h in (1, 2):
        for bk in range(len(S.KOSZE)):
            x = [t['ok'] for t in trafy if t['hop'] == h and t['kosz'] == bk]
            tab[f'{h}skok_{S.KOSZE[bk][0]}'] = (round(100 * sum(x) / len(x), 1) if x else None, len(x))
    res = dict(nazwa=nazwa, metoda='neurogeneza_kv', k=k, P=P, od=od, beta=BETA, swiat=sw, bpc_ostatnie=bity, wyniki=tab, czas_budowy=tb, czas=time.time() - t0,
               neurony=int(K.shape[1]) * K.shape[0] * K.shape[2])
    print('OCENA', json.dumps(res), flush=True)
    json.dump(res, open(f'{S.WY}ocena_{nazwa}_kv_{k}_{P}_{od}_{BETA:g}_{sw}.json', 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'ocen': ocen(a[1], int(a[2]), int(a[3]), int(a[4]))
    elif a[0] == 'test':  # zgodność: bez pamięci fwd == model(x)
        m, _ = S.wczytaj(a[1]); x = torch.randint(0, 4096, (2, 300), device=DEV)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16): print('roznica', (fwd(m, x)[0].float() - m(x).float()).abs().max().item())
