# Etap 13: „strumień wiedzy” — fakty widziane raz, pytania po długim czasie.
#   python strumien.py prep                         (dane treningowe z wplecionymi faktami + światy dev/test)
#   python strumien.py tf NAZWA d L H T             (trening transformera mini-llm-cpu)
#   python strumien.py ocen NAZWA METODA [args]     (METODA: kontekst | rag | douczanie lr kroki ; ŚWIAT=dev|test)
import json, math, os, re, sys, time, random
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mini'))
from tokenizers import Tokenizer

DD, SD, WY, DEV, LOG2 = 'dane/', 'dane/strumien/', 'wyniki13/', 'cuda', math.log(2)
os.environ.setdefault('BPE_DIR', SD); os.environ.setdefault('WYN', 'wyniki13')
TOK = Tokenizer.from_file('dane/bpe/tok.json')
ATR = {'pet': 'cat dog bird fish frog duck cow pig horse bunny bear lion mouse sheep fox owl turtle snake monkey goat',
       'color': 'red blue green yellow pink purple orange black white brown',
       'food': 'apple cake bread soup pizza cookie banana candy carrot cheese honey milk pie rice egg',
       'toy': 'ball kite doll car train truck boat drum robot block puzzle book'}
ATR = {k: v.split() for k, v in ATR.items()}
FAKT = {'pet': ' Note: {n} has a pet {v}.', 'color': ' Note: {n} likes the color {v}.', 'food': ' Note: {n} loves to eat {v}.',
        'toy': ' Note: {n} plays with a {v}.', 'friend': " Note: {n}'s friend is {v}."}
PYT = {'pet': ' Q: What pet does {n} have? A:', 'color': ' Q: What color does {n} like? A:', 'food': ' Q: What does {n} love to eat? A:',
       'toy': ' Q: What does {n} play with? A:'}
CAND = {a: [TOK.encode(' ' + w).ids[0] for w in ws] for a, ws in ATR.items()}
C_, V_ = 'bdfgklmnprstvz', 'aeiou'
KOSZE = [(0, 256), (256, 1024), (1024, 4096), (4096, 16384), (16384, 65536), (65536, 10 ** 9)]
CO = 4096  # odstęp punktów kontrolnych


def imie(rng):
    s = ''.join(rng.choice(C_) + rng.choice(V_) for _ in range(rng.choice([2, 2, 3])))
    if rng.random() < 0.4: s += rng.choice('nlrks')
    return s.capitalize()


def imiona(rng, n):
    out = set()
    while len(out) < n: out.add(imie(rng))
    return list(out)


def zdania(t): return [s for s in re.split(r'(?<=[.!?])\s+', t.strip()) if s]


def bajki(plik, maks):
    return [b.strip() for b in open(plik, encoding='utf-8', errors='ignore').read()[:maks].split('<|endoftext|>') if b.strip()]


def dokument(rng, bs):  # bajki + fakty o świeżych osobach + pytania 0..~40 zdań później
    zd = []
    for b in bs:  # zachowaj oryginalne odstępy/nowe linie między zdaniami
        cz = re.split(r'(?<=[.!?])(\s+)', b.strip()); zd += [[cz[i], cz[i + 1] if i + 1 < len(cz) else '\n'] for i in range(0, len(cz), 2)]
    n = len(zd); ws = imiona(rng, rng.randint(2, 8)); wst = {}; fakty = {}
    def gap(): r = rng.random(); return rng.randint(0, 3) if r < .5 else (rng.randint(3, 15) if r < .85 else rng.randint(15, 40))
    for w in ws:
        for a in rng.sample(list(ATR), rng.randint(1, 4)):
            p = rng.randint(0, int(n * .7)); v = rng.choice(ATR[a]); fakty[(w, a)] = (p, v)
            wst.setdefault(p, []).append(FAKT[a].format(n=w, v=v))
            if rng.random() < .6: wst.setdefault(min(n, p + 1 + gap()), []).append(PYT[a].format(n=w) + ' ' + v + '.')
        if rng.random() < .5 and len(ws) > 1:
            f = rng.choice([x for x in ws if x != w]); p = rng.randint(0, int(n * .7)); wst.setdefault(p, []).append(FAKT['friend'].format(n=w, v=f))
            for a in ATR:
                if (f, a) in fakty and rng.random() < .7:
                    q = max(p, fakty[(f, a)][0]); wst.setdefault(min(n, q + 1 + gap()), []).append(PYT[a].format(n=w + "'s friend") + ' ' + fakty[(f, a)][1] + '.')
    out = list(wst.get(0, [])) + ([' '] if 0 in wst else [])
    for i in range(n):
        out.append(zd[i][0]); out += wst.get(i + 1, []); out.append(zd[i][1])
    return ''.join(out)


def swiat(seed, Np=1000):
    rng = random.Random(seed); ws = imiona(rng, Np); osoby = {}
    for w in ws:
        osoby[w] = {a: rng.choice(ATR[a]) for a in ATR}; osoby[w]['friend'] = rng.choice([x for x in ws if x != w])
    fakty = [(w, a) for w in ws for a in list(ATR) + ['friend']]; rng.shuffle(fakty)
    wyp = [s for b in bajki(DD + 'valid.txt', 3_000_000) for s in zdania(b)]; k = 0
    segs, typ = [], []
    for w, a in fakty:
        segs.append(FAKT[a].format(n=w, v=osoby[w][a])); typ.append((w, a))
        for _ in range(rng.randint(2, 4)): segs.append(' ' + wyp[k % len(wyp)]); typ.append(None); k += 1
    ids = TOK.encode_batch(segs, add_special_tokens=False); stream = []; koniec = {}
    for e, t in zip(ids, typ):
        stream += e.ids
        if t: koniec[t] = (len(stream) - len(e.ids), len(stream))
    stream = np.array(stream, dtype=np.int64); pyt = []
    for cp in range(CO, len(stream) + 1, CO):
        for typ2 in (1, 2):
            kand = {i: [] for i in range(len(KOSZE))}
            for w in ws:
                for a in ATR:
                    if typ2 == 1:
                        e = koniec[(w, a)][1]; d = cp - e; odp = osoby[w][a]; nm = w
                    else:
                        f = osoby[w]['friend']; e1, e2 = koniec[(w, 'friend')][1], koniec[(f, a)][1]; d = cp - min(e1, e2)
                        if max(e1, e2) > cp: continue
                        odp = osoby[f][a]; nm = w + "'s friend"
                    if d < 0: continue
                    b = next(i for i, (lo, hi) in enumerate(KOSZE) if lo <= d < hi); kand[b].append((w, a, nm, odp, d))
            for b, lst in kand.items():
                for w, a, nm, odp, d in rng.sample(lst, min(len(lst), 6 if typ2 == 1 else 4)):
                    pyt.append(dict(cp=cp, hop=typ2, w=w, attr=a, q=PYT[a].format(n=nm), odp=CAND[a][ATR[a].index(odp)], d=d, kosz=b))
    return dict(stream=stream, koniec={f'{w}|{a}': v for (w, a), v in koniec.items()}, pyt=pyt, osoby=osoby)


def prep():
    os.makedirs(SD, exist_ok=True); rng = random.Random(0)
    bs = bajki(DD + 'train.txt', 200_000_000); docs = []; i = 0
    while i < len(bs):
        k = rng.randint(3, 8); docs.append(dokument(rng, bs[i:i + k])); i += k
    out = []
    for j in range(0, len(docs), 5000):
        for e in TOK.encode_batch(docs[j:j + 5000], add_special_tokens=False): out.append(0); out.extend(e.ids)
    t = np.array(out, dtype=np.uint16); t.tofile(SD + 'train.bin')
    v = np.fromfile('dane/bpe/valid.bin', dtype=np.uint16); v.tofile(SD + 'valid.bin'); import shutil; shutil.copy('dane/bpe/tok.json', SD + 'tok.json'); iv = json.load(open('dane/bpe/info.json'))
    zn = sum(map(len, docs))
    json.dump(dict(znaki_train=zn, tokeny_train=len(t), znaki_val=iv['znaki_val'], tokeny_val=iv['tokeny_val']), open(SD + 'info.json', 'w'))
    for nazwa, s in (('dev', 1), ('test', 2)):
        W = swiat(s); np.save(SD + f'{nazwa}_stream.npy', W.pop('stream')); json.dump(W, open(SD + f'{nazwa}.json', 'w'))
        print(nazwa, 'pytań', len(W['pyt']), flush=True)
    print('prep dokumentów', len(docs), 'znaków', zn, 'tokenów', len(t), flush=True)
    print('PRZYKŁAD', docs[1][:1500], flush=True)


# ------------------------------- modele -------------------------------
def tf(nazwa, d, L, H, T):
    from model import Config, GPT, make_optimizers
    from common import wsd
    os.makedirs(WY, exist_ok=True); torch.manual_seed(0)
    tr = np.fromfile(SD + 'train.bin', dtype=np.uint16); B = 8192 // T
    cfg = Config(preset='modern', V=4096, d=d, L=L, H=H, T=T); model = GPT(cfg).to(DEV)
    opts = make_optimizers(model, True, 0.03, 0.03, 3e-3, True); fwd = torch.compile(model)
    kroki = int(float(os.environ.get('EPOKI', 1)) * len(tr) / (B * T)); rng = np.random.default_rng(0); t0 = time.time()
    trg = torch.from_numpy(tr.astype(np.int32)).to(DEV); ar = torch.arange(T + 1, device=DEV)
    for k in range(kroki):
        frac = k / kroki; m = wsd(frac, 0.03, 0.45)
        for o in opts:
            for g in o.param_groups: g['lr'] = g['base_lr'] * m
        opts[0].param_groups[0]['momentum'] = 0.85 + 0.10 * min(1, frac / 0.1)
        ix = torch.from_numpy(rng.integers(0, len(tr) - T - 1, B)).to(DEV); xy = trg[ix[:, None] + ar].long()
        with torch.autocast('cuda', dtype=torch.bfloat16): loss = fwd(xy[:, :-1], xy[:, 1:])
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts: o.step()
        model.zero_grad(set_to_none=True)
        if k % 1000 == 0: print(f'{nazwa} krok {k}/{kroki} strata {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
    json.dump(dict(nazwa=nazwa, typ='tf', cfg=cfg.__dict__, czas=time.time() - t0, kroki=kroki, parametry=sum(p.numel() for p in model.parameters())),
              open(f'{WY}{nazwa}.json', 'w'))
    torch.save(model.state_dict(), f'{WY}{nazwa}.pt'); print('KONIEC', flush=True)


def wczytaj(nazwa):
    r = json.load(open(f'{WY}{nazwa}.json'))
    if r.get('typ') == 'tf':
        from model import Config, GPT
        cfg = Config(**r['cfg']); m = GPT(cfg); m.load_state_dict(torch.load(f'{WY}{nazwa}.pt')); m.T = cfg.T; m.typ = 'tf'
    else:
        import etap11 as E
        m = E.Siec(4096, r['seed'], r['siec'] == 'imp', 3 if r['siec'] == 'imp' else 0, r['mod']); m.load_state_dict(torch.load(f'{WY}{nazwa}.pt')); m.typ = 'nasza'
    return m.to(DEV).eval(), r


# ------------------------------- ocena -------------------------------
@torch.no_grad()
def bpc_bajki(m, n=200_000):  # jakość języka na zwykłych bajkach (bity/znak)
    v = torch.from_numpy(np.fromfile(SD + 'valid.bin', dtype=np.uint16)[:n].astype(np.int64)); iv = json.load(open(SD + 'info.json'))
    zv = iv['znaki_val'] / iv['tokeny_val']; bits = 0.0; cnt = 0
    if m.typ == 'tf':
        T = m.T; xs = []
        for s in range(0, len(v) - T - 1, T): xs.append(v[s:s + T + 1])
        X = torch.stack(xs)
        for i in range(0, len(X), 16):
            x = X[i:i + 16].to(DEV)
            with torch.autocast('cuda', dtype=torch.bfloat16): lg = m(x[:, :-1])
            bits += F.cross_entropy(lg.float().transpose(1, 2), x[:, 1:], reduction='sum').item() / LOG2; cnt += x[:, 1:].numel()
    else:
        Bv = 16; k = len(v) // Bv; X = torch.stack([v[i * k:(i + 1) * k] for i in range(Bv)]).to(DEV); st = m.stan(Bv)
        for k0 in range(0, k - 1, 128):
            x, y = X[:, k0:k0 + 128], X[:, k0 + 1:k0 + 129]; x = x[:, :y.shape[1]]
            lg, st, _ = m.chunk(x, st); bits += F.cross_entropy(lg.float().transpose(1, 2), y, reduction='sum').item() / LOG2; cnt += y.numel()
    return bits / cnt / zv


def logity_tf(m, wiersze):  # wiersze: listy tokenów (≤ T); logity po ostatnim tokenie
    out = []
    for i in range(0, len(wiersze), 32):
        grp = wiersze[i:i + 32]; L_ = max(map(len, grp)); X = torch.zeros(len(grp), L_, dtype=torch.long)
        for j, w in enumerate(grp): X[j, :len(w)] = torch.as_tensor(w)
        with torch.autocast('cuda', dtype=torch.bfloat16): lg = m(X.to(DEV)).float()
        out.append(lg[torch.arange(len(grp)), torch.tensor([len(w) - 1 for w in grp])])
    return torch.cat(out)


def logity_nasza(m, st, wiersze):  # ze stanu st (batch 1) rozgałęzienie na pytania
    L_ = max(map(len, wiersze)); X = torch.zeros(len(wiersze), L_, dtype=torch.long)
    for j, w in enumerate(wiersze): X[j, :len(w)] = torch.as_tensor(w)
    s2 = {k: v.expand(len(wiersze), *v.shape[1:]).contiguous() for k, v in st.items()}; X = X.to(DEV); out = []
    for k0 in range(0, L_, 128):
        lg, s2, _ = m.chunk(X[:, k0:k0 + 128], s2); out.append(lg.float())
    lg = torch.cat(out, 1); return lg[torch.arange(len(wiersze)), torch.tensor([len(w) - 1 for w in wiersze])]


def ocen(nazwa, metoda, lr=0.0, kroki=0):
    sw = os.environ.get('SWIAT', 'test'); W = json.load(open(SD + f'{sw}.json')); stream = np.load(SD + f'{sw}_stream.npy')
    m, r = wczytaj(nazwa); bpc0 = bpc_bajki(m); t0 = time.time()
    pyt = W['pyt']; cps = sorted(set(p['cp'] for p in pyt)); kon = W['koniec']
    poz_f = sorted((v[0], v[1], k) for k, v in kon.items()); fi = 0
    qtok = {}
    for p in pyt: qtok.setdefault(p['q'], TOK.encode(p['q'], add_special_tokens=False).ids)
    seg = {k: stream[v[0]:v[1]].tolist() for k, v in kon.items()}
    def rag(p):  # do 6 ostatnich faktów zawierających imię z pytania, widzianych przed punktem kontrolnym
        w = p['w']; f = [(v[1], k) for k, v in kon.items() if v[1] <= p['cp'] and (k.split('|')[0] == w or (k.endswith('|friend') and W['osoby'][k.split('|')[0]]['friend'] == w))]
        return [t for _, k in sorted(f)[-6:] for t in seg[k]]
    opt = None
    if metoda == 'douczanie':
        for p_ in m.parameters(): p_.requires_grad_(True)
        OPT = os.environ.get('OPT', 'adam')
        opt = torch.optim.SGD(m.parameters(), lr=lr) if OPT == 'sgd' else torch.optim.AdamW(m.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)
    trafy = []; st = m.stan(1) if m.typ == 'nasza' else None; poz = 0
    for cp in cps:
        if m.typ == 'nasza':  # stan płynie przez strumień
            with torch.no_grad():
                while poz < cp:
                    x = torch.from_numpy(stream[poz:min(cp, poz + 128)][None]).to(DEV); _, st, _ = m.chunk(x, st); poz += x.shape[1]
        if opt is not None:  # douczanie: po każdym fakcie k kroków na tym zdaniu (z 128 tokenami kontekstu przed nim)
            m.train()
            while fi < len(poz_f) and poz_f[fi][1] <= cp:
                a, b, _ = poz_f[fi]; fi += 1; s = max(0, b - 128); x = torch.from_numpy(stream[s:b][None]).to(DEV)
                for _ in range(kroki):
                    with torch.autocast('cuda', dtype=torch.bfloat16): lg = m(x[:, :-1]) if m.typ == 'tf' else m.chunk(x[:, :-1], m.stan(1))[0]
                    tgt = x[:, 1:].clone(); tgt[:, :a - s - 1] = -100
                    F.cross_entropy(lg.float().transpose(1, 2), tgt, ignore_index=-100).backward(); opt.step(); opt.zero_grad(set_to_none=True)
            m.eval()
        grp = [p for p in pyt if p['cp'] == cp]; wiersze = []
        for p in grp:
            q = (rag(p) if metoda == 'rag' else []) + qtok[p['q']]
            ctx = stream[max(0, cp - (m.T - len(q))):cp].tolist() if m.typ == 'tf' else []
            wiersze.append(ctx + q)
        with torch.no_grad():
            lg = logity_tf(m, wiersze) if m.typ == 'tf' else logity_nasza(m, st, wiersze)
        for p, l in zip(grp, lg):
            c = CAND[p['attr']]; trafy.append(dict(hop=p['hop'], kosz=p['kosz'], ok=int(c[int(l[c].argmax())] == p['odp'])))
    bpc1 = bpc_bajki(m) if opt is not None else bpc0
    tab = {}
    for h in (1, 2):
        for b in range(len(KOSZE)):
            x = [t['ok'] for t in trafy if t['hop'] == h and t['kosz'] == b]
            tab[f'{h}skok_{KOSZE[b][0]}'] = (round(100 * sum(x) / len(x), 1) if x else None, len(x))
    res = dict(opt=os.environ.get('OPT', 'adam'), nazwa=nazwa, metoda=metoda, lr=lr, kroki=kroki, swiat=sw, bpc_przed=bpc0, bpc_po=bpc1, wyniki=tab, czas=time.time() - t0)
    tag = f'{nazwa}_{metoda}' + (f'_{os.environ.get("OPT", "adam")}_{lr:g}_{kroki}' if metoda == 'douczanie' else '') + f'_{sw}'
    print('OCENA', json.dumps(res), flush=True); json.dump(res, open(f'{WY}ocena_{tag}.json', 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prep': prep()
    elif a[0] == 'tf': tf(a[1], *map(int, a[2:6]))
    elif a[0] == 'ocen': ocen(a[1], a[2], float(a[3]) if len(a) > 3 else 0.0, int(a[4]) if len(a) > 4 else 0)
