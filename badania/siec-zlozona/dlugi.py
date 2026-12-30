# Etap 12: długi tekst (książki PG-19). Ten sam tokenizer BPE 4096 dla wszystkich, ocena książka po książce od jej początku.
#   python dlugi.py prep
#   python dlugi.py tf NAZWA d L H T            (transformer mini-llm-cpu modern, 200M znaków)
#   python dlugi.py ocen NAZWA                  (nasza sieć z wyniki12/NAZWA.pt|json albo transformer)
import json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mini'))
from model import Config, GPT, make_optimizers
from common import wsd

PG, BD, WY, DEV = 'dane/pg19/', 'dane/bpe_pg/', 'wyniki12/', 'cuda'
os.environ.setdefault('BPE_DIR', BD); os.environ.setdefault('WYN', 'wyniki12')
LOG2 = math.log(2); ZNAKI, VAL_ZN, DALEKO = 200_000_000, 200_000, 2048
KOSZE = [(0, 256), (256, 1024), (1024, 4096), (4096, 16384), (16384, 10 ** 9)]


def prep():
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders
    os.makedirs(BD, exist_ok=True)
    tr = []; n = 0
    for b in pq.read_table(PG + 'train_0.parquet').column('text').to_pylist():
        tr.append(b[:ZNAKI - n]); n += len(tr[-1])
        if n >= ZNAKI: break
    va = [b[:VAL_ZN] for b in pq.read_table(PG + 'validation_0.parquet').column('text').to_pylist()]
    tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
    probe = [b[i:i + 100_000] for b in tr[:200] for i in range(0, min(len(b), 300_000), 100_000)]
    tok.train_from_iterator(probe, trainers.BpeTrainer(vocab_size=4096, special_tokens=['<|eot|>'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(BD + 'tok.json'); assert tok.token_to_id('<|eot|>') == 0

    def koduj(ks):  # każda książka poprzedzona tokenem 0
        out, gr = [], []
        for e in tok.encode_batch(ks): gr.append(len(out)); out.append(0); out.extend(e.ids)
        return np.array(out, dtype=np.uint16), gr
    t, _ = koduj(tr); v, gr = koduj(va); t.tofile(BD + 'train.bin'); v.tofile(BD + 'valid.bin')
    json.dump(dict(znaki_train=n, tokeny_train=len(t), znaki_val=sum(map(len, va)), tokeny_val=len(v), ksiazek_train=len(tr),
                   granice_val=gr, znaki_ksiazek_val=list(map(len, va))), open(BD + 'info.json', 'w'))
    print('prep', len(tr), 'książek', n / len(t), 'zn/tok train', sum(map(len, va)) / len(v), 'zn/tok val', flush=True)


def ksiazki():
    info = json.load(open(BD + 'info.json')); v = np.fromfile(BD + 'valid.bin', dtype=np.uint16).astype(np.int64)
    gr = info['granice_val'] + [len(v)]
    return info, [v[gr[i]:gr[i + 1]] for i in range(len(gr) - 1)]


def maski(ks):  # rzadki token, para (poprzedni, bieżący) była już w książce, ale nie w ostatnich DALEKO tokenach
    cnt = np.bincount(np.fromfile(BD + 'train.bin', dtype=np.uint16), minlength=4096); czeste = set(np.argsort(-cnt)[:500].tolist())
    out = []
    for x in ks:
        m = np.zeros(len(x) - 1, bool); ost = {}
        for p in range(1, len(x)):
            kl = (int(x[p - 1]), int(x[p]))
            if kl in ost and p - ost[kl] > DALEKO and kl[1] not in czeste: m[p - 1] = True
            ost[kl] = p
        out.append(m)
    return out


@torch.no_grad()
def bity_tf(model, ks, T):  # bity na każdy przewidywany token (x[1:]) każdej książki
    okna = []
    for bi, x in enumerate(ks):
        for s in range(0, len(x) - 1, T // 2):
            e = min(s + T, len(x) - 1); a = 0 if s == 0 else T // 2
            if e - s <= a: break
            okna.append((bi, s, e, a))
    out = [np.zeros(len(x) - 1, np.float32) for x in ks]; G = max(1, 65536 // T)
    for i in range(0, len(okna), G):
        grp = okna[i:i + G]; L_ = max(e - s for _, s, e, _ in grp)
        X = torch.zeros(len(grp), L_, dtype=torch.long); Y = torch.zeros(len(grp), L_, dtype=torch.long)
        for j, (bi, s, e, a) in enumerate(grp):
            X[j, :e - s] = torch.from_numpy(ks[bi][s:e]); Y[j, :e - s] = torch.from_numpy(ks[bi][s + 1:e + 1])
        with torch.autocast('cuda', dtype=torch.bfloat16): lg = model(X.to(DEV))
        b = (F.cross_entropy(lg.float().transpose(1, 2), Y.to(DEV), reduction='none') / LOG2).cpu().numpy()
        for j, (bi, s, e, a) in enumerate(grp): out[bi][s + a:e] = b[j, a:e - s]
    return out


@torch.no_grad()
def bity_nasza(model, ks, L=128):
    n = max(map(len, ks)); X = torch.zeros(len(ks), n + 1, dtype=torch.long)
    for i, x in enumerate(ks): X[i, :len(x)] = torch.from_numpy(x)
    X = X.to(DEV); st = model.stan(len(ks)); res = []
    for k0 in range(0, n - 1, L):
        x, y = X[:, k0:k0 + L], X[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]
        lg, st, _ = model.chunk(x, st)
        res.append((F.cross_entropy(lg.float().transpose(1, 2), y, reduction='none') / LOG2).cpu())
    b = torch.cat(res, 1).numpy()
    return [b[i, :len(x) - 1] for i, x in enumerate(ks)]


def podsumuj(nazwa, bity, info, ks, ms, extra):
    tot = sum(b.sum() for b in bity); bpc = tot / sum(info['znaki_ksiazek_val'])
    kosze = {}
    for lo, hi in KOSZE:
        s = sum(b[lo:hi].sum() for b in bity); c = sum(len(b[lo:hi]) for b in bity); kosze[f'{lo}-{hi}'] = float(s / max(c, 1))
    dal = float(sum(b[m].sum() for b, m in zip(bity, ms)) / max(1, sum(m.sum() for m in ms)))
    res = dict(nazwa=nazwa, bpc=float(bpc), bity_na_token_poz=kosze, bity_dalekie=dal, n_dalekie=int(sum(m.sum() for m in ms)), **extra)
    print('OCENA', json.dumps(res), flush=True); json.dump(res, open(f'{WY}{nazwa}_ocena.json', 'w'), indent=1)


def energia_tf(c, zv, ctx):
    return 4.6 * (c.L * (12 * c.d * c.d + c.d * c.H) + 2 * c.L * ctx * c.d + c.d * c.V) / zv


def tf(nazwa, d, L, H, T):
    os.makedirs(WY, exist_ok=True); SEED = int(os.environ.get('SEED', 0)); torch.manual_seed(SEED); info = json.load(open(BD + 'info.json'))
    zpt = info['znaki_train'] / info['tokeny_train']; zv = info['znaki_val'] / info['tokeny_val']
    tr = np.fromfile(BD + 'train.bin', dtype=np.uint16); B = 8192 // T
    cfg = Config(preset='modern', V=4096, d=d, L=L, H=H, T=T); model = GPT(cfg).to(DEV)
    npar = sum(p.numel() for p in model.parameters()); opts = make_optimizers(model, True, 0.03, 0.03, 3e-3, True)
    fwd = torch.compile(model); kroki = int(len(tr) / (B * T)); rng = np.random.default_rng(SEED); t0 = time.time()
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
    czas = time.time() - t0; model.eval(); torch.save(dict(cfg=cfg.__dict__, sd=model.state_dict()), f'{WY}{nazwa}.pt')
    info, ks = ksiazki(); ms = maski(ks)
    podsumuj(nazwa, bity_tf(model, ks, T), info, ks, ms, dict(typ='tf', d=d, L=L, T=T, parametry=npar, czas=czas, kroki=kroki,
             energia_pJ=energia_tf(cfg, zv, T)))
    print('KONIEC', flush=True)


def ocen(nazwa):  # nasza sieć wytrenowana przez etap11 (WYN=wyniki12)
    import etap11 as E
    r = json.load(open(f'{WY}{nazwa}.json')); m = E.Siec(4096, r['seed'], r['siec'] == 'imp', 3 if r['siec'] == 'imp' else 0, r['mod']).to(DEV)
    m.load_state_dict(torch.load(f'{WY}{nazwa}.pt')); m.eval()
    info, ks = ksiazki(); ms = maski(ks); t0 = time.time(); b = bity_nasza(m, ks)
    podsumuj(nazwa, b, info, ks, ms, dict(typ='nasza', d=r['szer'], parametry=r['parametry'], czas=r['czas'], kroki=r['kroki'],
             energia_pJ=r['energia_pJ'], czas_oceny=time.time() - t0))
    print('KONIEC', flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prep': prep()
    elif a[0] == 'tf': tf(a[1], *map(int, a[2:6]))
    elif a[0] == 'ocen': ocen(a[1])
