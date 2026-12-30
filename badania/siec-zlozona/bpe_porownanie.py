# Porównanie z mini-llm-cpu (transformer z BPE 4096 + Muon) na TYCH SAMYCH danych i TEJ SAMEJ metryce (bity/znak walidacji 1M znaków).
#   python bpe_porownanie.py prep
#   python bpe_porownanie.py train NAZWA PRESET d L H ZNAKI
#   python bpe_porownanie.py ckpt SCIEZKA_PT SCIEZKA_TOK      (ocena gotowego modelu z repozytorium)
import json, math, os, sys, time
import numpy as np, torch, torch.nn.functional as F
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'mini'))
from model import Config, GPT, make_optimizers
from common import wsd, cosine
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

DD = 'dane'; BD = 'dane/bpe/'; DEV = 'cuda'


def teksty():
    tr = open(f'{DD}/train.txt', encoding='utf-8', errors='ignore').read().replace('<|endoftext|>', '\x03')[:200_000_000]
    va = open(f'{DD}/valid.txt', encoding='utf-8', errors='ignore').read().replace('<|endoftext|>', '\x03')[:1_000_000]
    return tr, va


def koduj(tok, tekst, eot):  # dokładnie ten sam tekst co sieci znakowe: każdy separator \x03 = token eot
    segs = tekst.split('\x03'); out = []
    for i in range(0, len(segs), 10000):
        for j, e in enumerate(tok.encode_batch(segs[i:i + 10000])):
            if i + j > 0: out.append(eot)
            out.extend(e.ids)
    return np.array(out, dtype=np.uint16)


def prep():
    os.makedirs(BD, exist_ok=True); tr, va = teksty()
    docs = tr.split('\x03')
    tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False); tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(docs[:100000], trainers.BpeTrainer(vocab_size=4096, special_tokens=['<|eot|>'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(BD + 'tok.json'); eot = tok.token_to_id('<|eot|>')
    t = koduj(tok, tr, eot); v = koduj(tok, va, eot); t.tofile(BD + 'train.bin'); v.tofile(BD + 'valid.bin')
    json.dump(dict(znaki_train=len(tr), tokeny_train=len(t), znaki_val=len(va), tokeny_val=len(v)), open(BD + 'info.json', 'w'))
    print('prep', len(tr) / len(t), len(va) / len(v), flush=True)


@torch.no_grad()
def ocena(model, val, znaki, T, krok=None):  # okna T, przesuw T/2; liczymy tylko drugą połowę (kontekst ≥ T/2), pierwsze okno w całości
    krok = krok or T // 2; model.eval(); x = torch.from_numpy(val.astype(np.int64)); bits = 0.0; n = 0; poz = []
    for s in range(0, len(x) - 1, krok):
        e = min(s + T, len(x) - 1); a = 0 if s == 0 else T - krok
        if e - s <= a: break
        poz.append((s, e, a))
    for i in range(0, len(poz), 64):
        grp = poz[i:i + 64]; L_ = max(e - s for s, e, a in grp)
        X = torch.zeros(len(grp), L_, dtype=torch.long); Y = torch.full((len(grp), L_), -100, dtype=torch.long)
        for j, (s, e, a) in enumerate(grp):
            X[j, :e - s] = x[s:e]; Y[j, a:e - s] = x[s + 1 + a:e + 1]
        with torch.autocast('cuda', dtype=torch.bfloat16):
            lg = model(X.to(DEV))
        l = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), Y.to(DEV).reshape(-1), ignore_index=-100, reduction='sum')
        bits += l.item() / math.log(2); n += (Y != -100).sum().item()
    model.train(); return bits / znaki, n


def energia(c, zn_na_tok, ctx):  # pJ/znak, model 45 nm jak u nas: MAC 4.6 pJ
    mac = c.L * (12 * c.d * c.d + (c.d * c.H if c.gate else 0)) + 2 * c.L * ctx * c.d + c.d * c.V
    return 4.6 * mac / zn_na_tok


def train(nazwa, preset, d, L, H, znaki):
    torch.manual_seed(0); info = json.load(open(BD + 'info.json')); zpt = info['znaki_train'] / info['tokeny_train']
    tr = np.memmap(BD + 'train.bin', dtype=np.uint16, mode='r'); va = np.fromfile(BD + 'valid.bin', dtype=np.uint16)
    T, B = 256, 32; cfg = Config(preset=preset, V=4096, d=d, L=L, H=H, T=T); model = GPT(cfg).to(DEV)
    npar = sum(p.numel() for p in model.parameters()); muon = preset == 'modern'
    opts = make_optimizers(model, muon, 0.03, 0.03, 2e-3 if preset == 'gpt2' else 3e-3, True)
    try:
        fwd = torch.compile(model); x0 = torch.zeros(B, T, dtype=torch.long, device=DEV)
        with torch.autocast('cuda', dtype=torch.bfloat16): fwd(x0, x0).backward()
        model.zero_grad(set_to_none=True); kompil = True
    except Exception as ex:
        print('bez kompilacji:', repr(ex)[:200], flush=True); fwd = model; kompil = False
    kroki = int(znaki / zpt / (B * T)); rng = np.random.default_rng(0); t0 = time.time()
    sched = (lambda f: wsd(f, 0.03, 0.45)) if muon else cosine
    for k in range(kroki):
        frac = k / kroki; m = sched(frac)
        for o in opts:
            for g in o.param_groups: g['lr'] = g['base_lr'] * m
        if muon: opts[0].param_groups[0]['momentum'] = 0.85 + 0.10 * min(1, frac / 0.1)
        ix = rng.integers(0, len(tr) - T - 1, B)
        xy = torch.from_numpy(np.stack([tr[i:i + T + 1] for i in ix]).astype(np.int64)).to(DEV, non_blocking=True)
        with torch.autocast('cuda', dtype=torch.bfloat16): loss = fwd(xy[:, :-1], xy[:, 1:])
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        for o in opts: o.step()
        model.zero_grad(set_to_none=True)
        if k % 500 == 0: print(f'{nazwa} krok {k}/{kroki} strata {loss.item():.3f} {time.time() - t0:.0f}s', flush=True)
    czas = time.time() - t0; bpc, n = ocena(model, va, info['znaki_val'], T)
    zv = info['znaki_val'] / info['tokeny_val']
    res = dict(nazwa=nazwa, preset=preset, d=d, L=L, H=H, parametry=npar, znaki=znaki, kroki=kroki, tokeny=kroki * B * T, czas=czas, kompilacja=kompil,
               bpc=bpc, znaki_na_token_val=zv, energia_pJ_ctx128=energia(cfg, zv, 128), energia_pJ_ctx256=energia(cfg, zv, 256))
    print('WYNIK', json.dumps(res), flush=True); os.makedirs('wyniki_bpe', exist_ok=True)
    json.dump(res, open(f'wyniki_bpe/{nazwa}.json', 'w'), indent=1); torch.save(model.state_dict(), f'wyniki_bpe/{nazwa}.pt')


def ckpt(pt, tokp):
    ck = torch.load(pt, map_location='cpu', weights_only=False); cfg = Config.from_dict(ck['config'])
    m = GPT(cfg); m.load_state_dict(ck['model']); m.to(DEV)
    tok = Tokenizer.from_file(tokp); eot = tok.token_to_id('<|eot|>'); _, va = teksty(); v = koduj(tok, va, eot)
    bpc, n = ocena(m, v, len(va), cfg.T); zv = len(va) / len(v)
    res = dict(nazwa='repo_5min', parametry=sum(p.numel() for p in m.parameters()), wynik_repo=ck.get('result'), bpc=bpc, znaki_na_token_val=zv,
               energia_pJ_ctx128=energia(cfg, zv, 128), energia_pJ_ctx256=energia(cfg, zv, 256))
    print('WYNIK', json.dumps(res), flush=True); os.makedirs('wyniki_bpe', exist_ok=True); json.dump(res, open('wyniki_bpe/repo_5min.json', 'w'), indent=1)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a[0] == 'prep': prep()
    elif a[0] == 'train': train(a[1], a[2], int(a[3]), int(a[4]), int(a[5]), float(a[6]))
    elif a[0] == 'ckpt': ckpt(a[1], a[2])
