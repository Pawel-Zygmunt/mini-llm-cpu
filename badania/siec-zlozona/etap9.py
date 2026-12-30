# Etap 9: nauka nowych FAKTÓW na bieżąco i pytania o nie po wielu bajkach.
#   SZER=192 python etap9.py WAR KATALOG_MODELI OUT
import json, math, os, random, re, sys, time
import torch
import torch.nn.functional as F
import zlozona as Z
import etap7 as S7
import etap8 as S8
from etap7 import DEV, L, LOG2, chunk_f, M0, M1, ocena_tekstu, pakuj, nll_strumieni, wczytaj, koduj

JEDZ = ['apples', 'carrots', 'cookies', 'cheese', 'soup', 'bread', 'grapes', 'pie']
KOLOR = ['red', 'blue', 'green', 'yellow', 'pink', 'purple', 'orange', 'brown']
MIEJSCE = ['cave', 'castle', 'forest', 'farm', 'boat', 'garden', 'village', 'tower']
CECHY = {'jedzenie': JEDZ, 'kolor': KOLOR, 'miejsce': MIEJSCE}
FAKT = {'jedzenie': '{N} loved to eat {v}.', 'kolor': "{N}'s favorite color was {v}.", 'miejsce': '{N} lived in a {v}.'}
PYT_DOSL = {'jedzenie': ' {N} loved to eat', 'kolor': " {N}'s favorite color was", 'miejsce': ' {N} lived in a'}
PYT_INNE = {'jedzenie': ' One day, {N} was hungry. {N} ate some', 'kolor': ' {N} liked the color', 'miejsce': ' At night, {N} went home to the'}
EKSPOZYCJE = [1] * 8 + [3] * 8 + [10] * 8
N_KONTROL = 4


def wstep(N, kind): return f'Once upon a time, there was a little {kind} named {N}.'


def imiona(n, zakazane, rng):
    sp, sa = 'bdfgklmnprstvz', 'aeiou'; out = []
    while len(out) < n:
        w = (rng.choice(sp).upper() + rng.choice(sa) + rng.choice(sp) + rng.choice(sp) + rng.choice(sa))
        if w not in out and re.search(r'\b' + w.lower() + r'\b', zakazane) is None: out.append(w)
    return out


def przygotuj(d):
    itos = d['itos']; dec = lambda t: ''.join(itos[i] for i in t.tolist())
    tail = [s for s in dec(d['train'][200_000_000:]).split('\x03') if len(s) > 50]
    val = [s for s in dec(d['val']).split('\x03') if len(s) > 50]
    zak = (dec(d['train'][:20_000_000]) + dec(d['train'][200_000_000:]) + dec(d['val'])).lower()
    rng = random.Random(2026); rng.shuffle(tail)
    nm = imiona(24 + N_KONTROL, zak, rng); ent, kontrol = nm[:24], nm[24:]
    przyp = {c: rng.sample(v * 3, 24) for c, v in CECHY.items()}   # każda wartość u 3 postaci
    E = [dict(N=ent[i], kind=('girl' if i % 2 == 0 else 'boy'), ekspozycje=EKSPOZYCJE[i], **{c: przyp[c][i] for c in CECHY}) for i in range(24)]
    rng.shuffle(E); ti = 0; ucz = []
    for e in E:
        for _ in range(e['ekspozycje']):
            f = [FAKT[c].format(N=e['N'], v=e[c]) for c in CECHY]; rng.shuffle(f)
            ucz.append(wstep(e['N'], e['kind']) + ' ' + ' '.join(f) + '\n\n' + tail[ti].strip() + '\n'); ti += 1
    norm = [tail[ti + i] for i in range(88)]; ti += 88
    dzien = ucz + norm; rng.shuffle(dzien)
    strumien = dzien + [tail[ti + i] for i in range(1000)]
    filler = [v.strip()[:600] for v in val[:24]]
    return dict(E=E, kontrol=kontrol, strumien=strumien, filler=filler)


def sondy(model, meth, P, enc, kontekst=False):
    teksty, idx = [], []
    for ei, e in enumerate(P['E']):
        for c, wart in CECHY.items():
            for rodz, PY in (('dosl', PYT_DOSL), ('inne', PYT_INNE)):
                for imie in [e['N']] + ([] if kontekst else P['kontrol']):
                    pre = wstep(imie, e['kind'])
                    if kontekst:
                        f = [FAKT[cc].format(N=imie, v=e[cc]) for cc in CECHY]
                        pre += ' ' + ' '.join(f) + '\n\n' + P['filler'][ei] + '\n\n' + PY[c].format(N=imie).lstrip()
                    else: pre += PY[c].format(N=imie)
                    for v in wart:
                        kand = ' ' + v + '.'; teksty.append(pre + kand); idx.append((ei, c, rodz, imie == e['N'], v, len(pre), len(kand)))
    X, poz = pakuj(teksty, enc); nll = nll_strumieni(model, meth, X).cpu()
    wyn = {}
    for (ei, c, rodz, wlasne, v, a, ln), (j, p0) in zip(idx, poz):
        sc = -nll[j, p0 + a - 1:p0 + a + ln - 1].sum().item()
        k = (ei, c, rodz); w = wyn.setdefault(k, {'wl': {}, 'kt': {}})
        if wlasne: w['wl'][v] = sc
        else: w['kt'][v] = w['kt'].get(v, 0.0) + sc / N_KONTROL
    out = {}
    for (ei, c, rodz), w in wyn.items():
        e = P['E'][ei]; praw = e[c]
        surowe = max(w['wl'], key=w['wl'].get) == praw
        kal = max(w['wl'], key=lambda v: w['wl'][v] - w['kt'].get(v, 0.0)) == praw if w['kt'] else surowe
        o = out.setdefault(f"{rodz}_{e['ekspozycje']}", [0, 0, 0]); o[0] += surowe; o[1] += kal; o[2] += 1
    return {k: dict(trafnosc=v[0] / v[2], skalibrowana=v[1] / v[2], n=v[2]) for k, v in sorted(out.items())}


def main(war, kat, out):
    os.makedirs(out, exist_ok=True)
    d = torch.load(f'{Z.DD}/zn200.pt'); itos = d['itos']; V = len(itos); enc = koduj(itos)
    pk = f'{Z.DD}/etap9.pt'
    if not os.path.exists(pk): torch.save(przygotuj(d), pk)
    P = torch.load(pk); D7 = torch.load(f'{Z.DD}/etap7.pt')
    old = d['train'][:20_000_000]; starty = (old[:-200] == 0).nonzero()[:, 0]; gs = torch.Generator().manual_seed(7)
    def stare():
        p = starty[torch.randint(len(starty), (1,), generator=gs)].item(); w = old[p:p + L + 1].long().to(DEV)[None]
        return w[:, :-1], w[:, 1:]
    val_ids = d['val']; dev_ids = torch.tensor(sum(([0] + enc(t) for t in D7['dev']['walid']), []))
    T = S8.T_KNN[war]; szer = S7.E.D_MOD

    @torch.no_grad()
    def centroidy(model):
        Bv = 32; ln_ = 2_000_000 // Bv; X = torch.stack([old[i * ln_:(i + 1) * ln_] for i in range(Bv)]).long().to(DEV); st = model.stan(Bv); fs = []
        for k0 in range(0, X.shape[1] - 1, L):
            f, _, st = chunk_f(model, X[:, k0:k0 + L], st); fs.append(f.reshape(-1, f.shape[-1]))
        fs = torch.cat(fs); fs = fs[torch.randperm(len(fs), generator=torch.Generator().manual_seed(3))[:100_000].to(DEV)].float()
        c = fs[:S8.NCENT].clone()
        for _ in range(15):
            a = (-2 * fs @ c.T + (c ** 2).sum(1)[None]).argmin(1); cnt = torch.bincount(a, minlength=S8.NCENT)
            c = torch.zeros_like(c).index_add_(0, a, fs) / cnt.clamp(min=1)[:, None].float() + (cnt == 0)[:, None] * c
        return c

    def przebieg(model, meth):
        st = model.stan(1); r = {}
        for dz in range(0, len(P['strumien']), 100):
            ids = []
            for t in P['strumien'][dz:dz + 100]: ids += [0] + enc(t)
            ids = torch.tensor(ids + [0], device=DEV)[None]
            for k0 in range(0, ids.shape[1] - 1, L):
                x, y = ids[:, k0:k0 + L], ids[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]; _, _, st = meth.krok(x, y, st)
            meth.koniec_dnia()
            if dz + 100 == 200: r['po_nauce'] = sondy(model, meth, P, enc)
        r['koniec'] = sondy(model, meth, P, enc); r['bpc_val'] = ocena_tekstu(model, meth, val_ids); r['koszt'] = meth.koszt()
        return r

    for s_ in (0, 1):
        sc = f'{kat}/{war}_{s_}.pt'; m0 = wczytaj(war, s_, sc, V); z = M0(m0, {}); t0 = time.time()
        res = dict(war=war, seed=s_, szerokosc=szer, M0=dict(koniec=sondy(m0, z, P, enc), bpc_val=ocena_tekstu(m0, z, val_ids)),
                   w_kontekscie=sondy(m0, z, P, enc, kontekst=True))
        print('M0', s_, json.dumps(res['M0']), '\nKONTEKST', json.dumps(res['w_kontekscie']), flush=True)
        cent = centroidy(m0)
        # bramka jak w etapie 8: M5 na dev -> bramka startowa, M6 (C=50k) na dev -> bramka końcowa
        g = torch.tensor([-2.0, 0, 0, 0], device=DEV)
        for cfg in (dict(gate=g), dict(C=50_000, gate=None)):
            if cfg['gate'] is None: cfg['gate'] = g
            m = wczytaj(war, s_, sc, V); meth = S8.Pam(m, cfg, T, cent, stare); S8.czytaj(m, meth, D7['dev']['strumien'], enc)
            g = S8.dopasuj_bramke(m, meth, D7['dev'], enc, dev_ids)
        res['bramka'] = g.tolist()
        for nazwa, mk in (('M1_naiwne', lambda m: M1(m, dict(lr=3e-5))),
                          ('M6_pamiec_oszczedna', lambda m: S8.Pam(m, dict(C=50_000, gate=g), T, cent, stare))):
            m = wczytaj(war, s_, sc, V); r = przebieg(m, mk(m)); r['dBPC'] = r['bpc_val'] - res['M0']['bpc_val']; res[nazwa] = r
            print(nazwa, s_, json.dumps(r), flush=True)
        res['czas'] = time.time() - t0
        json.dump(res, open(f'{out}/{war}_d{szer}_{s_}.json', 'w'), indent=1)
    print('KONIEC', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
