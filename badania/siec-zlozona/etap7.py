# Etap 7: nauka na bieżąco (nowe zmyślone słowa) bez zapominania.
#   python etap7.py WAR OUT        (strojenie na zbiorze dev na ziarnie 0, potem test na ziarnach 0 i 1)
# Metody: M0 brak nauki | M1 naiwne douczanie online | M2 sen (konsolidacja zaskakujących okien, z/bez starych danych)
#         M3 pamięć długa (epizodyczna, kNN, bez gradientu) | M4 statystyki klas (LDA, jak Life Engineering, bez gradientu)
import json, math, os, random, re, sys, time, copy
import torch
import torch.nn.functional as F
import zlozona as Z
import etap2 as E

DEV, L, LOG2 = Z.DEV, Z.L, Z.LOG2
SLOWA = {'dog': 'wug', 'cat': 'dax', 'ball': 'blicket', 'tree': 'fep', 'bird': 'zavel',
         'park': 'kroop', 'box': 'mibble', 'car': 'yorn', 'hat': 'plonk', 'bear': 'drax'}
SLOWA_DEV = {'toy': 'glorp', 'sun': 'snerf', 'flower': 'vimble'}
N_UCZ, N_TEST, N_ZAKL, DZIEN = 10, 25, 1000, 100


# ---------- dane ----------
def zamien(s, noun, nowe):
    out, occ, last = [], [], 0
    for m in re.finditer(r'\b(' + noun + r')(s?)\b', s, flags=re.I):
        out.append(s[last:m.start()]); w = nowe.capitalize() if m.group(1)[0].isupper() else nowe
        pos = sum(map(len, out)); occ.append((pos, len(w))); out.append(w + m.group(2)); last = m.end()
    out.append(s[last:]); return ''.join(out), occ


def przygotuj(d):
    itos = d['itos']; dec = lambda t: ''.join(itos[i] for i in t.tolist())
    tail = [s for s in dec(d['train'][200_000_000:]).split('\x03') if len(s) > 50]
    val = [s for s in dec(d['val']).split('\x03') if len(s) > 50]
    rng = random.Random(1234); rng.shuffle(tail); rv = random.Random(99); vi = list(range(len(val))); rv.shuffle(vi)
    used = set(); has = lambda s, n: re.search(r'\b' + n + r's?\b', s, flags=re.I) is not None
    def bierz(pool, n, cond):
        r = []
        for i, s in enumerate(pool):
            if len(r) == n: break
            if i not in used and cond(s): r.append(i); used.add(i)
        return r
    D = {}
    for nm, slow, npool_test in (('glowny', SLOWA, 'val'), ('dev', SLOWA_DEV, 'tail')):
        ucz, test = [], []
        for noun, nw in slow.items():
            for i in bierz(tail, N_UCZ, lambda s: has(s, noun)): ucz.append(zamien(tail[i], noun, nw)[0])
        for noun, nw in slow.items():
            if npool_test == 'val': idx = [j for j in vi if has(val[j], noun)][:N_TEST]; src = [val[j] for j in idx]
            else: src = [tail[i] for i in bierz(tail, 20, lambda s: has(s, noun))]
            for s in src:
                t, occ = zamien(s, noun, nw); test.append(dict(slowo=nw, tekst=t, occ=occ, oryg=s, occ_oryg=zamien(s, noun, noun)[1]))
        rng.shuffle(ucz)
        zakl = [tail[i] for i in bierz(tail, N_ZAKL if nm == 'glowny' else 300, lambda s: True)]
        D[nm] = dict(strumien=ucz + zakl, test=test)
    D['dev']['walid'] = [tail[i] for i in bierz(tail, 200, lambda s: True)]
    return D


def koduj(itos):
    stoi = {c: i for i, c in enumerate(itos)}
    return lambda s: [stoi.get(c, 1) for c in s]


# ---------- model z cechami ----------
def chunk_f(model, x, st):
    h = model.tok(x); st2 = {}
    seg = torch.cumsum((x == 0).long(), 1) if model.reset else None
    for i, b in enumerate(model.bloki):
        m, st2[f'c{i}'], st2[f'S{i}'] = b.mix(b.wej(b.ln1, getattr(b, 'e1', None), h), st[f'c{i}'], st[f'S{i}'], seg); h = h + m
        m, _ = b.mlp(b.wej(b.ln2, getattr(b, 'e3', None), h)); h = h + m
    f = model.ln(h); return f, model.head(f), st2


# ---------- metody ----------
class M0:
    nazwa = 'M0_brak'
    def __init__(s, model, cfg): s.model = model; s.cfg = cfg
    def logp(s, f, lg): return F.log_softmax(lg.float(), -1)
    def krok(s, x, y, st):
        with torch.no_grad(): f, lg, st2 = chunk_f(s.model, x, st)
        return f, lg, {k: v.detach() for k, v in st2.items()}
    def koniec_dnia(s): pass
    def koszt(s): return {}


class M1(M0):  # naiwne douczanie: krok Adama po każdym oknie
    nazwa = 'M1_naiwne'
    def __init__(s, model, cfg):
        super().__init__(model, cfg); s.opt = torch.optim.Adam(model.parameters(), lr=cfg['lr']); s.n = 0
    def krok(s, x, y, st):
        f, lg, st2 = chunk_f(s.model, x, st)
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
        s.opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(s.model.parameters(), 1.0); s.opt.step(); s.n += 1
        return f.detach(), lg.detach(), {k: v.detach() for k, v in st2.items()}
    def koszt(s): return dict(kroki_gradientu=s.n)


class M2(M0):  # sen: w dzień tylko pamięć szybka; w nocy powtórka 25% najbardziej zaskakujących okien (2 przejścia)
    nazwa = 'M2_sen'
    def __init__(s, model, cfg, stare):
        super().__init__(model, cfg); s.opt = torch.optim.Adam(model.parameters(), lr=cfg['lr'])
        s.bufor = []; s.stare = stare; s.n = 0
        if not cfg['stare']: s.nazwa = 'M2_sen_bez_starych'
    def krok(s, x, y, st):
        with torch.no_grad(): f, lg, st2 = chunk_f(s.model, x, st)
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1)).item()
        s.bufor.append((ce, x.clone(), y.clone(), {k: v.clone() for k, v in st.items()}))
        return f, lg, {k: v.detach() for k, v in st2.items()}
    def koniec_dnia(s):
        b = sorted(s.bufor, key=lambda t: -t[0])[:max(1, len(s.bufor) // 4)]; s.bufor = []
        g = torch.Generator().manual_seed(len(b))
        for _ in range(2):
            for j in torch.randperm(len(b), generator=g).tolist():
                _, x, y, st = b[j]
                _, lg, _ = chunk_f(s.model, x, st); loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                if s.cfg['stare']:
                    xo, yo = s.stare(); _, lgo, _ = chunk_f(s.model, xo, s.model.stan(1))
                    loss = 0.5 * (loss + F.cross_entropy(lgo.reshape(-1, lgo.shape[-1]), yo.reshape(-1)))
                s.opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(s.model.parameters(), 1.0); s.opt.step(); s.n += 1
    def koszt(s): return dict(kroki_gradientu=s.n)


class M3(M0):  # pamięć epizodyczna: zapis (cecha kontekstu -> następny znak) gdy zaskoczenie > θ bitów
    nazwa = 'M3_pamiec_dluga'
    def __init__(s, model, cfg):
        super().__init__(model, cfg); s.K = []; s.Vv = []; s.Kt = None
    def krok(s, x, y, st):
        f, lg, st2 = M0.krok(s, x, y, st)
        nll = F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), y.reshape(-1), reduction='none') / LOG2
        m = nll > s.cfg['theta']
        if m.any(): s.K.append(f.reshape(-1, f.shape[-1])[m].half()); s.Vv.append(y.reshape(-1)[m]); s.Kt = None
        return f, lg, st2
    def logp(s, f, lg):
        lp = F.log_softmax(lg.float(), -1)
        if not s.K: return lp
        if s.Kt is None: s.Kt = torch.cat(s.K); s.Vt = torch.cat(s.Vv); s.kn = (s.Kt.float() ** 2).sum(1)
        q = f.reshape(-1, f.shape[-1]); out = []
        for i in range(0, len(q), 512):
            qq = q[i:i + 512]
            d2 = (qq.float() ** 2).sum(1, keepdim=True) + s.kn[None] - 2 * (qq.half() @ s.Kt.T).float()
            k = min(16, len(s.Kt)); dv, ix = d2.topk(k, largest=False)
            w = torch.softmax(-dv / s.cfg['T'], -1)
            pk = torch.zeros(len(qq), lg.shape[-1], device=f.device).scatter_add_(1, s.Vt[ix], w)
            out.append(pk)
        pk = torch.cat(out).reshape(lp.shape)
        return torch.logaddexp(lp + math.log(1 - s.cfg['lam']), torch.log(pk + 1e-12) + math.log(s.cfg['lam']))
    def koszt(s):
        n = sum(len(k) for k in s.K); dm = s.K[0].shape[1] if s.K else 0
        return dict(wpisy=n, bajty=n * (2 * dm + 1), mac_na_znak=n * dm)


class M4(M0):  # statystyki klas (średnie, wspólna kowariancja) aktualizowane strumieniowo; poprawka logitów LDA
    nazwa = 'M4_statystyki'
    def __init__(s, model, cfg, baza):
        super().__init__(model, cfg); s.n, s.S, s.M = [t.clone() for t in baza]; s.w0 = s._lda(); s.w = s.w0
    def _lda(s):
        n, S, M = s.n, s.S, s.M; N = n.sum(); mu = S / n.clamp(min=1)[:, None]
        W = (M - (S.T / n.clamp(min=1)) @ S) / N; W = W + 1e-3 * W.trace() / len(W) * torch.eye(len(W), device=W.device, dtype=W.dtype)
        A = torch.linalg.solve(W, mu.T).T; b = -0.5 * (A * mu).sum(1) + torch.log((n + 1) / (N + len(n)))
        return A.float(), b.float()
    def krok(s, x, y, st):
        f, lg, st2 = M0.krok(s, x, y, st)
        ff = f.reshape(-1, f.shape[-1]).double(); yy = y.reshape(-1); om = s.cfg['omega']
        s.n.index_add_(0, yy, torch.full_like(yy, 1, dtype=torch.float64) * om); s.S.index_add_(0, yy, ff * om); s.M += om * ff.T @ ff
        s.zmiana = True
        return f, lg, st2
    def logp(s, f, lg):
        if getattr(s, 'zmiana', False): s.w = s._lda(); s.zmiana = False
        (A, b), (A0, b0) = s.w, s.w0
        return F.log_softmax(lg.float() + f.float() @ (A - A0).T + (b - b0), -1)
    def koszt(s): return dict(bajty=(s.S.numel() + s.M.numel() + s.n.numel()) * 4, mac_na_znak=s.S.numel())


# ---------- ocena ----------
@torch.no_grad()
def nll_strumieni(model, meth, X):  # X: Bv,T long -> nll (bity) dla przewidywania pozycji 1..T-1
    st = model.stan(X.shape[0]); out = []
    for k0 in range(0, X.shape[1] - 1, L):
        x, y = X[:, k0:k0 + L], X[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]
        f, lg, st = chunk_f(model, x, st)
        out.append(-meth.logp(f, lg).gather(-1, y[..., None])[..., 0] / LOG2)
    return torch.cat(out, 1)


def pakuj(teksty, enc, Bv=32):  # rozkłada bajki na Bv strumieni; zwraca X i przesunięcia
    strumienie = [[] for _ in range(Bv)]; poz = []
    for i, t in enumerate(teksty):
        j = min(range(Bv), key=lambda q: len(strumienie[q])); poz.append((j, len(strumienie[j]) + 1))
        strumienie[j] += [0] + enc(t)
    T = max(map(len, strumienie)) + 1
    X = torch.zeros(Bv, T, dtype=torch.long)
    for j, s in enumerate(strumienie): X[j, :len(s)] = torch.tensor(s)
    return X.to(DEV), poz


def ocena_slow(model, meth, test, enc, oryg=False):
    X, poz = pakuj([t['oryg' if oryg else 'tekst'] for t in test], enc)
    nll = nll_strumieni(model, meth, X).cpu()
    pierw, dalsze = [], []
    for t, (j, p0) in zip(test, poz):
        for n, (a, ln) in enumerate(t['occ_oryg' if oryg else 'occ']):
            bity = sum(nll[j, p0 + a + c - 1].item() for c in range(ln))
            (pierw if n == 0 else dalsze).append(bity)
    sr = lambda v: sum(v) / max(len(v), 1)
    return dict(pierwsze=sr(pierw), dalsze=sr(dalsze), n_pierw=len(pierw), n_dalsze=len(dalsze))


def ocena_tekstu(model, meth, ids):
    Bv = 32; n = len(ids) // Bv; X = torch.stack([ids[i * n:(i + 1) * n] for i in range(Bv)]).long().to(DEV)
    return nll_strumieni(model, meth, X).mean().item()


# ---------- przebieg ----------
def wczytaj(war, seed, sciezka, V):
    typ, imp, lam, prune, reset, K = E.war5(war)
    m = E.Lin(V, seed, typ, imp, E.HID, reset, K).to(DEV); m.load_state_dict(torch.load(sciezka, map_location=DEV)); m.eval()
    return m


def przebieg(model, meth, strumien, test, enc, walid_ids, ref):
    st = model.stan(1); wynik = {}
    for dz in range(0, len(strumien), DZIEN):
        ids = []
        for t in strumien[dz:dz + DZIEN]: ids += [0] + enc(t)
        ids = torch.tensor(ids + [0], device=DEV)[None]
        for k0 in range(0, ids.shape[1] - 1, L):
            x, y = ids[:, k0:k0 + L], ids[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]
            _, _, st = meth.krok(x, y, st)
        meth.koniec_dnia()
        if dz == 0: wynik['po_nauce'] = ocena_slow(model, meth, test, enc)
    wynik['koniec'] = ocena_slow(model, meth, test, enc)
    wynik['bpc_tekst'] = ocena_tekstu(model, meth, walid_ids); wynik['koszt'] = meth.koszt()
    wynik['zysk_po_nauce'] = ref['pierwsze'] - wynik['po_nauce']['pierwsze']
    wynik['zysk_koniec'] = ref['pierwsze'] - wynik['koniec']['pierwsze']
    return wynik


def main(war, out):
    os.makedirs(out, exist_ok=True)
    d = torch.load(f'{Z.DD}/zn200.pt'); itos = d['itos']; V = len(itos); enc = koduj(itos)
    pk = f'{Z.DD}/etap7.pt'
    if not os.path.exists(pk): torch.save(przygotuj(d), pk)
    D = torch.load(pk)
    old = d['train'][:20_000_000]; starty = (old[:-200] == 0).nonzero()[:, 0]
    gs = torch.Generator().manual_seed(7)
    def stare():
        p = starty[torch.randint(len(starty), (1,), generator=gs)].item(); w = old[p:p + L + 1].long().to(DEV)[None]
        return w[:, :-1], w[:, 1:]
    val_ids = d['val']; dev_ids = torch.tensor(sum(([0] + enc(t) for t in D['dev']['walid']), []))
    sciezki = {s: f'wyniki4_200/{war}_{s}.pt' for s in (0, 1)}

    @torch.no_grad()
    def baza_stat(model):
        V_ = model.V; dm = model.ln.normalized_shape[0]
        n = torch.zeros(V_, dtype=torch.float64, device=DEV); S = torch.zeros(V_, dm, dtype=torch.float64, device=DEV)
        M = torch.zeros(dm, dm, dtype=torch.float64, device=DEV)
        Bv = 32; ln_ = len(old) // Bv; X = torch.stack([old[i * ln_:(i + 1) * ln_] for i in range(Bv)]).long().to(DEV)
        st = model.stan(Bv)
        for k0 in range(0, X.shape[1] - 1, L):
            x, y = X[:, k0:k0 + L], X[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]
            f, _, st = chunk_f(model, x, st); ff = f.reshape(-1, dm).double(); yy = y.reshape(-1)
            n.index_add_(0, yy, torch.ones_like(yy, dtype=torch.float64)); S.index_add_(0, yy, ff); M += ff.T @ ff
        return n, S, M

    def zrob(seed, nazwa, cfg, czesc, baza):
        model = wczytaj(war, seed, sciezki[seed], V)
        C = {'M0': lambda: M0(model, cfg), 'M1': lambda: M1(model, cfg), 'M2': lambda: M2(model, cfg, stare),
             'M3': lambda: M3(model, cfg), 'M4': lambda: M4(model, cfg, baza)}[nazwa]()
        P = D[czesc]; ref = REF[(seed, czesc)]
        t0 = time.time(); r = przebieg(model, C, P['strumien'], P['test'], enc, dev_ids if czesc == 'dev' else val_ids, ref)
        r.update(metoda=C.nazwa, cfg=cfg, czas=time.time() - t0); print(czesc, seed, json.dumps(r), flush=True); return r

    REF = {}; BAZA = {}
    for seed in (0, 1):
        m0 = wczytaj(war, seed, sciezki[seed], V); z = M0(m0, {})
        for cz in ('dev', 'glowny'): REF[(seed, cz)] = ocena_slow(m0, z, D[cz]['test'], enc)
        REF[(seed, 'znane')] = ocena_slow(m0, z, D['glowny']['test'], enc, oryg=True)
        BAZA[seed] = baza_stat(m0)
        print('REF', seed, REF[(seed, 'dev')], REF[(seed, 'glowny')], REF[(seed, 'znane')], flush=True)

    # --- strojenie na dev (ziarno 0); kryterium: max zysk przy pogorszeniu tekstu <= 0.01 bita ---
    siatka = {'M1': [dict(lr=lr) for lr in (1e-5, 3e-5, 1e-4, 3e-4)],
              'M2a': [dict(lr=lr, stare=True) for lr in (1e-5, 3e-5, 1e-4, 3e-4)],
              'M2b': [dict(lr=lr, stare=False) for lr in (1e-5, 3e-5, 1e-4, 3e-4)],
              'M3': [dict(theta=th, lam=la, T=T) for th in (0.0, 2.0) for la in (0.05, 0.15, 0.3) for T in (4.0, 16.0, 64.0, 256.0)],
              'M4': [dict(omega=om) for om in (1.0, 30.0, 1000.0)]}
    base_dev = zrob(0, 'M0', {}, 'dev', None); dev = {'M0': [base_dev]}; wybor = {}
    for klucz, cfgs in siatka.items():
        nm = klucz[:2]; dev[klucz] = []
        if nm == 'M3':  # pamięć budujemy raz na θ, potem tylko odczyt z różnymi λ, T
            for th in (0.0, 2.0):
                model = wczytaj(war, 0, sciezki[0], V); C = M3(model, dict(theta=th, lam=0.1, T=1.0))
                st = model.stan(1); P = D['dev']; ids = []
                for t in P['strumien']: ids += [0] + enc(t)
                ids = torch.tensor(ids + [0], device=DEV)[None]
                for k0 in range(0, ids.shape[1] - 1, L):
                    x, y = ids[:, k0:k0 + L], ids[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]; _, _, st = C.krok(x, y, st)
                for c in [c for c in cfgs if c['theta'] == th]:
                    C.cfg = c; r = dict(koniec=ocena_slow(model, C, P['test'], enc), bpc_tekst=ocena_tekstu(model, C, dev_ids), cfg=c)
                    r['zysk_koniec'] = REF[(0, 'dev')]['pierwsze'] - r['koniec']['pierwsze']; dev[klucz].append(r); print('dev M3', json.dumps(r), flush=True)
        else:
            for c in cfgs: dev[klucz].append(zrob(0, nm, c, 'dev', BAZA[0]))
        ok = [r for r in dev[klucz] if r['bpc_tekst'] - base_dev['bpc_tekst'] <= 0.01]
        wybor[klucz] = (max(ok, key=lambda r: r['zysk_koniec']) if ok else min(dev[klucz], key=lambda r: r['bpc_tekst']))['cfg']
    json.dump(dict(dev=dev, wybor=wybor), open(f'{out}/{war}_dev.json', 'w'), indent=1)
    print('WYBOR', wybor, flush=True)

    # --- test główny: 10 nowych słów, 100 bajek nauki, potem 1000 zwykłych bajek ---
    for seed in (0, 1):
        res = dict(war=war, seed=seed, ref=REF[(seed, 'glowny')], znane=REF[(seed, 'znane')], metody={})
        for klucz in ['M0'] + list(siatka):
            r = zrob(seed, klucz[:2], wybor.get(klucz, {}), 'glowny', BAZA[seed]); res['metody'][r['metoda']] = r
        json.dump(res, open(f'{out}/{war}_{seed}.json', 'w'), indent=1)
    print('KONIEC', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
