# Etap 8: pamięć długa z bramką (M5), oszczędna z zapominaniem i szybkim szukaniem (M6), + sen z konsolidacją (M7).
#   python etap8.py WAR OUT      (te same dane i modele co etap 7)
import json, math, os, sys, time
import torch
import torch.nn.functional as F
import zlozona as Z
import etap7 as S
from etap7 import DEV, L, LOG2, chunk_f, M0, ocena_slow, ocena_tekstu, pakuj, wczytaj, przebieg, koduj, DZIEN

T_KNN = {'hebb_reset': 16.0, 'imp_all3': 4.0}   # z wyboru dev w etapie 7
NPROBE, NCENT, PROG_KONS, LIMIT = 8, 256, 1.0, 0.008


class Pam(M0):
    def __init__(s, model, cfg, T, cent=None, stare=None):
        super().__init__(model, cfg); s.T = T; s.C = cfg.get('C'); s.gate = cfg.get('gate'); s.lr = cfg.get('lr')
        s.cent = cent if s.C else None; s.stare = stare; s.dm = model.ln.normalized_shape[0]
        s.K = torch.zeros(0, s.dm, dtype=torch.half, device=DEV); s.Vv = torch.zeros(0, dtype=torch.long, device=DEV)
        s.Sc = torch.zeros(0, device=DEV); s.lid = torch.zeros(0, dtype=torch.long, device=DEV); s.tag = torch.zeros(0, dtype=torch.long, device=DEV)
        s.pend = []; s.glob = 0; s.bufor = []; s.usun = 0; s.probed = [0.0, 0]; s.kroki = 0
        if s.lr: s.opt = torch.optim.Adam(model.parameters(), lr=s.lr)
        s.nazwa = 'M7_pamiec_sen' if s.lr else ('M6_pamiec_oszczedna' if s.C else 'M5_pamiec_bramka')

    def _mat(s):
        if s.pend:
            k, v, sc, li, tg = zip(*s.pend); s.pend = []
            s.K = torch.cat([s.K, *k]); s.Vv = torch.cat([s.Vv, *v]); s.Sc = torch.cat([s.Sc, *sc]); s.lid = torch.cat([s.lid, *li]); s.tag = torch.cat([s.tag, *tg])
            s.kn = (s.K.float() ** 2).sum(1)
        if not hasattr(s, 'kn') or len(s.kn) != len(s.K): s.kn = (s.K.float() ** 2).sum(1)

    def _wybierz(s, keep):
        s.K, s.Vv, s.Sc, s.lid, s.tag = s.K[keep], s.Vv[keep], s.Sc[keep], s.lid[keep], s.tag[keep]; s.kn = (s.K.float() ** 2).sum(1)

    def szukaj(s, q, V):  # -> pk (m,V), log d1², max pk, ix, ważne
        s._mat(); out = [[], [], [], [], []]
        for i in range(0, len(q), 512):
            qq = q[i:i + 512]
            d2 = ((qq.float() ** 2).sum(1, keepdim=True) + s.kn[None] - 2 * (qq.half() @ s.K.T).float()).clamp(min=0)
            if s.cent is not None:
                pr = (-2 * qq.float() @ s.cent.T + (s.cent ** 2).sum(1)[None]).topk(NPROBE, largest=False).indices
                pm = torch.zeros(len(qq), NCENT, dtype=torch.bool, device=DEV).scatter_(1, pr, True); mask = pm[:, s.lid]
                s.probed[0] += mask.float().sum().item(); s.probed[1] += len(qq)
                d2 = d2.masked_fill(~mask, float('inf'))
            k = min(16, len(s.K)); dv, ix = d2.topk(k, largest=False); ok = torch.isfinite(dv)
            w = torch.softmax((-dv / s.T).masked_fill(~ok, -1e30), -1) * ok
            pk = torch.zeros(len(qq), V, device=DEV).scatter_add_(1, s.Vv[ix], w)
            d1 = torch.where(ok[:, 0], dv[:, 0], torch.full_like(dv[:, 0], 1e6))
            for o, t in zip(out, (pk, torch.log(d1 + 1e-3), pk.max(1).values, ix, ok)): o.append(t)
        return [torch.cat(o) for o in out]

    def mieszaj(s, lp, pk, ld1, mx):
        H = -(lp.exp() * lp).sum(-1) / LOG2
        g = s.gate; lam = torch.sigmoid(g[0] + g[1] * H + g[2] * ld1 + g[3] * mx).clamp(1e-4, 0.999)[:, None]
        return torch.logaddexp(lp + torch.log(1 - lam), torch.log(pk + 1e-12) + torch.log(lam))

    def logp(s, f, lg):
        lp = F.log_softmax(lg.float(), -1)
        if len(s.K) + sum(len(p[0]) for p in s.pend) == 0: return lp
        V = lp.shape[-1]; pk, ld1, mx, _, _ = s.szukaj(f.reshape(-1, s.dm), V)
        return s.mieszaj(lp.reshape(-1, V), pk, ld1, mx).reshape(lp.shape)

    def krok(s, x, y, st):
        f, lg, st2 = M0.krok(s, x, y, st)
        ff = f.reshape(-1, s.dm); yy = y.reshape(-1); V = lg.shape[-1]; lp = F.log_softmax(lg.float(), -1).reshape(-1, V)
        if s.C and len(s.K) > 0:
            pk, ld1, mx, ix, ok = s.szukaj(ff, V)
            dobre = (s.Vv[ix] == yy[:, None]) & ok
            s.Sc.index_add_(0, ix[dobre], torch.ones(int(dobre.sum()), device=DEV))   # nagroda za użyteczność
            nll = -s.mieszaj(lp, pk, ld1, mx).gather(1, yy[:, None])[:, 0] / LOG2
        else:
            nll = -lp.gather(1, yy[:, None])[:, 0] / LOG2
        lid = (-2 * ff.float() @ s.cent.T + (s.cent ** 2).sum(1)[None]).argmin(1) if s.cent is not None else torch.zeros_like(yy)
        tg = s.glob * L + torch.arange(len(yy), device=DEV)
        if s.C:
            s._mat(); s.K = torch.cat([s.K, ff.half()]); s.Vv = torch.cat([s.Vv, yy]); s.Sc = torch.cat([s.Sc, nll]); s.lid = torch.cat([s.lid, lid]); s.tag = torch.cat([s.tag, tg])
            s.kn = (s.K.float() ** 2).sum(1)
            if len(s.K) > 1.1 * s.C: s._wybierz(s.Sc.topk(s.C).indices)   # zapominanie najmniej wartych
        else:
            s.pend.append((ff.half(), yy, nll, lid, tg))
        if s.lr: s.bufor.append((nll.mean().item(), x.clone(), y.clone(), {k: v.clone() for k, v in st.items()}, s.glob))
        s.glob += 1
        return f, lg, st2

    def koniec_dnia(s):
        if not s.lr: return
        b = sorted(s.bufor, key=lambda t: -t[0])[:max(1, len(s.bufor) // 4)]
        g = torch.Generator().manual_seed(len(b))
        for _ in range(2):
            for j in torch.randperm(len(b), generator=g).tolist():
                _, x, y, st, _ = b[j]
                _, lg, _ = chunk_f(s.model, x, st); loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                xo, yo = s.stare(); _, lgo, _ = chunk_f(s.model, xo, s.model.stan(1))
                loss = 0.5 * (loss + F.cross_entropy(lgo.reshape(-1, lgo.shape[-1]), yo.reshape(-1)))
                s.opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(s.model.parameters(), 1.0); s.opt.step(); s.kroki += 1
        # konsolidacja: wpisy z tego dnia, które sieć już sama zna (< PROG_KONS bitów), usuwamy; resztę odświeżamy
        s._mat(); g0 = s.bufor[0][4]; nF = torch.zeros(len(s.bufor) * L, s.dm, dtype=torch.half, device=DEV); nN = torch.full((len(s.bufor) * L,), 99.0, device=DEV)
        with torch.no_grad():
            for _, x, y, st, gi in s.bufor:
                f, lg, _ = chunk_f(s.model, x, st); t = x.shape[1]; o = (gi - g0) * L
                nF[o:o + t] = f[0].half(); nN[o:o + t] = F.cross_entropy(lg[0].float(), y[0], reduction='none') / LOG2
        dz = (s.tag >= g0 * L)
        if dz.any():
            idx = s.tag[dz] - g0 * L; znane = nN[idx] < PROG_KONS
            K = s.K.clone(); K[dz] = nF[idx]; s.K = K
            if s.cent is not None:
                li = s.lid.clone(); li[dz] = (-2 * s.K[dz].float() @ s.cent.T + (s.cent ** 2).sum(1)[None]).argmin(1); s.lid = li
            usun = torch.zeros_like(dz); usun[dz] = znane; s.usun += int(usun.sum()); s._wybierz(~usun)
        s.bufor = []

    def koszt(s):
        s._mat(); n = len(s.K)
        mac = (NCENT * s.dm + s.probed[0] / max(s.probed[1], 1) * s.dm) if s.cent is not None else n * s.dm
        return dict(wpisy=n, bajty=n * (2 * s.dm + 1), mac_na_znak=mac, energia_uJ=4.6 * mac / 1e6, usuniete=s.usun, kroki_gradientu=s.kroki)


def czytaj(model, meth, strumien, enc):
    st = model.stan(1)
    for dz in range(0, len(strumien), DZIEN):
        ids = []
        for t in strumien[dz:dz + DZIEN]: ids += [0] + enc(t)
        ids = torch.tensor(ids + [0], device=DEV)[None]
        for k0 in range(0, ids.shape[1] - 1, L):
            x, y = ids[:, k0:k0 + L], ids[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]; _, _, st = meth.krok(x, y, st)
        meth.koniec_dnia()


@torch.no_grad()
def cechy(model, meth, X):
    st = model.stan(X.shape[0]); R = []
    for k0 in range(0, X.shape[1] - 1, L):
        x, y = X[:, k0:k0 + L], X[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]
        f, lg, st = chunk_f(model, x, st); V = lg.shape[-1]
        lp = F.log_softmax(lg.float(), -1).reshape(-1, V); pk, ld1, mx, _, _ = meth.szukaj(f.reshape(-1, meth.dm), V); yy = y.reshape(-1, 1)
        H = -(lp.exp() * lp).sum(-1) / LOG2
        R.append(torch.stack([lp.gather(1, yy)[:, 0], torch.log(pk.gather(1, yy)[:, 0] + 1e-12), H, ld1, mx], 1).reshape(x.shape[0], x.shape[1], 5))
    return torch.cat(R, 1)


def dopasuj_bramke(model, meth, P, enc, dev_ids):
    Xt, poz = pakuj([t['tekst'] for t in P['test']], enc); Ct = cechy(model, meth, Xt)
    sel = [(j, p0 + a + c - 1) for t, (j, p0) in zip(P['test'], poz) for (a, ln) in t['occ'] for c in range(ln)]
    jj, pp = torch.tensor([u[0] for u in sel], device=DEV), torch.tensor([u[1] for u in sel], device=DEV); Cw = Ct[jj, pp]
    Bv = 32; n = len(dev_ids) // Bv; Xv = torch.stack([dev_ids[i * n:(i + 1) * n] for i in range(Bv)]).long().to(DEV)
    Cv = cechy(model, meth, Xv).reshape(-1, 5)
    def nll(g, C):
        lam = torch.sigmoid(g[0] + g[1] * C[:, 2] + g[2] * C[:, 3] + g[3] * C[:, 4]).clamp(1e-4, 0.999)
        return -torch.logaddexp(C[:, 0] + torch.log(1 - lam), C[:, 1] + torch.log(lam)).mean()
    base = -Cv[:, 0].mean()
    for alfa in (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.0):   # największa waga słów, przy której tekst dev traci <= LIMIT bita
        g = torch.tensor([-2.0, 0.0, 0.0, 0.0], device=DEV, requires_grad=True); opt = torch.optim.Adam([g], lr=0.05)
        for _ in range(400):
            opt.zero_grad(); loss = nll(g, Cv) + alfa * nll(g, Cw); loss.backward(); opt.step()
        with torch.no_grad(): dt = ((nll(g, Cv) - base) / LOG2).item()
        print(f'  bramka alfa {alfa} dtekst {dt:+.4f} slowa {nll(g, Cw).item() / LOG2:.3f}', flush=True)
        if dt <= LIMIT: break
    return g.detach()


def main(war, out):
    os.makedirs(out, exist_ok=True)
    d = torch.load(f'{Z.DD}/zn200.pt'); itos = d['itos']; V = len(itos); enc = koduj(itos); D = torch.load(f'{Z.DD}/etap7.pt')
    old = d['train'][:20_000_000]; starty = (old[:-200] == 0).nonzero()[:, 0]; gs = torch.Generator().manual_seed(7)
    def stare():
        p = starty[torch.randint(len(starty), (1,), generator=gs)].item(); w = old[p:p + L + 1].long().to(DEV)[None]
        return w[:, :-1], w[:, 1:]
    val_ids = d['val']; dev_ids = torch.tensor(sum(([0] + enc(t) for t in D['dev']['walid']), []))
    sc = {s_: f'wyniki4_200/{war}_{s_}.pt' for s_ in (0, 1)}; T = T_KNN[war]; REF, CENT, BRAMKA = {}, {}, {}

    @torch.no_grad()
    def centroidy(model):
        Bv = 32; ln_ = 2_000_000 // Bv; X = torch.stack([old[i * ln_:(i + 1) * ln_] for i in range(Bv)]).long().to(DEV); st = model.stan(Bv); fs = []
        for k0 in range(0, X.shape[1] - 1, L):
            f, _, st = chunk_f(model, X[:, k0:k0 + L], st); fs.append(f.reshape(-1, f.shape[-1]))
        fs = torch.cat(fs); fs = fs[torch.randperm(len(fs), generator=torch.Generator().manual_seed(3))[:100_000].to(DEV)].float()
        c = fs[:NCENT].clone()
        for _ in range(15):
            a = (-2 * fs @ c.T + (c ** 2).sum(1)[None]).argmin(1)
            c = torch.zeros_like(c).index_add_(0, a, fs) / torch.bincount(a, minlength=NCENT).clamp(min=1)[:, None].float() + (torch.bincount(a, minlength=NCENT) == 0)[:, None] * c
        return c

    for s_ in (0, 1):
        m0 = wczytaj(war, s_, sc[s_], V); z = M0(m0, {})
        REF[(s_, 'dev')] = ocena_slow(m0, z, D['dev']['test'], enc); REF[(s_, 'glowny')] = ocena_slow(m0, z, D['glowny']['test'], enc)
        REF[(s_, 'bpc_dev')] = ocena_tekstu(m0, z, dev_ids); REF[(s_, 'bpc_val')] = ocena_tekstu(m0, z, val_ids); CENT[s_] = centroidy(m0)
        print('REF', s_, REF[(s_, 'dev')]['pierwsze'], REF[(s_, 'glowny')]['pierwsze'], flush=True)

    def ocen(model, meth, cz, s_):
        P = D[cz]; r = dict(koniec=ocena_slow(model, meth, P['test'], enc), bpc_tekst=ocena_tekstu(model, meth, dev_ids if cz == 'dev' else val_ids))
        r['zysk_koniec'] = REF[(s_, cz)]['pierwsze'] - r['koniec']['pierwsze']; r['dBPC'] = r['bpc_tekst'] - REF[(s_, 'bpc_' + ('dev' if cz == 'dev' else 'val'))]
        r['koszt'] = meth.koszt(); return r

    def dev_zbuduj(s_, cfg, dopasuj=True):  # pamięć na strumieniu dev, (opcjonalnie) dopasowanie bramki, ocena dev
        model = wczytaj(war, s_, sc[s_], V); meth = Pam(model, cfg, T, CENT[s_], stare)
        czytaj(model, meth, D['dev']['strumien'], enc)
        if dopasuj: meth.gate = dopasuj_bramke(model, meth, D['dev'], enc, dev_ids)
        r = ocen(model, meth, 'dev', s_); r['cfg'] = {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in dict(cfg, gate=meth.gate).items()}
        print('dev', s_, meth.nazwa, json.dumps(r), flush=True); return r, meth.gate

    dev = {}; wybor = {}
    for s_ in (0, 1):  # bramka dopasowywana per ziarno na dev (geometria cech zależy od sieci)
        r5, g5 = dev_zbuduj(s_, dict(gate=torch.tensor([-2.0, 0, 0, 0], device=DEV))); BRAMKA[(s_, 'M5')] = g5; dev[f'M5_s{s_}'] = r5
    ok = lambda r: r['dBPC'] <= 0.01
    dev['M6'] = []
    for C in (20_000, 50_000):
        r, g6 = dev_zbuduj(0, dict(C=C, gate=BRAMKA[(0, 'M5')])); r['g'] = g6; dev['M6'].append(r)
    c6 = [r for r in dev['M6'] if ok(r)]; best6 = max(c6, key=lambda r: r['zysk_koniec']) if c6 else min(dev['M6'], key=lambda r: r['dBPC'])
    wybor['C'] = best6['cfg']['C']
    for s_ in (0, 1):
        if s_ == 0: BRAMKA[(0, 'M6')] = best6['g']
        else: _, BRAMKA[(1, 'M6')] = dev_zbuduj(1, dict(C=wybor['C'], gate=BRAMKA[(1, 'M5')]))
    dev['M7'] = []
    for lr in (3e-5, 1e-4):
        r, g7 = dev_zbuduj(0, dict(C=wybor['C'], gate=BRAMKA[(0, 'M6')], lr=lr)); r['g'] = g7; dev['M7'].append(r)
    c7 = [r for r in dev['M7'] if ok(r)]; best7 = max(c7, key=lambda r: r['zysk_koniec']) if c7 else min(dev['M7'], key=lambda r: r['dBPC'])
    wybor['lr'] = best7['cfg']['lr']; BRAMKA[(0, 'M7')] = best7['g']
    _, BRAMKA[(1, 'M7')] = dev_zbuduj(1, dict(C=wybor['C'], gate=BRAMKA[(1, 'M6')], lr=wybor['lr']))
    for r in dev['M6'] + dev['M7']: r.pop('g', None)
    json.dump(dict(dev=dev, wybor=wybor, bramki={f'{k[0]}_{k[1]}': v.tolist() for k, v in BRAMKA.items()}), open(f'{out}/{war}_dev.json', 'w'), indent=1)
    print('WYBOR', wybor, flush=True)

    for s_ in (0, 1):
        res = dict(war=war, seed=s_, ref=REF[(s_, 'glowny')], metody={})
        for cfg in (dict(gate=BRAMKA[(s_, 'M5')]), dict(C=wybor['C'], gate=BRAMKA[(s_, 'M6')]),
                    dict(C=wybor['C'], gate=BRAMKA[(s_, 'M7')], lr=wybor['lr'])):
            model = wczytaj(war, s_, sc[s_], V); meth = Pam(model, cfg, T, CENT[s_], stare); t0 = time.time()
            r = przebieg(model, meth, D['glowny']['strumien'], D['glowny']['test'], enc, val_ids, REF[(s_, 'glowny')])
            r['dBPC'] = r['bpc_tekst'] - REF[(s_, 'bpc_val')]
            r['bez_pamieci'] = ocena_slow(model, M0(model, {}), D['glowny']['test'], enc)  # ile wiedzy siedzi w samych wagach
            r['bpc_bez_pamieci'] = ocena_tekstu(model, M0(model, {}), val_ids)
            r['cfg'] = {k: (v.tolist() if torch.is_tensor(v) else v) for k, v in cfg.items()}; r['czas'] = time.time() - t0
            res['metody'][meth.nazwa] = r; print('glowny', s_, meth.nazwa, json.dumps(r), flush=True)
        json.dump(res, open(f'{out}/{war}_{s_}.json', 'w'), indent=1)
    print('KONIEC', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
