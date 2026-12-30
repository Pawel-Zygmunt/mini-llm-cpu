# Etap 10: pamięć epizodów (migawki macierzy Hebba S) + przywołanie przy wskazówce; sen intensywny (M9).
#   SZER=192 python etap10.py WAR KATALOG_MODELI OUT
import json, math, os, random, re, sys, time
import torch
import torch.nn.functional as F
import zlozona as Z
import etap7 as S7
import etap9 as S9
from etap7 import DEV, L, LOG2, chunk_f, M0, wczytaj, koduj, ocena_tekstu

E = S7.E; NL = E.NL
DK, TAU, CUE = 512, 0.05, 64
SIATKA = [dict(war=w, k=k, beta=b, biel=bl) for bl in (False, True) for w in ('all', 'w0', 'w1', 'w2') for k in (1, 3) for b in (0.5, 1.0, 2.0, 4.0)]
ALFY = (1.0, 0.3, 0.1, 0.03, 0.01, 0.003, 0.0)
LIMIT = 0.008


# ---------- dane dev (12 innych postaci) ----------
def przygotuj_dev(d, P):
    itos = d['itos']; dec = lambda t: ''.join(itos[i] for i in t.tolist())
    tail = [s for s in dec(d['train'][200_000_000:]).split('\x03') if len(s) > 50]
    random.Random(2026).shuffle(tail)                           # ta sama kolejność co etap 9; bierzemy od 3000
    zak = (dec(d['train'][:20_000_000]) + dec(d['train'][200_000_000:]) + dec(d['val'])).lower()
    zak += ' ' + ' '.join([e['N'] for e in P['E']] + P['kontrol']).lower()
    rng = random.Random(31); nm = S9.imiona(16, zak, rng); ent, kontrol = nm[:12], nm[12:]
    eksp = [1] * 4 + [3] * 4 + [10] * 4
    przyp = {c: rng.sample(v * 2, 12) for c, v in S9.CECHY.items()}
    Ed = [dict(N=ent[i], kind=('girl' if i % 2 == 0 else 'boy'), ekspozycje=eksp[i], **{c: przyp[c][i] for c in S9.CECHY}) for i in range(12)]
    rng.shuffle(Ed); ti = 3000; ucz = []
    for e in Ed:
        for _ in range(e['ekspozycje']):
            f = [S9.FAKT[c].format(N=e['N'], v=e[c]) for c in S9.CECHY]; rng.shuffle(f)
            ucz.append(S9.wstep(e['N'], e['kind']) + ' ' + ' '.join(f) + '\n\n' + tail[ti].strip() + '\n'); ti += 1
    dzien = ucz + tail[ti:ti + 44]; ti += 44; rng.shuffle(dzien)
    return dict(E=Ed, kontrol=kontrol, strumien=dzien + tail[ti:ti + 300], walid=tail[4000:4200])


# ---------- migawki ----------
def lewo(seqs, T):  # dopełnienie zerami z lewej do długości T (+1 zero końcowe)
    X = torch.zeros(len(seqs), T + 1, dtype=torch.long); M = torch.zeros(len(seqs), T + 1, dtype=torch.bool)
    for j, s in enumerate(seqs): X[j, T - len(s):T] = torch.tensor(s); M[j, T - len(s):T] = True
    return X.to(DEV), M.to(DEV)


def plaskie(st, n): return torch.cat([st[f'S{l}'].reshape(n, -1) for l in range(NL)], 1)


@torch.no_grad()
def migawki(model, teksty, enc, Bv=64):
    seqs = [[0] + enc(t) for t in teksty]; order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    Ss, sur, sid = [], [], []
    for b0 in range(0, len(order), Bv):
        ii = order[b0:b0 + Bv]; n = len(ii); T = -(-max(len(seqs[i]) for i in ii) // L) * L
        X, M = lewo([seqs[i] for i in ii], T); st = model.stan(n); idx = torch.tensor(ii, device=DEV)
        for k0 in range(0, T, L):
            x, y = X[:, k0:k0 + L], X[:, k0 + 1:k0 + L + 1]; _, lg, st = chunk_f(model, x, st)
            nll = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1), reduction='none').view(n, -1) / LOG2
            m = M[:, k0:k0 + L]; cnt = m.sum(1); ok = cnt >= 16
            if ok.any():
                Ss.append(plaskie(st, n)[ok].half()); sur.append(((nll * m).sum(1) / cnt.clamp(min=1))[ok]); sid.append(idx[ok])
    return torch.cat(Ss), torch.cat(sur), torch.cat(sid)


@torch.no_grad()
def koncowe_S(model, seqs, Bv=256):
    out = torch.zeros(len(seqs), sum(model.bloki[0].mix.d ** 2 // model.bloki[0].mix.H for _ in range(NL)), device=DEV)
    order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    for b0 in range(0, len(order), Bv):
        ii = order[b0:b0 + Bv]; n = len(ii); T = -(-max(len(seqs[i]) for i in ii) // L) * L
        X, _ = lewo([seqs[i] for i in ii], T); st = model.stan(n)
        for k0 in range(0, T, L): _, _, st = chunk_f(model, X[:, k0:k0 + L], st)
        out[torch.tensor(ii, device=DEV)] = plaskie(st, n)
    return out


class Magazyn:
    def __init__(s, S, sur, sid, Pm):
        s.S, s.sur, s.sid, s.Pm = S, sur, sid, Pm; s.K = s.klucze(S); s.mu = s.K.mean(0); Kc = s.K - s.mu
        C = torch.einsum('nld,nle->lde', Kc, Kc) / len(Kc); lam, U = torch.linalg.eigh(C)       # wybielanie na warstwę
        s.W = U * (lam + 0.01 * lam.mean(1, keepdim=True)).rsqrt()[:, None, :]
        s.Kn = {False: F.normalize(Kc, dim=-1), True: F.normalize(torch.einsum('nld,lde->nle', Kc, s.W), dim=-1)}
    def klucze(s, S):
        Dl = S.shape[1] // NL; out = []
        for i in range(0, len(S), 2048):
            out.append(torch.stack([S[i:i + 2048, l * Dl:(l + 1) * Dl].float() @ s.Pm[l] for l in range(NL)], 1))
        return torch.cat(out)
    def podzbior(s, mask): return Magazyn(s.S[mask], s.sur[mask], s.sid[mask], s.Pm)
    def przywolaj(s, Sq, cfg):  # Sq: M,D -> R (M,D), cos top-1, sid top-1
        qc = s.klucze(Sq) - s.mu; Kn = s.Kn[cfg['biel']]
        qn = F.normalize(torch.einsum('mld,lde->mle', qc, s.W) if cfg['biel'] else qc, dim=-1)
        sim = torch.einsum('mld,nld->mn', qn, Kn) / NL if cfg['war'] == 'all' else qn[:, int(cfg['war'][1])] @ Kn[:, int(cfg['war'][1])].T
        v, ix = sim.topk(min(cfg['k'], sim.shape[1]), 1)
        z = (v[:, 0] - sim.mean(1)) / sim.std(1).clamp(min=1e-6); s.z = z
        w = torch.softmax(v / TAU, 1) * (z >= cfg.get('theta', -1e9))[:, None].float()
        R = torch.zeros_like(Sq)
        for i in range(0, len(Sq), 128): R[i:i + 128] = cfg['beta'] * torch.einsum('mk,mkd->md', w[i:i + 128], s.S[ix[i:i + 128]].float())
        return R, v[:, 0], s.sid[ix[:, 0]]
    def bajty(s): return s.S.numel() * 2 + s.Kn[False].numel() * 2


def proj(model):
    Dl = model.bloki[0].mix.d ** 2 // model.bloki[0].mix.H; g = torch.Generator().manual_seed(11)
    return [(torch.randn(Dl, DK, generator=g) / math.sqrt(DK)).to(DEV) for _ in range(NL)]


# ---------- 2. przebieg z pamięcią wstawioną "sprzed bajki" ----------
@torch.no_grad()
def nll_R(model, seqs, R=None, ridx=None, Bv=128):  # seqs zaczynają się od 0; zwraca listę nll (bity), indeks i przewiduje seqs[i+1]
    out = [None] * len(seqs); order = sorted(range(len(seqs)), key=lambda i: -len(seqs[i]))
    H, dk = model.bloki[0].mix.H, model.bloki[0].mix.dk; Dl = H * dk * dk
    for b0 in range(0, len(order), Bv):
        ii = order[b0:b0 + Bv]; n = len(ii); T = max(len(seqs[i]) for i in ii)
        X = torch.zeros(n, T, dtype=torch.long)
        for j, i in enumerate(ii): X[j, :len(seqs[i])] = torch.tensor(seqs[i])
        X = X.to(DEV); st = model.stan(n); _, lg, st = chunk_f(model, X[:, :1], st); lgs = [lg]
        if R is not None:
            r = R[torch.tensor([ridx[i] for i in ii], device=DEV)]
            for l in range(NL): st[f'S{l}'] = st[f'S{l}'] + r[:, l * Dl:(l + 1) * Dl].reshape(n, H, dk, dk)
        for k0 in range(1, T - 1, L):
            _, lg, st = chunk_f(model, X[:, k0:min(k0 + L, T - 1)], st); lgs.append(lg)
        lg = torch.cat(lgs, 1)[:, :T - 1]
        lp = F.log_softmax(lg.float(), -1); nll = -lp.gather(-1, X[:, 1:, None])[..., 0] / LOG2
        ent = -(lp.exp() * lp).sum(-1) / LOG2
        for j, i in enumerate(ii): out[i] = (nll[j, :len(seqs[i]) - 1], ent[j, :len(seqs[i]) - 1])
    return out


def mieszaj(n0, e0, nR, eR, z, g):  # mieszanka per znak: λ = σ(g·[1, H_bez, H_z, z/10])
    lam = torch.sigmoid(torch.stack([torch.ones_like(e0), e0, eR, z / 10], -1) @ g)
    return -torch.logaddexp(-n0 * LOG2 + torch.log1p(-lam), -nR * LOG2 + torch.log(lam)) / LOG2


def dopasuj(Tt, Ff):
    base = Tt[0].mean().item()
    for alfa in ALFY:
        g = torch.tensor([-3.0, 0, 0, 0], device=DEV, requires_grad=True); opt = torch.optim.Adam([g], lr=0.05)
        for _ in range(400):
            loss = mieszaj(*Tt, g).mean() + alfa * mieszaj(*Ff, g).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): dt = mieszaj(*Tt, g).mean().item() - base
        if dt <= LIMIT: return g.detach(), alfa, dt
    return torch.tensor([-1e4, 0, 0, 0], device=DEV), None, 0.0


def sondy10(model, P, enc, mag, cfg, wlasc=None, g=None, zbierz=False):
    pref, pidx, items, teksty = [], {}, [], []
    for ei, e in enumerate(P['E']):
        for c, wart in S9.CECHY.items():
            for rodz, PY in (('dosl', S9.PYT_DOSL), ('inne', S9.PYT_INNE)):
                for imie in [e['N']] + P['kontrol']:
                    pre = S9.wstep(imie, e['kind']) + PY[c].format(N=imie)
                    if pre not in pidx: pidx[pre] = len(pref); pref.append(pre)
                    for v in wart:
                        kand = ' ' + v + '.'; teksty.append([0] + enc(pre + kand))
                        items.append((ei, c, rodz, imie == e['N'], v, pidx[pre], len(pre), len(kand)))
    R = None; diag = {}
    if mag is not None:
        Sq = koncowe_S(model, [[0] + enc(p) for p in pref]); R, cos1, sid1 = mag.przywolaj(Sq, cfg)
        if wlasc is not None:  # trafność przywołania dla pytań z własnym imieniem
            tr = {}
            for e in P['E']:
                for c in S9.CECHY:
                    for rodz, PY in (('dosl', S9.PYT_DOSL), ('inne', S9.PYT_INNE)):
                        p = pidx[S9.wstep(e['N'], e['kind']) + PY[c].format(N=e['N'])]
                        t = tr.setdefault(f"{rodz}_{e['ekspozycje']}", [0, 0]); t[0] += wlasc[sid1[p].item()] == e['N']; t[1] += 1
            diag = dict(przywolanie_top1={k: v[0] / v[1] for k, v in sorted(tr.items())}, cos_sr=cos1.mean().item(), z_sr=mag.z.mean().item(),
                        uzyte=(R.abs().sum(1) > 0).float().mean().item())
    ridx = [it[5] for it in items]; nr = nll_R(model, teksty, R, ridx, Bv=256)
    if mag is not None and (g is not None or zbierz):
        nb = nll_R(model, teksty, Bv=256); zz = mag.z
        zl = [zz[i].expand_as(x[0]) for i, x in zip(ridx, nb)]
        mx = [mieszaj(b[0], b[1], r[0], r[1], q, g) for b, r, q in zip(nb, nr, zl)] if g is not None else None
    nll = [x[0] for x in nr] if (mag is None or g is None) else mx
    if zbierz:
        sl = [(it[6], it[6] + it[7]) for it in items]; ok = [i for i, it in enumerate(items) if it[3] and it[4] == P['E'][it[0]][it[1]]]
        Ff = tuple(torch.cat([src[i][sl[i][0]:sl[i][1]] for i in ok]) for src in
                   ([x[0] for x in nb], [x[1] for x in nb], [x[0] for x in nr], [x[1] for x in nr], zl))
    wyn = {}
    for (ei, c, rodz, wlasne, v, _, a, ln), nl in zip(items, nll):
        sc = -nl[a:a + ln].sum().item(); w = wyn.setdefault((ei, c, rodz), {'wl': {}, 'kt': {}})
        if wlasne: w['wl'][v] = sc
        else: w['kt'][v] = w['kt'].get(v, 0.0) + sc / len(P['kontrol'])
    out = {}
    for (ei, c, rodz), w in wyn.items():
        e = P['E'][ei]; praw = e[c]
        sur = max(w['wl'], key=w['wl'].get) == praw; kal = max(w['wl'], key=lambda v: w['wl'][v] - w['kt'][v]) == praw
        o = out.setdefault(f"{rodz}_{e['ekspozycje']}", [0, 0, 0]); o[0] += sur; o[1] += kal; o[2] += 1
    out = {k: dict(trafnosc=v[0] / v[2], skalibrowana=v[1] / v[2], n=v[2]) for k, v in sorted(out.items())}
    out['srednia'] = sum(v['skalibrowana'] for v in out.values()) / 6; out.update(diag)
    return (out, Ff) if zbierz else out


def tekst10(model, stories, enc, mag, cfg, g=None, zbierz=False):  # bity/znak na znakach po wskazówce (pierwsze CUE znaków)
    seqs = [[0] + enc(t) + [0] for t in stories]
    Sq = koncowe_S(model, [s[:CUE + 1] for s in seqs]); R, _, _ = mag.przywolaj(Sq, cfg); zs = mag.z
    b = nll_R(model, seqs); r = nll_R(model, seqs, R, list(range(len(seqs))))
    Tt = tuple(torch.cat(v) for v in zip(*[(x[0][CUE:], x[1][CUE:], y[0][CUE:], y[1][CUE:], zs[i].expand_as(x[0][CUE:])) for i, (x, y) in enumerate(zip(b, r))]))
    sb = Tt[0].mean().item(); sr = Tt[2].mean().item()
    o = dict(bpc_baza=sb, bpc_bez_bramki=sr, dBPC_bez_bramki=sr - sb, z_sr=zs.mean().item())
    if g is not None:
        with torch.no_grad(): sm = mieszaj(*Tt, g).mean().item()
        o.update(bpc=sm, dBPC=sm - sb)
    return (o, Tt) if zbierz else o


def wlasciciele(strumien, P):
    nm = {S9.wstep(e['N'], e['kind']): e['N'] for e in P['E']}
    return [next((v for k, v in nm.items() if t.startswith(k)), '') for t in strumien]


# ---------- M9: sen intensywny ----------
class M9(S7.M2):
    nazwa = 'M9_sen_intensywny'
    def koniec_dnia(s):
        b = sorted(s.bufor, key=lambda t: -t[0])[:max(1, len(s.bufor) // 4)]; s.bufor = []
        g = torch.Generator().manual_seed(len(b))
        for _ in range(s.cfg['przejscia']):
            for j in torch.randperm(len(b), generator=g).tolist():
                _, x, y, st = b[j]
                _, lg, _ = chunk_f(s.model, x, st); loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1))
                xo, yo = s.stare(); _, lgo, _ = chunk_f(s.model, xo, s.model.stan(1))
                loss = 0.5 * (loss + F.cross_entropy(lgo.reshape(-1, lgo.shape[-1]), yo.reshape(-1)))
                s.opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(s.model.parameters(), 1.0); s.opt.step(); s.n += 1


def przebieg9(model, meth, P, enc, val_ids):
    st = model.stan(1); r = {}
    for dz in range(0, len(P['strumien']), 100):
        ids = []
        for t in P['strumien'][dz:dz + 100]: ids += [0] + enc(t)
        ids = torch.tensor(ids + [0], device=DEV)[None]
        for k0 in range(0, ids.shape[1] - 1, L):
            x, y = ids[:, k0:k0 + L], ids[:, k0 + 1:k0 + L + 1]; x = x[:, :y.shape[1]]; _, _, st = meth.krok(x, y, st)
        meth.koniec_dnia()
        if dz + 100 == 200: r['po_nauce'] = S9.sondy(model, meth, P, enc)
    r['koniec'] = S9.sondy(model, meth, P, enc); r['bpc_val'] = ocena_tekstu(model, meth, val_ids); r['koszt'] = meth.koszt()
    for k in ('po_nauce', 'koniec'): r[k]['srednia'] = sum(v['skalibrowana'] for v in r[k].values()) / 6
    return r


def main(war, kat, out):
    os.makedirs(out, exist_ok=True)
    d = torch.load(f'{Z.DD}/zn200.pt'); itos = d['itos']; V = len(itos); enc = koduj(itos)
    P = torch.load(f'{Z.DD}/etap9.pt')
    pk = f'{Z.DD}/etap10_dev.pt'
    if not os.path.exists(pk): torch.save(przygotuj_dev(d, P), pk)
    Pd = torch.load(pk)
    dec = lambda t: ''.join(itos[i] for i in t.tolist())
    val_st = [s for s in dec(d['val']).split('\x03') if len(s) > 50][24:324]
    old = d['train'][:20_000_000]; starty = (old[:-200] == 0).nonzero()[:, 0]; gs = torch.Generator().manual_seed(7)
    def stare():
        p = starty[torch.randint(len(starty), (1,), generator=gs)].item(); w = old[p:p + L + 1].long().to(DEV)[None]
        return w[:, :-1], w[:, 1:]
    wl_test, wl_dev = wlasciciele(P['strumien'], P), wlasciciele(Pd['strumien'], Pd)
    szer = E.D_MOD; cfg = None; g = None
    for s_ in (0, 1):
        sc = f'{kat}/{war}_{s_}.pt'; m = wczytaj(war, s_, sc, V); Pm = proj(m); t0 = time.time(); res = dict(war=war, seed=s_, szerokosc=szer)
        if cfg is None:  # strojenie na dev, ziarno 0
            Sd, surd, sidd = migawki(m, Pd['strumien'], enc); magd = Magazyn(Sd, surd, sidd, Pm)
            siatka = []
            for c in SIATKA:
                o = sondy10(m, Pd, enc, magd, c); siatka.append((o['srednia'], c)); print('DEV', c, round(o['srednia'], 3), flush=True)
            best = max(siatka, key=lambda t: t[0])[1]; cfg = dict(best)
            _, Tt = tekst10(m, Pd['walid'], enc, magd, cfg, zbierz=True); _, Ff = sondy10(m, Pd, enc, magd, cfg, zbierz=True)
            g, alfa, dt = dopasuj(Tt, Ff); print('BRAMKA', g.tolist(), alfa, dt, flush=True)
            prog = torch.quantile(surd.float(), 0.75).item()
            dev = dict(cfg=cfg, bramka=g.tolist(), alfa=alfa, prog_zaskoczenia=prog, siatka=[(a, c) for a, c in siatka],
                       tekst=tekst10(m, Pd['walid'], enc, magd, cfg, g), fakty=sondy10(m, Pd, enc, magd, cfg, wl_dev, g))
            print('WYBOR', json.dumps(dev['cfg']), json.dumps(dev['fakty']), flush=True); del magd, Sd
        res['dev'] = dev
        S, sur, sid = migawki(m, P['strumien'], enc); mag = Magazyn(S, sur, sid, Pm)
        res['M0'] = sondy10(m, P, enc, None, cfg)
        res['M8_epizody'] = dict(po_nauce=sondy10(m, P, enc, mag.podzbior(sid < 200), cfg, wl_test, g),
                                 koniec=sondy10(m, P, enc, mag, cfg, wl_test, g), koniec_bez_bramki=sondy10(m, P, enc, mag, cfg),
                                 tekst=tekst10(m, val_st, enc, mag, cfg, g),
                                 koszt=dict(migawki=len(S), bajty=mag.bajty(), mac_na_wskazowke=S.shape[1] * DK + len(S) * NL * DK + cfg['k'] * S.shape[1]))
        print('M8', s_, json.dumps(res['M8_epizody']), flush=True)
        ms = mag.podzbior(sur > dev['prog_zaskoczenia'])
        res['M8s_epizody_rzadkie'] = dict(koniec=sondy10(m, P, enc, ms, cfg, wl_test, g), tekst=tekst10(m, val_st, enc, ms, cfg, g),
                                          koszt=dict(migawki=len(ms.S), bajty=ms.bajty()))
        print('M8s', s_, json.dumps(res['M8s_epizody_rzadkie']), flush=True); del mag, ms, S
        torch.cuda.empty_cache()
        bpc0 = ocena_tekstu(m, M0(m, {}), d['val']); res['bpc_val_M0'] = bpc0
        for lr in (3e-4, 1e-3):
            mm = wczytaj(war, s_, sc, V); r = przebieg9(mm, M9(mm, dict(lr=lr, stare=True, przejscia=5), stare), P, enc, d['val'])
            r['dBPC'] = r['bpc_val'] - bpc0; res[f'M9_sen_lr{lr:g}'] = r; print('M9', lr, s_, json.dumps(r), flush=True)
        res['czas'] = time.time() - t0
        json.dump(res, open(f'{out}/{war}_d{szer}_{s_}.json', 'w'), indent=1)
    print('KONIEC', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3])
