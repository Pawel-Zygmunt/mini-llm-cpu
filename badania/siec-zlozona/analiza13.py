# Podsumowanie etapu 13: trafnosc z 95% przedzialem Wilsona, laczona po swiatach test i test2
import json, glob, math, sys
D = sys.argv[1] if len(sys.argv) > 1 else 'wyniki13/'

def wilson(p, n):
    if n == 0: return (0, 0)
    z = 1.96; ph = p / 100; c = ph + z*z/(2*n); r = z*math.sqrt(ph*(1-ph)/n + z*z/(4*n*n)); m = 1 + z*z/n
    return (100*(c-r)/m, 100*(c+r)/m)

GR = {'<256': ['0'], '256-1k': ['256'], '1k-4k': ['1024'], '>=4k': ['4096', '16384', '65536']}

def klucz(r):
    m = r['metoda']
    if m == 'neurogeneza_kv': return f"{r['nazwa']} KV k{r['k']} b{r['beta']:g}"
    if m == 'douczanie': return f"{r['nazwa']} douczanie {r.get('opt','adam')} {r['lr']:g} k{r['kroki']}"
    return f"{r['nazwa']} {m}"

wiersze = {}
for f in sorted(glob.glob(D + 'ocena_*_test*.json')):
    r = json.load(open(f))
    if r.get('swiat') not in ('test', 'test2'): continue
    k = klucz(r); w = wiersze.setdefault(k, {})
    for h in ('1', '2'):
        for g, ks in GR.items():
            t, n = w.get((h, g), (0, 0))
            for b in ks:
                v = r['wyniki'].get(f'{h}skok_{b}')
                if v and v[0] is not None: t += v[0]*v[1]/100; n += v[1]
            w[(h, g)] = (t, n)
    w.setdefault('sw', []).append(r['swiat'])
    if 'bpc_ostatnie' in r: w.setdefault('dbpc', []).append(r['bpc_ostatnie']['z_pamiecia'] - r['bpc_ostatnie']['bez'])
    if 'bpc_po' in r: w.setdefault('dbpc', []).append(r['bpc_po'] - r.get('bpc_przed', r['bpc_po']))

for k, w in wiersze.items():
    out = [k.ljust(38), '+'.join(w['sw']).ljust(11)]
    for h, g in [('1', '<256'), ('1', '256-1k'), ('1', '1k-4k'), ('1', '>=4k'), ('2', '>=4k')]:
        t, n = w[(h, g)]; p = 100*t/n if n else 0; lo, hi = wilson(p, n)
        out.append(f"{h}s{g}={p:5.1f} [{lo:4.1f}-{hi:4.1f}] n={n}")
    if 'dbpc' in w: out.append('dBPC=' + ','.join(f'{x:+.3f}' for x in w['dbpc']))
    print(' | '.join(out))
