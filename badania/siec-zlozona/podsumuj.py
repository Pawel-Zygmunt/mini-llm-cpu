import json, glob, sys
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else 'wyniki'
R = {}
for f in sorted(glob.glob(f'{D}/*.json')):
    r = json.load(open(f)); R.setdefault(r['war'], {})[r['seed']] = r
kol = ['tanh', 'transformer', 'lif', 'lif_hebb', 'lif_hebb_kara', 'zlozona']


def bpc(r, z):
    for p in r['krzywa']:
        if abs(p['znaki'] - z) < 1e5 or (z == 60e6 and p['znaki'] > 59e6): return p['bpc']


print('BPC wg liczby znaków (ziarno 0 / 1)')
for w in kol:
    if w not in R: print(w, 'brak'); continue
    row = []
    for z in (1e6, 3e6, 10e6, 30e6, 60e6):
        row.append('/'.join(f'{bpc(R[w][s], z):.3f}' for s in sorted(R[w])))
    e = [R[w][s]['krzywa'][-1]['energia_pJ'] / 1e6 for s in sorted(R[w])]
    sp = [R[w][s]['krzywa'][-1]['impulsy_na_krok'] for s in sorted(R[w])]
    im = {k: '/'.join(f'{R[w][s]["imiona"][k][0]:.2f}' for s in sorted(R[w])) for k in ('pierwsze', 'blisko', 'daleko')}
    print(f'{w:14s}', ' | '.join(row), '| energia µJ', '/'.join(f'{x:.3f}' for x in e), '| impulsy', sp,
          '| imiona', im, '| param', R[w][0]['parametry'], '| czas', [round(R[w][s]['czas']) for s in sorted(R[w])])

if all(w in R for w in kol):
    zl, ta, tr = R['zlozona'], R['tanh'], R['transformer']
    z1 = all(bpc(zl[s], 60e6) <= bpc(ta[s], 60e6) + 0.10 for s in (0, 1))
    z2 = all(bpc(zl[s], 10e6) <= bpc(tr[s], 10e6) for s in (0, 1))
    E = lambda w: np.mean([R[w][s]['krzywa'][-1]['energia_pJ'] for s in (0, 1)])
    z3 = E('zlozona') <= 0.1 * E('tanh') and E('zlozona') <= 0.1 * E('transformer')
    far = lambda w, s: R[w][s]['imiona']['daleko'][0]
    z4 = all(far('lif_hebb', s) <= far('lif', s) - 0.3 and far('lif_hebb', s) < far('transformer', s) for s in (0, 1))
    print(f'Z1 {z1}  Z2 {z2}  Z3 {z3} (zlozona/tanh {E("zlozona") / E("tanh"):.3%}, zlozona/transformer {E("zlozona") / E("transformer"):.3%})  Z4 {z4}')
    for w in kol: print('---', w, '\n', R[w][0]['probka'][:350])
