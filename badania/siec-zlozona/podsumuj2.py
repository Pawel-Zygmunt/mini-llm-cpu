import json, glob
R = {}
for f in sorted(glob.glob('wyniki2/*.json')) + sorted(glob.glob('wyniki/transformer_*.json')) + sorted(glob.glob('wyniki/zlozona_*.json')) + sorted(glob.glob('wyniki/tanh_*.json')):
    r = json.load(open(f)); R.setdefault(r['war'], {})[r['seed']] = r
kol = ['transformer', 'tanh', 'zlozona', 'hebb_par', 'delta', 'delta_imp', 'zlozona2']


def bpc(r, z):
    for p in r['krzywa']:
        if abs(p['znaki'] - z) < 1e5 or (z == 60e6 and p['znaki'] > 59e6): return p['bpc']


for w in kol:
    if w not in R: print(w, 'brak'); continue
    s_ = sorted(R[w])
    row = ['/'.join(f'{bpc(R[w][s], z):.3f}' for s in s_) for z in (1e6, 3e6, 10e6, 30e6, 60e6)]
    last = [R[w][s]['krzywa'][-1] for s in s_]
    im = {k: '/'.join(f'{R[w][s]["imiona"][k][0]:.2f}' for s in s_) for k in ('pierwsze', 'blisko', 'daleko')}
    print(f'{w:12s}', ' | '.join(row), '| E µJ', '/'.join(f'{p["energia_pJ"] / 1e6:.2f}' for p in last),
          '| frakcja', [round(p.get('frakcja_mlp', -1), 3) for p in last], '| imiona', im, '| param', R[w][0]['parametry'])
et = R['hebb_par'][0]['energia_transformer']; print('transformer energia ctx128/2048 µJ', et['ctx128'] / 1e6, et['ctx2048'] / 1e6)
tr = R['transformer']
best = min(['hebb_par', 'delta', 'delta_imp', 'zlozona2'], key=lambda w: sum(bpc(R[w][s], 60e6) for s in (0, 1)))
e1 = all(bpc(R[best][s], 60e6) <= bpc(tr[s], 60e6) + 0.10 for s in (0, 1))
e3 = all(R['delta'][s]['imiona']['blisko'][0] <= R['hebb_par'][s]['imiona']['blisko'][0] - 1.0 for s in (0, 1))
e4 = all(bpc(R['delta_imp'][s], 60e6) <= bpc(R['delta'][s], 60e6) + 0.05 and R['delta_imp'][s]['krzywa'][-1]['frakcja_mlp'] <= 0.15
         and R['delta_imp'][s]['krzywa'][-1]['energia_pJ'] <= 0.75 * et['ctx128'] for s in (0, 1))
e5 = all(bpc(R['zlozona2'][s], 60e6) <= bpc(R['delta_imp'][s], 60e6) for s in (0, 1))
print('najlepszy', best, 'E1', e1, 'E3', e3, 'E4', e4, 'E5', e5)
for w in ['zlozona2', 'delta']: print('---', w, '\n', R[w][0]['probka'][:400])
