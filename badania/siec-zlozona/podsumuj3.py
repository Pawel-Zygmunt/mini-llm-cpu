import json, glob, math, torch
import zlozona as Z, etap2 as E
R = {}
for f in sorted(glob.glob('wyniki3/*.json')) + sorted(glob.glob('wyniki2/hebb_par_*.json')) + sorted(glob.glob('wyniki/transformer_*.json')):
    r = json.load(open(f)); R.setdefault(r['war'], {})[r['seed']] = r
d = torch.load('dane/zn.pt'); val = d['val']; V = len(d['itos'])
idx = (val == 0).nonzero()[:, 0].tolist()
stories = [val[a:b] for a, b in zip(idx[:-1], idx[1:]) if b - a > 50][:300]


def od_zera(w, s):
    if w == 'transformer':
        m = Z.GPT(V, s).to(Z.DEV); m.load_state_dict(torch.load(f'wyniki/transformer_{s}.pt')); m.eval(); lps = Z.logp_gpt(m, stories)
    else:
        typ, imp, lam, pr, rs = E.WARIANTY[w]; m = E.Lin(V, s, typ, imp, 1536 if pr else 768, rs).to(Z.DEV)
        m.load_state_dict(torch.load(f'wyniki{"2" if w == "hebb_par" else "3"}/{w}_{s}.pt')); m.eval(); lps = []
        for i in range(0, len(stories), 50): lps += Z.logp_rnn(m, stories[i:i + 50])[0]
    return (-torch.cat(lps).mean() / math.log(2)).item()


b60 = lambda w, s: R[w][s]['krzywa'][-1]['bpc']
kol = ['transformer', 'hebb_par', 'hebb_reset', 'hebb_imp0', 'hebb_imp', 'zlozona3', 'delta_reset']
for w in kol:
    s_ = sorted(R[w]); kr = [R[w][s]['krzywa'] for s in s_]
    print(f'{w:12s}', ' | '.join('/'.join(f'{k[i]["bpc"]:.3f}' for k in kr) for i in range(len(kr[0]))),
          '| od zera', '/'.join(f'{od_zera(w, s):.3f}' for s in s_),
          '| E µJ', '/'.join(f'{k[-1]["energia_pJ"] / 1e6:.2f}' for k in kr),
          '| frakcja', '/'.join(f'{k[-1].get("frakcja_mlp", -1):.3f}' for k in kr),
          '| imiona blisko', '/'.join(f'{R[w][s]["imiona"]["blisko"][0]:.2f}' for s in s_),
          'pierwsze', '/'.join(f'{R[w][s]["imiona"]["pierwsze"][0]:.2f}' for s in s_))
et = 6.86688e6
f1 = all(b60('hebb_reset', s) <= b60('transformer', s) - 0.03 for s in (0, 1))
f2 = all(b60('hebb_imp', s) <= b60('hebb_reset', s) + 0.05 and R['hebb_imp'][s]['krzywa'][-1]['frakcja_mlp'] <= 0.15
         and R['hebb_imp'][s]['krzywa'][-1]['energia_pJ'] <= 0.75 * et for s in (0, 1))
f3 = all(b60('zlozona3', s) <= b60('hebb_imp', s) for s in (0, 1))
f4 = all(R['delta_reset'][s]['imiona']['blisko'][0] <= R['hebb_reset'][s]['imiona']['blisko'][0] - 1.0 for s in (0, 1))
print('F1', f1, 'F2', f2, 'F3', f3, 'F4', f4)
for w in ['hebb_reset', 'hebb_imp', 'zlozona3', 'delta_reset']: print('---', w, '\n', R[w][0]['probka'][:380].replace('\n', ' '))
