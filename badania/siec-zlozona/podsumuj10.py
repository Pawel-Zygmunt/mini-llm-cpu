import json, os
K = ('dosl_1', 'dosl_3', 'dosl_10', 'inne_1', 'inne_3', 'inne_10')
for war, sz in (('hebb_reset', 192), ('imp_all3', 192), ('hebb_reset', 320)):
    fs = [f'wyniki10/{war}_d{sz}_{s}.json' for s in (0, 1)]
    R = [json.load(open(f)) for f in fs if os.path.exists(f)]
    if not R: continue
    R9 = [json.load(open(f'wyniki9/{war}_d{sz}_{s}.json')) for s in (0, 1)]
    print(f'== {war} d{sz}  (ziarna: {len(R)})  wybór: {R[0]["dev"]["cfg"]}  bramka α={R[0]["dev"]["alfa"]}')
    def row(name, get, rr=R):
        v = [[get(r)[k]['skalibrowana'] for r in rr] for k in K]
        cells = ' '.join(f'{100 * sum(x) / len(x):4.0f}' for x in v); sr = 100 * sum(sum(x) / len(x) for x in v) / 6
        print(f'{name:26s} {cells}   śr {sr:4.1f}')
    print(' ' * 27 + '  '.join(K))
    row('M0', lambda r: r['M0'])
    row('w kontekście (et.9)', lambda r: r['w_kontekscie'], R9)
    row('M6 kNN (et.9)', lambda r: r['M6_pamiec_oszczedna']['koniec'], R9)
    row('M8 po nauce', lambda r: r['M8_epizody']['po_nauce'])
    row('M8 koniec', lambda r: r['M8_epizody']['koniec'])
    row('M8 bez bramki', lambda r: r['M8_epizody']['koniec_bez_bramki'])
    row('M8s rzadkie koniec', lambda r: r['M8s_epizody_rzadkie']['koniec'])
    for lr in ('0.0003', '0.001'):
        if f'M9_sen_lr{lr}' in R[0]: row(f'M9 sen lr {lr}', lambda r: r[f'M9_sen_lr{lr}']['koniec'])
    for r in R:
        print('  ziarno', r['seed'], 'tekst M8 dBPC', round(r['M8_epizody']['tekst']['dBPC'], 4), 'M8s', round(r['M8s_epizody_rzadkie']['tekst']['dBPC'], 4),
              '| M9 dBPC', [round(r[k]['dBPC'], 4) for k in r if k.startswith('M9')],
              '| przywołanie top1', {k: round(v, 2) for k, v in r['M8_epizody']['koniec']['przywolanie_top1'].items()},
              '| pamięć MB', round(r['M8_epizody']['koszt']['bajty'] / 1e6), round(r['M8s_epizody_rzadkie']['koszt']['bajty'] / 1e6),
              'MAC/wskazówkę', r['M8_epizody']['koszt']['mac_na_wskazowke'])
