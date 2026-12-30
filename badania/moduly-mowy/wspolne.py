# TEST 6: dane z „czcionkami” - zadania niejęzykowe używają tych samych ids co język
import torch, skala as S
d = torch.load('dane.pt'); g = torch.Generator().manual_seed(6); out = {'jezyk': d['jezyk']}
for t in S.TASKS[1:]:
    parts = []
    for part in d[t]:
        X, Y, M, E, lab, att = part
        c = torch.randint(0, 5, (X.shape[0], 1), generator=g)
        X2 = torch.where(X < 11, X + 12 * c, X); Y2 = torch.where((M > 0) & (Y < 11), Y + 12 * c, Y)
        parts.append((X2, Y2, M, E, lab, att))
    out[t] = tuple(parts)
    tr, te = out[t]
    a = {r.numpy().tobytes() for r in tr[0]}; b = {r.numpy().tobytes() for r in te[0]}
    print(t, 'ids wejścia', sorted(set(tr[0].unique().tolist()))[:6], '...', 'max', int(tr[0][tr[0] < 62].max()),
          'wspólne wejścia trening/test', len(a & b))
torch.save(out, 'dane_wspolne.pt')
uz = torch.zeros(64)
for t in S.TASKS[1:]: uz[out[t][0][0].unique()] = 1
print('ids używane przez inne zadania:', int(uz[:62].sum()), 'z 62')
