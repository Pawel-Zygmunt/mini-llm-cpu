"""Ponowna analiza z PRAWDZIWYM wyłączaniem każdego neuronu osobno (atrybucja nie przeszła własnej kontroli).
python reanaliza.py KATALOG [L=lesions na przebieg]  -> KATALOG/<nazwa>_les.json"""
import glob, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
import skala as S

DEV = S.DEV


def wczytaj(path, side):
    sd = torch.load(path)
    net = S.Sieci(1, side, [0])
    for n, p in zip(["Win", "bin", "Wrec", "Wout", "bout"], net.params):
        p.data.copy_(sd[n].float().to(DEV)[None])
    return net


@torch.no_grad()
def straty_lez(net, X, Y, M, task, masks):
    """masks: (L,N). Zwraca straty (L,4) przy każdym wyłączeniu; nie trzyma całego H w pamięci."""
    L, N = masks.shape; B = X.shape[0]
    Win, bin_, Wrec, Wout, bout = [p[0] for p in net.params]
    inp = Win[X] + (Win[S.V + task] + bin_)[:, None, :]  # B,T,N
    h = torch.zeros(L, B, N, device=DEV)
    ce_sum = torch.zeros(L, B, device=DEV)
    for t in range(S.T):
        h = torch.tanh(inp[None, :, t] + h @ Wrec.T) * masks[:, None, :]
        lg = h @ Wout + bout
        ce = F.cross_entropy(lg.reshape(-1, S.V), Y[:, t].repeat(L), reduction="none").reshape(L, B)
        ce_sum += ce * M[:, t][None]
    out = []
    for k in range(S.NT):
        r = task == k
        out.append(ce_sum[:, r].sum(1) / M[r].sum())
    return torch.stack(out, 1)


def main(d, Lb=16):
    files = sorted(f for f in glob.glob(f"{d}/*.json") if not f.endswith("_les.json"))
    data = S.zaladuj(); tb = S.test_batch(data)
    sub = S.test_batch(data, 400, 200)  # podzbiór do pojedynczych wyłączeń
    X, Y, M, E, lab, att, task = sub
    for f in files:
        out = f[:-5] + "_les.json"
        if os.path.exists(out): continue
        r = json.load(open(f)); side = r["side"]; t0 = time.time()
        net = wczytaj(f[:-5] + ".pt", side); N = net.N
        base = straty_lez(net, X, Y, M.float(), task, torch.ones(1, N, device=DEV))[0]
        imp = torch.zeros(N, S.NT, device=DEV)
        for i in range(0, N, Lb):
            u = torch.arange(i, min(i + Lb, N), device=DEV)
            masks = torch.ones(len(u), N, device=DEV); masks[torch.arange(len(u)), u] = 0
            imp[u] = straty_lez(net, X, Y, M.float(), task, masks) - base
        imp = imp.cpu().numpy()
        impn = imp.clip(0) / np.clip(imp.clip(0).sum(0, keepdims=True), 1e-12, None)
        Kg = int(math.ceil(0.14 * N)); rng = np.random.default_rng(r["seed"])
        groups = [np.argsort(-impn[:, t])[:Kg] for t in range(S.NT)]
        acc0, _ = S.ocena(net, 0, tb)
        Mx = np.zeros((S.NT, S.NT))
        for g in range(S.NT):
            les = torch.ones(1, N, device=DEV); les[0, groups[g]] = 0
            Mx[g] = (acc0[:S.NT] - S.ocena(net, 0, tb, les)[0][:S.NT]) * 100
        spec = [float(Mx[t, t] - np.mean([Mx[t, j] for j in range(S.NT) if j != t])) for t in range(S.NT)]
        C = net.coords

        def md(ix):
            ix = ix if len(ix) <= 400 else rng.choice(ix, 400, replace=False)
            dd = np.sqrt(((C[ix][:, None] - C[ix][None]) ** 2).sum(-1)); return dd[np.triu_indices(len(ix), 1)].mean()
        rd = np.mean([md(rng.choice(N, Kg, replace=False)) for _ in range(20)])
        compact = [float(md(g) / rd) for g in groups]
        jac = [[len(set(groups[a]) & set(groups[b])) / len(set(groups[a]) | set(groups[b])) for b in range(S.NT)] for a in range(S.NT)]
        # zgodność atrybucji z prawdziwym wyłączaniem (dla wszystkich neuronów)
        res = dict(spec=spec, M=Mx.tolist(), compact=compact, jaccard=jac, Kg=Kg,
                   imp_dodatnie_frac=(imp > 0).mean(0).tolist(), groups=[g.tolist() for g in groups],
                   imp=impn.astype(np.float32).tolist() if N <= 1024 else None)
        json.dump(res, open(out, "w"))
        print(os.path.basename(f), f"({time.time() - t0:.0f}s) spec", np.round(spec, 1), "zwart", np.round(compact, 2),
              "jac-jęz", np.round(jac[0][1:], 2), flush=True)
        del net; torch.cuda.empty_cache()
    print("KONIEC")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 16)
