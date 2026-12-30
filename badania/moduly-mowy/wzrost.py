# TEST 4: rodzenie / umieranie neuronów vs stały rozmiar (maska żywych w skala.Sieci)
import torch, math, json, sys, time
import torch.nn.functional as F
import skala as S
DEV, V, NT, TASKS = S.DEV, S.V, S.NT, S.TASKS

def ile_zywych(cond, step, cel):
    st = cel // 4                     # start wzrostu
    if cond == 'wzrost': return min(cel, st + (step // 1500) * (cel // 8))
    if cond == 'przycinanie':
        if step < 3000: return 256
        return max(cel, 256 - ((step - 3000) // 1500 + 1) * ((256 - cel) // 9 + 1))
    if cond == 'stala256': return 256
    return cel

def reinit(net, k, units, gen):
    N = net.N; a = 1 / math.sqrt(V + NT); b = 1 / math.sqrt(N); n = len(units)
    with torch.no_grad():
        net.Win[k][:, units] = ((torch.rand(V + NT, n, generator=gen) * 2 - 1) * a).to(DEV)
        net.bin[k][units] = ((torch.rand(n, generator=gen) * 2 - 1) * a).to(DEV)
        net.Wrec[k][units, :] = (torch.randn(n, N, generator=gen) * 0.5 / math.sqrt(N)).to(DEV)
        net.Wrec[k][:, units] = (torch.randn(N, n, generator=gen) * 0.5 / math.sqrt(N)).to(DEV)
        net.Wout[k][units] = ((torch.rand(n, V, generator=gen) * 2 - 1) * b).to(DEV)

def waznosc(net, H, k):
    # aktywność × siła wyjść (do innych neuronów i do ust)
    act = H[k].abs().mean((0, 1))
    out = net.Wrec[k].abs().sum(0) + net.Wout[k].abs().sum(1)
    return (act * out).detach()

def main(steps, lr, nseeds, out, cel=64, n_per=64):
    import os; os.makedirs(out, exist_ok=True)
    conds = ['stala64', 'stala256', 'wzrost', 'przycinanie', 'rotacja']
    specs = [(c, s) for c in conds for s in range(1, nseeds + 1)]; K = len(specs)
    d = S.zaladuj(); net = S.Sieci(K, 16, [s for _, s in specs]); N = net.N
    gen = torch.Generator().manual_seed(77)
    mask = torch.zeros(K, N, device=DEV); koszt = [0.0] * K
    for k, (c, s) in enumerate(specs):
        perm = torch.randperm(N, generator=torch.Generator().manual_seed(s))
        mask[k, perm[:ile_zywych(c, 0, cel)]] = 1
    opt = torch.optim.Adam(net.params, lr=lr)
    useeds = sorted(set(s for _, s in specs)); sidx = torch.tensor([useeds.index(s) for _, s in specs], device=DEV)
    gens = [torch.Generator(device=DEV).manual_seed(1000 + s) for s in useeds]
    sizes = [len(d[t][0][0]) for t in TASKS]; tb = S.test_batch(d, 1000, 500)
    krzywe = {k: [] for k in range(K)}; t0 = time.time()
    for step in range(steps + 1):
        Xs = []
        for g in gens:
            idxs = [torch.randint(0, sizes[i], (n_per,), device=DEV, generator=g) for i in range(NT)]
            X, Y, M, E, lab, att, task = S.zloz(d, 0, idxs); Xs.append((X, Y, M))
        Xk = torch.stack([x[0] for x in Xs])[sidx]; Yk = torch.stack([x[1] for x in Xs])[sidx]
        Mk = torch.stack([x[2] for x in Xs])[sidx].float()
        logits, H, _ = net.forward(Xk, task, lesion=mask)
        ce = F.cross_entropy(logits.reshape(-1, V), Yk.reshape(-1), reduction='none').reshape(Yk.shape)
        L_t = torch.stack([(ce[:, task == t] * Mk[:, task == t]).sum((1, 2)) / Mk[:, task == t].sum((1, 2)) for t in range(NT)], 1)
        opt.zero_grad(set_to_none=True); L_t.mean(1).sum().backward()
        with torch.no_grad():
            nrm = torch.sqrt(sum((p.grad ** 2).flatten(1).sum(1) for p in net.params)); sc = (1.0 / (nrm + 1e-6)).clamp(max=1.0)
            for p in net.params: p.grad.mul_(sc.view(-1, *[1] * (p.dim() - 1)))
        opt.step()
        al = mask.sum(1).tolist()
        for k in range(K): koszt[k] += al[k] ** 2 + al[k] * V
        # zmiany struktury
        for k, (c, s) in enumerate(specs):
            alive = mask[k].nonzero()[:, 0]; dead = (mask[k] == 0).nonzero()[:, 0]
            want = ile_zywych(c, step + 1, cel)
            if c == 'wzrost' and want > len(alive):
                new = dead[torch.randperm(len(dead), generator=gen)[:want - len(alive)].to(DEV)]
                reinit(net, k, new.cpu(), gen); mask[k, new] = 1
            elif c == 'przycinanie' and want < len(alive):
                w = waznosc(net, H, k)[alive]; mask[k, alive[w.argsort()[:len(alive) - want]]] = 0
            elif c == 'rotacja' and step > 0 and step % 2000 == 0 and step < steps - 4000:
                w = waznosc(net, H, k)[alive]; kill = alive[w.argsort()[:4]]
                new = dead[torch.randperm(len(dead), generator=gen)[:4].to(DEV)]
                mask[k, kill] = 0; reinit(net, k, new.cpu(), gen); mask[k, new] = 1
        if step % 2000 == 0 or step == steps:
            with torch.no_grad():
                X, Y, M, E, lab, att, task_te = tb
                acc = torch.cat([S.dokladnosc(net.forward(X, task_te, lesion=mask[i:i + 5], ks=slice(i, i + 5))[0], Y, E, lab, att, task_te)
                                 for i in range(0, K, 5)])
            for k in range(K): krzywe[k].append((step, acc[k, :4].mean().item(), int(mask[k].sum().item())))
            print(f'krok {step} {time.time() - t0:.0f}s ' + ' | '.join(f'{c[:5]}{s}:{acc[k,:4].mean():.3f}/{int(mask[k].sum())}' for k, (c, s) in enumerate(specs)), flush=True)
    res = {f'{c}_{s}': dict(cond=c, seed=s, acc=krzywe[k][-1][1], zadania=acc[k, :4].tolist(), koszt=koszt[k],
                            krzywa=krzywe[k]) for k, (c, s) in enumerate(specs)}
    json.dump(res, open(f'{out}/wzrost_{cel}.json', 'w'))
    for c in conds:
        a = [res[f'{c}_{s}']['acc'] for s in range(1, nseeds + 1)]; ko = res[f'{c}_1']['koszt'] / res['stala64_1']['koszt']
        print(f'{c:12s} trafnosc {sum(a)/len(a):.3f}  ziarna {[round(x,3) for x in a]}  koszt/stala {ko:.2f}', flush=True)
    print('KONIEC', flush=True)

if __name__ == '__main__':
    main(int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5]) if len(sys.argv) > 5 else 64)
