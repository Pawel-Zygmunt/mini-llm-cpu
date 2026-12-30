"""Uczy wiele sieci RNN2 naraz na GPU (jedna paczka). Sieci o tym samym ziarnie dostają te same dane,
więc warunki są porównywane na identycznym strumieniu przykładów. Po treningu każda sieć jest
przenoszona do zwykłego RNN2 i analizowana tak samo jak wcześniej."""
import sys, json, time, math
import numpy as np
import torch
import torch.nn.functional as F
import siec_gpu as s
import siec2

DEV = s.DEV


def make_batch(rng, n_per):
    data = s.batch(rng, n_per)
    xs, ys, ms = [], [], []
    for t, (x, y, m, em, num) in enumerate(data):
        xs.append(s.to_input(x, t)); ys.append(torch.as_tensor(y).long()); ms.append(torch.as_tensor(m, dtype=torch.float32))
    return torch.cat(xs), torch.cat(ys), torch.cat(ms)


def main(conds, seeds, steps, outdir, n_per=64):
    nets = [(c, lam, sd) for sd in seeds for (c, lam) in conds]
    M = len(nets); N = 144; Vin = s.V + s.NTASK; V = s.V
    ref = siec2.RNN2()
    Drec, Din, Dout = ref.D, ref.Din, ref.Dout
    gens = []
    for (c, lam, sd) in nets:
        torch.manual_seed(sd); gens.append(siec2.RNN2())
    P = {
        "Win": torch.stack([g.Win.weight.detach() for g in gens]).clone().requires_grad_(),
        "bin": torch.stack([g.Win.bias.detach() for g in gens]).clone().requires_grad_(),
        "Wrec": torch.stack([g.Wrec.detach() for g in gens]).clone().requires_grad_(),
        "Wout": torch.stack([g.Wout.weight.detach() for g in gens]).clone().requires_grad_(),
        "bout": torch.stack([g.Wout.bias.detach() for g in gens]).clone().requires_grad_(),
    }
    lam = torch.tensor([l for (_, l, _) in nets], dtype=torch.float32)
    sp = torch.tensor([1.0 if c == "przestrzen" else 0.0 for (c, _, _) in nets])
    l1 = torch.tensor([1.0 if c == "L1" else 0.0 for (c, _, _) in nets])
    opt = torch.optim.Adam(P.values(), lr=2e-3)
    # pula przykładów generowana raz (przestrzeń zadań jest mała, pula pokrywa ją prawie całą)
    POOL = 50000
    gx, gy, gm = [], [], []
    prng = np.random.default_rng(12345)
    pdata = s.batch(prng, POOL)
    for t, (x, y, m, em, num) in enumerate(pdata):
        gx.append(s.to_input(x, t)); gy.append(torch.as_tensor(y).long()); gm.append(torch.as_tensor(m, dtype=torch.float32))
    PX, PY, PM = torch.cat(gx), torch.cat(gy), torch.cat(gm)
    tg = {}
    for sd in seeds:
        tg[sd] = torch.Generator(device=DEV); tg[sd].manual_seed(sd)
    print("pula gotowa", flush=True)
    idx_seed = {sd: [i for i, n in enumerate(nets) if n[2] == sd] for sd in seeds}
    B = 4 * n_per
    task_of = torch.arange(4).repeat_interleave(n_per)
    t0 = time.time()
    for st in range(steps):
        X = torch.zeros(M, B, s.T, Vin); Y = torch.zeros(M, B, s.T, dtype=torch.long); Mk = torch.zeros(M, B, s.T)
        for sd in seeds:
            sel = torch.cat([k * POOL + torch.randint(POOL, (n_per,), generator=tg[sd], device=DEV) for k in range(4)])
            ii = idx_seed[sd]; X[ii] = PX[sel]; Y[ii] = PY[sel]; Mk[ii] = PM[sel]
        pre = torch.einsum("mbti,mni->mbtn", X, P["Win"]) + P["bin"][:, None, None]
        h = torch.zeros(M, B, N); hs = []
        WT = P["Wrec"].transpose(1, 2)
        for t in range(s.T):
            h = torch.tanh(pre[:, :, t] + torch.bmm(h, WT)); hs.append(h)
        H = torch.stack(hs, 2)
        logits = torch.einsum("mbtn,mvn->mbtv", H, P["Wout"]) + P["bout"][:, None, None]
        ce = F.cross_entropy(logits.reshape(-1, V), Y.reshape(-1), reduction="none").reshape(M, B, s.T)
        per_sample = (ce * Mk).sum(2); cnt = Mk.sum(2)
        task_loss = torch.stack([per_sample[:, task_of == k].sum(1) / cnt[:, task_of == k].sum(1) for k in range(4)], 1)
        Lm = task_loss.mean(1)
        aW = [P["Wrec"].abs(), P["Win"].abs(), P["Wout"].abs()]
        pen_sp = (aW[0] * Drec).sum((1, 2)) + (aW[1] * Din).sum((1, 2)) + (aW[2] * Dout).sum((1, 2))
        pen_l1 = aW[0].sum((1, 2)) + aW[1].sum((1, 2)) + aW[2].sum((1, 2))
        L = (Lm + lam * (sp * pen_sp + l1 * pen_l1)).sum()
        opt.zero_grad(); L.backward()
        with torch.no_grad():  # przycinanie gradientu osobno dla każdej sieci (jak clip_grad_norm_ 1.0)
            sq = sum((p.grad.reshape(M, -1) ** 2).sum(1) for p in P.values())
            scale = (1.0 / (sq.sqrt() + 1e-6)).clamp(max=1.0)
            for p in P.values(): p.grad.mul_(scale.view(M, *([1] * (p.dim() - 1))))
        opt.step()
        if st % 1000 == 0:
            print(f"krok {st} czas {time.time()-t0:.0f}s strata sr {float(Lm.mean()):.3f}", flush=True)
    print(f"trening {time.time()-t0:.0f}s", flush=True)
    for i, (c, l, sd) in enumerate(nets):
        m = siec2.RNN2()
        with torch.no_grad():
            m.Win.weight.copy_(P["Win"][i]); m.Win.bias.copy_(P["bin"][i]); m.Wrec.copy_(P["Wrec"][i])
            m.Wout.weight.copy_(P["Wout"][i]); m.Wout.bias.copy_(P["bout"][i])
        r = s.analyse(m, sd)
        drops, pm = siec2.patch_map(m, sd)
        r.update(cond=c, lam=l, seed=sd, laty=pm, mapa=drops.tolist())
        json.dump(r, open(f"{outdir}/{c}_{sd}.json", "w"))
        torch.save(m.state_dict(), f"{outdir}/{c}_{sd}.pt")
        print(c, sd, np.round(r["acc"], 3), "spec", np.round(r["spec"], 1), "zwart", np.round(r["compact"], 2),
              "Q", round(r["Q"], 3), "lata_jezyk", round(pm["jezyk"]["spadek_wlasny"], 1), round(pm["jezyk"]["spadek_innych"], 1), flush=True)
    print("KONIEC", flush=True)


if __name__ == "__main__":
    steps = int(sys.argv[1]); outdir = sys.argv[2]; nseeds = int(sys.argv[3])
    import os; os.makedirs(outdir, exist_ok=True)
    main([("brak", 0.0), ("L1", 3e-5), ("przestrzen", 3e-5)], list(range(1, nseeds + 1)), steps, outdir)
