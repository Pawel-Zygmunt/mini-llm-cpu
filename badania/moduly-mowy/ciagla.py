"""Test 1: nowe zadanie bez zapominania. Bierze wytrenowane sieci (4 stare zadania), dokłada 5. zadanie
(odejmowanie (a-b) mod 10 na tych samych cyfrach = najsilniejsza kolizja ze starym dodawaniem) i uczy TYLKO go.
Mierzy: szybkość nauki nowego, spadek starych. python ciagla.py KATALOG_SIECI SIDE KROKI LR OUT"""
import glob, json, math, os, sys, time, itertools
import numpy as np
import torch
import torch.nn.functional as F
import skala as S

DEV = S.DEV
NEW = 4  # indeks wskazówki nowego zadania (5. wiersz)


def pula_odejm(rng, n, wz):
    X = np.full((n, S.T), S.BLANK); Y = np.full((n, S.T), S.BLANK); M = np.zeros((n, S.T))
    for i in range(n):
        a, b = rng.integers(10, size=2); k = wz[rng.integers(len(wz))]
        s = [a] + [S.BLANK] * k[0] + [b] + [S.BLANK] * k[1] + [S.GO]
        X[i, :len(s)] = s; Y[i, len(s) - 1] = (a - b) % 10; M[i, len(s) - 1] = 1
    return [torch.tensor(v, device=DEV) for v in (X, Y)] + [torch.tensor(M, device=DEV, dtype=torch.float32)]


def dane_nowe():
    rng = np.random.default_rng(7)
    wz = list(itertools.product(range(4), repeat=2)); pw = rng.permutation(16)
    return pula_odejm(rng, 50000, [wz[i] for i in pw[3:]]), pula_odejm(rng, 1000, [wz[i] for i in pw[:3]])


class Paczka:
    def __init__(self, files, side):
        sds = [torch.load(f) for f in files]
        g = torch.Generator().manual_seed(123)
        a = 1 / math.sqrt(S.V + S.NT)
        Win = []
        for sd in sds:  # dokładamy wiersz wskazówki dla nowego zadania
            Win.append(torch.cat([sd["Win"].float(), (torch.rand(1, side * side, generator=g) * 2 - 1) * a]))
        mk = lambda L: torch.stack(L).to(DEV).requires_grad_(True)
        self.Win = mk(Win)
        self.bin, self.Wrec, self.Wout, self.bout = [mk([sd[n].float() for sd in sds]) for n in ["bin", "Wrec", "Wout", "bout"]]
        self.params = [self.Win, self.bin, self.Wrec, self.Wout, self.bout]
        ref = S.Sieci(1, side, [0]); self.D, self.din, self.dout = ref.D, ref.din, ref.dout
        self.K, self.N = len(files), side * side

    def forward(self, X, task, ks=None):
        Win, bin_, Wrec, Wout, bout = self.params if ks is None else [p[ks] for p in self.params]
        K = Win.shape[0]; N = self.N; R = S.V + S.NT + 1
        if X.dim() == 2: X = X.unsqueeze(0).expand(K, -1, -1)
        base = torch.arange(K, device=DEV)[:, None, None] * R
        Wf = Win.reshape(-1, N)
        inp = Wf[base + X] + (Wf[base[:, :, 0] + S.V + task[None, :]] + bin_[:, None, :])[:, :, None, :]
        h = torch.zeros(K, X.shape[1], N, device=DEV); hs = []
        WT = Wrec.transpose(1, 2)
        for t in range(S.T):
            h = torch.tanh(inp[:, :, t] + torch.bmm(h, WT)); hs.append(h)
        H = torch.stack(hs, 2)
        return torch.einsum("kbtn,knv->kbtv", H, Wout) + bout[:, None, None, :], H

    def kary(self, lam_sp, lam_l1):
        Wa, Ia, Oa = self.Wrec.abs(), self.Win.abs(), self.Wout.abs()
        sp = (Wa * self.D).sum((1, 2)) + (Ia[:, :S.V] * self.din).sum((1, 2)) + Ia[:, S.V:].sum((1, 2)) + (Oa * self.dout[:, None]).sum((1, 2))
        return lam_sp * sp + lam_l1 * (Wa.sum((1, 2)) + Ia.sum((1, 2)) + Oa.sum((1, 2)))


@torch.no_grad()
def ocen(net, tb, nte):
    X, Y, M, E, lab, att, task = tb
    old = torch.cat([S.dokladnosc(net.forward(X, task, ks=slice(i, i + 5))[0], Y, E, lab, att, task)[:, :4] for i in range(0, net.K, 5)])
    Xn, Yn, Mn = nte; tn = torch.full((len(Xn),), NEW, device=DEV)
    new = []
    for i in range(0, net.K, 5):
        lg, _ = net.forward(Xn, tn, ks=slice(i, i + 5)); e = Mn.bool()
        new.append((lg.argmax(-1)[:, e] == Yn[e][None]).float().mean(1))
    return old.cpu().numpy(), torch.cat(new).cpu().numpy()


def main(d, side, steps, lr, out, bez_kar=False):
    os.makedirs(out, exist_ok=True)
    files = sorted(f for f in glob.glob(f"{d}/*.json") if not f.endswith("_les.json"))
    metas = [json.load(open(f)) for f in files]
    # warianty: każda sieć uczy się nowego zadania z karami swojego warunku; plus „brak+powtórki” jako górna granica
    specs = [(m["cond"], m["seed"], m["lam_sp"], m["lam_l1"], m["lam_act"], 0, f[:-5] + ".pt") for m, f in zip(metas, files)]
    specs += [("brak_powtorki", m["seed"], 0, 0, 0, 1, f[:-5] + ".pt") for m, f in zip(metas, files) if m["cond"] == "brak"]
    net = Paczka([s[6] for s in specs], side)
    if bez_kar: specs = [(c, sd, 0, 0, 0, r, f) for c, sd, a_, b_, c_, r, f in specs]
    lam_sp = torch.tensor([s[2] for s in specs], device=DEV); lam_l1 = torch.tensor([s[3] for s in specs], device=DEV)
    lam_a = torch.tensor([s[4] for s in specs], device=DEV); rep = torch.tensor([s[5] for s in specs], device=DEV).bool()
    data = S.zaladuj(); tb = S.test_batch(data, 1000, 500); ntr, nte = dane_nowe()
    old0, new0 = ocen(net, tb, nte)
    opt = torch.optim.Adam(net.params, lr=lr)
    g = torch.Generator(device=DEV).manual_seed(5)
    sizes = [len(data[t][0][0]) for t in S.TASKS]
    hist = []; t0 = time.time()
    for step in range(steps + 1):
        if step % 250 == 0 or step == steps:
            o, n = ocen(net, tb, nte); hist.append(dict(step=step, old=o.tolist(), new=n.tolist()))
            if step % 1000 == 0:
                print(f"krok {step} {time.time() - t0:.0f}s nowe: " + " ".join(f"{s[0][:6]}{s[1]}={x:.2f}" for s, x in zip(specs, n)), flush=True)
        if step == steps: break
        # paczka: 128 nowych + (tylko dla powtórek) 4x32 starych; sieci bez powtórek mają stare z wagą 0
        idn = torch.randint(0, len(ntr[0]), (128,), device=DEV, generator=g)
        Xn, Yn, Mn = ntr[0][idn], ntr[1][idn], ntr[2][idn]
        ido = [torch.randint(0, sizes[i], (32,), device=DEV, generator=g) for i in range(4)]
        Xo, Yo, Mo, Eo, lab, att, to = S.zloz(data, 0, ido)
        X = torch.cat([Xn, Xo]); Y = torch.cat([Yn, Yo]); task = torch.cat([torch.full((128,), NEW, device=DEV), to])
        Mall = torch.cat([Mn, Mo.float()])
        logits, H = net.forward(X, task)
        ce = F.cross_entropy(logits.reshape(-1, S.V), Y.expand(net.K, -1, -1).reshape(-1), reduction="none").reshape(net.K, len(X), S.T)
        Ln = (ce[:, :128] * Mn).sum((1, 2)) / Mn.sum()
        Lo = torch.stack([(ce[:, 128 + 32 * i:128 + 32 * (i + 1)] * Mall[128 + 32 * i:128 + 32 * (i + 1)]).sum((1, 2)) /
                          Mall[128 + 32 * i:128 + 32 * (i + 1)].sum() for i in range(4)], 1).mean(1)
        act = H[:, :128].abs().mean((1, 2, 3))
        loss = torch.where(rep, (Ln + 4 * Lo) / 5, Ln) + net.kary(lam_sp, lam_l1) + lam_a * act
        opt.zero_grad(set_to_none=True); loss.sum().backward()
        with torch.no_grad():
            nrm = torch.sqrt(sum((p.grad ** 2).flatten(1).sum(1) for p in net.params)); sc = (1 / (nrm + 1e-6)).clamp(max=1)
            for p in net.params: p.grad.mul_(sc.view(-1, *[1] * (p.dim() - 1)))
        opt.step()
    res = []
    for k, s in enumerate(specs):
        new_curve = [h["new"][k] for h in hist]
        k90 = next((h["step"] for h in hist if h["new"][k] >= 0.9), None)
        res.append(dict(cond=s[0], seed=s[1], old0=old0[k].tolist(), old_end=hist[-1]["old"][k], new0=float(new0[k]),
                        new_end=new_curve[-1], kroki_do_90=k90, krzywa_nowe=new_curve,
                        krzywa_stare=[float(np.mean(h["old"][k])) for h in hist]))
    json.dump(res, open(f"{out}/ciagla_{side}{'_bezkar' if bez_kar else ''}.json", "w"))
    for c in ["brak", "L1", "przestrzen", "przestrzen_rzadka", "brak_powtorki"]:
        rs = [r for r in res if r["cond"] == c]
        drop = [np.mean(np.array(r["old0"]) - np.array(r["old_end"])) * 100 for r in rs]
        print(f"{c:18s} spadek starych {np.mean(drop):5.1f} p.p. (ziarna: {np.round(drop, 1)})  nowe {np.mean([r['new_end'] for r in rs]):.3f}"
              f"  kroki do 90%: {[r['kroki_do_90'] for r in rs]}  stare przed: {np.mean([r['old0'] for r in rs]):.3f}", flush=True)
    print("KONIEC")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5], len(sys.argv) > 6 and sys.argv[6] == "bez_kar")
