# TEST 5: prawdziwe impulsy (LIF, gradient zastępczy) vs tanh + liczenie operacji synaptycznych
import torch, math, json, sys, time
import torch.nn.functional as F
import skala as S
DEV, V, NT, TASKS, T = S.DEV, S.V, S.NT, S.TASKS, S.T
TH = float(__import__('os').environ.get('TH', '0.05'))   # próg odpalenia

class Impuls(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x): ctx.save_for_backward(x); return (x > 0).float()
    @staticmethod
    def backward(ctx, g): x, = ctx.saved_tensors; return g / (5 * x.abs() + 1) ** 2
spike = Impuls.apply

class LIF(S.Sieci):
    def __init__(self, K, side, seeds, m):
        super().__init__(K, side, seeds); self.m = m
        import os
        with torch.no_grad():
            self.Wrec.mul_(float(os.environ.get('WREC', '1'))); self.Win.mul_(float(os.environ.get('WIN', '1')))
            self.bin.mul_(float(os.environ.get('WIN', '1')))
        self.beta_p = torch.full((K, self.N), 2.2, device=DEV, requires_grad=True)   # sigmoid(2.2)≈0.9
        self.params = self.params + [self.beta_p]
    def forward(self, X, task, lesion=None, keep_h=False, ks=None):
        Win, bin_, Wrec, Wout, bout, bp = self.params if ks is None else [p[ks] for p in self.params]
        K = Win.shape[0]; N = self.N
        if X.dim() == 2: X = X.unsqueeze(0).expand(K, -1, -1)
        base = torch.arange(K, device=DEV)[:, None, None] * (V + NT); Wf = Win.reshape(-1, N)
        cue = Wf[(base[:, :, 0] + V + task[None, :])]
        inp = Wf[base + X] + (cue + bin_[:, None, :])[:, :, None, :]
        beta = torch.sigmoid(bp)[:, None, :]; WT = Wrec.transpose(1, 2)
        v = torch.zeros(K, X.shape[1], N, device=DEV); s = torch.zeros_like(v); rates = []
        for t in range(T):
            acc = 0
            for _ in range(self.m):
                v = beta * v + inp[:, :, t] + torch.bmm(s, WT) - TH * s     # miękki reset
                s = spike(v / TH - 1)
                acc = acc + s
            rates.append(acc / self.m)
        H = torch.stack(rates, 2)
        logits = torch.einsum('kbtn,knv->kbtv', H, Wout) + bout[:, None, None, :]
        return logits, H, None

def koszt(H, m, N, M):
    # H: (K,B,T,N) tempo impulsów; M maska ważnych kroków (K,B,T) - liczymy tylko kroki z wejściem
    # tanh: N² MAC rekurencji + N·V MAC odczytu na krok tokenu. LIF: impulsy × (N + V) AC + N MAC membrany na podkrok
    return None

def main(mode, steps, lr, nseeds, out, lam_s=0.0, n_per=64):
    import os; os.makedirs(out, exist_ok=True)
    d = S.zaladuj(); seeds = list(range(1, nseeds + 1)); K = len(seeds)
    m = 0 if mode == 'tanh' else int(mode[3])
    net = S.Sieci(K, 16, seeds) if m == 0 else LIF(K, 16, seeds, m); N = net.N
    opt = torch.optim.Adam(net.params, lr=lr)
    gens = [torch.Generator(device=DEV).manual_seed(1000 + s) for s in seeds]
    sizes = [len(d[t][0][0]) for t in TASKS]; tb = S.test_batch(d, 1000, 500); t0 = time.time(); krzywa = []
    for step in range(steps + 1):
        Xs = []
        for g in gens:
            idxs = [torch.randint(0, sizes[i], (n_per,), device=DEV, generator=g) for i in range(NT)]
            X, Y, M, E, lab, att, task = S.zloz(d, 0, idxs); Xs.append((X, Y, M))
        Xk = torch.stack([x[0] for x in Xs]); Yk = torch.stack([x[1] for x in Xs]); Mk = torch.stack([x[2] for x in Xs]).float()
        logits, H, _ = net.forward(Xk, task)
        ce = F.cross_entropy(logits.reshape(-1, V), Yk.reshape(-1), reduction='none').reshape(Yk.shape)
        L_t = torch.stack([(ce[:, task == t] * Mk[:, task == t]).sum((1, 2)) / Mk[:, task == t].sum((1, 2)) for t in range(NT)], 1)
        loss = L_t.mean(1) + lam_s * H.mean((1, 2, 3))
        opt.zero_grad(set_to_none=True); loss.sum().backward()
        with torch.no_grad():
            nrm = torch.sqrt(sum((p.grad ** 2).flatten(1).sum(1) for p in net.params)); sc = (1.0 / (nrm + 1e-6)).clamp(max=1.0)
            for p in net.params: p.grad.mul_(sc.view(-1, *[1] * (p.dim() - 1)))
        opt.step()
        if step % 2000 == 0 or step == steps:
            with torch.no_grad():
                X, Y, M, E, lab, att, task_te = tb
                lg, Ht, _ = net.forward(X, task_te)
                acc = S.dokladnosc(lg, Y, E, lab, att, task_te)
                # tylko kroki, na których jest prawdziwe wejście lub odpowiedź (bez dopełnienia na końcu)
                valid = ((X != S.BLANK) | (M > 0)).float()                       # (B,T)
                nk = valid.sum().item()
                if m == 0:
                    rate = (Ht.abs() > 0.1).float().mean().item()
                    mac = nk * (N * N + N * V); ac = 0.0
                else:
                    sp = (Ht * valid[None, :, :, None]).sum((1, 2, 3)) * m       # impulsy na sieć
                    rate = (sp / (nk * N * m)).mean().item()
                    ac = (sp * (N + V)).mean().item(); mac = nk * m * N
                energia = (4.6 * mac + 0.9 * ac) / nk                              # pJ na krok tokenu (45 nm, float32)
            krzywa.append((step, acc[:, :4].mean(1).tolist(), rate, energia))
            print(f'{mode} krok {step} {time.time() - t0:.0f}s acc {[round(x, 3) for x in acc[:, :4].mean(1).tolist()]} '
                  f'aktywnosc {rate:.3f} energia {energia / 1e3:.1f} nJ/krok', flush=True)
    res = dict(mode=mode, lam_s=lam_s, th=TH, acc=acc[:, :4].tolist(), srednia=acc[:, :4].mean(1).tolist(), aktywnosc=rate,
               energia_pJ=energia, krzywa=krzywa)
    json.dump(res, open(f'{out}/impulsy_{mode}_{lam_s}.json', 'w')); print('KONIEC', flush=True)

if __name__ == '__main__':
    main(sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5], float(sys.argv[6]) if len(sys.argv) > 6 else 0.0)
