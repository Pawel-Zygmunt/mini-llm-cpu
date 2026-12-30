"""Poprawka 1: wejścia zmysłów wchodzą w określonych miejscach siatki (jak słuch, wzrok), wyjścia też.
Koszt połączeń obejmuje wtedy także wejścia i wyjścia. Dodatkowa miara: wyłączanie łat 3x3 (bez wybierania neuronów)."""
import sys, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import siec_gpu as s

# modalność każdego tokenu: 0 język, 1 liczby, 2 przestrzeń, 3 sekwencja, -1 wspólne
MOD = np.full(s.V + s.NTASK, -1)
MOD[s.DIG] = 1; MOD[s.POS] = 2; MOD[s.SYM] = 3; MOD[26:43] = 0
ANCH = np.array([[0, 5.5], [5.5, 11], [11, 5.5], [5.5, 0]])  # góra, prawo, dół, lewo


class RNN2(s.RNN):
    def __init__(self):
        super().__init__()
        C = self.coords.astype(float)
        D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1)); mD = D[D > 0].mean()
        da = np.sqrt(((C[:, None] - ANCH[None]) ** 2).sum(-1)) / mD  # N x 4
        Din = np.ones((self.N, s.V + s.NTASK))
        for j, m in enumerate(MOD):
            if m >= 0: Din[:, j] = da[:, m] / da.mean()
        self.register_buffer("Din", torch.tensor(Din, dtype=torch.float32))
        self.register_buffer("Dout", torch.tensor(Din[:, :s.V].T.copy(), dtype=torch.float32))


def train2(cond, lam, seed, steps, n_per=64):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = RNN2()
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    for st in range(steps):
        data = s.batch(rng, n_per)
        L = sum(s.task_loss(model, data)) / s.NTASK
        Wr, Wi, Wo = model.Wrec.abs(), model.Win.weight.abs(), model.Wout.weight.abs()
        if cond == "L1": L = L + lam * (Wr.sum() + Wi.sum() + Wo.sum())
        elif cond == "przestrzen": L = L + lam * ((Wr * model.D).sum() + (Wi * model.Din).sum() + (Wo * model.Dout).sum())
        opt.zero_grad(); L.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
    return model


def patch_map(model, seed):
    rng = np.random.default_rng(2000 + seed)
    data = s.batch(rng, 400, eval_mode=True)
    acc0, _ = s.evaluate(model, data)
    side = 12; drops = np.zeros((side - 2, side - 2, s.NTASK))
    for i in range(side - 2):
        for j in range(side - 2):
            les = torch.ones(model.N)
            for a in range(3):
                for b in range(3): les[(i + a) * side + (j + b)] = 0
            acc, _ = s.evaluate(model, data, les)
            drops[i, j] = (acc0 - acc) * 100
    out = {}
    for t in range(s.NTASK):
        flat = drops[..., t].reshape(-1); k = int(flat.argmax())
        other = np.delete(drops.reshape(-1, s.NTASK)[k], t)
        out[s.TASKS[t]] = dict(najgorsza_lata=[k // (side - 2), k % (side - 2)], spadek_wlasny=float(flat[k]),
                               spadek_innych=float(other.mean()))
    return drops, out


if __name__ == "__main__":
    cond, lam, seed, name = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
    t0 = time.time(); m = train2(cond, lam, seed, 8000)
    r = s.analyse(m, seed)
    drops, pm = patch_map(m, seed)
    r.update(cond=name, lam=lam, seed=seed, czas=round(time.time() - t0), laty=pm, mapa=drops.tolist())
    json.dump(r, open(f"wyniki2/{name}_{seed}.json", "w"))
    torch.save(m.state_dict(), f"wyniki2/{name}_{seed}.pt")
    print(name, seed, np.round(r["acc"], 3), "spec", np.round(r["spec"], 1), "zwart", np.round(r["compact"], 2),
          "Q", round(r["Q"], 3), "lata_jezyk", round(pm["jezyk"]["spadek_wlasny"], 1), round(pm["jezyk"]["spadek_innych"], 1), flush=True)
