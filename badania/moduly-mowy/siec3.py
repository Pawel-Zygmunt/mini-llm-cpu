"""Poprawka 2: wspólne tokeny dla wszystkich zadań i jedno wspólne „ucho” oraz „usta”.
Słowa, cyfry, pozycje i symbole dzielą te same linie wejścia (np. token 3 to cyfra 3, pozycja P7? nie: patrz R),
więc rozdział zadań nie jest podany z góry przez osobne wejścia ani osobne miejsca wejścia.
Uruchomienie: python siec3.py KROKI KATALOG ZIARNA"""
import sys, os
import numpy as np
import torch
import siec_gpu as s
import siec2
import paczka_gpu

# mapa starych tokenów (45) na wspólne (20)
R = np.zeros(45, dtype=int)
R[0:10] = np.arange(10)            # cyfry 0-9 -> 0-9
R[10:18] = np.arange(4, 12)        # pozycje P0-P7 -> 4-11
R[18:26] = np.arange(8, 16)        # symbole S0-S7 -> 8-15
R[26:43] = np.arange(17)           # słowa (17) -> 0-16
R[43] = 18; R[44] = 19             # GO, pauza

_orig_batch = s.batch


def batch_shared(rng, n_per, eval_mode=False):
    out = []
    for (x, y, m, em, num) in _orig_batch(rng, n_per, eval_mode):
        out.append((R[x.astype(int)], R[y.astype(int)], m, em, num))
    return out


# UWAGA: nie podmieniać s.V_SG / s.V_PL, bo używa ich generator zdań (błąd w 1. uruchomieniu).
V_SG3 = [int(R[i]) for i in [37, 38, 39]]
V_PL3 = [int(R[i]) for i in [40, 41, 42]]
import torch.nn.functional as F


@torch.no_grad()
def evaluate3(model, data, lesion=None):
    accs, losses = [], []
    for t, (x, y, m, em, num) in enumerate(data):
        logits = model(s.to_input(x, t), lesion)
        yy = torch.as_tensor(y).long(); mm = torch.as_tensor(m, dtype=torch.float32)
        ce = F.cross_entropy(logits.reshape(-1, s.V), yy.reshape(-1), reduction="none").reshape(yy.shape)
        losses.append(float((ce * mm).sum() / mm.sum()))
        pred = logits.argmax(-1); emt = torch.as_tensor(em).bool()
        if t == 0:
            p = pred[emt]; nn_ = torch.as_tensor(num)
            ok = torch.where(nn_ == 1, torch.isin(p, torch.tensor(V_PL3)), torch.isin(p, torch.tensor(V_SG3)))
            accs.append(float(ok.float().mean()))
        else:
            accs.append(float((pred[emt] == yy[emt]).float().mean()))
    return np.array(accs), np.array(losses)


s.evaluate = evaluate3
s.batch = batch_shared
s.V = 20

EAR = np.array([0, 5.5]); MOUTH = np.array([11, 5.5])


class RNN3(s.RNN):
    def __init__(self):
        super().__init__()
        C = self.coords.astype(float)
        D = np.sqrt(((C[:, None] - C[None]) ** 2).sum(-1)); mD = D[D > 0].mean()
        de = np.sqrt(((C - EAR) ** 2).sum(-1)) / mD
        dm = np.sqrt(((C - MOUTH) ** 2).sum(-1)) / mD
        Din = np.ones((self.N, s.V + s.NTASK))
        Din[:, :s.V] = (de / de.mean())[:, None]          # wszystkie tokeny wchodzą „uchem”
        Dout = np.tile((dm / dm.mean())[None], (s.V, 1))  # wszystkie wyjścia „ustami”
        self.register_buffer("Din", torch.tensor(Din, dtype=torch.float32))
        self.register_buffer("Dout", torch.tensor(Dout, dtype=torch.float32))


siec2.RNN2 = RNN3

if __name__ == "__main__":
    steps = int(sys.argv[1]); outdir = sys.argv[2]; nseeds = int(sys.argv[3])
    os.makedirs(outdir, exist_ok=True)
    paczka_gpu.main([("brak", 0.0), ("L1", 3e-5), ("przestrzen", 3e-5)], list(range(1, nseeds + 1)), steps, outdir)
