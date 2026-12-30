"""Podsumowanie etapu skali: python podsumuj_skala.py skala144 skala1024 skala10k"""
import json, glob, sys, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CHANCE = np.array([0.5, 0.1, 0.125, 0.125])


def spec_norm(r):
    """Dodatkowa (nierejestrowana) miara: spadki jako % przewagi nad zgadywaniem."""
    M = np.array(r["M"]) / np.clip((np.array(r["acc"][:4]) - CHANCE) * 100, 1e-6, None) * 100
    return [M[t, t] - np.mean([M[t, j] for j in range(4) if j != t]) for t in range(4)]


CONDS = ["brak", "L1", "przestrzen", "przestrzen_rzadka"]
TASKS = ["język", "liczby", "przestrzeń", "sekwencja"]
dirs = sys.argv[1:]
allres = {}
for d in dirs:
    R = {}
    for c in CONDS:
        fs = [f for f in glob.glob(f"{d}/{c}_*.json") if os.path.basename(f)[len(c) + 1:-5].isdigit()]
        fs = sorted(fs, key=lambda f: int(f.split("_")[-1][:-5]))
        R[c] = []
        for f in fs:
            r = json.load(open(f)); r["spec_atr"] = r["spec"]
            if os.path.exists(f[:-5] + "_les.json"):
                r.update(json.load(open(f[:-5] + "_les.json"))); r["les"] = True
            R[c].append(r)
    side = next(r for c in CONDS for r in R[c])["side"]
    allres[side * side] = R
    print(f"\n===== {side * side} neuronów ({d}) =====")
    print(f"{'warunek':18s} n  dokładność[jęz liczb przestrz sekw | jęz-atraktor]   spec.jęz     łata.jęz     zwartość(4 zad.)        Jaccard jęz-inne   aktywne%  rho")
    for c in CONDS:
        rs = R[c]
        if not rs: continue
        acc = np.array([r["acc"] for r in rs]); sp = np.array([r["spec"] for r in rs])
        ps = np.array([r["patch_sel"] for r in rs]); cp = np.array([r["compact"] for r in rs])
        jac = np.array([r["jaccard"][0][1:] for r in rs]); act = np.array([np.mean(r["aktywne_frac"]) for r in rs])
        rho = np.array([r["rho_atryb"] for r in rs])
        print(f"{c:18s} {len(rs)}  " + " ".join(f"{a:.3f}" for a in acc.mean(0)) +
              f"   {sp[:, 0].mean():6.1f}±{sp[:, 0].std():4.1f}  {ps.mean():6.1f}±{ps.std():4.1f}   " +
              " ".join(f"{a:.2f}" for a in cp.mean(0)) + "   " + " ".join(f"{a:.2f}" for a in jac.mean(0)) +
              f"   {act.mean() * 100:5.1f}   " + " ".join(f"{a:.2f}" for a in np.nanmean(rho, 0)))
        ok = [(r["spec"][0] >= 20 and r["patch_sel"] >= 20) for r in rs]
        print(f"{'':18s}    (grupy z {'wyłączania' if all(r.get('les') for r in rs) else 'ATRYBUCJI'}; spec.jęz z atrybucji: {np.mean([r['spec_atr'][0] for r in rs]):.1f})")
        sn = np.array([spec_norm(r) for r in rs])
        print(f"{'':18s}    [dodatkowa] spec. znormalizowana do szansy (jęz liczb przestrz sekw): " + " ".join(f"{a:.1f}" for a in sn.mean(0)) + f";  jęz ≥20: {(sn[:, 0] >= 20).sum()}/{len(rs)}")
        print(f"{'':18s}    spec.jęz≥20 i łata≥20: {sum(ok)}/{len(rs)};  spec wszystkich zadań: " +
              " ".join(f"{a:.1f}" for a in sp.mean(0)) + f";  ważne (wszystkie zad. ≥0,90): {sum(min(r['acc'][:4]) >= 0.9 for r in rs)}/{len(rs)}")

# kryteria
print("\n===== KRYTERIA =====")
if 10000 in allres:
    R = allres[10000]
    rs = R["przestrzen"]
    ok = [(r["spec"][0] >= 20 and r["patch_sel"] >= 20) for r in rs]
    print(f"S1 (10k, przestrzeń, spec.jęz ≥20 i łata ≥20 w ≥2/3): {sum(ok)}/{len(rs)} -> {'TAK' if len(rs) and sum(ok) >= 2 * len(rs) / 3 else 'NIE'}")
    if R["przestrzen_rzadka"] and rs:
        a_r = np.mean([r["acc"][:4] for r in R["przestrzen_rzadka"]], 0); a_p = np.mean([r["acc"][:4] for r in rs], 0)
        act = np.mean([np.mean(r["aktywne_frac"]) for r in R["przestrzen_rzadka"]])
        s2 = act <= 0.10 and np.all(a_r >= a_p - 0.03)
        print(f"S2 (10k rzadka: aktywne ≤10% i dokładność ≥ przestrzeń−3pp): aktywne {act * 100:.1f}%, różnica dokładności " +
              " ".join(f"{(x - y) * 100:+.1f}" for x, y in zip(a_r, a_p)) + f" -> {'TAK' if s2 else 'NIE'}")
print("Trend spec. języka (średnia) wg rozmiaru:")
for c in CONDS:
    print(f"  {c:18s} " + "  ".join(f"{n}: {np.mean([r['spec'][0] for r in allres[n][c]]):6.1f}" if allres[n][c] else f"{n}: -" for n in sorted(allres)))

# rysunek: mapy łat (ziarno 1) dla każdego rozmiaru, warunki przestrzen i rzadka
sizes = sorted(allres)
fig, ax = plt.subplots(len(sizes) * 2, 5, figsize=(15, 3 * 2 * len(sizes)))
ax = np.atleast_2d(ax)
cols = np.array([[0.12, 0.47, 0.71], [1.0, 0.5, 0.05], [0.17, 0.63, 0.17], [0.84, 0.15, 0.16]])
for si, n in enumerate(sizes):
    for ci, c in enumerate(["przestrzen", "przestrzen_rzadka"]):
        row = si * 2 + ci
        rs = allres[n][c]
        if not rs: continue
        P = np.array(rs[0]["patch_drops"])
        for t in range(4):
            a = ax[row, t]; im = a.imshow(P[..., t], vmin=0, vmax=100, cmap="magma"); a.set_xticks([]); a.set_yticks([])
            a.set_title(f"{n} | {c} | łata → spadek: {TASKS[t]}", fontsize=8)
        dom = cols[P.argmax(-1)] * (P.max(-1, keepdims=True) / 100).clip(0.15, 1)
        ax[row, 4].imshow(dom); ax[row, 4].set_xticks([]); ax[row, 4].set_yticks([])
        ax[row, 4].set_title("które zadanie najbardziej psuje łata", fontsize=8)
fig.suptitle("Wyłączanie łat (~6% neuronów), ziarno 1. Ucho u góry, usta u dołu. Kolory: niebieski=język, pomarańcz.=liczby, zielony=przestrzeń, czerwony=sekwencja", fontsize=10)
plt.tight_layout(); plt.savefig("mapy-skala.png", dpi=90)
print("zapisano mapy-skala.png")
