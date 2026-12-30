import json, glob, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TASKS = ["jezyk", "liczby", "przestrzen", "sekwencja"]


def load(d):
    R = {}
    for f in sorted(glob.glob(f"{d}/*.json")):
        r = json.load(open(f)); R.setdefault(r["cond"], []).append(r)
    return R


def table(R, title, conds):
    print(f"\n### {title}")
    print("| warunek | n | dokł. min | spec. języka (p.p.) | zwartość języka | Q wag | łata: spadek języka | łata: spadek innych |")
    print("|---|---|---|---|---|---|---|---|")
    for c in conds:
        rs = R.get(c, [])
        if not rs: continue
        acc = np.array([r["acc"] for r in rs]); spec = np.array([r["spec"][0] for r in rs])
        comp = np.array([r["compact"][0] for r in rs]); Q = np.array([r["Q"] for r in rs])
        lw = [r["laty"]["jezyk"]["spadek_wlasny"] for r in rs if "laty" in r]
        li = [r["laty"]["jezyk"]["spadek_innych"] for r in rs if "laty" in r]
        f = lambda a: f"{np.mean(a):.1f} ± {np.std(a):.1f}" if len(a) else "—"
        print(f"| {c} | {len(rs)} | {acc.min(1).mean():.2f} | {f(spec)} | {np.mean(comp):.2f} | {np.mean(Q):.2f} | {f(lw)} | {f(li)} |")
    return R


def wins(R, a, b, key):
    A = {r["seed"]: key(r) for r in R[a]}; B = {r["seed"]: key(r) for r in R[b]}
    s = sorted(set(A) & set(B)); return sum(A[x] > B[x] for x in s), len(s)


R1 = load("wyniki"); table(R1, "Próba 1 (Mac): wejścia bez miejsca", ["brak", "L1slabe", "L1", "przestrzen"])
for b in ["L1", "brak"]:
    print(f"przestrzeń > {b} w spec. języka: {wins(R1, 'przestrzen', b, lambda r: r['spec'][0])}")
if len(sys.argv) > 1:
    R2 = load(sys.argv[1]); table(R2, "Poprawka 1 (5090): wejścia zmysłów w stałych miejscach", ["brak", "L1", "przestrzen"])
    for b in ["L1", "brak"]:
        print(f"przestrzeń > {b} w spec. języka: {wins(R2, 'przestrzen', b, lambda r: r['spec'][0])}")
        print(f"przestrzeń > {b} w selektywności łaty: {wins(R2, 'przestrzen', b, lambda r: r['laty']['jezyk']['spadek_wlasny']-r['laty']['jezyk']['spadek_innych'])}")
    for c in ["brak", "L1", "przestrzen"]:
        sel = [r['laty']['jezyk']['spadek_wlasny'] - r['laty']['jezyk']['spadek_innych'] for r in R2[c]]
        print(f"{c}: łata języka ≥20 p.p. selektywna w {sum(x >= 20 for x in sel)}/{len(sel)} ziaren")
        cz = [r['compact'][0] for r in R2[c]]
        print(f"{c}: zwartość języka < 0,7 w {sum(x < 0.7 for x in cz)}/{len(cz)}")
        jac = np.mean([[r['jaccard'][0][j] for j in range(1, 4)] for r in R2[c]], 0)
        print(f"{c}: wspólne neurony język–(liczby, przestrzeń, sekwencja), Jaccard: {np.round(jac, 2)}")
    # mapy: spadek języka i średni spadek innych przy wyłączeniu łaty, ziarno 1
    fig, ax = plt.subplots(3, 5, figsize=(15, 9))
    for i, c in enumerate(["brak", "L1", "przestrzen"]):
        r = [x for x in R2[c] if x["seed"] == 1][0]; m = np.array(r["mapa"])
        imp = np.array(r["imp"])
        for t in range(4):
            a = ax[i, t]; im = a.imshow(m[..., t], vmin=0, vmax=100, cmap="magma")
            a.set_title(f"{c}: łata → spadek {TASKS[t]}", fontsize=9); a.axis("off")
        a = ax[i, 4]
        dom = imp.argmax(1).reshape(12, 12)
        a.imshow(dom, cmap="tab10", vmin=0, vmax=9); a.set_title(f"{c}: zadanie, dla którego\nneuron najważniejszy", fontsize=9); a.axis("off")
    fig.colorbar(im, ax=ax[:, :4], shrink=0.6, label="spadek dokładności (p.p.)")
    fig.suptitle("Wyłączanie łat 3×3 na siatce 12×12 (ziarno 1). Język wchodzi u góry, liczby z prawej, przestrzeń u dołu, sekwencje z lewej.\nOstatnia kolumna: niebieski=język, pomarańczowy=liczby, zielony=przestrzeń, czerwony=sekwencja")
    plt.savefig("mapy.png", dpi=110, bbox_inches="tight")
    print("zapisano mapy.png")
